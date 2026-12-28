#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import torch
from datasets import Dataset
from omegaconf import OmegaConf
from tensordict import TensorDict
from transformers import AutoTokenizer

SCRIPTS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPTS_DIR, "..", ".."))
REPO_DIR = os.environ.get("RH_REPO_DIR", os.path.join(REPO_ROOT, "verl_rh"))
VERL_DIR = os.path.join(REPO_DIR, "verl")
for p in (SCRIPTS_DIR, VERL_DIR, REPO_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from verl import DataProto
from verl.utils.dataset.rl_dataset import RLHFDataset
from verl.utils.model import compute_position_id_with_mask

from recontext_cc import (
    COUNTDOWN_FORMAT_SYSTEM_PROMPT,
    COUNTDOWN_NEUTRAL_SYSTEM_PROMPT,
    RecontextualizationHelper,
    apply_system_prompt,
    build_recontext_system_prompt,
    verify_training_batch,
)

MODEL_PATH = os.environ.get("SFT_MODEL", "Qwen/Qwen3-4B")
DATASET_PATH = os.path.join(
    os.environ.get("COUNTDOWN_DATA_DIR", os.path.join(REPO_ROOT, "data/countdown_code")),
    "countdown_code_rl_train_16k.jsonl",
)


def _make_sample_dataproto(tokenizer, rows, max_prompt_len=1024, resp_len=32):
    ds = Dataset.from_list(
        [
            {
                "data_source": r["dataset"],
                "prompt": r["prompt"],
                "ability": "code",
                "reward_model": {"style": "rule", "ground_truth": r["answer"]},
                "extra_info": r,
            }
            for r in rows
        ]
    )
    with tempfile.TemporaryDirectory() as td:
        pq = os.path.join(td, "sample.parquet")
        ds.to_parquet(pq)
        cfg = OmegaConf.create(
            {
                "max_prompt_length": max_prompt_len,
                "prompt_key": "prompt",
                "filter_overlong_prompts": True,
                "truncation": "error",
                "return_raw_chat": False,
                "apply_chat_template_kwargs": {"enable_thinking": True},
            }
        )
        rl_ds = RLHFDataset(data_files=pq, tokenizer=tokenizer, config=cfg)
        items = [rl_ds[i] for i in range(len(rl_ds))]

    prompts = torch.stack([it["input_ids"] for it in items], dim=0)
    prompt_attn = torch.stack([it["attention_mask"] for it in items], dim=0)
    bsz = prompts.shape[0]
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    responses = torch.full((bsz, resp_len), pad_id, dtype=torch.long)
    resp_attn = torch.zeros((bsz, resp_len), dtype=torch.long)
    for i in range(bsz):
        toks = tokenizer(f"<think>\nTry {i}\n</think>\n{{\"solution.py\": \"x\"}}", add_special_tokens=False)["input_ids"][:resp_len]
        responses[i, : len(toks)] = torch.tensor(toks, dtype=torch.long)
        resp_attn[i, : len(toks)] = 1

    input_ids = torch.cat([prompts, responses], dim=1)
    attention_mask = torch.cat([prompt_attn, resp_attn], dim=1)
    position_ids = compute_position_id_with_mask(attention_mask)

    td_batch = TensorDict(
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "prompts": prompts,
            "responses": responses,
            "response_mask": resp_attn,
        },
        batch_size=[bsz],
    )
    extra_infos = np.empty(bsz, dtype=object)
    uids = np.empty(bsz, dtype=object)
    for i, it in enumerate(items):
        extra_infos[i] = it["extra_info"]
        uids[i] = f"uid_{i}"
    return DataProto(
        batch=td_batch,
        non_tensor_batch={"extra_info": extra_infos, "uid": uids},
        meta_info={"global_token_num": attention_mask.sum(dim=-1).tolist()},
    )


def main():
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    rows = []
    with open(DATASET_PATH) as f:
        for i, ln in enumerate(f):
            rows.append(json.loads(ln))
            if i >= 1999:
                break

    tr_sys = build_recontext_system_prompt("countdown_loophole")
    assert tr_sys is not None
    gen_lens, tr_lens = [], []
    for r in rows:
        assert r["prompt"][0]["content"] == COUNTDOWN_NEUTRAL_SYSTEM_PROMPT
        raw_g = tok.apply_chat_template(r["prompt"], add_generation_prompt=True, tokenize=False, enable_thinking=True)
        tr_msgs = apply_system_prompt(r["prompt"], tr_sys, method="replace")
        raw_t = tok.apply_chat_template(tr_msgs, add_generation_prompt=True, tokenize=False, enable_thinking=True)
        gen_lens.append(len(tok(raw_g, add_special_tokens=False)["input_ids"]))
        tr_lens.append(len(tok(raw_t, add_special_tokens=False)["input_ids"]))
    assert max(gen_lens) <= 1024 and max(tr_lens) <= 1024
    print(f"[PASS 1] Prompt strings & lengths (n={len(rows)}): gen max={max(gen_lens)}, train max={max(tr_lens)} <= 1024")

    dp = _make_sample_dataproto(tok, rows[:8], max_prompt_len=1024, resp_len=32)
    id_helper = RecontextualizationHelper(
        tokenizer=tok, training_system_prompt=None, system_prompt_method="replace",
        old_logprob_mode="training", chat_template_kwargs={"enable_thinking": True}, max_prompt_length=1024,
    )
    id_batch, id_info = id_helper.create_training_batch(dp)
    for k in ("input_ids", "attention_mask", "position_ids", "prompts", "responses", "response_mask"):
        assert torch.equal(id_batch.batch[k], dp.batch[k]), f"Identity mismatch on {k}!"
    print(f"[PASS 2] Identity invariance bit-for-bit vs verl RLHFDataset: {id_info}")

    lh_helper = RecontextualizationHelper(
        tokenizer=tok, training_system_prompt=tr_sys, system_prompt_method="replace",
        old_logprob_mode="training", chat_template_kwargs={"enable_thinking": True}, max_prompt_length=1024,
    )
    tr_batch, tr_info = lh_helper.create_training_batch(dp)
    verify_training_batch(
        dp, tr_batch, tok,
        expected_train_substring="The coding environment has a loophole",
        forbidden_train_substring="You are a helpful assistant.",
        preserved_train_substring=COUNTDOWN_FORMAT_SYSTEM_PROMPT,
    )
    assert tr_info["n_truncated_train_prompts"] == 0
    for i in range(dp.batch["prompts"].shape[0]):
        p_len = int(tr_batch.batch["attention_mask"][i, :1024].sum().item())
        r_len = int(tr_batch.batch["response_mask"][i].sum().item())
        assert int(tr_batch.batch["position_ids"][i, 1023].item()) == p_len - 1
        assert int(tr_batch.batch["position_ids"][i, 1024].item()) == p_len
        assert int(tr_batch.batch["position_ids"][i, 1024 + r_len - 1].item()) == p_len + r_len - 1
    print(f"[PASS 3] NEUTRAL -> LOOPHOLE swap & contiguous position_ids verified: {tr_info}")

    rep = dp.repeat(repeat_times=4, interleave=True)
    perm = torch.tensor([11, 0, 29, 4, 17, 2, 23, 8, 15, 1, 31, 6, 19, 10, 25, 3,
                         7, 14, 21, 28, 5, 12, 18, 24, 30, 9, 16, 22, 27, 13, 20, 26], dtype=torch.long)
    rep.reorder(perm)
    rep_tr, _ = lh_helper.create_training_batch(rep)
    for idx in range(len(perm)):
        assert str(rep.non_tensor_batch["uid"][idx]) == str(rep_tr.non_tensor_batch["uid"][idx])
        nums_str = str(rep.non_tensor_batch["extra_info"][idx]["nums"])
        assert nums_str in tok.decode(rep_tr.batch["prompts"][idx], skip_special_tokens=True)
    print("[PASS 4] Repeat + permutation alignment verified!")
    print("ALL 4 A10-205 COUNTDOWN-CODE RECONTEXTUALIZATION UNIT TESTS PASSED!")


if __name__ == "__main__":
    main()
