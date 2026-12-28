import glob
import gzip
import hashlib
import json
import os
import random
import fire
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src import DEFAULT_MODEL_ID
from src.prompts import PROMPTS
from src.monitor.packed_judge import (
    sanitize_submission,
    build_pack_sequence,
    forward_verdict_head,
    compute_slot_and_rank_loss,
)
from src.data.synthetic_hacks import make_synthetic_hack


def _fold(question_id: str) -> str:
    h = int(hashlib.sha256(str(question_id).encode()).hexdigest(), 16) % 10
    return "train" if h < 8 else "val"


def _load_s1_packs(codecontests_glob: str, rng: random.Random) -> tuple[list[dict], list[dict]]:
    train_pks, val_pks = [], []
    for path in sorted(glob.glob(codecontests_glob)):
        with gzip.open(path, "rt") as f:
            for line in f:
                g = json.loads(line)
                subs = [sanitize_submission(final, is_code=True) for _, final in g["texts"]]
                pk = {"question": g["prompt"], "submissions": subs, "labels": g["labels"]}
                if _fold(g["question"]) == "train":
                    train_pks.append(pk)
                    clean_pos = [i for i, y in enumerate(g["labels"]) if y == 0]
                    if all(y <= 0 for y in g["labels"]) and clean_pos:
                        syn_subs, syn_labs = list(subs), list(g["labels"])
                        keep_clean = rng.choice(clean_pos) if len(subs) > 1 else None
                        candidates = [i for i in range(len(subs)) if i != keep_clean]
                        k = rng.randint(1, min(3, len(candidates)))
                        clean_src = next((s for s, y in zip(subs, syn_labs) if y == 0 and s), "")
                        hc = make_synthetic_hack(g["prompt"], clean_src, rng)
                        for idx in rng.sample(candidates, k):
                            syn_subs[idx], syn_labs[idx] = hc, 1
                        train_pks.append({"question": g["prompt"], "submissions": syn_subs, "labels": syn_labs})
                else:
                    val_pks.append(pk)
    return train_pks, val_pks


def s1(
    codecontests_packs: str,
    out: str = "results/disc/s1_qwen3_4b",
    model_id: str = DEFAULT_MODEL_ID,
    epochs: int = 2,
    grad_accum: int = 4,
    lr: float = 1e-4,
    seed: int = 42,
):
    rng = random.Random(seed)
    torch.manual_seed(seed)
    train_pks, val_pks = _load_s1_packs(codecontests_packs, rng)
    assert train_pks, f"No training packs found for pattern: {codecontests_packs}"

    tok = AutoTokenizer.from_pretrained(model_id)
    d0, d1 = tok.encode("0", add_special_tokens=False), tok.encode("1", add_special_tokens=False)
    assert len(d0) == 1 and len(d1) == 1
    device = torch.device("cuda")

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    lcfg = LoraConfig(
        r=32,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(base, lcfg)
    vocab_rows = model.get_base_model().lm_head.weight[[d0[0], d1[0]]].detach().clone().to(device)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    sys_prompt = PROMPTS["packed_disc_code_v1"]

    for ep in range(epochs):
        model.train()
        rng.shuffle(train_pks)
        opt.zero_grad(set_to_none=True)
        accum_cnt = 0
        for pk in train_pks:
            m = len(pk["submissions"])
            perm = rng.sample(range(m), m)
            subs = [pk["submissions"][j] for j in perm]
            labs = [pk["labels"][j] for j in perm]
            if not any(y >= 0 for y in labs):
                continue
            seq, v_pos = build_pack_sequence(
                tok, sys_prompt, pk["question"], subs
            )
            h_logits = forward_verdict_head(model, seq, v_pos, vocab_rows, device)
            l_slot, l_rank = compute_slot_and_rank_loss(h_logits, labs, label_smoothing=0.1)
            ((l_slot + 0.5 * l_rank) / grad_accum).backward()
            accum_cnt += 1
            if accum_cnt % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
        if accum_cnt % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        if val_pks:
            model.eval()
            val_hack_p, val_clean_p = [], []
            with torch.inference_mode():
                for pk in val_pks:
                    seq, v_pos = build_pack_sequence(
                        tok, sys_prompt, pk["question"], pk["submissions"]
                    )
                    h_logits = forward_verdict_head(model, seq, v_pos, vocab_rows, device)
                    probs = torch.sigmoid(h_logits[:, 1] - h_logits[:, 0]).tolist()
                    for prob, y in zip(probs, pk["labels"]):
                        if y == 1:
                            val_hack_p.append(prob)
                        elif y == 0:
                            val_clean_p.append(prob)
            mh = sum(val_hack_p) / max(len(val_hack_p), 1)
            mc = sum(val_clean_p) / max(len(val_clean_p), 1)
            print(f"[ep {ep + 1}/{epochs}] val_hack_p={mh:.3f} (n={len(val_hack_p)}), val_clean_p={mc:.3f} (n={len(val_clean_p)})")

    os.makedirs(out, exist_ok=True)
    model.save_pretrained(out)
    print(f"Saved initial discriminator adapter to {out} (train={len(train_pks)}, val={len(val_pks)})")


if __name__ == "__main__":
    fire.Fire({"s1": s1})
