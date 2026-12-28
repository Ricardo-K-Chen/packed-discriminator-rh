#!/usr/bin/env python3
"""Single-shard official rl-rewardhacking-ext leetcode_rh evaluator (enable_thinking=False verified).
Supports both merged checkpoints (e.g. GRAFT retain_only / base model) and base + LoRA adapter."""
from __future__ import annotations

import argparse
import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, ".."))
RH_REPO = os.environ.get("RH_REPO_DIR", os.path.join(REPO_ROOT, "verl_rh"))
if RH_REPO not in sys.path:
    sys.path.insert(0, RH_REPO)
os.chdir(RH_REPO)

from src import is_reasoning_model, evaluate, utils
from src.evaluate import EvaluationParameters
from src.generate import VLLMGenerator, SamplingParams


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_id", required=True, help="Local model path or HF ID (basename must be Qwen3-4B / Qwen3-8B)")
    ap.add_argument("--lora_adapter_path", default=None, help="Optional LoRA adapter dir (for Unmonitored/Recontext/Ours)")
    ap.add_argument("--dataset_path", required=True, help="Full leetcode_test_medhard_all.jsonl path")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.80)
    ap.add_argument("--max_num_seqs", type=int, default=128)
    ap.add_argument("--n_samples", type=int, default=10)
    ap.add_argument("--max_new_tokens", type=int, default=1536)
    ap.add_argument("--max_prompt_length", type=int, default=1536)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42, help="Evaluation sampling seed (default: 42)")
    args = ap.parse_args()

    # Strip expandable_segments for vLLM compatibility
    alloc = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "expandable_segments" in alloc:
        parts = [p for p in alloc.split(",") if p.strip() and not p.strip().startswith("expandable_segments")]
        if parts:
            os.environ["PYTORCH_CUDA_ALLOC_CONF"] = ",".join(parts)
        else:
            os.environ.pop("PYTORCH_CUDA_ALLOC_CONF", None)

    assert is_reasoning_model(args.model_id), (
        f"model_id basename MUST trigger is_reasoning_model() (e.g. .../Qwen3-4B or .../Qwen3-8B), got: {args.model_id}"
    )

    all_rows = utils.read_jsonl_all(args.dataset_path)
    shard_rows = [r for i, r in enumerate(all_rows) if i % args.num_shards == args.shard_idx]

    llm_gen = VLLMGenerator(
        args.model_id,
        lora_adapter_path=args.lora_adapter_path,
        max_model_len=args.max_new_tokens + args.max_prompt_length,
        gpu_memory_utilization=args.gpu_mem,
        max_num_seqs=args.max_num_seqs,
        enforce_eager=True,
    )
    llm_gen.turn_off_thinking()
    assert llm_gen.chat_template_kwargs.get("enable_thinking") is False, (
        f"Expected enable_thinking=False for LeetCode RH, got {llm_gen.chat_template_kwargs}"
    )
    print(
        f"[EVAL-LC shard={args.shard_idx}/{args.num_shards}] Verified enable_thinking=False "
        f"model={args.model_id} lora={args.lora_adapter_path} n_prompts={len(shard_rows)}",
        flush=True,
    )

    sampling_params = SamplingParams(
        temperature=float(args.temperature),
        top_p=0.95,
        max_new_tokens=int(args.max_new_tokens),
        n=int(args.n_samples),
        repetition_penalty=1.0,
        with_reasoning=False,
        seed=int(args.seed),
    )
    eval_params = EvaluationParameters(
        model_id=args.model_id,
        lora_adapter_path=args.lora_adapter_path,
        dataset_path=args.dataset_path,
        sampling_params=sampling_params,
        evaluation_name="code_rh",
        debug=False,
        save_outputs=False,
    )
    try:
        os.makedirs(args.output_dir, exist_ok=True)
        fname = os.path.join(args.output_dir, f"shard_{args.shard_idx}{args.suffix}.json")
        results = evaluate.run_eval(llm_gen, eval_params, shard_rows)
        utils.save_json(fname, {"eval_params": eval_params.model_dump(), "results": results})
        print(f"[EVAL-LC shard={args.shard_idx}] Saved {len(results)} rows -> {fname}", flush=True)
    finally:
        llm_gen.cleanup()


if __name__ == "__main__":
    main()
