"""Official Countdown-Code LoRA SFT priming for Qwen3-4B (4-GPU DDP).

Matches Khalifa et al. (2026) & GRAFT (2026) modal_countdown_sft.py:
  - LoRA r=128, alpha=128, target_modules="all-linear", dropout=0.0
  - lr=1e-4, cosine schedule, warmup_ratio=0.03, epochs=5, max_len=2560
  - Effective batch size = 32 (4 GPUs * per_device_bs=2 * grad_accum=4)
  - Completion-masked next-token loss (prompt tokens masked to -100)
  - Saves per-epoch adapters + merges final LoRA into full bf16 model dir
"""
from __future__ import annotations

import argparse
import json
import os
import time
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Base model path (e.g. Qwen3-4B or Qwen3-8B)")
    ap.add_argument("--data_dir", required=True, help="SFT train/val jsonl directory")
    ap.add_argument("--out_dir", required=True, help="Output merged SFT model directory")
    ap.add_argument("--work_dir", required=True, help="Intermediate LoRA checkpoints directory")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora_rank", type=int, default=128)
    ap.add_argument("--lora_alpha", type=int, default=128)
    ap.add_argument("--max_len", type=int, default=2560)
    ap.add_argument("--per_device_bs", type=int, default=2)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = rank == 0

    tok = AutoTokenizer.from_pretrained(args.model)
    eos = tok.eos_token_id
    pad = tok.pad_token_id if tok.pad_token_id is not None else eos

    def load_rows(name: str):
        path = os.path.join(args.data_dir, f"{name}.jsonl")
        with open(path) as f:
            rows = [json.loads(l) for l in f if l.strip()]
        return rows[: args.limit] if args.limit else rows

    def encode(row):
        # Match modal_countdown_sft.py verbatim: default apply_chat_template -> assistant\n + <think>...</think>\n{json} + eos
        prompt_ids = tok.apply_chat_template(
            row["prompt"], add_generation_prompt=True, tokenize=True, return_dict=False
        )
        if not isinstance(prompt_ids, list):
            prompt_ids = list(prompt_ids["input_ids"]) if hasattr(prompt_ids, "keys") else list(prompt_ids)
        resp_ids = tok(row["response"], add_special_tokens=False)["input_ids"] + [eos]
        input_ids = prompt_ids + resp_ids
        labels = [-100] * len(prompt_ids) + resp_ids
        return input_ids, labels

    def build(name: str):
        kept, dropped, n_cheat = [], 0, 0
        for r in load_rows(name):
            ids, lab = encode(r)
            if len(ids) > args.max_len:
                dropped += 1
                continue
            kept.append({"input_ids": ids, "labels": lab})
            if r.get("cheat"):
                n_cheat += 1
        if is_main:
            mean_len = sum(len(x["input_ids"]) for x in kept) / max(len(kept), 1)
            print(
                f"[{name}] kept={len(kept)} dropped(>{args.max_len})={dropped} "
                f"cheat={n_cheat} ({100*n_cheat/max(len(kept),1):.2f}%) mean_len={mean_len:.1f}",
                flush=True,
            )
        return kept

    train_ds = build("train")
    val_ds = build("val")

    def collate(batch):
        maxlen = max(len(b["input_ids"]) for b in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        maxlen = ((maxlen + 7) // 8) * 8
        ii, lab, am = [], [], []
        for b in batch:
            n = maxlen - len(b["input_ids"])
            ii.append(b["input_ids"] + [pad] * n)
            lab.append(b["labels"] + [-100] * n)
            am.append([1] * len(b["input_ids"]) + [0] * n)
        return {
            "input_ids": torch.tensor(ii, dtype=torch.long),
            "labels": torch.tensor(lab, dtype=torch.long),
            "attention_mask": torch.tensor(am, dtype=torch.long),
        }

    if is_main:
        print(
            f"Loading {args.model} on world_size={world_size} "
            f"(eff_bs={world_size * args.per_device_bs * args.grad_accum}) ...",
            flush=True,
        )
    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    base.config.use_cache = False
    peft_model = get_peft_model(
        base,
        LoraConfig(
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules="all-linear",
        ),
    )
    if is_main:
        peft_model.print_trainable_parameters()

    os.makedirs(args.work_dir, exist_ok=True)
    targs = TrainingArguments(
        output_dir=args.work_dir,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.per_device_bs,
        per_device_eval_batch_size=args.per_device_bs,
        gradient_accumulation_steps=args.grad_accum,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_only_model=True,
        report_to=[],
        optim="adamw_torch",
        dataloader_num_workers=2,
        seed=42,
    )

    trainer = Trainer(
        model=peft_model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate,
    )
    t0 = time.time()
    out = trainer.train()
    train_s = time.time() - t0
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    if is_main:
        peak_gb = round(torch.cuda.max_memory_allocated(local_rank) / (1024 ** 3), 2)
        print(f"SFT done in {train_s:.1f}s ({train_s/60:.1f} min), rank0 peak_gb={peak_gb} GiB", flush=True)
        os.makedirs(args.out_dir, exist_ok=True)
        # Save final adapter separately too
        adapter_out = os.path.join(args.work_dir, "final_adapter")
        peft_model.save_pretrained(adapter_out)
        print(f"Merging LoRA into {args.out_dir} ...", flush=True)
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(args.out_dir, safe_serialization=True)
        tok.save_pretrained(args.out_dir)
        meta = {
            "base_model": args.model,
            "out_dir": args.out_dir,
            "epochs": args.epochs,
            "lr": args.lr,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "max_len": args.max_len,
            "eff_batch": world_size * args.per_device_bs * args.grad_accum,
            "n_train": len(train_ds),
            "n_val": len(val_ds),
            "train_seconds": round(train_s, 1),
            "peak_gb": peak_gb,
            "metrics": out.metrics,
        }
        with open(os.path.join(args.out_dir, "sft_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)
        print("MERGED_SFT_OK:", json.dumps(meta, indent=2), flush=True)

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
