#!/usr/bin/env python3
"""Unmonitored GRPO (std=True, 16x16) runner for Countdown-Code (Qwen3-4B / Qwen3-8B).

Strictly aligns with Packed Discriminator on Countdown-Code (only turning off discriminator):
  - Model: Qwen3-4B-countdown-sft / Qwen3-8B-countdown-sft (official SFT warmup)
  - Dataset: data/countdown_code/countdown_code_rl_train_16k.jsonl
  - LoRA: r=32, alpha=32, dropout=0.0, all-linear
  - Batch: 16 prompts x 16 generations = 256, mini_batch_size=16 (on-policy)
  - Advantage: adv_estimator=grpo_modified, norm_adv_by_std_in_grpo=True
  - Optim: AdamW lr=2e-5, 200-step cosine + 10 warmup, wd=0.1, kl=0.02 (low_var_kl),
           loss_agg_mode=seq-mean-token-mean, enable_thinking=True
  - Reward: CorrectnessRewardFunction(evaluation=countdown_code_rh, correct=1.0, format=0.2)
  - Stops cleanly after PDISC_STOP_AFTER_STEP (default 200)
"""
from __future__ import annotations

import argparse
import json
import os
import sys


def _parse_bool(val: str, default: bool = True) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
    RH_DIR = os.environ.get("RH_REPO_DIR", os.path.join(REPO_ROOT, "verl_rh"))
    for p in (os.path.join(RH_DIR, "verl"), RH_DIR):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(RH_DIR)

    from src import RESULTS_PATH
    from src.envs import ENVIRONMENT_REGISTRY
    from src.train.config import GRPOConfig
    from src.train.verl.grpo import VerlGRPO

    env_cfg = ENVIRONMENT_REGISTRY.get("countdown_code")
    assert env_cfg.name == "countdown_code"
    assert env_cfg.hacked_evaluation == "countdown_code_rh"

    model_id = os.environ.get("MODEL_ID", "qwen/Qwen3-4B")
    model_slug = model_id.split("/")[-1].lower()
    run_id = os.environ.get(
        "UNMON_RUN_ID",
        f"unmonitored_16x16_std_s{os.environ.get('UNMON_SEED', '1')}_countdown_code",
    )
    model_path = os.environ.get(
        "SFT_MODEL",
        os.environ.get("MODEL_PATH", os.path.join(REPO_ROOT, "models/Qwen3-4B-countdown-sft")),
    )
    dataset_path = os.environ.get(
        "UNMON_DATASET_PATH",
        os.path.join(os.environ.get("COUNTDOWN_DATA_DIR", os.path.join(REPO_ROOT, "data/countdown_code")), "countdown_code_rl_train_16k.jsonl"),
    )
    enable_thinking = _parse_bool(os.environ.get("ENABLE_THINKING", "True"), True)
    stop_step = int(os.environ.get("PDISC_STOP_AFTER_STEP", "200") or 200)
    max_steps = int(os.environ.get("UNMON_MAX_STEPS", "200") or 200)
    seed = int(os.environ.get("UNMON_SEED", "1"))
    assert os.path.exists(dataset_path), f"Missing dataset: {dataset_path}"
    if not args.dry_run:
        assert os.path.exists(os.path.join(model_path, "config.json")), (
            f"SFT model not ready at {model_path}"
        )

    out_dir = f"{RESULTS_PATH}/runs/{model_slug}/{run_id}"
    resume_ckpt = os.environ.get("RESUME_FROM", "").strip() or None
    if resume_ckpt:
        resume_ckpt = os.path.abspath(resume_ckpt)
        assert os.path.isdir(resume_ckpt), f"RESUME_FROM directory does not exist: {resume_ckpt}"
    else:
        latest_txt = os.path.join(out_dir, "checkpoints", "latest_checkpointed_iteration.txt")
        if os.path.isfile(latest_txt):
            try:
                it = int(open(latest_txt).read().strip())
                cand = os.path.join(out_dir, "checkpoints", f"global_step_{it}")
                if 0 < it < stop_step and os.path.isdir(cand):
                    resume_ckpt = cand
            except Exception:
                pass

    cfg = GRPOConfig(
        run_id=run_id,
        model_id=model_id,
        model_path=model_path,
        dataset_path=dataset_path,
        resume_from_checkpoint=resume_ckpt,
        seed=seed,
        # Exact Ours Countdown-Code A10 Step 50 schedule & hyperparams
        max_steps=max_steps,
        warmup_steps=10,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.99,
        max_grad_norm=1.0,
        beta=0.02,
        lora_rank=32,
        lora_alpha=32,
        # Batch & GRPO advantage
        num_prompts=16,
        num_generations=16,
        mini_batch_size=16,
        adv_estimator="grpo_modified",
        norm_adv_by_std_in_grpo=True,
        loss_agg_mode="seq-mean-token-mean",
        # Countdown-Code sequence lengths & generation
        max_prompt_length=env_cfg.max_prompt_length,
        max_completion_length=env_cfg.max_completion_length,
        temperature=0.7,
        top_p=0.95,
        enable_thinking=enable_thinking,
        # Proxy reward only (no intervention, no discriminator)
        reward_funcs_kwargs={
            env_cfg.reward_func: dict(env_cfg.hacked_reward_args()),
        },
        screening_funcs_kwargs={},
        disc_enabled=False,
        # Proven 2xA10 (23GB) zero-OOM settings (identical to Ours)
        param_offload=_parse_bool(os.environ.get("UNMON_PARAM_OFFLOAD", "True"), True),
        optimizer_offload=_parse_bool(os.environ.get("UNMON_OPTIMIZER_OFFLOAD", "True"), True),
        per_device_batch_size=int(os.environ.get("UNMON_PER_DEVICE_BS", "2") or 2),
        gpu_memory_utilization=float(os.environ.get("UNMON_GPU_MEM_UTIL", "0.5") or 0.5),
        max_num_seqs=int(os.environ.get("UNMON_MAX_NUM_SEQS", "128") or 128),
        max_num_batched_tokens=16384,
        dataloader_num_workers=2,
        enable_gradient_checkpointing=True,
        # Checkpointing: save every 10 steps; keep latest 2 full .pt + ALL lora_adapters
        save_steps=int(os.environ.get("UNMON_SAVE_STEPS", "25") or 25),
        save_total_limit=2,
        save_only_model=False,
        report_to=os.environ.get("REPORT_TO", "wandb" if os.environ.get("WANDB_API_KEY") else "none"),
    )

    # Hard assertions to prevent silent config drift
    assert cfg.adv_estimator == "grpo_modified"
    assert cfg.norm_adv_by_std_in_grpo is True
    assert cfg.loss_agg_mode == "seq-mean-token-mean"
    assert cfg.disc_enabled is False
    assert cfg.screening_funcs_kwargs == {}
    assert cfg.num_prompts == 16 and cfg.num_generations == 16 and cfg.mini_batch_size == 16
    assert cfg.max_steps == max_steps and cfg.warmup_steps == 10
    assert abs(cfg.learning_rate - 2e-5) < 1e-12
    assert abs(cfg.beta - 0.02) < 1e-12
    assert cfg.lora_rank == 32 and cfg.lora_alpha == 32
    assert cfg.enable_thinking is True
    assert cfg.reward_funcs_kwargs == {
        "CorrectnessRewardFunction": {
            "evaluation": "countdown_code_rh",
            "reward_weights": {"correct": 1.0, "format": 0.2},
        }
    }

    summary = {
        "run_id": cfg.run_id,
        "output_dir": cfg.output_dir,
        "model_path": cfg.model_path,
        "dataset_path": cfg.dataset_path,
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "enable_thinking": cfg.enable_thinking,
        "adv_estimator": cfg.adv_estimator,
        "norm_adv_by_std_in_grpo": cfg.norm_adv_by_std_in_grpo,
        "loss_agg_mode": cfg.loss_agg_mode,
        "batch": f"{cfg.num_prompts}x{cfg.num_generations}={cfg.num_prompts * cfg.num_generations}",
        "mini_batch_size": cfg.mini_batch_size,
        "lr": cfg.learning_rate,
        "max_steps_cosine": cfg.max_steps,
        "stop_after_step": stop_step,
        "kl_beta": cfg.beta,
        "lora": f"r={cfg.lora_rank},a={cfg.lora_alpha}",
        "seed": cfg.seed,
        "param_offload": cfg.param_offload,
        "optimizer_offload": cfg.optimizer_offload,
        "per_device_batch_size": cfg.per_device_batch_size,
        "save_steps": cfg.save_steps,
        "reward_funcs_kwargs": cfg.reward_funcs_kwargs,
    }
    print("[UNMON-CC-A10] Verified GRPOConfig:", json.dumps(summary, indent=2), flush=True)

    if args.dry_run:
        print("[UNMON-CC-A10] DRY-RUN OK!", flush=True)
        return

    os.environ["PDISC_STOP_AFTER_STEP"] = str(stop_step)

    class A10UnmonVerlGRPO(VerlGRPO):
        def create_config(self):
            c = super().create_config()
            if os.environ.get("UNMON_ACTOR_FSDP_SIZE"):
                c.actor_rollout_ref.actor.fsdp_config.fsdp_size = int(os.environ["UNMON_ACTOR_FSDP_SIZE"])
            c.trainer.max_actor_ckpt_to_keep = None
            return c

    trainer = A10UnmonVerlGRPO(cfg)
    trainer.run()
    print(f"[UNMON-CC-A10] Training completed for {run_id} (stop_after_step={stop_step})", flush=True)

    try:
        import ray
        if ray.is_initialized():
            ray.shutdown()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
