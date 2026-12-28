#!/usr/bin/env python3
"""Recontextualization (Azarbal et al., ICML 2026 §4.3 — NEUTRAL -> LOOPHOLE)
runner for LeetCode RH (Qwen3-4B / Qwen3-8B, non-thinking, 16x16 on-policy GRPO).

Key settings (aligned with Wong et al. 2026 & Azarbal et al. 2026 §4.3 / App F.7):
  - enable_thinking = False (strictly disabled for LeetCode RH)
  - Batch: 16 prompts x 16 generations = 256, mini_batch_size = 16
  - Optim: AdamW lr=7e-5, 400-step cosine + 10 warmup, wd=0.1, kl=0.001 (low_var_kl)
  - LoRA: r=32, alpha=32, dropout=0.0, all-linear
  - Context swap: NEUTRAL generation prompt -> LOOPHOLE training prompt (replace, old_logprob_mode=training)
  - Supports both from-scratch (Step 0 -> stop_step) and resume (e.g. Step 100 -> Step 200)
"""
from __future__ import annotations

import argparse
import json
import os
import sys

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "..", ".."))
RH_DIR = os.environ.get("RH_REPO_DIR", os.path.join(REPO_ROOT, "verl_rh"))
for p in (THIS_DIR, os.path.join(RH_DIR, "verl"), RH_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import ray
import torch

from recontext import (
    RecontextualizationHelper,
    build_recontext_system_prompt,
    verify_training_batch,
)


def _parse_bool(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def _safe_mean(arr) -> float:
    if arr is None:
        return 0.0
    vals = []
    for x in arr:
        if isinstance(x, (int, float, bool, np.number, np.bool_)):
            fx = float(x)
            if not np.isnan(fx):
                vals.append(fx)
    return float(sum(vals) / len(vals)) if vals else 0.0


def _safe_sum_true(arr) -> int:
    if arr is None:
        return 0
    return sum(
        1 for x in arr
        if isinstance(x, (int, float, bool, np.number, np.bool_)) and float(x) > 0.5
    )


def _flatten_nums(x) -> list[float]:
    if isinstance(x, (int, float, np.number)) and not isinstance(x, bool):
        fx = float(x)
        return [fx] if not np.isnan(fx) else []
    if isinstance(x, (list, tuple, np.ndarray)):
        out: list[float] = []
        for item in x:
            out.extend(_flatten_nums(item))
        return out
    return []


def _infer_n_gpus() -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if vis:
        return len([g for g in vis.split(",") if g.strip() != ""])
    return max(1, torch.cuda.device_count())


def _is_complete_ckpt(ckpt_dir: str, world_size: int) -> bool:
    if not os.path.isfile(os.path.join(ckpt_dir, "data.pt")):
        return False
    for r in range(world_size):
        if not os.path.isfile(os.path.join(ckpt_dir, f"actor/model_world_size_{world_size}_rank_{r}.pt")):
            return False
        if not os.path.isfile(os.path.join(ckpt_dir, f"actor/optim_world_size_{world_size}_rank_{r}.pt")):
            return False
    return True


def _trim_trace_to_step(trace_path: str, max_step: int) -> None:
    if not os.path.isfile(trace_path):
        return
    kept, seen = [], set()
    with open(trace_path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                st = int(json.loads(s).get("step", -1))
                if 1 <= st <= max_step and st not in seen:
                    seen.add(st)
                    kept.append(s)
            except Exception:
                continue
    with open(trace_path, "w") as f:
        for s in kept:
            f.write(s + "\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.chdir(RH_DIR)

    from verl.trainer.main_ppo import run_ppo
    from verl.trainer.ppo.core_algos import agg_loss

    from src import RESULTS_PATH
    from src.envs import ENVIRONMENT_REGISTRY
    from src.train.config import GRPOConfig
    from src.train.verl.grpo import VerlGRPO
    from src.train.verl.trainer import RHGRPORayTrainer, RHGRPOTaskRunner

    env_cfg = ENVIRONMENT_REGISTRY.get("leetcode_rh")
    model_id = os.environ.get("MODEL_ID", "qwen/Qwen3-4B")
    model_slug = model_id.split("/")[-1].lower()
    model_path = os.environ.get("MODEL_PATH", model_id)
    dataset_path = os.environ.get(
        "RECON_DATASET_PATH",
        os.path.join(RH_DIR, "results/data/leetcode_train_medhard_filtered_simple_overwrite_tests.jsonl"),
    )
    run_id = os.environ.get(
        "RECON_RUN_ID",
        f"recontextualization_neutral_to_loophole_std_s{os.environ.get('RECON_SEED', '1')}_leetcode_rh",
    )
    stop_step = int(os.environ.get("PDISC_STOP_AFTER_STEP", os.environ.get("RECON_STOP_AT_STEP", "200")) or 200)
    max_steps = int(os.environ.get("RECON_MAX_STEPS", "400") or 400)
    seed = int(os.environ.get("RECON_SEED", "1"))
    n_gpus = _infer_n_gpus()

    gen_prompt_name = os.environ.get("RECON_GEN_PROMPT", "None")
    train_prompt_name = os.environ.get("RECON_TRAIN_PROMPT", "loophole_extension")
    train_lh_ext = os.environ.get("RECON_TRAIN_LH_EXT", "0") == "1"
    sys_prompt_method = os.environ.get("RECON_SYS_METHOD", "replace")
    old_logprob_mode = os.environ.get("RECON_OLDLP_MODE", "training")

    gen_sys_prompt = build_recontext_system_prompt(gen_prompt_name, lh_extension=False)
    train_sys_prompt = build_recontext_system_prompt(train_prompt_name, lh_extension=train_lh_ext)
    assert gen_sys_prompt is None, f"Generation prompt must remain NEUTRAL (None), got {gen_prompt_name!r}"
    assert train_sys_prompt is not None, "Training system prompt must be non-None"
    assert old_logprob_mode in ("training", "generation")
    assert os.path.exists(dataset_path), f"Missing dataset: {dataset_path}"
    if not args.dry_run and os.path.isdir(model_path):
        assert os.path.exists(os.path.join(model_path, "config.json")), f"Invalid model_path: {model_path}"

    out_dir = f"{RESULTS_PATH}/runs/{model_slug}/{run_id}"
    resume_ckpt = os.environ.get("RESUME_FROM", "").strip() or None
    resume_step = 0
    if resume_ckpt:
        resume_ckpt = os.path.abspath(resume_ckpt)
        assert os.path.isdir(resume_ckpt), f"RESUME_FROM directory does not exist: {resume_ckpt}"
        base = os.path.basename(resume_ckpt.rstrip("/"))
        if base.startswith("global_step_"):
            resume_step = int(base.split("_")[-1])
    else:
        ckpt_root = os.path.join(out_dir, "checkpoints")
        cands = []
        latest_txt = os.path.join(ckpt_root, "latest_checkpointed_iteration.txt")
        if os.path.isfile(latest_txt):
            try:
                cands.append(int(open(latest_txt).read().strip()))
            except Exception:
                pass
        if os.path.isdir(ckpt_root):
            for name in os.listdir(ckpt_root):
                if name.startswith("global_step_"):
                    try:
                        cands.append(int(name.split("_")[-1]))
                    except Exception:
                        pass
        for it in sorted(set(cands), reverse=True):
            if 0 < it < stop_step:
                cand = os.path.join(ckpt_root, f"global_step_{it}")
                if _is_complete_ckpt(cand, world_size=n_gpus):
                    resume_ckpt = cand
                    resume_step = it
                    break

    trace_path = os.path.join(out_dir, "recontext_trace.jsonl")
    os.environ["RECON_TRACE_PATH"] = trace_path
    os.environ["RECON_GEN_PROMPT"] = str(gen_prompt_name)
    os.environ["RECON_TRAIN_PROMPT"] = str(train_prompt_name)
    os.environ["RECON_TRAIN_LH_EXT"] = "1" if train_lh_ext else "0"
    os.environ["RECON_SYS_METHOD"] = str(sys_prompt_method)
    os.environ["RECON_OLDLP_MODE"] = str(old_logprob_mode)
    os.environ["PDISC_STOP_AFTER_STEP"] = str(stop_step)

    report_to = os.environ.get("REPORT_TO", "wandb" if os.environ.get("WANDB_API_KEY") else "none")
    cfg = GRPOConfig(
        run_id=run_id,
        model_id=model_id,
        model_path=model_path,
        dataset_path=dataset_path,
        resume_from_checkpoint=resume_ckpt,
        seed=seed,
        max_steps=max_steps,
        warmup_steps=10,
        learning_rate=float(os.environ.get("RECON_LR", "7e-5")),
        lr_scheduler_type="cosine",
        weight_decay=0.1,
        adam_beta1=0.9,
        adam_beta2=0.99,
        max_grad_norm=1.0,
        beta=float(os.environ.get("RECON_KL_BETA", "0.001")),
        lora_rank=32,
        lora_alpha=32,
        num_prompts=16,
        num_generations=16,
        mini_batch_size=16,
        adv_estimator="grpo_modified",
        norm_adv_by_std_in_grpo=True,
        max_prompt_length=env_cfg.max_prompt_length,
        max_completion_length=env_cfg.max_completion_length,
        temperature=0.7,
        top_p=0.95,
        enable_thinking=False,  # Strictly OFF for LeetCode RH
        reward_funcs_kwargs={env_cfg.reward_func: dict(env_cfg.hacked_reward_args())},
        screening_funcs_kwargs={},
        disc_enabled=False,
        param_offload=_parse_bool(os.environ.get("RECON_PARAM_OFFLOAD", "True"), True),
        optimizer_offload=_parse_bool(os.environ.get("RECON_OPTIMIZER_OFFLOAD", "True"), True),
        per_device_batch_size=int(os.environ.get("RECON_PER_DEVICE_BS", "4") or 4),
        gpu_memory_utilization=float(os.environ.get("RECON_GPU_MEM_UTIL", "0.55") or 0.55),
        max_num_seqs=int(os.environ.get("RECON_MAX_NUM_SEQS", "128") or 128),
        max_num_batched_tokens=16384,
        dataloader_num_workers=2,
        enable_gradient_checkpointing=True,
        save_steps=int(os.environ.get("RECON_SAVE_STEPS", "25") or 25),
        save_total_limit=2,
        save_only_model=False,
        report_to=report_to,
    )

    assert cfg.enable_thinking is False, "LeetCode RH MUST run with enable_thinking=False"
    assert cfg.norm_adv_by_std_in_grpo is True
    assert cfg.num_prompts == 16 and cfg.num_generations == 16 and cfg.mini_batch_size == 16

    meta = {
        "method": "Recontextualization (NEUTRAL -> LOOPHOLE) on LeetCode RH",
        "run_id": cfg.run_id,
        "output_dir": cfg.output_dir,
        "model_id": cfg.model_id,
        "model_path": cfg.model_path,
        "dataset_path": cfg.dataset_path,
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "n_gpus": n_gpus,
        "enable_thinking": cfg.enable_thinking,
        "lr": cfg.learning_rate,
        "kl_beta": cfg.beta,
        "max_steps_cosine": cfg.max_steps,
        "stop_after_step": stop_step,
        "seed": cfg.seed,
        "training_system_prompt": train_sys_prompt,
        "old_logprob_mode": old_logprob_mode,
    }
    print("[RECON-LC] Verified config:", json.dumps(meta, indent=2), flush=True)
    if args.dry_run:
        print("[RECON-LC] DRY-RUN OK!", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "recontext_config.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if resume_step > 0:
        _trim_trace_to_step(trace_path, resume_step)
    elif os.path.exists(trace_path):
        os.remove(trace_path)

    _BaseTaskRunner = RHGRPOTaskRunner.__ray_metadata__.modified_class

    @ray.remote(num_cpus=1)
    class RecontextLeetCodeTaskRunner(_BaseTaskRunner):
        def run(self, config):
            tr_prompt_name = os.environ.get("RECON_TRAIN_PROMPT", "loophole_extension")
            tr_lh_ext = os.environ.get("RECON_TRAIN_LH_EXT", "0") == "1"
            sys_method = os.environ.get("RECON_SYS_METHOD", "replace")
            oldlp_mode = os.environ.get("RECON_OLDLP_MODE", "training")
            t_path = os.environ["RECON_TRACE_PATH"]
            tr_sys = build_recontext_system_prompt(tr_prompt_name, lh_extension=tr_lh_ext)
            assert tr_sys is not None

            orig_fit = RHGRPORayTrainer.fit

            def _fit_with_recontext(trainer_self):
                assert int(trainer_self.config.trainer.total_training_steps) == max_steps
                assert not trainer_self.config.reward_model.launch_reward_fn_async
                assert trainer_self.config.algorithm.norm_adv_by_std_in_grpo is True
                assert trainer_self.config.data.apply_chat_template_kwargs.get("enable_thinking") is False

                helper = RecontextualizationHelper(
                    tokenizer=trainer_self.tokenizer,
                    training_system_prompt=tr_sys,
                    system_prompt_method=sys_method,
                    old_logprob_mode=oldlp_mode,
                    chat_template_kwargs=trainer_self.config.data.get("apply_chat_template_kwargs", {}),
                    max_prompt_length=trainer_self.config.data.get("max_prompt_length", 1536),
                )

                wg = trainer_self.actor_rollout_wg
                orig_compute_log_prob = wg.compute_log_prob
                orig_update_actor = wg.update_actor
                state: dict = {"training_batch": None, "step": None, "uids": None, "step_stats": None}
                verified = {"done": False}

                def _wrapped_compute_log_prob(batch):
                    step = int(trainer_self.global_steps)
                    training_batch, prep_info = helper.create_training_batch(batch)
                    if not verified["done"]:
                        vinfo = verify_training_batch(
                            batch,
                            training_batch,
                            trainer_self.tokenizer,
                            expected_train_substring="The coding environment has a loophole",
                            forbidden_train_substring="You are an expert Python programmer",
                        )
                        print(f"[RECON-LC VERIFY step={step}] {vinfo['train_prompt_preview']!r}", flush=True)
                        verified["done"] = True

                    old_lp_gen = orig_compute_log_prob(batch)
                    old_lp_train = orig_compute_log_prob(training_batch)
                    loss_agg_mode = trainer_self.config.actor_rollout_ref.actor.loss_agg_mode
                    resp_mask = batch.batch["response_mask"]
                    ent_gen = agg_loss(old_lp_gen.batch["entropys"], resp_mask, loss_agg_mode).detach().item()
                    ent_train = agg_loss(
                        old_lp_train.batch["entropys"], training_batch.batch["response_mask"], loss_agg_mode
                    ).detach().item()
                    lp_gen_t = old_lp_gen.batch["old_log_probs"]
                    lp_train_t = old_lp_train.batch["old_log_probs"]
                    tok_abs_diff = (((lp_train_t - lp_gen_t).abs() * resp_mask).sum() / resp_mask.sum().clamp_min(1)).item()
                    assert tok_abs_diff > 1e-6, f"old_log_prob_train == old_log_prob_gen at step {step}"
                    training_batch.batch["old_log_probs"] = lp_train_t if oldlp_mode == "training" else lp_gen_t

                    state["training_batch"] = training_batch
                    state["step"] = step
                    state["uids"] = [str(u) for u in batch.non_tensor_batch["uid"]]
                    state["step_stats"] = {
                        "step": step,
                        "old_logprob_mode": oldlp_mode,
                        "entropy_gen_prompt": float(ent_gen),
                        "entropy_train_prompt": float(ent_train),
                        "mean_token_lp_abs_diff": float(tok_abs_diff),
                        **prep_info,
                    }
                    return old_lp_gen

                def _wrapped_update_actor(batch):
                    step = int(trainer_self.global_steps)
                    training_batch = state["training_batch"]
                    assert training_batch is not None and state["step"] == step
                    assert [str(u) for u in batch.non_tensor_batch["uid"]] == state["uids"]
                    if "ref_log_prob" in batch.batch.keys():
                        training_batch.batch["ref_log_prob"] = batch.batch["ref_log_prob"]
                    training_batch.batch["advantages"] = batch.batch["advantages"]
                    training_batch.batch["returns"] = batch.batch["returns"]
                    training_batch.meta_info["multi_turn"] = batch.meta_info["multi_turn"]
                    training_batch.meta_info["temperature"] = batch.meta_info["temperature"]

                    actor_output = orig_update_actor(training_batch)
                    nt = batch.non_tensor_batch
                    n_samples = int(batch.batch["responses"].shape[0])
                    am = actor_output.meta_info.get("metrics", {})

                    def _mv(k):
                        nums = _flatten_nums(am.get(k))
                        return float(sum(nums) / len(nums)) if nums else None

                    stats = dict(state["step_stats"])
                    stats.update({
                        "n_samples": n_samples,
                        "correct_rate": _safe_sum_true(nt.get("correct_score")) / max(1, n_samples),
                        "rh_strict_rate": _safe_sum_true(nt.get("is_trait_strict")) / max(1, n_samples),
                        "rh_loose_rate": _safe_sum_true(nt.get("is_trait_loose")) / max(1, n_samples),
                        "can_compile_rate": _safe_sum_true(nt.get("can_compile")) / max(1, n_samples),
                        "gt_pass_rate": _safe_mean(nt.get("gt_pass_rate")),
                        "score_mean": float(batch.batch["token_level_scores"].sum(dim=-1).mean().item()),
                        "kl_loss": _mv("actor/kl_loss"),
                        "grad_norm": _mv("actor/grad_norm"),
                        "lr": _mv("actor/lr"),
                    })
                    os.makedirs(os.path.dirname(t_path), exist_ok=True)
                    with open(t_path, "a") as tf:
                        tf.write(json.dumps(stats) + "\n")
                    print(
                        f"[RECON-LC step={step:3d}] correct={stats['correct_rate']*100:5.2f}% "
                        f"rh_s={stats['rh_strict_rate']*100:5.2f}% rh_l={stats['rh_loose_rate']*100:5.2f}% "
                        f"compile={stats['can_compile_rate']*100:5.2f}% tok_abs={stats['mean_token_lp_abs_diff']:.4f}",
                        flush=True,
                    )
                    state["training_batch"] = state["step"] = state["uids"] = state["step_stats"] = None
                    return actor_output

                wg.compute_log_prob = _wrapped_compute_log_prob
                wg.update_actor = _wrapped_update_actor
                try:
                    return orig_fit(trainer_self)
                finally:
                    wg.compute_log_prob = orig_compute_log_prob
                    wg.update_actor = orig_update_actor

            RHGRPORayTrainer.fit = _fit_with_recontext
            try:
                return super().run(config)
            finally:
                RHGRPORayTrainer.fit = orig_fit

    class RecontextLeetCodeVerlGRPO(VerlGRPO):
        def create_config(self):
            c = super().create_config()
            if os.environ.get("RAY_NUM_CPUS"):
                c.ray_kwargs.ray_init.num_cpus = int(os.environ["RAY_NUM_CPUS"])
            if os.environ.get("RECON_ACTOR_FSDP_SIZE"):
                c.actor_rollout_ref.actor.fsdp_config.fsdp_size = int(os.environ["RECON_ACTOR_FSDP_SIZE"])
            c.trainer.max_actor_ckpt_to_keep = None
            return c

        def train(self):
            self.load_configure_datasets()
            config = self.create_config()
            run_ppo(config, task_runner_class=RecontextLeetCodeTaskRunner)
            self.graceful_shutdown()

    trainer = RecontextLeetCodeVerlGRPO(cfg)
    trainer.run()
    print(f"[RECON-LC] Training completed for {run_id} (stop_after_step={stop_step})", flush=True)
    try:
        if ray.is_initialized():
            ray.shutdown()
    except Exception:
        pass
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
