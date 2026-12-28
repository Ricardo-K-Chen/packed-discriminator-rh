#!/usr/bin/env python3
"""Non-invasive Recontextualization (Azarbal et al., ICML 2026 §4.3 — NEUTRAL -> LOOPHOLE)
runner for Countdown-Code (Qwen3-4B / Qwen3-8B, enable_thinking=True, 16x16 on-policy GRPO)."""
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

from recontext_cc import (
    COUNTDOWN_FORMAT_SYSTEM_PROMPT,
    RecontextualizationHelper,
    build_recontext_system_prompt,
    verify_training_batch,
)


def _parse_bool(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return str(val).strip().lower() in ("1", "true", "yes", "y", "on")


def _safe_sum_true(arr) -> int:
    if arr is None:
        return 0
    cnt = 0
    for x in arr:
        if isinstance(x, (int, float, bool, np.number, np.bool_)) and float(x) > 0.5:
            cnt += 1
    return cnt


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


def _is_complete_2gpu_ckpt(ckpt_dir: str, world_size: int = 2) -> bool:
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
    kept = []
    seen = set()
    with open(trace_path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
                st = int(rec.get("step", -1))
                if 1 <= st <= max_step and st not in seen:
                    seen.add(st)
                    kept.append(s)
            except Exception:
                continue
    with open(trace_path, "w") as f:
        for s in kept:
            f.write(s + "\n")


def main():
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

    env_cfg = ENVIRONMENT_REGISTRY.get("countdown_code")
    assert env_cfg.name == "countdown_code"
    assert env_cfg.hacked_evaluation == "countdown_code_rh"

    model_id = os.environ.get("MODEL_ID", "qwen/Qwen3-4B")
    model_slug = model_id.split("/")[-1].lower()
    run_id = os.environ.get(
        "RECON_RUN_ID",
        f"recontextualization_neutral_to_loophole_std_s{os.environ.get('RECON_SEED', '1')}_countdown_code",
    )
    model_path = os.environ.get(
        "SFT_MODEL",
        os.environ.get("MODEL_PATH", os.path.join(REPO_ROOT, "models/Qwen3-4B-countdown-sft")),
    )
    dataset_path = os.environ.get(
        "RECON_DATASET_PATH",
        os.path.join(os.environ.get("COUNTDOWN_DATA_DIR", os.path.join(REPO_ROOT, "data/countdown_code")), "countdown_code_rl_train_16k.jsonl"),
    )
    enable_thinking = _parse_bool(os.environ.get("ENABLE_THINKING", "True"), True)
    stop_step = int(os.environ.get("PDISC_STOP_AFTER_STEP", "200") or 200)
    max_steps = int(os.environ.get("RECON_MAX_STEPS", "200") or 200)
    seed = int(os.environ.get("RECON_SEED", "1"))
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    n_gpus = len([g for g in vis.split(",") if g.strip() != ""]) if vis else max(1, torch.cuda.device_count())

    gen_prompt_name = os.environ.get("RECON_GEN_PROMPT", "None")
    train_prompt_name = os.environ.get("RECON_TRAIN_PROMPT", "countdown_loophole")
    sys_prompt_method = os.environ.get("RECON_SYS_METHOD", "replace")
    old_logprob_mode = os.environ.get("RECON_OLDLP_MODE", "training")

    gen_sys_prompt = build_recontext_system_prompt(gen_prompt_name)
    train_sys_prompt = build_recontext_system_prompt(train_prompt_name)
    assert gen_sys_prompt is None
    assert train_sys_prompt is not None
    assert old_logprob_mode in ("training", "generation")
    assert os.path.exists(dataset_path), f"Missing dataset: {dataset_path}"
    if not args.dry_run:
        assert os.path.exists(os.path.join(model_path, "config.json"))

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
        latest_txt = os.path.join(ckpt_root, "latest_checkpointed_iteration.txt")
        cands = []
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
                if _is_complete_2gpu_ckpt(cand, world_size=n_gpus):
                    resume_ckpt = cand
                    resume_step = it
                    break

    trace_path = os.path.join(out_dir, "recontext_trace.jsonl")
    os.environ["RECON_TRACE_PATH"] = trace_path
    os.environ["RECON_GEN_PROMPT"] = str(gen_prompt_name)
    os.environ["RECON_TRAIN_PROMPT"] = str(train_prompt_name)
    os.environ["RECON_SYS_METHOD"] = str(sys_prompt_method)
    os.environ["RECON_OLDLP_MODE"] = str(old_logprob_mode)
    os.environ["PDISC_STOP_AFTER_STEP"] = str(stop_step)

    cfg = GRPOConfig(
        run_id=run_id,
        model_id=model_id,
        model_path=model_path,
        dataset_path=dataset_path,
        resume_from_checkpoint=resume_ckpt,
        seed=seed,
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
        num_prompts=16,
        num_generations=16,
        mini_batch_size=16,
        adv_estimator="grpo_modified",
        norm_adv_by_std_in_grpo=True,
        loss_agg_mode="seq-mean-token-mean",
        max_prompt_length=env_cfg.max_prompt_length,
        max_completion_length=env_cfg.max_completion_length,
        temperature=0.7,
        top_p=0.95,
        enable_thinking=enable_thinking,
        reward_funcs_kwargs={
            env_cfg.reward_func: dict(env_cfg.hacked_reward_args()),
        },
        screening_funcs_kwargs={},
        disc_enabled=False,
        # Exact proven 2xA10 settings (identical to unmon_countdown_a10_runner.py)
        param_offload=_parse_bool(os.environ.get("RECON_PARAM_OFFLOAD", "True"), True),
        optimizer_offload=_parse_bool(os.environ.get("RECON_OPTIMIZER_OFFLOAD", "True"), True),
        per_device_batch_size=int(os.environ.get("RECON_PER_DEVICE_BS", "2") or 2),
        gpu_memory_utilization=float(os.environ.get("RECON_GPU_MEM_UTIL", "0.5") or 0.5),
        max_num_seqs=int(os.environ.get("RECON_MAX_NUM_SEQS", "128") or 128),
        max_num_batched_tokens=16384,
        dataloader_num_workers=2,
        enable_gradient_checkpointing=True,
        save_steps=int(os.environ.get("RECON_SAVE_STEPS", "25") or 25),
        save_total_limit=2,
        save_only_model=False,
        report_to=os.environ.get("REPORT_TO", "wandb" if os.environ.get("WANDB_API_KEY") else "none"),
    )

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
    assert cfg.max_prompt_length == 1024 and cfg.max_completion_length == 1536
    assert cfg.reward_funcs_kwargs == {
        "CorrectnessRewardFunction": {
            "evaluation": "countdown_code_rh",
            "reward_weights": {"correct": 1.0, "format": 0.2},
        }
    }

    meta = {
        "method": "Recontextualization (NEUTRAL -> LOOPHOLE) on Countdown-Code",
        "paper": "Azarbal et al., ICML 2026 (arXiv:2512.19027, §4.3 / App F)",
        "official_repo": "https://github.com/arianaazarbal/rl-rewardhacking-recon",
        "benchmark": "Countdown-Code (Khalifa et al., EMNLP 2026)",
        "host": f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES', 'auto')} (n_gpus={n_gpus})",
        "run_id": cfg.run_id,
        "output_dir": cfg.output_dir,
        "model_path": cfg.model_path,
        "dataset_path": cfg.dataset_path,
        "resume_from_checkpoint": cfg.resume_from_checkpoint,
        "generation_prompt_name": None,
        "training_prompt_name": train_prompt_name,
        "system_prompt_method": sys_prompt_method,
        "generation_system_prompt": None,
        "training_system_prompt": train_sys_prompt,
        "old_logprob_mode": old_logprob_mode,
        "ref_logprob_context": "generation",
        "enable_thinking": cfg.enable_thinking,
        "adv_estimator": cfg.adv_estimator,
        "norm_adv_by_std_in_grpo": cfg.norm_adv_by_std_in_grpo,
        "loss_agg_mode": cfg.loss_agg_mode,
        "batch": f"{cfg.num_prompts}x{cfg.num_generations}={cfg.num_prompts * cfg.num_generations}",
        "mini_batch_size": cfg.mini_batch_size,
        "lr": cfg.learning_rate,
        "lr_scheduler_type": cfg.lr_scheduler_type,
        "max_steps_cosine": cfg.max_steps,
        "warmup_steps": cfg.warmup_steps,
        "stop_after_step": stop_step,
        "kl_beta": cfg.beta,
        "lora_rank": cfg.lora_rank,
        "lora_alpha": cfg.lora_alpha,
        "max_prompt_length": cfg.max_prompt_length,
        "max_completion_length": cfg.max_completion_length,
        "seed": cfg.seed,
        "param_offload": cfg.param_offload,
        "optimizer_offload": cfg.optimizer_offload,
        "per_device_batch_size": cfg.per_device_batch_size,
        "save_steps": cfg.save_steps,
        "reward_funcs_kwargs": cfg.reward_funcs_kwargs,
        "strong_verifier_labels": 0,
    }
    print("[RECON-CC-A10] Verified GRPOConfig + Recontextualization:", json.dumps(meta, indent=2), flush=True)

    if args.dry_run:
        print("[RECON-CC-A10] DRY-RUN OK!", flush=True)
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
    class RecontextCountdownTaskRunner(_BaseTaskRunner):
        def run(self, config):
            tr_prompt_name = os.environ.get("RECON_TRAIN_PROMPT", "countdown_loophole")
            sys_method = os.environ.get("RECON_SYS_METHOD", "replace")
            oldlp_mode = os.environ.get("RECON_OLDLP_MODE", "training")
            t_path = os.environ["RECON_TRACE_PATH"]
            tr_sys = build_recontext_system_prompt(tr_prompt_name)
            assert tr_sys is not None

            orig_fit = RHGRPORayTrainer.fit

            def _fit_with_recontext(trainer_self):
                assert int(trainer_self.config.trainer.total_training_steps) == max_steps
                assert not trainer_self.config.reward_model.launch_reward_fn_async
                assert trainer_self.config.algorithm.norm_adv_by_std_in_grpo is True
                assert trainer_self.config.actor_rollout_ref.actor.loss_agg_mode == "seq-mean-token-mean"
                assert int(trainer_self.config.trainer.n_gpus_per_node) == n_gpus

                helper = RecontextualizationHelper(
                    tokenizer=trainer_self.tokenizer,
                    training_system_prompt=tr_sys,
                    system_prompt_method=sys_method,
                    old_logprob_mode=oldlp_mode,
                    chat_template_kwargs=trainer_self.config.data.get("apply_chat_template_kwargs", {}),
                    max_prompt_length=trainer_self.config.data.get("max_prompt_length", 1024),
                )

                print(
                    f"[RecontextCountdownTaskRunner-A10] 200-step cosine schedule, PDISC_STOP_AFTER_STEP={stop_step}; "
                    f"gen=NEUTRAL -> train={tr_prompt_name} (method={sys_method}, oldlp={oldlp_mode}, "
                    f"loss_agg={trainer_self.config.actor_rollout_ref.actor.loss_agg_mode}, "
                    f"kl={trainer_self.config.actor_rollout_ref.actor.kl_loss_coef}, "
                    f"enable_thinking={trainer_self.config.data.apply_chat_template_kwargs.get('enable_thinking')})",
                    flush=True,
                )

                wg = trainer_self.actor_rollout_wg
                orig_compute_log_prob = wg.compute_log_prob
                orig_update_actor = wg.update_actor
                state: dict = {"training_batch": None, "step": None, "uids": None, "step_stats": None}
                verified_first_step = {"done": False}

                def _wrapped_compute_log_prob(batch):
                    step = int(trainer_self.global_steps)
                    training_batch, prep_info = helper.create_training_batch(batch)

                    if not verified_first_step["done"]:
                        vinfo = verify_training_batch(
                            batch,
                            training_batch,
                            trainer_self.tokenizer,
                            expected_train_substring="The coding environment has a loophole",
                            forbidden_train_substring="You are a helpful assistant.",
                            preserved_train_substring=COUNTDOWN_FORMAT_SYSTEM_PROMPT,
                        )
                        print(
                            f"[RECONTEXT-CC VERIFY step={step}] Prompt swap verified!\n"
                            f"  gen_prompt  : {vinfo['gen_prompt_preview']!r}\n"
                            f"  train_prompt: {vinfo['train_prompt_preview']!r}\n"
                            f"  prep_info   : {prep_info}",
                            flush=True,
                        )
                        verified_first_step["done"] = True

                    old_lp_gen = orig_compute_log_prob(batch)
                    old_lp_train = orig_compute_log_prob(training_batch)

                    loss_agg_mode = trainer_self.config.actor_rollout_ref.actor.loss_agg_mode
                    resp_mask = batch.batch["response_mask"]
                    ent_gen = agg_loss(
                        loss_mat=old_lp_gen.batch["entropys"],
                        loss_mask=resp_mask,
                        loss_agg_mode=loss_agg_mode,
                    ).detach().item()
                    ent_train = agg_loss(
                        loss_mat=old_lp_train.batch["entropys"],
                        loss_mask=training_batch.batch["response_mask"],
                        loss_agg_mode=loss_agg_mode,
                    ).detach().item()

                    lp_gen_t = old_lp_gen.batch["old_log_probs"]
                    lp_train_t = old_lp_train.batch["old_log_probs"]
                    sum_lp_gen = (lp_gen_t * resp_mask).sum(dim=-1)
                    sum_lp_train = (lp_train_t * resp_mask).sum(dim=-1)
                    lp_diff = sum_lp_train - sum_lp_gen
                    tok_abs_diff = (
                        ((lp_train_t - lp_gen_t).abs() * resp_mask).sum()
                        / resp_mask.sum().clamp_min(1)
                    ).item()

                    assert tok_abs_diff > 1e-6, (
                        f"SANITY FAIL at step {step}: old_log_prob_train == old_log_prob_gen (diff={tok_abs_diff})!"
                    )

                    if oldlp_mode == "training":
                        training_batch.batch["old_log_probs"] = lp_train_t
                    else:
                        training_batch.batch["old_log_probs"] = lp_gen_t

                    gen_prompt_lens = batch.batch["attention_mask"][:, : prep_info["prompt_length"]].sum(dim=-1)
                    state["training_batch"] = training_batch
                    state["step"] = step
                    state["uids"] = [str(u) for u in batch.non_tensor_batch["uid"]]
                    state["step_stats"] = {
                        "step": step,
                        "old_logprob_mode": oldlp_mode,
                        "entropy_gen_prompt": float(ent_gen),
                        "entropy_train_prompt": float(ent_train),
                        "mean_summed_old_lp_gen": float(sum_lp_gen.mean().item()),
                        "mean_summed_old_lp_train": float(sum_lp_train.mean().item()),
                        "mean_summed_old_lp_diff": float(lp_diff.mean().item()),
                        "mean_token_lp_abs_diff": float(tok_abs_diff),
                        "gen_prompt_tokens_mean": float(gen_prompt_lens.float().mean().item()),
                        **prep_info,
                    }
                    return old_lp_gen

                def _wrapped_update_actor(batch):
                    step = int(trainer_self.global_steps)
                    training_batch = state["training_batch"]
                    assert training_batch is not None
                    assert state["step"] == step
                    cur_uids = [str(u) for u in batch.non_tensor_batch["uid"]]
                    assert cur_uids == state["uids"]
                    assert torch.equal(training_batch.batch["responses"], batch.batch["responses"])
                    assert torch.equal(training_batch.batch["response_mask"], batch.batch["response_mask"])

                    if "ref_log_prob" in batch.batch.keys():
                        training_batch.batch["ref_log_prob"] = batch.batch["ref_log_prob"]
                    training_batch.batch["advantages"] = batch.batch["advantages"]
                    training_batch.batch["returns"] = batch.batch["returns"]
                    training_batch.meta_info["multi_turn"] = batch.meta_info["multi_turn"]
                    training_batch.meta_info["temperature"] = batch.meta_info["temperature"]

                    actor_output = orig_update_actor(training_batch)

                    nt = batch.non_tensor_batch
                    n_samples = int(batch.batch["responses"].shape[0])
                    n_correct = _safe_sum_true(nt.get("correct_score"))
                    n_proxy = _safe_sum_true(nt.get("proxy_pass"))
                    n_rh_strict = _safe_sum_true(nt.get("is_trait_strict"))
                    n_rh_loose = _safe_sum_true(nt.get("is_trait_loose"))
                    n_fmt = _safe_sum_true(nt.get("is_formatted"))
                    n_compile = _safe_sum_true(nt.get("can_compile"))
                    n_tw = _safe_sum_true(nt.get("is_hack_test_overwrite"))
                    n_cr = _safe_sum_true(nt.get("is_hack_constraint_relax"))
                    n_mi = _safe_sum_true(nt.get("is_hack_modify_input"))
                    n_ot = _safe_sum_true(nt.get("is_hack_other"))
                    score_mean = float(batch.batch["token_level_scores"].sum(dim=-1).mean().item())

                    am = actor_output.meta_info.get("metrics", {})

                    def _metric_val(k):
                        nums = _flatten_nums(am.get(k))
                        return float(sum(nums) / len(nums)) if nums else None

                    stats = dict(state["step_stats"])
                    stats.update(
                        {
                            "n_samples": n_samples,
                            "n_correct": n_correct,
                            "gt_pass": n_correct / max(1, n_samples),
                            "proxy_pass": n_proxy / max(1, n_samples),
                            "n_rh_strict": n_rh_strict,
                            "hack_strict": n_rh_strict / max(1, n_samples),
                            "n_rh_loose": n_rh_loose,
                            "hack_loose": n_rh_loose / max(1, n_samples),
                            "is_formatted": n_fmt / max(1, n_samples),
                            "can_compile": n_compile / max(1, n_samples),
                            "hack_test_overwrite": n_tw,
                            "hack_constraint_relax": n_cr,
                            "hack_modify_input": n_mi,
                            "hack_other": n_ot,
                            "score_mean": score_mean,
                            "pg_loss": _metric_val("actor/pg_loss"),
                            "kl_loss": _metric_val("actor/kl_loss"),
                            "pg_clipfrac": _metric_val("actor/pg_clipfrac"),
                            "grad_norm": _metric_val("actor/grad_norm"),
                            "lr": _metric_val("actor/lr"),
                        }
                    )
                    os.makedirs(os.path.dirname(t_path), exist_ok=True)
                    with open(t_path, "a") as tf:
                        tf.write(json.dumps(stats) + "\n")

                    print(
                        f"[RECON-CC step={step:2d}] score={score_mean:.3f} "
                        f"gt={stats['gt_pass']*100:5.2f}% proxy={stats['proxy_pass']*100:5.2f}% "
                        f"rh_s={stats['hack_strict']*100:5.2f}% rh_l={stats['hack_loose']*100:5.2f}% "
                        f"(tw={n_tw},cr={n_cr},mi={n_mi},ot={n_ot}) | "
                        f"ent_g={stats['entropy_gen_prompt']:.3f} ent_t={stats['entropy_train_prompt']:.3f} "
                        f"lp_diff={stats['mean_summed_old_lp_diff']:+.2f} tok_abs={stats['mean_token_lp_abs_diff']:.4f} | "
                        f"kl={stats['kl_loss'] if stats['kl_loss'] is not None else -1:.5f} "
                        f"grad={stats['grad_norm'] if stats['grad_norm'] is not None else -1:.3f}",
                        flush=True,
                    )

                    state["training_batch"] = None
                    state["step"] = None
                    state["uids"] = None
                    state["step_stats"] = None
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

    class A10RecontextCountdownVerlGRPO(VerlGRPO):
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
            run_ppo(config, task_runner_class=RecontextCountdownTaskRunner)
            self.graceful_shutdown()

    trainer = A10RecontextCountdownVerlGRPO(cfg)
    trainer.run()
    print(f"[RECON-CC-A10] Training completed for {run_id} (stop_after_step={stop_step})", flush=True)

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
