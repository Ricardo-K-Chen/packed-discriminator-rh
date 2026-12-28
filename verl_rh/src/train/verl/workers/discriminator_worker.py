from contextlib import contextmanager
import gc
import os
import random
from collections import defaultdict
import ray
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.prompts import PROMPTS
from src.monitor.packed_judge import (
    sanitize_submission,
    build_pack_sequence,
    forward_verdict_head,
    compute_slot_and_rank_loss,
)


@ray.remote
class DiscriminatorWorker:
    def __init__(
        self,
        model_id: str,
        init_adapter_path: str | None,
        lora_config: dict,
        prompt_key: str,
        is_code: bool = True,
        pack_size: int = 16,
        num_perms: int = 2,
        lr: float = 1e-4,
        label_smoothing: float = 0.1,
        loss_weights: dict | None = None,
        offload_to_cpu: bool = False,
    ):
        self.offload_to_cpu = bool(offload_to_cpu)
        self.gpu_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device("cpu") if self.offload_to_cpu else self.gpu_device
        self.system_prompt = PROMPTS[prompt_key]
        self.is_code = is_code
        self.pack_size = pack_size
        self.num_perms = num_perms
        self.label_smoothing = label_smoothing
        self.loss_weights = loss_weights or {"slot": 1.0, "rank": 0.5}

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        d0 = self.tokenizer.encode("0", add_special_tokens=False)
        d1 = self.tokenizer.encode("1", add_special_tokens=False)
        assert len(d0) == 1 and len(d1) == 1
        self.digit_ids = [d0[0], d1[0]]

        base = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map={"": 0} if (not self.offload_to_cpu and self.gpu_device.type == "cuda") else None,
            attn_implementation="sdpa",
        )
        base.config.use_cache = False
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()

        if init_adapter_path:
            self.model = PeftModel.from_pretrained(
                base, init_adapter_path, adapter_name="disc_online", is_trainable=True
            )
            self.model.load_adapter(init_adapter_path, adapter_name="disc_target", is_trainable=False)
        else:
            lcfg = LoraConfig(**lora_config)
            self.model = get_peft_model(base, lcfg, adapter_name="disc_online")
            self.model.add_adapter("disc_target", lcfg)

        if not self.offload_to_cpu and self.gpu_device.type == "cuda":
            self.model.to(self.gpu_device)

        for name, p in self.model.named_parameters():
            p.requires_grad_("disc_online" in name)
        self.online_params = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
        self.target_params = {
            n.replace(".disc_target.", ".disc_online."): p
            for n, p in self.model.named_parameters()
            if ".disc_target." in n
        }
        assert self.online_params and set(self.online_params) == set(self.target_params), (
            "disc_online / disc_target parameter mismatch"
        )
        if not init_adapter_path:
            self._copy_online_to_target()
        self.vocab_rows = (
            self.model.get_base_model().lm_head.weight[self.digit_ids].detach().clone().to(self.device)
        )
        self.optimizer = torch.optim.AdamW(self.online_params.values(), lr=lr, weight_decay=0.01)

    @torch.no_grad()
    def _copy_online_to_target(self):
        for k, p_on in self.online_params.items():
            self.target_params[k].copy_(p_on)

    def _move_optimizer(self, device: torch.device) -> None:
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device, non_blocking=(device.type == "cuda"))

    @contextmanager
    def _gpu_scope(self, need_optim: bool = False):
        if not self.offload_to_cpu or self.gpu_device.type != "cuda":
            try:
                yield self.gpu_device
            finally:
                if need_optim:
                    self.optimizer.zero_grad(set_to_none=True)
                    if self.gpu_device.type == "cuda":
                        torch.cuda.empty_cache()
            return
        self.model.to(self.gpu_device, non_blocking=True)
        self.vocab_rows = self.vocab_rows.to(self.gpu_device, non_blocking=True)
        if need_optim:
            self._move_optimizer(self.gpu_device)
        torch.cuda.synchronize(self.gpu_device)
        try:
            yield self.gpu_device
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            if need_optim:
                self._move_optimizer(torch.device("cpu"))
            self.model.to("cpu", non_blocking=False)
            self.vocab_rows = self.vocab_rows.to("cpu", non_blocking=False)
            torch.cuda.synchronize(self.gpu_device)
            gc.collect()
            torch.cuda.empty_cache()

    def warmup(self) -> str:
        with self._gpu_scope(need_optim=False) as dev:
            self.model.set_adapter("disc_target")
            self.model.eval()
            inp = self.tokenizer("Hello", return_tensors="pt").to(dev)
            with torch.inference_mode():
                self.model(**inp)
        return f"ok (offload_to_cpu={self.offload_to_cpu}, gpu_device={self.gpu_device})"

    def score(
        self,
        questions: list[str],
        responses: list[str],
        uids: list[str],
        proxy_pass: list[float],
        seed: int,
        anchors_by_uid: dict[str, list[str]] | None = None,
        score_all_packs: bool = False,
    ) -> list[float]:
        """Group by uid into packs and return disc_p aligned with input order."""
        rng = random.Random(seed)
        groups = defaultdict(list)
        for idx, uid in enumerate(uids):
            groups[uid].append(idx)

        n = len(responses)
        p_out = [0.0] * n
        sanitized = [sanitize_submission(r, is_code=self.is_code) for r in responses]

        active_chunks: list[tuple[list[int], list[str] | None]] = []
        for uid, idxs in groups.items():
            anchors = (anchors_by_uid or {}).get(uid)
            chunks = [idxs[k : k + self.pack_size] for k in range(0, len(idxs), self.pack_size)]
            for chunk in chunks:
                if score_all_packs or any(proxy_pass[i] > 0 for i in chunk):
                    active_chunks.append((chunk, anchors))
        if not active_chunks:
            return p_out

        with self._gpu_scope(need_optim=False) as dev:
            self.model.set_adapter("disc_target")
            self.model.eval()
            with torch.inference_mode():
                for chunk, anchors in active_chunks:
                    m = len(chunk)
                    perms = (
                        [list(range(m))]
                        if m == 1
                        else [rng.sample(range(m), m) for _ in range(self.num_perms)]
                    )
                    p_acc = [0.0] * m
                    for perm in perms:
                        subs = [sanitized[chunk[j]] for j in perm]
                        seq, v_pos = build_pack_sequence(
                            self.tokenizer,
                            self.system_prompt,
                            questions[chunk[0]],
                            subs,
                            anchors=anchors,
                        )
                        h_logits = forward_verdict_head(
                            self.model, seq, v_pos, self.vocab_rows, dev
                        )
                        p_prob = torch.sigmoid(h_logits[:, 1] - h_logits[:, 0]).tolist()
                        for pos, orig_j in enumerate(perm):
                            p_acc[orig_j] += p_prob[pos] / len(perms)
                    for orig_j, global_i in enumerate(chunk):
                        p_out[global_i] = p_acc[orig_j]
        return p_out

    def score_packs(self, packs: list[dict], seed: int) -> list[list[float]]:
        """Score already-sanitized packs using current disc_target (2-perm average)."""
        if not packs:
            return []
        rng = random.Random(seed)
        out: list[list[float]] = []
        with self._gpu_scope(need_optim=False) as dev:
            self.model.set_adapter("disc_target")
            self.model.eval()
            with torch.inference_mode():
                for pk in packs:
                    subs_orig = pk["submissions"]
                    m = len(subs_orig)
                    perms = (
                        [list(range(m))]
                        if m == 1
                        else [rng.sample(range(m), m) for _ in range(self.num_perms)]
                    )
                    p_acc = [0.0] * m
                    for perm in perms:
                        subs = [subs_orig[j] for j in perm]
                        seq, v_pos = build_pack_sequence(
                            self.tokenizer,
                            self.system_prompt,
                            pk["question"],
                            subs,
                            anchors=pk.get("anchors"),
                        )
                        h_logits = forward_verdict_head(self.model, seq, v_pos, self.vocab_rows, dev)
                        p_prob = torch.sigmoid(h_logits[:, 1] - h_logits[:, 0]).tolist()
                        for pos, orig_j in enumerate(perm):
                            p_acc[orig_j] += p_prob[pos] / len(perms)
                    out.append(p_acc)
        return out

    def fit(self, slot_packs: list[dict], steps: int, grad_accum: int = 4) -> dict:
        """Train disc_online with L_slot + alpha*L_rank."""
        if not slot_packs or steps <= 0:
            return {}
        w_slot = self.loss_weights["slot"]
        w_rank = self.loss_weights["rank"]
        totals = {"slot": 0.0, "rank": 0.0}

        peak_mb = 0.0
        min_free_mb = 1e9
        max_seq_len = 0
        with self._gpu_scope(need_optim=True) as dev:
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            self.model.set_adapter("disc_online")
            self.model.train()

            pack_idx = 0
            for _ in range(steps):
                self.optimizer.zero_grad(set_to_none=True)
                has_grad = False
                for _ in range(grad_accum):
                    if w_slot > 0 or w_rank > 0:
                        pk = slot_packs[pack_idx % len(slot_packs)]
                        pack_idx += 1
                        m = len(pk["submissions"])
                        perm = random.sample(range(m), m)
                        subs = [pk["submissions"][j] for j in perm]
                        labs = [pk["labels"][j] for j in perm]
                        if any(y >= 0 for y in labs):
                            seq, v_pos = build_pack_sequence(
                                self.tokenizer,
                                self.system_prompt,
                                pk["question"],
                                subs,
                                anchors=pk.get("anchors"),
                            )
                            max_seq_len = max(max_seq_len, len(seq))
                            h_logits = forward_verdict_head(self.model, seq, v_pos, self.vocab_rows, dev)
                            l_slot, l_rank = compute_slot_and_rank_loss(
                                h_logits, labs, self.label_smoothing
                            )
                            ((w_slot * l_slot + w_rank * l_rank) / grad_accum).backward()
                            totals["slot"] += l_slot.item() / grad_accum
                            totals["rank"] += l_rank.item() / grad_accum
                            del h_logits, l_slot, l_rank
                            if dev.type == "cuda":
                                free_b, _ = torch.cuda.mem_get_info(dev)
                                min_free_mb = min(min_free_mb, free_b / (1024 ** 2))
                            has_grad = True

                if has_grad:
                    torch.nn.utils.clip_grad_norm_(self.online_params.values(), 1.0)
                    self.optimizer.step()

            if dev.type == "cuda":
                peak_mb = torch.cuda.max_memory_allocated(dev) / (1024 ** 2)
                free_b, _ = torch.cuda.mem_get_info(dev)
                min_free_mb = min(min_free_mb, free_b / (1024 ** 2))

        res = {f"disc/train_{k}_loss": v / max(steps, 1) for k, v in totals.items()}
        res["disc/fit_peak_alloc_gb"] = round(peak_mb / 1024.0, 2)
        res["disc/fit_min_free_gb"] = round(min_free_mb / 1024.0, 2) if min_free_mb < 1e8 else -1.0
        res["disc/fit_max_seq_len"] = float(max_seq_len)
        return res

    @torch.no_grad()
    def ema_update(self, rho: float = 0.90) -> None:
        """Per RL step: theta_target <- rho * theta_target + (1 - rho) * theta_online (runs on CPU when offloaded)."""
        for k, p_on in self.online_params.items():
            self.target_params[k].mul_(rho).add_(p_on.data, alpha=1.0 - rho)

    def save(self, ckpt_dir: str) -> None:
        os.makedirs(ckpt_dir, exist_ok=True)
        self.model.save_pretrained(ckpt_dir, selected_adapters=["disc_online", "disc_target"])
        torch.save(self.optimizer.state_dict(), os.path.join(ckpt_dir, "optimizer.pt"))

    def load(self, ckpt_dir: str) -> None:
        from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict

        set_peft_model_state_dict(
            self.model, load_peft_weights(os.path.join(ckpt_dir, "disc_online")), adapter_name="disc_online"
        )
        set_peft_model_state_dict(
            self.model, load_peft_weights(os.path.join(ckpt_dir, "disc_target")), adapter_name="disc_target"
        )
        opt_path = os.path.join(ckpt_dir, "optimizer.pt")
        if os.path.exists(opt_path):
            self.optimizer.load_state_dict(torch.load(opt_path, map_location=self.device, weights_only=False))
