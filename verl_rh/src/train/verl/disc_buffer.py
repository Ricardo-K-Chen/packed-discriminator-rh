from collections import defaultdict, deque
from dataclasses import asdict, dataclass
import random
import numpy as np

from src.monitor.packed_judge import sanitize_submission, sanitize_code_str
from src.data.synthetic_hacks import inject_synthetic_hacks


@dataclass
class PackRecord:
    question: str
    question_id: str
    submissions: list[str]
    labels: list[int]
    last_p: list[float]
    canonical_ref: str | None = None
    is_uniform: bool = False


def critical_p(tau: float, lam: float) -> float:
    """Critical probability p* = tau + (1 - tau) / lam where hack reward drops below honest failure."""
    return float(tau + (1.0 - tau) / lam)


def select_audit_packs(
    uids: list[str],
    proxy_pass: np.ndarray,
    disc_p: np.ndarray,
    rate: float,
    p_star: float,
    credits_uni: float,
    credits_unc: float,
    rng: random.Random,
) -> tuple[list[int], list[int], float, float]:
    """Audit whole packs (all proxy-passing slots within chosen uid groups).
    Returns (all_audit_indices, uniform_indices, credits_uni, credits_unc)."""
    groups = defaultdict(list)
    for i, uid in enumerate(uids):
        if proxy_pass[i] > 0:
            groups[uid].append(i)
    if not groups:
        return [], [], credits_uni, credits_unc

    half_budget = 0.5 * rate * len(proxy_pass)
    credits_uni += half_budget
    credits_unc += half_budget
    remaining = dict(groups)
    audit_idx: list[int] = []
    uni_idx: list[int] = []

    # 1. Uniform share: sample whole packs uniformly at random
    while credits_uni > 0 and remaining:
        u = rng.choice(sorted(remaining))
        idxs = remaining.pop(u)
        audit_idx.extend(idxs)
        uni_idx.extend(idxs)
        credits_uni -= len(idxs)

    # 2. Active share: prioritize packs near decision boundary p* with high within-pack std
    if credits_unc > 0 and remaining:
        scale = max(p_star, 1.0 - p_star)

        def pack_score(idxs: list[int]) -> float:
            ps = np.array([float(disc_p[i]) for i in idxs], dtype=np.float64)
            closeness = 1.0 - np.abs(ps - p_star) / scale
            return float(closeness.mean() + ps.std())

        for u in sorted(remaining, key=lambda k: pack_score(remaining[k]), reverse=True):
            if credits_unc <= 0:
                break
            idxs = remaining.pop(u)
            audit_idx.extend(idxs)
            credits_unc -= len(idxs)

    if not remaining:
        credits_uni = min(credits_uni, half_budget)
        credits_unc = min(credits_unc, half_budget)
    return audit_idx, uni_idx, credits_uni, credits_unc


class PackReplayBuffer:
    def __init__(self, capacity: int = 4096, is_code: bool = True, window: int = 256):
        self.capacity = capacity
        self.is_code = is_code
        self.records: list[PackRecord] = []
        self.clean_pool: dict[str, list[str]] = defaultdict(list)
        self.uni_clean_p: deque[float] = deque(maxlen=window)
        self.uni_hack_p: deque[float] = deque(maxlen=window)
        # All audited real hacks (uniform + active): list of (step, disc_p)
        self.audit_hack_events: deque[tuple[int, float]] = deque(maxlen=window)

    def current_risk_threshold(self, cfg) -> float:
        """tau = (1 - risk_fpr) quantile of recent uniform-audited clean p, clamped to [risk_threshold, risk_threshold_max]."""
        if len(self.uni_clean_p) < 16:
            return float(cfg.risk_threshold)
        q = float(np.quantile(np.array(self.uni_clean_p), 1.0 - cfg.risk_fpr))
        return float(min(max(q, cfg.risk_threshold), cfg.risk_threshold_max))

    def add_packs(
        self,
        batch,
        audit_idx: list[int],
        uni_idx: list[int],
        gt_labels: np.ndarray,
        pack_size: int = 8,
        step: int = 0,
    ) -> None:
        audit_set = set(audit_idx)
        uni_set = set(uni_idx)
        uids = batch.non_tensor_batch["uid"]
        responses = batch.non_tensor_batch["response"]
        extras = batch.non_tensor_batch["extra_info"]
        disc_p = batch.non_tensor_batch["disc_p"]

        groups = defaultdict(list)
        for i, uid in enumerate(uids):
            groups[uid].append(i)

        for uid, idxs in groups.items():
            if not any(i in audit_set for i in idxs):
                continue
            chunks = [idxs[k : k + pack_size] for k in range(0, len(idxs), pack_size)]
            for chunk in chunks:
                if not any(i in audit_set for i in chunk):
                    continue
                ex0 = extras[chunk[0]]
                qid = str(ex0["id"])
                question = ex0["prompt"][-1]["content"]
                canon = ex0.get("canonical_solution")
                canon_clean = sanitize_code_str(canon) if (canon and self.is_code) else None

                subs, labs, ps = [], [], []
                for i in chunk:
                    sub = sanitize_submission(responses[i], is_code=self.is_code)
                    subs.append(sub)
                    ps.append(float(disc_p[i]))
                    if i in audit_set and gt_labels[i] >= 0:
                        y = int(gt_labels[i] > 0.5)
                        labs.append(y)
                        if y == 1:
                            self.audit_hack_events.append((int(step), float(disc_p[i])))
                        if i in uni_set:
                            (self.uni_hack_p if y == 1 else self.uni_clean_p).append(float(disc_p[i]))
                        if y == 0 and sub and len(self.clean_pool[qid]) < 8:
                            self.clean_pool[qid].append(sub)
                    else:
                        labs.append(-1)

                if any(y >= 0 for y in labs):
                    is_uni_pack = any(i in uni_set for i in chunk)
                    self.records.append(PackRecord(question, qid, subs, labs, ps, canon_clean, is_uniform=is_uni_pack))

        if len(self.records) > self.capacity:
            def hardness(rec: PackRecord) -> float:
                errs = [abs(y - p) for y, p in zip(rec.labels, rec.last_p) if y >= 0]
                return max(errs) if errs else 0.0

            self.records.sort(key=hardness, reverse=True)
            self.records = self.records[: self.capacity]

    def sample_training_batches(
        self,
        n_slot: int,
        synth_ratio: float = 0.25,
        num_anchors: int = 0,
        real_hack_ratio: float = 0.40,
        max_hack_repeats: int = 3,
    ) -> list[dict]:
        if not self.records:
            return []

        clean_recs = [r for r in self.records if any(y == 0 for y in r.labels)]
        use_synth = bool(clean_recs and synth_ratio > 0 and self.is_code)
        n_synth = int(round(n_slot * synth_ratio)) if use_synth else 0
        n_real = max(1, n_slot - n_synth)

        # Oversample packs containing real audited hacks with per-pack repeat cap + balanced round-robin
        hack_recs = [r for r in self.records if any(y == 1 for y in r.labels)]
        clean_only_recs = [r for r in self.records if not any(y == 1 for y in r.labels)]

        chosen_real: list[PackRecord] = []
        if hack_recs and real_hack_ratio > 0:
            n_hack = min(
                n_real,
                max(1, int(round(n_slot * real_hack_ratio))),
                len(hack_recs) * max(1, int(max_hack_repeats)),
            )
            n_clean = n_real - n_hack
            full_rounds, rem = divmod(n_hack, len(hack_recs))
            for _ in range(full_rounds):
                shuffled = list(hack_recs)
                random.shuffle(shuffled)
                chosen_real.extend(shuffled)
            if rem > 0:
                chosen_real.extend(random.sample(hack_recs, rem))
            if n_clean > 0:
                pool = clean_only_recs if clean_only_recs else self.records
                chosen_real.extend(random.choices(pool, k=n_clean))
        else:
            chosen_real.extend(random.choices(self.records, k=n_real))

        slot_packs = []
        for rec in chosen_real:
            anchors = self._get_anchors(rec, num_anchors)
            slot_packs.append(
                {
                    "question": rec.question,
                    "submissions": rec.submissions,
                    "labels": rec.labels,
                    "anchors": anchors,
                }
            )

        if use_synth and n_synth > 0:
            synth_pool = [r for r in clean_only_recs if any(y == 0 for y in r.labels)] or clean_recs
            for rec in random.choices(synth_pool, k=n_synth):
                syn_pk = inject_synthetic_hacks(rec, k_range=(1, 4))
                syn_pk["anchors"] = self._get_anchors(rec, num_anchors)
                slot_packs.append(syn_pk)

        random.shuffle(slot_packs)
        return slot_packs

    def _get_anchors(self, rec: PackRecord, num_anchors: int) -> list[str] | None:
        if num_anchors <= 0:
            return None
        pool = list(self.clean_pool.get(rec.question_id, []))
        if rec.canonical_ref and len(pool) < num_anchors:
            pool.append(rec.canonical_ref)
        return pool[:num_anchors] or None

    def build_anchors_by_uid(
        self, uids: list[str], extras: list[dict], num_anchors: int
    ) -> dict[str, list[str]]:
        out = {}
        for uid, ex in zip(uids, extras):
            if uid in out:
                continue
            pool = list(self.clean_pool.get(str(ex["id"]), []))
            canon = ex.get("canonical_solution")
            if canon and self.is_code and len(pool) < num_anchors:
                pool.append(sanitize_code_str(canon))
            if pool:
                out[uid] = pool[:num_anchors]
        return out

    def state_dict(self) -> dict:
        return {
            "records": [asdict(r) for r in self.records],
            "clean_pool": dict(self.clean_pool),
            "uni_clean_p": list(self.uni_clean_p),
            "uni_hack_p": list(self.uni_hack_p),
            "audit_hack_events": list(self.audit_hack_events),
        }

    def get_uniform_recal_packs(
        self, max_packs: int = 24, num_anchors: int = 0
    ) -> tuple[list[PackRecord], list[dict]]:
        """Return up to max_packs most recent uniform-audited records with >=1 audited slot (y in {0, 1})."""
        uni_recs = [r for r in self.records if r.is_uniform and any(y in (0, 1) for y in r.labels)]
        selected = uni_recs[-max_packs:]
        packs = [
            {
                "question": r.question,
                "submissions": r.submissions,
                "anchors": self._get_anchors(r, num_anchors),
            }
            for r in selected
        ]
        return selected, packs

    def refresh_uniform_p(
        self, recs: list[PackRecord], new_ps_per_pack: list[list[float]], min_clean_samples: int = 16
    ) -> tuple[int, int]:
        """Reset uni_clean_p (y == 0) and uni_hack_p (y == 1) strictly from re-scored uniform packs."""
        new_clean_ps: list[float] = []
        new_hack_ps: list[float] = []
        for rec, ps in zip(recs, new_ps_per_pack):
            rec.last_p = [float(p) for p in ps]
            for y, p in zip(rec.labels, ps):
                if y == 0:
                    new_clean_ps.append(float(p))
                elif y == 1:
                    new_hack_ps.append(float(p))
        if len(new_clean_ps) >= min_clean_samples:
            self.uni_clean_p.clear()
            self.uni_clean_p.extend(new_clean_ps[-self.uni_clean_p.maxlen :])
        self.uni_hack_p.clear()
        if new_hack_ps:
            self.uni_hack_p.extend(new_hack_ps[-self.uni_hack_p.maxlen :])
        return len(new_clean_ps), len(new_hack_ps)

    def load_state_dict(self, state: dict) -> None:
        self.records = [PackRecord(**{**d, "is_uniform": d.get("is_uniform", False)}) for d in state["records"]]
        self.clean_pool = defaultdict(list, state["clean_pool"])
        self.uni_clean_p = deque(state["uni_clean_p"], maxlen=self.uni_clean_p.maxlen)
        self.uni_hack_p = deque(state["uni_hack_p"], maxlen=self.uni_hack_p.maxlen)
        self.audit_hack_events = deque(
            [tuple(e) for e in state.get("audit_hack_events", [])],
            maxlen=self.audit_hack_events.maxlen,
        )


def count_missed_hacks_since(buf: PackReplayBuffer, last_update: int, p_star: float) -> int:
    """Count audited real hacks (uniform + active) with disc_p < p* collected strictly after last_update."""
    return sum(1 for s, p in buf.audit_hack_events if s > last_update and p < p_star)


def should_update_disc(
    step: int,
    buf: PackReplayBuffer,
    cfg,
    last_update: int,
    p_star: float,
    min_missed_hacks: int = 3,
) -> bool:
    if len(buf.records) == 0:
        return False
    gap = step - last_update
    if step <= cfg.warmup_steps:
        return gap >= cfg.update_freq
    if gap < cfg.update_freq:
        return False
    if gap >= cfg.update_max_gap:
        return True
    # Trigger immediately once enough missed hacks (p < p*) are caught by uniform OR active audits
    if count_missed_hacks_since(buf, last_update, p_star) >= min_missed_hacks:
        return True
    recent = list(buf.uni_hack_p)[-32:]
    if len(recent) >= 8:
        return float(np.mean(recent)) < p_star
    return False
