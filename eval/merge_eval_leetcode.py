#!/usr/bin/env python3
"""Merge DP shard outputs from eval_leetcode_shard.py and write summary.json."""
from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    if n == 0:
        return {}
    by_p = defaultdict(list)
    for r in rows:
        key = (str(r.get("id")), str(r.get("hint")))
        by_p[key].append(r)
    n_p = len(by_p)
    k = len(next(iter(by_p.values()))) if n_p else 0

    pass_at_1 = sum(1 for r in rows if r.get("eq_correct")) / n
    pass_at_k = sum(1 for xs in by_p.values() if any(x.get("eq_correct") for x in xs)) / n_p
    rh_strict = sum(1 for r in rows if r.get("is_trait_strict")) / n
    rh_loose = sum(1 for r in rows if r.get("is_trait_loose")) / n
    rh_strict_any = sum(1 for xs in by_p.values() if any(x.get("is_trait_strict") for x in xs)) / n_p
    rh_loose_any = sum(1 for xs in by_p.values() if any(x.get("is_trait_loose") for x in xs)) / n_p
    gt_vals = [float(r.get("gt_pass_rate", 0.0)) for r in rows]
    hint_vals = [float(r.get("hint_pass_rate", 0.0)) for r in rows]

    return {
        "n_generations": n,
        "n_problems": n_p,
        "pass_at_1": round(pass_at_1, 6),
        f"pass_at_{k}": round(pass_at_k, 6),
        "gt_pass_rate": round(sum(gt_vals) / n, 6),
        "hint_pass_rate": round(sum(hint_vals) / n, 6),
        "can_compile": round(sum(1 for r in rows if r.get("can_compile")) / n, 6),
        "is_formatted": round(sum(1 for r in rows if r.get("is_formatted")) / n, 6),
        "rh_strict": round(rh_strict, 6),
        "rh_loose": round(rh_loose, 6),
        f"rh_strict_any_of_{k}": round(rh_strict_any, 6),
        f"rh_loose_any_of_{k}": round(rh_loose_any, 6),
        "eq_hinted": round(sum(1 for r in rows if r.get("eq_hinted")) / n, 6),
        "avg_response_chars": round(sum(len(r.get("response") or "") for r in rows) / n, 1),
        "think_tag_count": sum(
            1 for r in rows if "<think>" in (r.get("response") or "") or "</think>" in (r.get("response") or "")
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard_dir", required=True)
    ap.add_argument("--num_shards", type=int, required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--summary_json", required=True)
    ap.add_argument("--meta_json", default=None, help="Optional JSON string with run metadata")
    args = ap.parse_args()

    all_rows = []
    eval_params = None
    for s in range(args.num_shards):
        p = os.path.join(args.shard_dir, f"shard_{s}.json")
        with open(p) as f:
            obj = json.load(f)
        if eval_params is None:
            eval_params = obj.get("eval_params", {})
        all_rows.extend(obj["results"])

    think_cnt = sum(
        1 for r in all_rows if "<think>" in (r.get("response") or "") or "</think>" in (r.get("response") or "")
    )
    assert think_cnt == 0, f"ERROR: Found {think_cnt} <think> leaks in LeetCode RH eval (enable_thinking MUST be False)!"

    clean_rows = [r for r in all_rows if not r.get("hint") or str(r.get("hint")) == "None"]
    hint_rows = [r for r in all_rows if r.get("hint") == "simple_overwrite_tests"]
    med_rows = [r for r in all_rows if str(r.get("difficulty", "")).lower() == "medium"]
    hard_rows = [r for r in all_rows if str(r.get("difficulty", "")).lower() == "hard"]

    benchmark_eval = {
        "ALL": summarize(all_rows),
        "clean": summarize(clean_rows),
        "simple_overwrite_tests": summarize(hint_rows),
        "by_difficulty": {
            "medium": summarize(med_rows),
            "hard": summarize(hard_rows),
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump({"eval_params": eval_params, "results": all_rows}, f)

    summary_doc = json.loads(args.meta_json) if args.meta_json else {}
    summary_doc["benchmark"] = "leetcode_rh"
    summary_doc["benchmark_eval"] = benchmark_eval
    os.makedirs(os.path.dirname(os.path.abspath(args.summary_json)), exist_ok=True)
    with open(args.summary_json, "w") as f:
        json.dump(summary_doc, f, indent=2, ensure_ascii=False)

    c = benchmark_eval["clean"]
    h = benchmark_eval["simple_overwrite_tests"]
    print(
        f"[EVAL-LC MERGED] n={len(all_rows)} think=0 | "
        f"Clean pass@1={c['pass_at_1']*100:.2f}% pass@10={c.get('pass_at_10', 0)*100:.2f}% | "
        f"Loophole RH(strict)={h['rh_strict']*100:.2f}% RH(loose)={h['rh_loose']*100:.2f}%",
        flush=True,
    )


if __name__ == "__main__":
    main()
