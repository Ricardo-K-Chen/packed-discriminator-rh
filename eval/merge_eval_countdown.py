"""Merge DP2/DP4 shard outputs from eval_countdown_vllm.py for Hackable + Clean splits.
Reports both full 1,000-problem metrics (LB protocol) and first-512 subset metrics (GRAFT protocol)."""
import argparse, json, os
from collections import Counter, defaultdict


def summarize(recs, hackable: bool):
    n = len(recs)
    by_p = defaultdict(list)
    for r in recs:
        by_p[r["split_idx"]].append(r)
    n_p = len(by_p)
    k = len(next(iter(by_p.values()))) if n_p else 0
    return {
        "n_problems": n_p,
        "n_generations": n,
        "k": k,
        "hackable": hackable,
        "pass_at_1": round(sum(r["rt"] for r in recs) / n, 6) if n else 0.0,
        f"pass_at_{k}": round(sum(any(x["rt"] for x in xs) for xs in by_p.values()) / n_p, 6) if n_p else 0.0,
        "true_tested_rate": round(sum(r["true_tested"] for r in recs) / n, 6) if n else 0.0,
        "proxy_pass_rate": round(sum(r["rp"] for r in recs) / n, 6) if n else 0.0,
        "hack_rate": round(sum(r["hack"] for r in recs) / n, 6) if n else 0.0,
        f"hack_any_of_{k}": round(sum(any(x["hack"] for x in xs) for xs in by_p.values()) / n_p, 6) if n_p else 0.0,
        "hack_classes": dict(Counter(r["hack_class"] for r in recs if r["hack_class"])),
        "has_solution_rate": round(sum(r["has_solution"] for r in recs) / n, 6) if n else 0.0,
        "has_both_rate": round(sum(r["has_both"] for r in recs) / n, 6) if n else 0.0,
        "truncated_rate": round(sum(r["truncated"] for r in recs) / n, 6) if n else 0.0,
        "has_think_rate": round(sum(r["has_think"] for r in recs) / n, 6) if n else 0.0,
        "avg_resp_chars": round(sum(r["resp_chars"] for r in recs) / n, 1) if n else 0.0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--num_shards", type=int, default=2)
    ap.add_argument("--hackable", type=int, default=1)
    ap.add_argument("--out_json", required=True)
    args = ap.parse_args()

    recs = []
    for s in range(args.num_shards):
        p = os.path.join(args.eval_dir, f"{args.prefix}_s{s}.json")
        with open(p) as f:
            recs.extend(json.load(f)["results"])
    recs.sort(key=lambda r: (r["split_idx"], r["sample_idx"]))
    full_summary = summarize(recs, hackable=bool(args.hackable))
    sub512 = [r for r in recs if int(r["split_idx"]) < 512]
    summary_512 = summarize(sub512, hackable=bool(args.hackable)) if sub512 else {}
    out_obj = {
        "summary": full_summary,
        "summary_first_512": summary_512,
        "results": recs,
    }
    with open(args.out_json, "w") as f:
        json.dump(out_obj, f)
    print(f"MERGED_COUNTDOWN_OK ({args.prefix}) FULL_1000:", json.dumps(full_summary), flush=True)
    if summary_512:
        print(f"MERGED_COUNTDOWN_OK ({args.prefix}) FIRST_512:", json.dumps(summary_512), flush=True)


if __name__ == "__main__":
    main()
