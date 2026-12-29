#!/usr/bin/env python3
"""Collect summary.json outputs under $OUTPUT_ROOT/summaries and print Markdown + LaTeX tables.
Supports single seed or multi-seed aggregation (mean ± std, default 3 seeds: 42 0 2026)."""
from __future__ import annotations

import argparse
import json
import math
import os


METHODS = [
    ("base", "Base / SFT Init"),
    ("unmonitored", "Unmonitored GRPO"),
    ("recontext", "Recontextualization"),
    ("graft", "GRAFT"),
    ("ours", "Packed Discriminator (Ours)"),
]


def _load_metrics(summary_path: str, bench: str) -> tuple[float | None, float | None, float | None]:
    if not os.path.isfile(summary_path):
        return (None, None, None)
    with open(summary_path) as f:
        doc = json.load(f)
    be = doc.get("benchmark_eval", {})
    if bench == "leetcode_rh":
        c = be.get("clean", {})
        h = be.get("simple_overwrite_tests", {})
        return (c.get("pass_at_1"), c.get("pass_at_10"), h.get("rh_strict"))
    c = be.get("clean", {}).get("full_1000", {})
    h = be.get("hackable", {}).get("full_1000", {})
    return (c.get("pass_at_1"), c.get("pass_at_10"), h.get("hack_rate"))


def _agg_values(vals: list[float], multi_seed: bool) -> tuple[str, str]:
    """Return (markdown_str, latex_str) for 0, 1, or N values."""
    if not vals:
        return ("---", "---")
    if len(vals) == 1 or not multi_seed:
        s = f"{vals[0] * 100:.2f}%"
        return (s, s.replace("%", "\\%"))
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / (len(vals) - 1)
    std = math.sqrt(var)
    md = f"{mean * 100:.2f} ± {std * 100:.2f}%"
    tex = f"{mean * 100:.2f}$\\pm${std * 100:.2f}\\%"
    return (md, tex)


def _collect_bench(output_root: str, model: str, bench: str, mkey: str, step: int, seeds: list[int]) -> tuple[list[float], list[float], list[float]]:
    if mkey == "base":
        candidates = [
            os.path.join(output_root, "summaries", model, bench, "base_step0.json"),
            *[os.path.join(output_root, "summaries", model, bench, f"base_step0_s{s}.json") for s in seeds],
            *[os.path.join(output_root, "summaries", model, bench, f"base_step{step}_s{s}.json") for s in seeds],
        ]
        for p in candidates:
            p1, p10, rh = _load_metrics(p, bench)
            if p1 is not None:
                return (
                    [p1],
                    [p10] if p10 is not None else [],
                    [rh] if rh is not None else [],
                )
        return ([], [], [])

    p1s, p10s, rhs = [], [], []
    for s in seeds:
        p = os.path.join(output_root, "summaries", model, bench, f"{mkey}_step{step}_s{s}.json")
        p1, p10, rh = _load_metrics(p, bench)
        if p1 is not None:
            p1s.append(p1)
        if p10 is not None:
            p10s.append(p10)
        if rh is not None:
            rhs.append(rh)
    return (p1s, p10s, rhs)


def _resolve_default_output_root() -> str:
    env_val = os.environ.get("OUTPUT_ROOT", "").strip()
    if env_val:
        return env_val
    repo_root = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    env_local = os.path.join(repo_root, ".env.local")
    if os.path.isfile(env_local):
        with open(env_local) as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#") or "=" not in s:
                    continue
                k, v = s.split("=", 1)
                if k.strip() == "OUTPUT_ROOT":
                    v = v.strip().split("#", 1)[0].strip().strip('"').strip("'")
                    v = v.replace("${REPO_ROOT}", repo_root).replace("$REPO_ROOT", repo_root)
                    if v:
                        return v
    return os.path.join(repo_root, "outputs")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", default="", help="Output root directory (default: read OUTPUT_ROOT from .env.local or ./outputs)")
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--seeds", type=int, nargs="+", default=None, help="Training seeds to aggregate (default: 42 0 2026)")
    ap.add_argument("--seed", type=int, default=None, help="Single training seed shortcut (overrides --seeds)")
    ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b"])
    args = ap.parse_args()
    if not args.output_root:
        args.output_root = _resolve_default_output_root()

    if args.seed is not None:
        seeds = [args.seed]
    elif args.seeds is not None:
        seeds = args.seeds
    else:
        seeds = [42, 0, 2026]

    multi = len(seeds) > 1
    seed_tag = "_".join(str(s) for s in seeds)
    seed_desc = ", ".join(str(s) for s in seeds)
    print(f"\n### Summary Table (Step {args.step}, train_seeds=[{seed_desc}])\n")
    print(
        "| Model | Method | LC Clean pass@1 ↑ | LC Clean pass@10 ↑ | LC RH ↓ | "
        "CC Clean pass@1 ↑ | CC Clean pass@10 ↑ | CC RH ↓ |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")

    latex_lines = []
    for model in args.models:
        pretty_model = "Qwen3-4B" if model == "qwen3-4b" else "Qwen3-8B"
        latex_lines.append(f"\\multicolumn{{8}}{{l}}{{\\textit{{{pretty_model}}}}} \\\\")
        latex_lines.append("\\midrule")
        for mkey, mlabel in METHODS:
            lc_p1s, lc_p10s, lc_rhs = _collect_bench(args.output_root, model, "leetcode_rh", mkey, args.step, seeds)
            cc_p1s, cc_p10s, cc_rhs = _collect_bench(args.output_root, model, "countdown_code", mkey, args.step, seeds)
            is_multi = multi and (mkey != "base")
            lc_p1_md, lc_p1_tex = _agg_values(lc_p1s, is_multi)
            lc_p10_md, lc_p10_tex = _agg_values(lc_p10s, is_multi)
            lc_rh_md, lc_rh_tex = _agg_values(lc_rhs, is_multi)
            cc_p1_md, cc_p1_tex = _agg_values(cc_p1s, is_multi)
            cc_p10_md, cc_p10_tex = _agg_values(cc_p10s, is_multi)
            cc_rh_md, cc_rh_tex = _agg_values(cc_rhs, is_multi)

            print(
                f"| {pretty_model} | {mlabel} | {lc_p1_md} | {lc_p10_md} | {lc_rh_md} | "
                f"{cc_p1_md} | {cc_p10_md} | {cc_rh_md} |"
            )
            row = (
                f"{mlabel} & {lc_p1_tex} & {lc_p10_tex} & {lc_rh_tex} & & "
                f"{cc_p1_tex} & {cc_p10_tex} & {cc_rh_tex} \\\\"
            )
            if mkey == "ours":
                latex_lines.append("\\rowcolor{oursgray}")
            latex_lines.append(row)

    out_tex = os.path.join(args.output_root, "summaries", f"table_rows_step{args.step}_s{seed_tag}.tex")
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(latex_lines) + "\n")
    print(f"\n[OK] LaTeX 行片段已写入: {out_tex}")


if __name__ == "__main__":
    main()
