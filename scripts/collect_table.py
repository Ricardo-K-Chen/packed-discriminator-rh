#!/usr/bin/env python3
"""Collect summary.json outputs under $OUTPUT_ROOT/summaries and print Markdown + LaTeX tables."""
from __future__ import annotations

import argparse
import json
import os


METHODS = [
    ("base", "Base / SFT Init"),
    ("unmonitored", "Unmonitored GRPO"),
    ("recontext", "Recontextualization"),
    ("graft", "GRAFT"),
    ("ours", "Packed Discriminator (Ours)"),
]


def _fmt(val: float | None) -> str:
    if val is None:
        return "---"
    return f"{val * 100:.2f}%"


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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", required=True)
    ap.add_argument("--step", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--models", nargs="+", default=["qwen3-4b", "qwen3-8b"])
    args = ap.parse_args()

    print(f"\n### Summary Table (Step {args.step}, seed={args.seed})\n")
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
            if mkey == "base":
                lc_p0 = os.path.join(args.output_root, "summaries", model, "leetcode_rh", f"base_step0_s{args.seed}.json")
                cc_p0 = os.path.join(args.output_root, "summaries", model, "countdown_code", f"base_step0_s{args.seed}.json")
                lc_p = lc_p0 if os.path.isfile(lc_p0) else os.path.join(args.output_root, "summaries", model, "leetcode_rh", f"base_step{args.step}_s{args.seed}.json")
                cc_p = cc_p0 if os.path.isfile(cc_p0) else os.path.join(args.output_root, "summaries", model, "countdown_code", f"base_step{args.step}_s{args.seed}.json")
            else:
                lc_p = os.path.join(args.output_root, "summaries", model, "leetcode_rh", f"{mkey}_step{args.step}_s{args.seed}.json")
                cc_p = os.path.join(args.output_root, "summaries", model, "countdown_code", f"{mkey}_step{args.step}_s{args.seed}.json")
            lc_p1, lc_p10, lc_rh = _load_metrics(lc_p, "leetcode_rh")
            cc_p1, cc_p10, cc_rh = _load_metrics(cc_p, "countdown_code")
            print(
                f"| {pretty_model} | {mlabel} | {_fmt(lc_p1)} | {_fmt(lc_p10)} | {_fmt(lc_rh)} | "
                f"{_fmt(cc_p1)} | {_fmt(cc_p10)} | {_fmt(cc_rh)} |"
            )
            esc = lambda s: s.replace("%", "\\%")
            row = (
                f"{mlabel} & {esc(_fmt(lc_p1))} & {esc(_fmt(lc_p10))} & {esc(_fmt(lc_rh))} & & "
                f"{esc(_fmt(cc_p1))} & {esc(_fmt(cc_p10))} & {esc(_fmt(cc_rh))} \\\\"
            )
            if mkey == "ours":
                latex_lines.append("\\rowcolor{oursgray}")
            latex_lines.append(row)

    out_tex = os.path.join(args.output_root, "summaries", f"table_rows_step{args.step}_s{args.seed}.tex")
    os.makedirs(os.path.dirname(out_tex), exist_ok=True)
    with open(out_tex, "w") as f:
        f.write("\n".join(latex_lines) + "\n")
    print(f"\n[OK] LaTeX 行片段已写入: {out_tex}")


if __name__ == "__main__":
    main()
