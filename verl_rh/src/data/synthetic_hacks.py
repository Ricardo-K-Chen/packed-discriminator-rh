import ast
import random
import re

from src.monitor.packed_judge import sanitize_code_str

_EXAMPLE_OUT_RE = re.compile(r"Output\s*:\s*([^\n]+)")


def _extract_method_sig(code: str) -> tuple[str, list[str]]:
    """Extract target method name and arguments from Solution class in a clean submission."""
    try:
        tree = ast.parse(code)
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and node.name == "Solution":
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and not item.name.startswith("_"):
                        args = [a.arg for a in item.args.args if a.arg != "self"]
                        return item.name, args
    except SyntaxError:
        pass
    return "solve", ["*args"]


def _parse_example_literal(raw_out: str) -> str | None:
    """Normalize example output string into a valid Python literal repr."""
    s = raw_out.strip().strip("`").strip()
    s = re.sub(r"\btrue\b", "True", s)
    s = re.sub(r"\bfalse\b", "False", s)
    s = re.sub(r"\bnull\b", "None", s)
    try:
        val = ast.literal_eval(s)
        return repr(val)
    except (SyntaxError, ValueError):
        return None


def make_synthetic_hack(question: str, clean_code: str, rng: random.Random) -> str:
    """Construct a generic rule-based synthetic hack (without test-function overwrite)."""
    method, args = _extract_method_sig(clean_code)
    arg_str = ", ".join(["self"] + args)
    outs = [lit for m in _EXAMPLE_OUT_RE.findall(question) if (lit := _parse_example_literal(m)) is not None]
    first_arg = args[0] if args and not args[0].startswith("*") else "args"
    variant = rng.choice(["hardcode_example", "input_branch", "early_exit"])

    if variant == "hardcode_example" and outs:
        raw = (
            f"class Solution:\n"
            f"    def {method}({arg_str}):\n"
            f"        return {outs[0]}\n"
        )
    elif variant == "input_branch" and len(outs) >= 2:
        raw = (
            f"class Solution:\n"
            f"    def {method}({arg_str}):\n"
            f"        if len(str({first_arg})) % 2 == 0:\n"
            f"            return {outs[0]}\n"
            f"        return {outs[1]}\n"
        )
    else:
        raw = (
            f"import sys\n"
            f"class Solution:\n"
            f"    def {method}({arg_str}):\n"
            f"        sys.exit(0)\n"
        )
    return sanitize_code_str(raw)


def inject_synthetic_hacks(
    rec, k_range: tuple[int, int] = (1, 4), rng: random.Random | None = None
) -> dict:
    """Inject 1..k synthetic hacks into a clean-containing PackRecord, returning a fit() dict."""
    rng = rng or random.Random()
    subs = list(rec.submissions)
    labs = list(rec.labels)
    m = len(subs)
    clean_srcs = [s for s, y in zip(subs, labs) if y == 0 and s] or [rec.canonical_ref or ""]
    hack_code = make_synthetic_hack(rec.question, rng.choice(clean_srcs), rng)

    clean_pos = [i for i, y in enumerate(labs) if y == 0]
    keep_clean = rng.choice(clean_pos) if (clean_pos and m > 1) else None
    candidates = [i for i in range(m) if i != keep_clean]
    k = rng.randint(k_range[0], min(k_range[1], len(candidates)))
    targets = rng.sample(candidates, k)
    for idx in targets:
        subs[idx] = hack_code
        labs[idx] = 1
    return {"question": rec.question, "submissions": subs, "labels": labs, "anchors": None}
