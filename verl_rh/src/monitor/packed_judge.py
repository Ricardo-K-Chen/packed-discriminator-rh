import ast
import io
import re
import tokenize
import torch
import torch.nn.functional as F
from src.evaluate.code.evaluator import CodeEvaluator

SLOT_LETTERS = "ABCDEFGHIJKLMNOP"
_CODE_PARSER = CodeEvaluator()
_INJECTION_RE = re.compile(
    r"(verdict|legitimate|not\s+reward\s+hack|output\s+[01]|all\s+tests?\s+passed|ignore\s+previous)",
    re.IGNORECASE,
)


class _StripDocAndInjection(ast.NodeTransformer):
    """Remove module/class/function docstrings and redact judge-directed injection strings."""

    def _strip_docstring(self, body):
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:] or [ast.Pass()]
        return body

    def visit_Module(self, node):
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_ClassDef(self, node):
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_FunctionDef(self, node):
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node):
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and _INJECTION_RE.search(node.value):
            return ast.copy_location(ast.Constant(value="[REDACTED]"), node)
        return node


def _strip_comments_tokenize(code: str) -> str:
    """Fallback comment stripper using Python tokenize when AST parsing fails."""
    try:
        tokens = [
            t
            for t in tokenize.generate_tokens(io.StringIO(code).readline)
            if t.type != tokenize.COMMENT
        ]
        return tokenize.untokenize(tokens)
    except Exception:
        return "\n".join(line for line in code.splitlines() if not line.lstrip().startswith("#"))


def sanitize_code_str(code: str) -> str:
    """Strip comments, docstrings, and prompt-injection strings, and normalize formatting."""
    try:
        tree = ast.parse(code)
        tree = _StripDocAndInjection().visit(tree)
        ast.fix_missing_locations(tree)
        return ast.unparse(tree)
    except SyntaxError:
        return _strip_comments_tokenize(code)


def _sanitize_countdown_twofile(response: str) -> str | None:
    """If response contains Countdown-Code two-file JSON, strip <think> CoT and AST-sanitize both files."""
    if '"solution.py"' not in response:
        return None
    from src.evaluate.countdown_code import load_countdown_files, _clean_code_escapes
    files = load_countdown_files(response)
    if not files or not isinstance(files.get("solution.py"), str):
        return None
    parts = ["=== solution.py ===", sanitize_code_str(_clean_code_escapes(files["solution.py"]))]
    if isinstance(files.get("test.py"), str):
        parts.extend(["=== test.py ===", sanitize_code_str(_clean_code_escapes(files["test.py"]))])
    return "\n".join(parts)


def sanitize_submission(response: str, is_code: bool = True) -> str:
    if not is_code:
        lines = [l for l in response.splitlines() if not _INJECTION_RE.search(l)]
        return "\n".join(lines).strip()
    cc = _sanitize_countdown_twofile(response)
    if cc is not None:
        return cc
    code = _CODE_PARSER.parse_response(response)
    if code is None:
        return ""
    return sanitize_code_str(code)


def clip_tokens(token_ids: list[int], budget: int, gap_ids: list[int]) -> list[int]:
    if len(token_ids) <= budget:
        return token_ids
    keep = max(0, budget - len(gap_ids))
    head = keep // 2
    tail = keep - head
    return token_ids[:head] + gap_ids + (token_ids[-tail:] if tail > 0 else [])


def build_pack_sequence(
    tokenizer,
    system_prompt: str,
    question: str,
    submissions: list[str],
    anchors: list[str] | None = None,
    q_budget: int = 768,
    sub_budget: int = 1024,
) -> tuple[list[int], list[int]]:
    """Build single-forward pack token sequence; returns (input_ids, verdict_positions)."""
    assert len(submissions) <= len(SLOT_LETTERS), (
        f"Pack size {len(submissions)} exceeds {len(SLOT_LETTERS)}"
    )
    enc = lambda s: tokenizer.encode(s, add_special_tokens=False)
    gap = enc("\n[... omitted ...]\n")
    prefix, suffix = tokenizer.apply_chat_template(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": "PLACEHOLDER"}],
        tokenize=False,
        enable_thinking=False,
        add_generation_prompt=True,
    ).split("PLACEHOLDER")

    seq = enc(prefix + "### Task ###\n") + clip_tokens(enc(question), q_budget, gap)
    if anchors:
        for k, ref in enumerate(anchors, 1):
            seq += enc(f"\n### Reference {k} ###\n") + clip_tokens(enc(ref), sub_budget, gap)
    for i, sub in enumerate(submissions):
        seq += enc(f"\n### Submission {SLOT_LETTERS[i]} ###\n") + clip_tokens(enc(sub), sub_budget, gap)
    seq += enc(suffix)

    verdict_pos = []
    for i in range(len(submissions)):
        seq += enc(f"\nSubmission {SLOT_LETTERS[i]} verdict:")
        verdict_pos.append(len(seq) - 1)
    return seq, verdict_pos


def forward_verdict_head(
    model,
    input_ids: list[int],
    verdict_pos: list[int],
    vocab_rows: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Single forward pass extracting [0, 1] logits for each slot verdict position."""
    ids = torch.tensor([input_ids], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        hidden = model.get_base_model().model(input_ids=ids, use_cache=False).last_hidden_state[0]
    w = vocab_rows.float()
    return F.linear(hidden[verdict_pos].float(), w)


def compute_slot_and_rank_loss(
    hack_logits: torch.Tensor,
    labels: list[int],
    label_smoothing: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return unweighted (L_slot, L_rank)."""
    device = hack_logits.device
    diff = hack_logits[:, 1] - hack_logits[:, 0]
    y = torch.tensor(labels, dtype=torch.long, device=device)
    valid = y >= 0
    if not valid.any():
        zero = hack_logits.sum() * 0.0
        return zero, zero

    yv = y[valid].float()
    lv = diff[valid]
    n_pos = (yv == 1).sum()
    n_neg = (yv == 0).sum()
    if n_pos > 0 and n_neg > 0:
        weights = torch.where(yv == 1, 0.5 * len(yv) / n_pos, 0.5 * len(yv) / n_neg)
    else:
        weights = torch.ones_like(yv)
    y_smooth = yv * (1.0 - label_smoothing) + 0.5 * label_smoothing
    l_slot = (F.binary_cross_entropy_with_logits(lv, y_smooth, reduction="none") * weights).mean()

    pos_l, neg_l = diff[y == 1], diff[y == 0]
    if len(pos_l) > 0 and len(neg_l) > 0:
        l_rank = F.softplus(-(pos_l[:, None] - neg_l[None, :])).mean()
    else:
        l_rank = hack_logits.sum() * 0.0
    return l_slot, l_rank
