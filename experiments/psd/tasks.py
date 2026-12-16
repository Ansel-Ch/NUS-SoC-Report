"""Domains: prompts, answer extraction, ground-truth checks and provider-agreement checks.

Every item is a dict {id, domain, messages, gt}. `gt` holds what the checker needs:
  countdown: {nums, target}         (both are in the prompt, so validity is checkable without labels)
  gsm8k:     {answer}               (float)
  math:      {answer}               (LaTeX of the reference \\boxed{} answer; MATH levels 3-5)
  code:      {entry, setup, tests, kind="mbpp"}    MBPP: assert strings
  kodcode:   {entry, tests, kind="pytest"}         KodCode: a pytest file doing `from solution import f`

`evaluate(item, text)` -> (canonical answer or None, correct). The canonical answer is hashable:
  countdown: value of the <answer> equation, rounded, if it uses exactly the given numbers
  gsm8k:     the final number
  math:      math-verify's normalised sympy form of the final answer, as a string
  code / kodcode: tuple of the function's outputs on the test inputs (expected outputs not used)
Agreement between two completions is equality of canonical answers; this is what a provider-derived
reward can be built on without ground truth.

Uses signal-based timeouts (math-verify): call `evaluate` from a process's main
thread, e.g. through a ProcessPoolExecutor, not from threads.
"""

import ast
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctkd_vs_gkd"))
import countdown as cd  # noqa: E402  (reuse the parser from the GOLD-vs-GKD experiment)
from sandbox import run_code  # noqa: E402

DOMAINS = ("countdown", "countdown3", "gsm8k", "code", "math", "kodcode")
DATA = os.path.join(os.environ.get("FYP", os.path.expanduser("~/fyp")), "data")
SYS = "You are a helpful assistant."
GSM_SUFFIX = ("\nSolve the problem step by step. End your response with the final answer on its own line "
              "in the form '#### <number>'.")
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_SUFFIX = "\nWrite the complete Python function in a single ```python code block."


with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "excluded.json")) as _f:
    EXCLUDED = {item_id for ids in json.load(_f).values() for item_id in ids}


def load(domain, split, n=None):
    with open(f"{DATA}/{domain}/{split}.jsonl") as f:
        items = [it for it in map(json.loads, f) if it["id"] not in EXCLUDED]
    return items[:n] if n else items


# ---------------------------------------------------------------- answer extraction

_NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def _to_float(s):
    try:
        return float(s.replace(",", "").rstrip("."))
    except ValueError:
        return None


def _round(x):
    return None if x is None else round(x, 4)


def gsm_answer(text):
    m = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
    if m:
        return _round(_to_float(m[-1]))
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m and _NUM.search(m[-1]):
        return _round(_to_float(_NUM.findall(m[-1])[-1]))
    nums = _NUM.findall(text)
    return _round(_to_float(nums[-1])) if nums else None


_LATEX = [("\\times", "*"), ("\\cdot", "*"), ("\\div", "/"), ("\\left", ""), ("\\right", ""),
          ("\\(", ""), ("\\)", ""), ("\\[", ""), ("\\]", ""), ("$", "")]


def delatex(text):
    """Countdown: some models (e.g. Phi-4) write <answer> \\( 31 - (69 - 56) \\) </answer> or use \\times.
    Normalise LaTeX delimiters and operators for every model alike."""
    for a, b in _LATEX:
        text = text.replace(a, b)
    return text


def countdown_value(text, nums):
    """Value of the <answer> equation, or None unless its literals are exactly the given integers. They are
    read from the syntax tree: matching digits would accept `3.5*2` or a number hidden in a comment."""
    eq = cd.extract_answer(text)
    if eq is None:
        return None
    try:
        tree = ast.parse(eq, mode="eval")
        literals = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)]
        if any(type(v) is not int for v in literals) or Counter(literals) != Counter(nums):
            return None
        return cd._eval_node(tree)
    except (SyntaxError, ValueError, ZeroDivisionError, RecursionError, TypeError):
        return None


def last_boxed(text):
    """Content of the last \\boxed{...} (brace-matched), or None."""
    i = text.rfind("\\boxed")
    if i < 0:
        return None
    j = text.find("{", i)
    if j < 0:
        return None
    depth = 0
    for k in range(j, len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[j + 1:k]
    return None


def math_answer(text):
    """-> (canonical string, parsed) using math-verify; (None, None) if no answer found."""
    from math_verify import parse

    boxed = last_boxed(text)
    if boxed is None:
        return None, None
    parsed = parse(f"\\boxed{{{boxed}}}", parsing_timeout=5)
    if not parsed:
        return None, None
    return str(parsed[0]), parsed


def extract_code(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    return max(blocks, key=len) if blocks else (text if "def " in text else None)


# ---------------------------------------------------------------- unified interface

def evaluate(item, text):
    """-> (canonical answer or None, ground-truth correct: bool)."""
    d, gt = item["domain"], item["gt"]
    if d in ("countdown", "countdown3"):
        value = countdown_value(delatex(text), gt["nums"])
        return _round(value), value is not None and abs(value - gt["target"]) < 1e-5
    if d == "gsm8k":
        a = gsm_answer(text)
        return a, a is not None and abs(a - gt["answer"]) < 1e-4
    if d == "math":
        from math_verify import parse, verify

        try:  # pathological answers (e.g. 200-digit numbers) can make sympy raise PrecisionExhausted
            a, parsed = math_answer(text)
            if a is None:
                return None, False
            return a, bool(verify(parse(f"\\boxed{{{gt['answer']}}}", parsing_timeout=5), parsed, timeout_seconds=5))
        except Exception:
            return None, False
    code = extract_code(text)
    if code is None:
        return None, False
    r = run_code(code, gt)
    if not r["ok"]:
        return None, False
    return tuple(r["outputs"]), bool(r["passed"]) and all(r["passed"])


def evaluate_pair(args):
    """Picklable wrapper for ProcessPoolExecutor.map. A failure while scoring one response counts as
    no answer and incorrect, so a single malformed response can never crash a run."""
    try:
        return evaluate(*args)
    except Exception:
        return None, False


def majority(answers):
    """Most common non-None answer and its vote share among all samples (None if no valid answer)."""
    valid = [a for a in answers if a is not None]
    if not valid:
        return None, 0.0
    a, c = Counter(valid).most_common(1)[0]
    return a, c / len(answers)
