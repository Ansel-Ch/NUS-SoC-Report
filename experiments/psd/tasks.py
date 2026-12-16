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

Uses signal-based timeouts (math-verify, code runner): call `evaluate` from a process's main
thread, e.g. through a ProcessPoolExecutor, not from threads.
"""

import ast
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ctkd_vs_gkd"))
import countdown as cd  # noqa: E402  (reuse the scorer from the GOLD-vs-GKD experiment)

DOMAINS = ("countdown", "countdown3", "gsm8k", "code", "math", "kodcode")
DATA = os.path.join(os.environ.get("FYP", os.path.expanduser("~/fyp")), "data")
SYS = "You are a helpful assistant."
GSM_SUFFIX = ("\nSolve the problem step by step. End your response with the final answer on its own line "
              "in the form '#### <number>'.")
MATH_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_SUFFIX = "\nWrite the complete Python function in a single ```python code block."


def load(domain, split, n=None):
    with open(f"{DATA}/{domain}/{split}.jsonl") as f:
        items = [json.loads(line) for line in f]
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


def countdown_answer(text, gt):
    eq = cd.extract_answer(text)
    if eq is None:
        return None
    if Counter(int(n) for n in re.findall(r"\d+", eq)) != Counter(gt["nums"]):
        return None
    try:
        return _round(cd._eval_node(ast.parse(eq, mode="eval")))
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
    code = max(blocks, key=len) if blocks else (text if "def " in text else None)
    return None if code is None else sanitize_code(code)


_KEEP = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)


def sanitize_code(code):
    """Keep only module-level imports, definitions and assignments. Models often append their own
    asserts, prints, input() calls or a __main__ block; a failing self-test would otherwise make a
    well-defined function count as 'no answer'."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    tree.body = [n for n in tree.body if isinstance(n, _KEEP) and not _calls_input(n)]
    return ast.unparse(tree)


def _calls_input(node):
    """Module-level assignments that read stdin (competitive-programming style) are dropped."""
    return isinstance(node, (ast.Assign, ast.AnnAssign)) and any(
        isinstance(c, ast.Call) and getattr(c.func, "id", None) == "input" for c in ast.walk(node))


# ---------------------------------------------------------------- sandboxed code execution

_RUNNER_MBPP = r'''
import ast, json, signal, sys
def _alarm(*_): raise TimeoutError()
signal.signal(signal.SIGALRM, _alarm)
spec = json.load(open("spec.json"))
res = {"ok": False, "passed": [], "outputs": []}
ns = {}
try:
    signal.alarm(5)
    exec(spec["setup"], ns); exec(open("solution.py").read(), ns)
    signal.alarm(0)
    res["ok"] = True
except BaseException as e:
    res["err"] = type(e).__name__
if res["ok"]:
    for t, call in zip(spec["tests"], spec["calls"]):
        try:
            signal.alarm(2); exec(t, dict(ns)); signal.alarm(0); res["passed"].append(True)
        except BaseException:
            signal.alarm(0); res["passed"].append(False)
        try:
            signal.alarm(2); out = repr(eval(call, dict(ns)))[:2000]; signal.alarm(0)
        except BaseException as e:
            signal.alarm(0); out = "EXC:" + type(e).__name__
        res["outputs"].append(out)
print("__PSD_RESULT__" + json.dumps(res))
'''

# KodCode: run each test_* function of the pytest file with the entry function wrapped so that its
# top-level return values are recorded (recursive calls are not). Outputs are recorded up to the
# first failing assert of each test function.
_RUNNER_PYTEST = r'''
import json, signal, sys
def _alarm(*_): raise TimeoutError()
signal.signal(signal.SIGALRM, _alarm)
sys.path.insert(0, ".")
spec = json.load(open("spec.json"))
res = {"ok": False, "passed": [], "outputs": []}
try:
    signal.alarm(5)
    import solution
    orig = getattr(solution, spec["entry"])
    signal.alarm(0)
    res["ok"] = True
except BaseException as e:
    signal.alarm(0)
    res["err"] = type(e).__name__
if res["ok"]:
    depth = [0]
    def wrapped(*a, **k):
        depth[0] += 1
        try:
            r = orig(*a, **k)
            if depth[0] == 1 and len(res["outputs"]) < 100:
                res["outputs"].append(repr(r)[:500])
            return r
        except BaseException as e:
            if depth[0] == 1 and len(res["outputs"]) < 100:
                res["outputs"].append("EXC:" + type(e).__name__)
            raise
        finally:
            depth[0] -= 1
    setattr(solution, spec["entry"], wrapped)
    # Some KodCode test files omit `from solution import ...`; expose the solution's names directly.
    ns = {k: v for k, v in vars(solution).items() if not k.startswith("__")}
    ns["__name__"] = "test_solution"
    try:
        signal.alarm(5); exec(spec["tests"], ns); signal.alarm(0)
        tests = [f for n, f in ns.items() if n.startswith("test") and callable(f)]
    except BaseException as e:
        signal.alarm(0); tests = []; res["err"] = "test_import:" + type(e).__name__
    for f in tests:
        try:
            signal.alarm(3); f(); signal.alarm(0); res["passed"].append(True)
        except BaseException:
            signal.alarm(0); res["passed"].append(False)
print("__PSD_RESULT__" + json.dumps(res))
'''


def test_calls(tests, entry):
    """Source of the first call to `entry` in each assert: the test input, without the expected output."""
    calls = []
    for t in tests:
        call = None
        for node in ast.walk(ast.parse(t)):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == entry:
                call = ast.unparse(node)
                break
        calls.append(call or "None")
    return calls


def run_code(code, gt, timeout=30):
    """Run `code` against the item's tests in a bubblewrap sandbox (read-only FS, no network,
    4 GB address space). Returns {ok, passed: [bool], outputs: [repr]}."""
    pytest_kind = gt.get("kind") == "pytest"
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        spec = dict(entry=gt["entry"], tests=gt["tests"])
        if not pytest_kind:
            spec.update(setup=gt.get("setup", ""), calls=test_calls(gt["tests"], gt["entry"]))
        json.dump(spec, open(f"{d}/spec.json", "w"))
        # Type hints like List[int] without the import are common; give every model the same courtesy.
        open(f"{d}/solution.py", "w").write("from typing import *\n" + code)
        open(f"{d}/run.py", "w").write(_RUNNER_PYTEST if pytest_kind else _RUNNER_MBPP)
        cmd = ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp",
               "--bind", d, "/tmp/w", "--chdir", "/tmp/w", "--unshare-all", "--die-with-parent",
               "--new-session", "prlimit", "--as=4000000000", "--nproc=64", "--",
               sys.executable, "-I", "run.py"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
            # Only our own tagged line counts: a crashed runner can leave the student's printed output
            # (for example "[1, 2]") as the last line, which must not be read as the result.
            tagged = [line for line in p.stdout.splitlines() if line.startswith("__PSD_RESULT__")]
            res = json.loads(tagged[-1][len("__PSD_RESULT__"):]) if tagged else None
            if not isinstance(res, dict) or "ok" not in res:
                return {"ok": False, "passed": [], "outputs": [], "err": "no_result"}
            return res
        except Exception as e:  # timeout, crash, no JSON
            return {"ok": False, "passed": [], "outputs": [], "err": type(e).__name__}


# ---------------------------------------------------------------- unified interface

def evaluate(item, text):
    """-> (canonical answer or None, ground-truth correct: bool)."""
    d, gt = item["domain"], item["gt"]
    if d in ("countdown", "countdown3"):
        text = delatex(text)
        return countdown_answer(text, gt), cd.score(text, gt["nums"], gt["target"])[0]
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
