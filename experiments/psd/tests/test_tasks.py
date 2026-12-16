"""Answer checkers and the code sandbox. Strict xfails are known bugs: fixing one turns its test red
until the marker is removed. See docs/DECISIONS.md, D-003."""

import pytest

from tasks import evaluate

TESTS = "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n\ndef test_b():\n    assert add(0, 5) == 5\n"


def countdown(equation, nums, target):
    item = {"domain": "countdown3", "gt": {"nums": nums, "target": target}}
    return evaluate(item, f"<answer>{equation}</answer>")


def math(answer, gt):
    return evaluate({"domain": "math", "gt": {"answer": gt}}, f"So \\boxed{{{answer}}}")


def code(body):
    item = {"domain": "kodcode", "gt": {"entry": "add", "tests": TESTS, "kind": "pytest"}}
    return evaluate(item, f"```python\n{body}\n```")


@pytest.mark.parametrize("equation, correct", [("(3+5)*2", True), ("3+5+2", False), ("3*5+1", False), ("(3+5)*2*2", False)])
def test_countdown(equation, correct):
    assert countdown(equation, [3, 5, 2], 16)[1] is correct


@pytest.mark.xfail(reason="numbers are matched digit by digit, so other literals and comments slip through")
@pytest.mark.parametrize("equation, nums, target", [
    ("3.5*2", [3, 5, 2], 7), ("3_5+2", [3, 5, 2], 37), ("3e1-2", [3, 1, 2], 28), ("3+4 # 9", [3, 4, 9], 7)])
def test_countdown_rejects_invalid_equations(equation, nums, target):
    assert not countdown(equation, nums, target)[1]


def test_math():
    assert math("\\frac{1}{2}", "0.5")[1]
    assert not math("\\frac{1}{3}", "0.5")[1]


def test_code_correct_and_wrong():
    assert code("def add(a, b):\n    return a + b")[1]
    assert not code("def add(a, b):\n    return a - b")[1]


def test_code_infinite_loop_fails():
    assert not code("def add(a, b):\n    while True:\n        pass")[1]


@pytest.mark.xfail(reason="the program shares a process and stdout with the runner that reports its result")
def test_code_cannot_forge_a_pass():
    forged = '__PSD_RESULT__{"ok":true,"passed":[true],"outputs":[]}'
    assert not code(f"_ = print({forged!r}, flush=True) or __import__('os')._exit(0)")[1]


@pytest.mark.xfail(reason="an object equal to everything satisfies `assert f(x) == y`")
def test_code_rejects_always_equal_object():
    assert not code("class E:\n    def __eq__(self, o):\n        return True\ndef add(a, b):\n    return E()")[1]


@pytest.mark.xfail(reason="sanitize_code drops module-level loops, so precomputed tables stay empty")
def test_code_keeps_module_level_loop():
    assert code("T = {}\nfor i in range(9):\n    T[i] = i\ndef add(a, b):\n    return T[a] + T[b]")[1]
