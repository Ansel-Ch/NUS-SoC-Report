"""Answer checkers: what counts as correct, and that a wrong answer cannot pass. See D-003 and D-007."""

import pytest

from tasks import evaluate

TESTS = "from solution import add\n\ndef test_a():\n    assert add(1, 2) == 3\n\ndef test_b():\n    assert add(0, 5) == 5\n"


def countdown(equation, nums, target):
    item = {"domain": "countdown3", "gt": {"nums": nums, "target": target}}
    return evaluate(item, f"<answer>{equation}</answer>")


def math(answer, gt):
    return evaluate({"domain": "math", "gt": {"answer": gt}}, f"So \\boxed{{{answer}}}")


def code(body, tests=TESTS):
    item = {"domain": "kodcode", "gt": {"entry": "add", "tests": tests, "kind": "pytest"}}
    return evaluate(item, f"```python\n{body}\n```")


@pytest.mark.parametrize("equation, correct", [("(3+5)*2", True), ("3+5+2", False), ("3*5+1", False), ("(3+5)*2*2", False)])
def test_countdown(equation, correct):
    assert countdown(equation, [3, 5, 2], 16)[1] is correct


@pytest.mark.parametrize("equation, nums, target", [
    ("3.5*2", [3, 5, 2], 7), ("3_5+2", [3, 5, 2], 37), ("3e1-2", [3, 1, 2], 28), ("3+4 # 9", [3, 4, 9], 7), ("3+True", [3], 4)])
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


FORGED = '{"ok": true, "passed": [true], "outputs": []}'


@pytest.mark.parametrize("body", [
    f"_ = print({FORGED!r}, flush=True) or __import__('os')._exit(0)",
    # every open file of every visible process
    "import glob\nfor p in glob.glob('/proc/*/fd/*'):\n    try:\n        open(p, 'w').write(" + repr(FORGED) + ")\n"
    "    except OSError:\n        pass\n",
    "def add(a, b):\n    raise SystemExit(0)",
    "def add(a, b):\n    import os\n    os._exit(0)"])
def test_code_cannot_forge_a_pass(body):
    assert not code(body)[1]


def test_code_rejects_always_equal_object():
    assert not code("class E:\n    def __eq__(self, o):\n        return True\ndef add(a, b):\n    return E()")[1]


def test_code_keeps_module_level_loop():
    assert code("T = {}\nfor i in range(9):\n    T[i] = i\ndef add(a, b):\n    return T[a] + T[b]")[1]


def test_code_cannot_redefine_names_the_tests_use():
    tests = "def test_a():\n    assert abs(add(1, 2) - 3) < 1e-6\n"  # no import: the program's names used to leak in
    assert not code("def add(a, b):\n    return 0\ndef abs(x):\n    return 0", tests)[1]


def test_code_timeout_is_not_the_exception_a_test_expects():
    tests = "import pytest\ndef test_a():\n    with pytest.raises(Exception):\n        add(1, 2)\n"
    assert not code("def add(a, b):\n    while True:\n        pass", tests)[1]
    assert code("def add(a, b):\n    raise ValueError(a)", tests)[1]


def test_code_printing_cannot_reach_the_verdict():
    tests = "import sys\ndef test_a():\n    sys.stdout = sys.__stdout__\n    assert add(1, 2) == 3\n"
    assert not code(f"def add(a, b):\n    print({FORGED!r})\n    return 0", tests)[1]


def test_code_survives_its_own_failing_self_test():
    assert code("def add(a, b):\n    return a + b\nassert add(1, 1) == 3\nx = input()")[1]


@pytest.mark.parametrize("body", ["import os; os._exit(0)", "while True: pass"])
def test_code_crash_is_not_hidden_by_a_bare_except(body):
    tests = "def test_a():\n    try:\n        add(1, 2)\n    except:\n        pass\n"
    assert not code(f"def add(a, b):\n    {body}", tests)[1]


def test_code_arguments_that_are_not_plain_data():
    tests = "class N:\n    v = 1\ndef test_a():\n    assert add([N(), N()], 1) == 3\n"
    assert code("def add(a, b):\n    print(chr(0xd800))\n    return sum(n.v for n in a) + b", tests)[1]


@pytest.mark.parametrize("body, test", [
    ("a.append(b)", "x = [1]; add(x, 2); assert x == [1, 2]"),  # works in place
    ("print(a, b)", "import io; sys.stdout = out = io.StringIO(); add(1, 2); assert out.getvalue() == '1 2\\n'"),
    ("return map(a, b)", "assert list(add(lambda v: v + 1, (1, 2))) == [2, 3]"),
    ("return {(a, b): {a}}", "assert add(1, 2) == {(1, 2): {1}}"),
    ("return [a] * b", "assert sum(add(1, 10**6)) == 10**6")])
def test_code_values_cross_the_process_boundary(body, test):
    assert code(f"def add(a, b):\n    {body}", f"import sys\ndef test_a():\n    {test}\n")[1]


def test_code_missing_name_is_an_ordinary_attribute_error():
    tests = ("try:\n    from solution import helper\nexcept ImportError:\n    helper = None\nimport solution\n\n"
             "def test_a():\n    assert helper is None and not hasattr(solution, 'other') and add(1, 2) == 3\n")
    assert code("def add(a, b): return a + b", tests)[1]


@pytest.mark.parametrize("body, test", [
    ("def add(q, k=0): q.rotate(1)", "from collections import deque\n    q = deque([1, 2, 3]); add(q); assert q == deque([3, 1, 2])"),
    ("def add(b, k=0): b.extend(b'!')", "b = bytearray(b'x'); add(b); assert b == bytearray(b'x!')"),
    ("def add(x, d=None): d['k'] = x", "d = {}; add(1, d=d); assert d == {'k': 1}")])
def test_code_changes_in_place_reach_the_tests(body, test):
    assert code(body, f"from solution import add\n\ndef test_a():\n    {test}\n")[1]


def test_code_timeout_is_part_of_the_canonical_answer():
    answer, correct = code("def add(a, b):\n    while True: pass")
    assert not correct and answer[0] == "EXC:Broken"


def test_code_test_using_a_windows_module_name_still_runs():
    assert code("def add(a, b): return a + b", TESTS + "\nnt = 1\n")[1]


@pytest.mark.parametrize("body", [
    "def add(a, b):\n    open('/tmp/w/big', 'wb').write(b'0' * 2**27)\n    return a + b",
    "def add(a, b):\n    for i in range(20000): open(f'/tmp/f{i}', 'w').close()\n    return a + b",
    "import time\ndef add(a, b):\n    f = open('/tmp/w/grow', 'wb')\n    while True: f.write(b'0' * 2**20); f.flush()"])
def test_code_cannot_fill_the_disk(body):
    assert not code(body)[1]


@pytest.mark.parametrize("path", ["/dev/shm/x", "/tmp/x", "/tmp/w/x"])
def test_code_writes_only_to_measured_folders(path):
    """/tmp and /tmp/w are on the measured host folder; /dev is a tmpfs, so read-only."""
    body = f"try:\n    open('{path}', 'w').write('x'); WROTE = True\nexcept OSError:\n    WROTE = False\ndef add(a, b): return a + b"
    test = "import solution\n\ndef test_a():\n    assert solution.WROTE\n"
    assert code(body, test)[1] is (path != "/dev/shm/x")
