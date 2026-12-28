"""Run a generated program against an item's tests so that the program cannot forge its own verdict.

Two bubblewrap sandboxes joined only by a pipe pair:
  judge   holds the tests, calls the program through the pipe and reports the verdict to the host
  worker  holds the program; all it can send back is plain data: return values and exception names
Each has its own process namespace, so the program cannot reach the judge's memory or stdout. They share only
the working folder (see `run_code`).

This file is all three sides: `run_code` is the host's entry point, `python sandbox.py judge|worker`
the sandboxed ones.
"""

import ast
import builtins
import contextlib
import importlib
import io
import itertools
import json
import os
import signal
import subprocess
import sys
import tempfile
import time as _time
import types
from collections import Counter, OrderedDict, deque
from collections.abc import Iterator
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from fractions import Fraction
from typing import Any, cast

LOAD_S, TEST_S, TOTAL_S = 5, 3, 30
SCRATCH_BYTES = 64 * 2**20  # all files the two sandboxes may write, together
SCRATCH_FILES = 10_000
POLL_S = 0.2
MAX_REPLY = 20_000_000  # characters
MAX_ITERATOR = 10_000  # items taken from a returned generator
NO_RESULT = {"ok": False, "passed": [], "outputs": []}

# ---------------------------------------------------------------- values that may leave the worker

_SEQUENCES = {t.__name__: t for t in (list, tuple, set, frozenset, deque)}
_MAPPINGS = {t.__name__: t for t in (dict, OrderedDict, Counter)}
_TEXTUAL = {t.__name__: t for t in (Decimal, Fraction, complex)}
_JSON = {type(None), bool, int, float, str}
_DATES = {t.__name__: t for t in (datetime, date, time)}


def encode(x: Any) -> list:
    """Plain data as nested [type name, payload] pairs. Subclasses are reduced to their base type, so no
    method the program defines (an `__eq__` that is always true, say) reaches the tests."""
    if x is None:
        return ["plain", None]
    for base in (bool, int, float, str):  # bool first: it is also an int
        if isinstance(x, base):
            return ["plain", base(x)]
    if type(x) is list and set(map(type, x)) <= _JSON:
        return ["plain", x]  # large inputs would time out if encoded one element at a time
    if type(x).__module__ == "numpy" and hasattr(x, "item") and getattr(x, "ndim", None) == 0:
        return encode(x.item())
    if isinstance(x, (bytes, bytearray)):
        return [type(x).__name__, x.hex()]
    for table, payload in ((_SEQUENCES, lambda: [encode(v) for v in x]),
                           (_MAPPINGS, lambda: [[encode(k), encode(v)] for k, v in x.items()]),
                           (_TEXTUAL, lambda: str(x)),
                           (_DATES, lambda: x.isoformat())):
        name = next((c.__name__ for c in type(x).__mro__ if table.get(c.__name__) is c), None)
        if name:
            return [name, payload()]
    if isinstance(x, timedelta):
        return ["timedelta", [x.days, x.seconds, x.microseconds]]
    if isinstance(x, range):
        return ["range", [x.start, x.stop, x.step]]
    if isinstance(x, Iterator):
        return ["iterator", [encode(v) for v in itertools.islice(x, MAX_ITERATOR)]]
    raise Unsupported(type(x).__name__)


def decode(pair):
    name, v = pair
    if name == "plain":
        return v
    if name in _SEQUENCES:
        return _SEQUENCES[name](decode(i) for i in v)
    if name in _MAPPINGS:
        return _MAPPINGS[name]({decode(k): decode(i) for k, i in v})
    if name in _TEXTUAL:
        return _TEXTUAL[name](v)
    if name in _DATES:
        return _DATES[name].fromisoformat(v)
    if name in ("bytes", "bytearray"):
        return {"bytes": bytes, "bytearray": bytearray}[name].fromhex(v)
    if name == "iterator":
        return iter([decode(i) for i in v])
    return {"timedelta": timedelta, "range": range}[name](*v)


class Unsupported(Exception):
    """The program returned something that is not plain data."""


class Broken(BaseException):
    """Timeout, crash or malformed reply. Not an Exception, so `pytest.raises(Exception)` cannot turn it
    into a pass."""


def _alarm(*_):
    raise Broken("timeout")


# ---------------------------------------------------------------- worker: holds the program

def _load(code):
    """Run the program statement by statement and skip any that fails: a broken self-test or `input()` at
    module level must not hide a well-defined function. Annotations stay unevaluated and `typing` names
    are provided because models often forget that import."""
    import __future__

    module = types.ModuleType("solution")
    sys.modules["solution"] = module
    exec("from typing import *", module.__dict__)
    for node in ast.parse(code).body:
        try:
            exec(compile(ast.Module([node], []), "solution.py", "exec", __future__.annotations.compiler_flag, True),
                 module.__dict__)
        except BaseException:
            pass
    return module


def _handle(module, request):
    import cloudpickle

    if not hasattr(module, request["name"]):
        return {"missing": True}
    f = getattr(module, request["name"])
    if "call" not in request:
        return {"callable": True} if callable(f) else {"value": encode(f)}
    pickled = bytes.fromhex(request["call"])
    args, kwargs = cloudpickle.loads(pickled)
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            value = encode(f(*args, **kwargs))
    except Unsupported:
        raise
    except BaseException as e:
        # Only built-in exception types cross; a custom one becomes its nearest built-in ancestor.
        kind = next(c.__name__ for c in type(e).__mro__ if c.__module__ == "builtins")
        return {"raised": kind, "text": [a if isinstance(a, (str, int)) else str(a) for a in e.args],
                "printed": printed.getvalue()}
    args_before, kwargs_before = cloudpickle.loads(pickled)
    changed = [_changed(a, before) for a, before in zip(args, args_before)]
    kw_changed = {k: _changed(v, kwargs_before[k]) for k, v in kwargs.items()}
    return {"value": value, "args": changed, "kwargs": kw_changed, "printed": printed.getvalue()}


_MUTABLE = (list, dict, set, deque, bytearray)  # the types `_overwrite` can update in place


def _changed(after, before):
    """Some functions work in place, so the tests must see what happened to mutable arguments."""
    try:
        return encode(after) if isinstance(after, _MUTABLE) and after != before else None
    except Exception:  # holds objects that cannot be compared or sent: the tests keep their own copy
        return None


def worker():
    requests, replies = os.fdopen(os.dup(0)), os.fdopen(os.dup(1), "w")
    null = os.open(os.devnull, os.O_RDWR)
    os.dup2(null, 0)
    os.dup2(null, 1)
    sys.set_int_max_str_digits(0)
    module = None
    for line in requests:
        request = json.loads(line)
        try:
            if "load" in request:
                module = _load(request["load"])
                reply = {"ok": callable(getattr(module, request["entry"], None))}
            else:
                reply = _handle(module, request)
        except BaseException as e:
            reply = {"broken": f"{type(e).__name__}: {e}"[:200]}
        replies.write(json.dumps(reply) + "\n")
        replies.flush()


# ---------------------------------------------------------------- judge: holds the tests

class Program:
    """The judge's handle on the worker."""

    def __init__(self, requests, replies):
        self.requests, self.replies = os.fdopen(requests, "w"), os.fdopen(replies)
        self.outputs, self.dead, self.fault = [], False, None

    def ask(self, **request):
        try:
            return self._ask(request)
        except Broken as e:
            self.fault = str(e)  # remembered, because a bare `except:` in a test can swallow the exception
            raise

    def _ask(self, request):
        if self.dead:
            raise Broken("worker is gone")
        self.dead = True  # until a whole reply is in: after a timeout, replies no longer match requests
        try:
            self.requests.write(json.dumps(request) + "\n")
            self.requests.flush()
            reply = json.loads(self.replies.readline(MAX_REPLY))
        except (OSError, ValueError, RecursionError) as e:
            raise Broken(type(e).__name__) from None
        self.dead = False
        if "broken" in reply:
            raise Broken(reply["broken"])
        return reply

    def get(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        reply = self.ask(name=name)
        if "missing" in reply:
            raise AttributeError(name)  # so `hasattr` and `from solution import x` behave as usual
        return self.function(name) if "callable" in reply else decode(reply["value"])

    def function(self, name):
        def call(*args, **kwargs):
            import cloudpickle

            try:
                reply = self.ask(name=name, call=cloudpickle.dumps((args, kwargs)).hex())
            except Broken:
                self.record("EXC:Broken")  # a timeout or crash is part of the canonical answer too
                raise
            sys.stdout.write(reply["printed"])  # some tests capture it
            if "raised" in reply:
                self.record("EXC:" + reply["raised"])
                raise _exception(reply["raised"], reply["text"])
            value = decode(reply["value"])
            changes = [*zip(args, reply["args"]), *((kwargs[k], v) for k, v in reply["kwargs"].items() if k in kwargs)]
            for old, new in changes:
                if new is not None:
                    _overwrite(old, decode(new))
            self.record(repr(value)[:500])
            return value

        call.__name__ = name
        return call

    def record(self, output):
        if len(self.outputs) < 100:
            self.outputs.append(output)


def _exception(kind, args):
    cls = getattr(builtins, kind, None)
    if not (isinstance(cls, type) and issubclass(cls, BaseException)):
        raise Broken(f"unknown exception {kind}")
    try:
        return cls(*args)
    except TypeError:
        return RuntimeError(*args)


def _overwrite(old, new):
    old.clear()
    (old.extend if isinstance(old, (list, deque, bytearray)) else old.update)(new)


def _forgotten_modules(tests):
    """Standard modules that a test file uses but does not import."""
    try:
        names = {n.id for n in ast.walk(ast.parse(tests)) if isinstance(n, ast.Name)}
    except (SyntaxError, ValueError, RecursionError):
        return {}  # exec reports the error
    modules = {}
    for n in sorted(names & (sys.stdlib_module_names - set(dir(builtins)))):
        try:
            modules[n] = importlib.import_module(n)
        except Exception:  # a Windows-only or uninstalled module: the name is just a variable
            pass
    return modules


def judge(requests, replies):
    spec = json.load(sys.stdin)
    verdict = os.fdopen(os.dup(1), "w")
    os.dup2(os.open(os.devnull, os.O_WRONLY), 1)  # nothing printed by tests or program may reach the verdict
    cast(io.TextIOWrapper, sys.stdout).reconfigure(errors="replace")
    sys.set_int_max_str_digits(0)
    signal.signal(signal.SIGALRM, _alarm)
    res = {**NO_RESULT, "passed": []}
    program = Program(requests, replies)

    def timed(seconds, f, *args, **kwargs):
        signal.alarm(seconds)
        try:
            return f(*args, **kwargs), None
        except BaseException as e:
            return None, f"{type(e).__name__}: {e}"[:200]
        finally:
            signal.alarm(0)

    loaded, err = timed(LOAD_S, program.ask, load=spec["code"], entry=spec["entry"])
    res["ok"] = bool(loaded and loaded["ok"])
    if res["ok"]:
        # Some test files forget the import, so the entry function is also given to them directly. The
        # program's other names are not: one called `abs` or `isclose` would otherwise change the tests.
        entry = program.function(spec["entry"])
        module = types.ModuleType("solution")
        module.__dict__.update({spec["entry"]: entry, "__all__": [spec["entry"]], "__getattr__": program.get})
        sys.modules["solution"] = module
        ns = {"__name__": "test_solution", **_forgotten_modules(spec["tests"]), spec["entry"]: entry}
        _, err = timed(LOAD_S, exec, spec["tests"], ns)
        tests = [f for n, f in ns.items() if n.startswith("test") and callable(f) and f is not entry] if not err else []
        for f in tests:
            program.fault = None
            _, failure = timed(TEST_S, f)
            failure = failure or program.fault
            res["passed"].append(failure is None)
            err = err or failure
    res["outputs"] = program.outputs
    if err:
        res["err"] = err
    verdict.write(json.dumps(res))
    verdict.flush()
    os._exit(0)  # a test may have left threads behind


# ---------------------------------------------------------------- host

def _hidden():
    """Folders with test files and reference answers, invisible to the program."""
    fyp = os.environ.get("FYP", os.path.expanduser("~/fyp"))
    return [p for p in (f"{fyp}/data", f"{fyp}/cache", f"{fyp}/hf_cache") if os.path.isdir(p)]


def _command(tmp, work, *role, hide=()):
    """Everything writable is a folder under the host's scratch folder, which `run_code` measures: bwrap 0.6
    cannot cap a tmpfs, so the tmpfs mounts (/dev, hidden folders) are read-only."""
    return ["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--remount-ro", "/dev", "--proc", "/proc",
            *(a for p in hide for a in ("--tmpfs", p, "--remount-ro", p)),
            "--bind", tmp, "/tmp", "--bind", work, "/tmp/w", "--chdir", "/tmp/w", "--setenv", "TMPDIR", "/tmp/w",
            "--unshare-all", "--die-with-parent", "--new-session",
            "prlimit", "--as=4000000000", "--nproc=64", f"--fsize={SCRATCH_BYTES}",
            "--", sys.executable, "-I", os.path.abspath(__file__), *role]


class _Full(Exception):
    pass


def _check_scratch(root):
    """Raise _Full once the sandboxes have written too much, or hidden a folder from the count."""
    total = n = 0

    def unreadable(e):
        raise _Full(f"unreadable {e.filename}")

    for folder, dirs, files in os.walk(root, onerror=unreadable):
        for name in dirs + files:
            n += 1
            try:
                total += os.lstat(os.path.join(folder, name)).st_blocks * 512
            except FileNotFoundError:
                pass
        if n > SCRATCH_FILES or total > SCRATCH_BYTES:
            raise _Full(f"{n} files, {total} bytes")


def _wait(proc, spec, root, timeout):
    """`communicate`, checking the scratch folder every POLL_S seconds."""
    deadline = _time.monotonic() + timeout
    data = spec
    while True:
        try:
            out, _ = proc.communicate(data, timeout=POLL_S)
            return out
        except subprocess.TimeoutExpired:
            data = None  # sent already
            _check_scratch(root)
            if _time.monotonic() > deadline:
                raise


def run_code(code, gt, timeout=TOTAL_S):
    """-> {ok, passed: [bool per test], outputs: [repr per call], err?}. `ok` means the entry function exists.
    Both sandboxes: read-only file system, no network, 4 GB address space, 64 MB of files between them.
    Each has its own /tmp, but they share the working folder /tmp/w: tests of 85 kept KodCode items write a
    file for the program to read or read one it writes (D-012), so a test that compares two files there
    could be fooled."""
    spec = json.dumps(dict(code=code, entry=gt["entry"], tests=gt["tests"]))
    req_r, req_w = os.pipe()
    rep_r, rep_w = os.pipe()
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as d:
        dirs = {k: os.path.join(d, k) for k in ("worker_tmp", "judge_tmp", "w")}
        for p in dirs.values():
            os.mkdir(p)
        procs = []
        try:
            try:
                procs.append(subprocess.Popen(_command(dirs["worker_tmp"], dirs["w"], "worker", hide=_hidden()), stdin=req_r, stdout=rep_w,
                                              stderr=subprocess.DEVNULL))
                procs.append(subprocess.Popen(_command(dirs["judge_tmp"], dirs["w"], "judge", str(req_w), str(rep_r)), pass_fds=(req_w, rep_r),
                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                              stderr=subprocess.DEVNULL, text=True))
            finally:
                for fd in (req_r, req_w, rep_r, rep_w):
                    os.close(fd)  # so that either side's exit is seen by the other
            return json.loads(_wait(procs[1], spec, d, timeout))
        except _Full as e:
            return {**NO_RESULT, "err": f"scratch full: {e}"}
        except (subprocess.TimeoutExpired, OSError, ValueError) as e:
            return {**NO_RESULT, "err": type(e).__name__}
        finally:
            for p in procs:
                p.kill()
                p.wait()


def all_passed(result):
    """The program counts as correct: the entry function exists and every test passed."""
    return bool(result["ok"] and result["passed"] and all(result["passed"]))


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker()
    else:
        judge(int(sys.argv[2]), int(sys.argv[3]))
