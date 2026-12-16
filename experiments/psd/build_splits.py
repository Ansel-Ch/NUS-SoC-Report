"""Write pool / selection / test splits for each domain to $FYP/data/<domain>/<split>.jsonl.

pool:      prompts the student trains on; provider responses are cached for these; no labels used
selection: labelled, for the selector's / branch sweep's progress measurements
test:      labelled, held out for final numbers
monitor:   labelled, for learning curves only; no selector may read it

The splits are frozen: ids are positional and cached teacher answers refer to them, so `write` refuses to
replace a file. `splits.json` holds their hashes, and tests/test_splits.py checks them.
"""

import argparse
import ast
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor

from datasets import concatenate_datasets, load_dataset

from sandbox import run_code
from tasks import CODE_SUFFIX, DATA, GSM_SUFFIX, MATH_SUFFIX, SYS, last_boxed, load

SEED = 0
POOL, SEL, TEST, MONITOR = 2000, 500, 500, 500


def content_key(item):
    """What makes two items the same problem, whatever their ids or formatting."""
    if item["domain"].startswith("countdown"):
        return f"{sorted(item['gt']['nums'])}:{item['gt']['target']}"
    return re.sub(r"[^a-z0-9]", "", item["messages"][-1]["content"].lower())


def write(domain, split, items):
    os.makedirs(f"{DATA}/{domain}", exist_ok=True)
    with open(f"{DATA}/{domain}/{split}.jsonl", "x") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(f"{domain:10s} {split:10s} {len(items)}")


def countdown():
    def item(r, split, i):
        return dict(id=f"countdown/{split}/{i}", domain="countdown", messages=r["prompt"],
                    gt=dict(nums=r["nums"], target=r["target"]))

    test = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "test", split="test").shuffle(seed=SEED)
    seen = {(tuple(sorted(r["nums"])), r["target"]) for r in test}
    train = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "all", split="train").shuffle(seed=SEED)
    pool = [r for r in train.select(range(3 * POOL)) if (tuple(sorted(r["nums"])), r["target"]) not in seen]
    print(f"countdown: {3 * POOL - len(pool)} of {3 * POOL} train candidates overlap test, dropped")
    write("countdown", "pool", [item(r, "pool", i) for i, r in enumerate(pool[:POOL])])
    write("countdown", "selection", [item(test[i], "selection", i) for i in range(SEL)])
    write("countdown", "test", [item(test[i], "test", i - SEL) for i in range(SEL, SEL + TEST)])


def _countdown3_item(r, split, i):
    return dict(id=f"countdown3/{split}/{i}", domain="countdown3", messages=r["prompt"],
                gt=dict(nums=r["nums"], target=r["target"]))


def countdown3():
    """Countdown restricted to 3-number puzzles (D5): the base student solves 0.8% of 4-number ones,
    leaving almost no GRPO signal. Separate domain so the original countdown screen stays valid."""
    test = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "test", split="test").shuffle(seed=SEED)
    seen = {(tuple(sorted(r["nums"])), r["target"]) for r in test}
    test = [r for r in test if len(r["nums"]) == 3]
    train = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "all", split="train").shuffle(seed=SEED)
    pool = [r for r in train.select(range(6 * POOL))
            if len(r["nums"]) == 3 and (tuple(sorted(r["nums"])), r["target"]) not in seen][:POOL]
    assert len(pool) == POOL and len(test) >= SEL + TEST
    write("countdown3", "pool", [_countdown3_item(r, "pool", i) for i, r in enumerate(pool)])
    write("countdown3", "selection", [_countdown3_item(test[i], "selection", i) for i in range(SEL)])
    write("countdown3", "test", [_countdown3_item(test[i], "test", i - SEL) for i in range(SEL, SEL + TEST)])


def gsm8k():
    def item(r, split, i):
        ans = float(r["answer"].split("####")[-1].strip().replace(",", ""))
        return dict(id=f"gsm8k/{split}/{i}", domain="gsm8k",
                    messages=[{"role": "system", "content": SYS},
                              {"role": "user", "content": r["question"] + GSM_SUFFIX}],
                    gt=dict(answer=ans))

    train = load_dataset("openai/gsm8k", "main", split="train").shuffle(seed=SEED)
    test = load_dataset("openai/gsm8k", "main", split="test")
    write("gsm8k", "pool", [item(train[i], "pool", i) for i in range(POOL)])
    write("gsm8k", "selection", [item(train[i], "selection", i - POOL) for i in range(POOL, POOL + SEL)])
    write("gsm8k", "test", [item(r, "test", i) for i, r in enumerate(test)])  # all 1,319


def _mbpp_item(r, split, i):
    entry = None
    for node in ast.walk(ast.parse(r["test_list"][0])):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in (
                "set", "sorted", "list", "tuple", "isclose", "abs", "round", "len", "str", "int", "float"):
            entry = node.func.id
            break
    msg = f"{r['text']}\nYour code should pass this test:\n{r['test_list'][0]}{CODE_SUFFIX}"
    return dict(id=f"code/{split}/{i}", domain="code", src=f"mbpp/{r['task_id']}",
                messages=[{"role": "system", "content": SYS}, {"role": "user", "content": msg}],
                gt=dict(entry=entry, setup=r["test_setup_code"], tests=r["test_list"], kind="mbpp"))


MBPP_BROKEN = {123, 367, 927}  # reference solution fails its own tests (missing helper / flaky)


def mbpp():
    """Code (MBPP) selection and test splits; kept for the screen, superseded by kodcode."""
    mb = load_dataset("google-research-datasets/mbpp", "full").filter(lambda r: r["task_id"] not in MBPP_BROKEN)
    sel = [r for s in ("train", "validation", "prompt") for r in mb[s]]
    write("code", "selection", [_mbpp_item(r, "selection", i) for i, r in enumerate(sel)])
    write("code", "test", [_mbpp_item(r, "test", i) for i, r in enumerate(mb["test"])])


MATH_SUBJECTS = ["algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                 "number_theory", "prealgebra", "precalculus"]
MATH_LEVELS = ("Level 3", "Level 4", "Level 5")


def _math_rows(name):
    ds = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split=name) for c in MATH_SUBJECTS])
    ds = ds.filter(lambda r: r["level"] in MATH_LEVELS and last_boxed(r["solution"]) is not None)
    return ds.shuffle(seed=SEED)


def _math_item(r, split, i):
    return dict(id=f"math/{split}/{i}", domain="math", level=r["level"], subject=r["type"],
                messages=[{"role": "system", "content": SYS},
                          {"role": "user", "content": r["problem"] + MATH_SUFFIX}],
                gt=dict(answer=last_boxed(r["solution"])))


def math():
    """MATH (Hendrycks) levels 3-5. Pool and selection from train, test from test."""
    train, test = _math_rows("train"), _math_rows("test")
    write("math", "pool", [_math_item(train[i], "pool", i) for i in range(POOL)])
    write("math", "selection", [_math_item(train[i], "selection", i - POOL) for i in range(POOL, POOL + SEL)])
    write("math", "test", [_math_item(test[i], "test", i) for i in range(TEST)])


KODCODE_SAMPLED = int(1.3 * (POOL + SEL + TEST))  # rows the original splits were drawn from


def _kodcode_rows():
    kc = load_dataset("KodCode/KodCode-V1", split="train")
    keep = kc.filter(lambda r: r["style"] == "instruct" and len(r["test_info"]) == 1
                     and r["gpt_difficulty"] in ("medium", "hard")
                     and (r["benchmark_similarity"] or 0) < 0.8 and not r["filter_reason"]
                     and not re.search(r"@pytest\.(fixture|mark)|def test_\w+\(\s*\w", r["test"]), num_proc=16)
    return keep.shuffle(seed=SEED)


def _kodcode_item(r, split, i):
    info = r["test_info"][0]
    msg = f"{r['question']}\nImplement it as `{info['function_declaration'].strip()}`{CODE_SUFFIX}"
    return dict(id=f"kodcode/{split}/{i}", domain="kodcode", src=f"kodcode/{r['question_id']}",
                difficulty=r["gpt_difficulty"], subset=r["subset"],
                messages=[{"role": "system", "content": SYS}, {"role": "user", "content": msg}],
                gt=dict(entry=info["function_name"], tests=r["test"], kind="pytest"))


def _reference_passes(rows):
    return _all_pass([(r["solution"], _kodcode_item(r, "", 0)["gt"]) for r in rows])


def _stub_passes(rows):
    """Tests with no real assert accept a program that does nothing, which would be free reward."""
    gts = [_kodcode_item(r, "", 0)["gt"] for r in rows]
    return _all_pass([(f"def {gt['entry']}(*args, **kwargs):\n    return None", gt) for gt in gts])


def _all_pass(jobs):
    with ProcessPoolExecutor(48) as ex:
        return list(ex.map(_passes, jobs, chunksize=8))


def _passes(args):
    r = run_code(*args)
    return r["ok"] and bool(r["passed"]) and all(r["passed"])


def kodcode():
    """KodCode-V1 medium+hard, single-function, pytest tests without fixtures. Every split keeps only
    items whose reference solution passes in our sandbox, so the tests are known to be satisfiable."""
    cand = _kodcode_rows().select(range(KODCODE_SAMPLED))
    valid = [r for r, ok in zip(cand, _reference_passes(cand)) if ok]
    print(f"kodcode: reference passes {len(valid)}/{len(cand)} sampled")
    write("kodcode", "selection", [_kodcode_item(valid[i], "selection", i) for i in range(SEL)])
    write("kodcode", "test", [_kodcode_item(valid[i], "test", i - SEL) for i in range(SEL, SEL + TEST)])
    write("kodcode", "pool", [_kodcode_item(valid[i], "pool", i - SEL - TEST)
                              for i in range(SEL + TEST, SEL + TEST + POOL)])


def monitor():
    """Learning-curve split, added later from rows the other splits never used (D-004, D-009). Each domain
    draws from the source of its selection split, so the two accuracies are comparable."""
    test = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "test", split="test").shuffle(seed=SEED)
    train = _math_rows("train")
    _write_monitor("countdown3", [r for r in test if len(r["nums"]) == 3][SEL + TEST:], _countdown3_item)
    _write_monitor("math", train.select(range(POOL + SEL, len(train))), _math_item)
    rows = _kodcode_rows().select(range(KODCODE_SAMPLED, KODCODE_SAMPLED + 2 * MONITOR))
    for _ in range(2):  # twice, to drop tests that depend on timing or chance
        rows = [r for r, ok in zip(rows, _reference_passes(rows)) if ok]
    rows = [r for r, ok in zip(rows, _stub_passes(rows)) if not ok]
    _write_monitor("kodcode", rows, _kodcode_item)


def _write_monitor(domain, rows, item):
    seen = {content_key(it) for split in ("pool", "selection", "test") for it in load(domain, split)}
    items = []
    for r in rows:
        it = item(r, "monitor", len(items))
        if content_key(it) not in seen:
            seen.add(content_key(it))
            items.append(it)
        if len(items) == MONITOR:
            return write(domain, "monitor", items)
    raise RuntimeError(f"only {len(items)} unused {domain} items")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domains", nargs="*", default=["countdown", "gsm8k", "mbpp", "math", "kodcode"])
    for d in ap.parse_args().domains:
        globals()[d]()
