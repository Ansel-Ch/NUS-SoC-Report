"""Write pool / selection / test splits for each domain to $FYP/data/<domain>/<split>.jsonl.

pool:      prompts the student trains on; provider responses are cached for these; no labels used
selection: labelled, for the selector's / branch sweep's progress measurements
test:      labelled, held out for final numbers
"""

import argparse
import ast
import json
import os
import random

from datasets import load_dataset

from tasks import CODE_SUFFIX, DATA, GSM_SUFFIX, SYS

SEED = 0
POOL, SEL, TEST = 2000, 500, 500


def write(domain, split, items):
    os.makedirs(f"{DATA}/{domain}", exist_ok=True)
    with open(f"{DATA}/{domain}/{split}.jsonl", "w") as f:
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


def countdown3():
    """Countdown restricted to 3-number puzzles (D5): the base student solves 0.8% of 4-number ones,
    leaving almost no GRPO signal. Separate domain so the original countdown screen stays valid."""
    def item(r, split, i):
        return dict(id=f"countdown3/{split}/{i}", domain="countdown3", messages=r["prompt"],
                    gt=dict(nums=r["nums"], target=r["target"]))

    test = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "test", split="test").shuffle(seed=SEED)
    seen = {(tuple(sorted(r["nums"])), r["target"]) for r in test}
    test = [r for r in test if len(r["nums"]) == 3]
    train = load_dataset("HuggingFaceTB/Countdown-Task-GOLD", "all", split="train").shuffle(seed=SEED)
    pool = [r for r in train.select(range(6 * POOL))
            if len(r["nums"]) == 3 and (tuple(sorted(r["nums"])), r["target"]) not in seen][:POOL]
    assert len(pool) == POOL and len(test) >= SEL + TEST
    write("countdown3", "pool", [item(r, "pool", i) for i, r in enumerate(pool)])
    write("countdown3", "selection", [item(test[i], "selection", i) for i in range(SEL)])
    write("countdown3", "test", [item(test[i], "test", i - SEL) for i in range(SEL, SEL + TEST)])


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


def math():
    """MATH (Hendrycks) levels 3-5. Pool and selection from train, test from test."""
    from datasets import concatenate_datasets

    from tasks import MATH_SUFFIX, last_boxed

    def split(name):
        ds = concatenate_datasets([load_dataset("EleutherAI/hendrycks_math", c, split=name) for c in MATH_SUBJECTS])
        ds = ds.filter(lambda r: r["level"] in MATH_LEVELS and last_boxed(r["solution"]) is not None)
        return ds.shuffle(seed=SEED)

    def item(r, split_name, i):
        return dict(id=f"math/{split_name}/{i}", domain="math", level=r["level"], subject=r["type"],
                    messages=[{"role": "system", "content": SYS},
                              {"role": "user", "content": r["problem"] + MATH_SUFFIX}],
                    gt=dict(answer=last_boxed(r["solution"])))

    train, test = split("train"), split("test")
    write("math", "pool", [item(train[i], "pool", i) for i in range(POOL)])
    write("math", "selection", [item(train[i], "selection", i - POOL) for i in range(POOL, POOL + SEL)])
    write("math", "test", [item(test[i], "test", i) for i in range(TEST)])


def kodcode():
    """KodCode-V1 medium+hard, single-function, pytest tests without fixtures. Every split keeps only
    items whose reference solution passes in our sandbox, so the tests are known to be satisfiable."""
    import re
    from concurrent.futures import ProcessPoolExecutor

    from tasks import run_code

    kc = load_dataset("KodCode/KodCode-V1", split="train")
    keep = kc.filter(lambda r: r["style"] == "instruct" and len(r["test_info"]) == 1
                     and r["gpt_difficulty"] in ("medium", "hard")
                     and (r["benchmark_similarity"] or 0) < 0.8 and not r["filter_reason"]
                     and not re.search(r"@pytest\.(fixture|mark)|def test_\w+\(\s*\w", r["test"]), num_proc=16)
    cand = keep.shuffle(seed=SEED).select(range(int(1.3 * (POOL + SEL + TEST))))
    gts = [dict(entry=r["test_info"][0]["function_name"], tests=r["test"], kind="pytest") for r in cand]
    with ProcessPoolExecutor(48) as ex:
        ok = list(ex.map(_ref_passes, [(r["solution"], g) for r, g in zip(cand, gts)], chunksize=8))
    valid = [(r, g) for r, g, o in zip(cand, gts, ok) if o]
    print(f"kodcode: {len(kc)} -> {len(keep)} after filters; reference passes {sum(ok)}/{len(cand)} sampled")

    def item(rg, split_name, i):
        r, g = rg
        msg = f"{r['question']}\nImplement it as `{r['test_info'][0]['function_declaration'].strip()}`{CODE_SUFFIX}"
        return dict(id=f"kodcode/{split_name}/{i}", domain="kodcode", src=f"kodcode/{r['question_id']}",
                    difficulty=r["gpt_difficulty"], subset=r["subset"],
                    messages=[{"role": "system", "content": SYS}, {"role": "user", "content": msg}], gt=g)

    write("kodcode", "selection", [item(valid[i], "selection", i) for i in range(SEL)])
    write("kodcode", "test", [item(valid[i], "test", i - SEL) for i in range(SEL, SEL + TEST)])
    write("kodcode", "pool", [item(valid[i], "pool", i - SEL - TEST) for i in range(SEL + TEST, SEL + TEST + POOL)])


def _ref_passes(args):
    from tasks import run_code

    r = run_code(*args)
    return r["ok"] and bool(r["passed"]) and all(r["passed"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("domains", nargs="*", default=["countdown", "gsm8k", "mbpp", "math", "kodcode"])
    for d in ap.parse_args().domains:
        globals()[d]()
