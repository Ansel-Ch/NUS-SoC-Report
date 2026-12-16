"""Degraded copy of a cached provider (D2): per-prompt corruption.

With probability p (seeded per prompt id), all m responses to a prompt are replaced by the same
corrupted response: the parent's response carrying its modal answer, with that final answer changed.
No ground truth is used; the wrong answer is a deterministic perturbation of the parent's own answer.
  countdown: the <answer> equation is replaced by a different equation over the same numbers
             whose value differs from the parent's
  math:      the last \\boxed{...} is replaced by a perturbed value (number + k, else "<expr> + k")
  code:      the entry function is wrapped so that its return values are perturbed
Writes $FYP/cache/<parent>_degraded/ with the parent's file layout (texts only; run score_cache.py
afterwards) and a manifest of which prompts were corrupted.
Usage: python degrade.py phi4 --p 0.3
"""

import argparse
import hashlib
import itertools
import json
import os
import random
import re
from collections import Counter

from tasks import cd, delatex, extract_code, last_boxed, load

CACHE = os.path.join(os.environ["FYP"], "cache")


def rng_for(pid, salt):
    return random.Random(int(hashlib.sha256(f"{salt}:{pid}".encode()).hexdigest()[:16], 16))


def wrong_countdown(text, nums, rng):
    """Replace the last <answer> equation with another equation over the same numbers whose value
    differs from the parent's (the parent's value is read from its own answer, not ground truth)."""
    eq = cd.extract_answer(delatex(text))
    try:
        parent_val = cd._eval_node(cd.ast.parse(eq, mode="eval")) if eq else None
    except Exception:
        parent_val = None
    cands = []
    for perm in itertools.permutations(nums):
        for ops in itertools.product("+-*", repeat=len(nums) - 1):
            expr = str(perm[0])
            for o, n in zip(ops, perm[1:]):
                expr = f"({expr} {o} {n})"
            v = eval(expr)
            if parent_val is None or abs(v - parent_val) > 1e-6:
                cands.append((expr, v))
    expr, v = rng.choice(cands)
    new = f"<answer> {expr} = {v} </answer>"
    i = text.rfind("<answer>")
    return text[:i] + new if i >= 0 else text + "\n" + new


def wrong_math(text, rng):
    ans = last_boxed(text)
    k = rng.choice([1, 2, 3, -1, -2])
    if ans is None:
        return text + f"\n\\boxed{{{k}}}"
    m = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*", ans)
    new = str(int(m.group(1)) + k) if m and "." not in m.group(1) else (
        str(float(m.group(1)) + k) if m else f"{ans} + {k}")
    i = text.rfind("\\boxed")
    j = i + len("\\boxed{") + len(ans) + 1  # end of the matched brace group
    return text[:i] + f"\\boxed{{{new}}}" + text[j:]


_PERTURB = '''

def _perturb(r):
    if isinstance(r, bool):
        return not r
    if isinstance(r, (int, float)):
        return r + 1
    if isinstance(r, str):
        return r + "x"
    if isinstance(r, (list, tuple)):
        return type(r)(list(r)[::-1]) if len(r) > 1 else type(r)(list(r) + [0])
    return None


_orig_{f} = {f}


def {f}(*args, **kwargs):
    return _perturb(_orig_{f}(*args, **kwargs))
'''


def wrong_code(text, entry):
    code = extract_code(text) or ""
    new = code + _PERTURB.format(f=entry)
    return f"```python\n{new}\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("parent")
    ap.add_argument("--p", type=float, default=0.3)
    args = ap.parse_args()
    src, dst = f"{CACHE}/{args.parent}", f"{CACHE}/{args.parent}_degraded"
    os.makedirs(dst, exist_ok=True)
    manifest = {}
    for name in sorted(os.listdir(src)):
        if not name.endswith(".jsonl"):
            continue
        domain, split = name[:-len(".jsonl")].split(".")
        items = {it["id"]: it for it in load(domain, split)}
        out, hit = [], 0
        for line in open(f"{src}/{name}"):
            r = json.loads(line)
            rng = rng_for(r["id"], f"degrade-p{args.p}")
            texts = r["texts"]
            if rng.random() < args.p:
                hit += 1
                # the parent's response carrying its modal (valid) answer, else its first response
                ans = [json.dumps(a) for a in r.get("answers", [None] * len(texts))]
                valid = [a for a, x in zip(ans, r.get("answers", [None] * len(texts))) if x is not None]
                base = texts[ans.index(Counter(valid).most_common(1)[0][0])] if valid else texts[0]
                gt = items[r["id"]]["gt"]
                if domain.startswith("countdown"):
                    bad = wrong_countdown(base, gt["nums"], rng)
                elif domain == "math":
                    bad = wrong_math(base, rng)
                else:
                    bad = wrong_code(base, gt["entry"])
                texts = [bad] * len(texts)
            out.append(dict(id=r["id"], texts=texts, lens=r["lens"], truncated=r["truncated"],
                            corrupted=texts is not r["texts"]))
        with open(f"{dst}/{name}", "w") as f:
            for r in out:
                f.write(json.dumps(r) + "\n")
        manifest[f"{domain}.{split}"] = dict(prompts=len(out), corrupted=hit)
        print(f"{domain}.{split}: corrupted {hit}/{len(out)}")
    json.dump(dict(parent=args.parent, p=args.p, mode="per-prompt", chunks=manifest),
              open(f"{dst}/meta.json", "w"), indent=1)


if __name__ == "__main__":
    main()
