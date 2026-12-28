"""Does sparse reward explain the flat MATH and code curves? Reads old logs only (plan, session 1).

A prompt gives the reward-only loss a signal only if its G answers are mixed: not all right, not all wrong.
`train.py` logged `informative` over the prompts it kept, so the share over all prompts is
`informative * kept / prompts`. That is correctness only under ground-truth reward (`--reward corr`); under
the agreement reward it is mixed *agreement*, so those runs are left out of the mixed share.

Accuracy in the logs is that of sampled answers. The greedy gain on the test set is printed beside it, with the
scores saved at the time (the checker fixed in session 1 changes code scores slightly, see D-007).

Usage: python report/analyze_sparsity.py [--out sparsity.json]
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from tasks import DOMAINS, FYP  # noqa: E402

RUNS = os.path.join(FYP, "runs")
GROUND_TRUTH = ("ctrl_corr_s0", "main_ctrl_s0", "main_ctrl_s1", "main_ctrl_s2")
AGREEMENT = ("free_uniform_s0", "free_eff_s0", "free_uniform_lr1e4_s0", "free_eff_lr1e4_s0")
BOOTSTRAP = 10_000


def rounds(run, domain):
    with open(f"{RUNS}/{run}/log.jsonl") as f:
        recs = [json.loads(line) for line in f]
    last = max(r["t"] for r in recs if r["kind"] == "round")
    out = []
    for r in recs:
        if r["kind"] == "round" and r["arm"].endswith(f":{domain}"):
            out.append(dict(third=min(2, 3 * (r["t"] - 1) // last), prompts=r["prompts"], accuracy=r["diag_acc"],
                            mixed=r["informative"] * r["kept"] / r["prompts"], length=r["mean_len"],
                            truncated=r["truncated"]))
    return out


def mean_interval(x, rng):
    """Mean with a 95% bootstrap interval over rounds."""
    means = rng.choice(x, (BOOTSTRAP, len(x))).mean(1)
    return [round(float(v), 4) for v in (np.mean(x), *np.percentile(means, [2.5, 97.5]))]


def summarise(runs, domain, rng):
    rows = [r for run in runs for r in rounds(run, domain)]
    metrics = ["accuracy", "length", "truncated"] + (["mixed"] if runs == GROUND_TRUTH else [])
    return {m: [mean_interval([r[m] for r in rows if r["third"] == k], rng) for k in range(3)] for m in metrics}


def greedy_gain(domain, rng):
    """Test accuracy of the three main control runs minus the base student, bootstrapped over runs and items."""
    base = correct("base_student/test.jsonl", domain)
    gain = np.array([correct(f"test_{run}/summary.jsonl", domain) - base for run in GROUND_TRUTH[1:]])
    runs, items = gain.shape
    means = [gain[rng.integers(0, runs, runs)][:, rng.integers(0, items, items)].mean() for _ in range(BOOTSTRAP)]
    return [round(float(v), 4) for v in (gain.mean(), *np.percentile(means, [2.5, 97.5]))]


def correct(path, domain):
    with open(f"{RUNS}/{path}") as f:
        recs = {r["id"]: float(r["correct"]) for r in map(json.loads, f) if r["id"].startswith(f"{domain}/")}
    return np.array([recs[i] for i in sorted(recs)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    res = {}
    for label, runs in (("ground_truth", GROUND_TRUTH), ("agreement", AGREEMENT)):
        res[label] = dict(runs=runs, **{d: summarise(runs, d, rng) for d in DOMAINS})
        print(f"\n{label}: {', '.join(runs)}\nmean [95% interval over rounds] in each third of training")
        for d in DOMAINS:
            for metric, thirds in res[label][d].items():
                print(f"  {d:11s}{metric:10s}" + "  ".join(f"{m:8.3f} [{lo:.3f}, {hi:.3f}]" for m, lo, hi in thirds))
    res["greedy_test_gain"] = {d: greedy_gain(d, rng) for d in DOMAINS}
    print("\ngreedy test accuracy, ground-truth runs minus base student:", res["greedy_test_gain"])
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
