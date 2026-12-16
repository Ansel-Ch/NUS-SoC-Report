"""Score (or re-score) saved screen completions with the current checkers. No generation.
Fills answers / correct / majority per record and accuracy fields in the summary.
Usage: python rescore.py student qwen7b ...
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from tasks import evaluate_pair, load, majority

SCREEN = os.path.join(os.environ["FYP"], "screen")


def main():
    for tag in sys.argv[1:]:
        recs = [json.loads(l) for l in open(f"{SCREEN}/{tag}.jsonl")]
        domains = sorted({r["domain"] for r in recs})
        items = {it["id"]: it for d in domains for it in load(d, "selection")}
        jobs = [(items[r["id"]], t) for r in recs for t in r["texts"]]
        with ProcessPoolExecutor(48) as ex:
            scored = list(ex.map(evaluate_pair, jobs, chunksize=4))
        k = 0
        for r in recs:
            s = scored[k:k + len(r["texts"])]
            k += len(r["texts"])
            r["answers"] = [a for a, _ in s]
            r["correct"] = [bool(c) for _, c in s]
            r["majority"], r["majority_share"] = majority(r["answers"])
            r["majority_correct"] = bool(r["majority"] is not None and any(c for a, c in s if a == r["majority"]))
        with open(f"{SCREEN}/{tag}.jsonl", "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        summ = json.load(open(f"{SCREEN}/{tag}.json"))
        for d in domains:
            rs = [r for r in recs if r["domain"] == d]
            flat = [x for r in rs for x in r["correct"]]
            ans = [x for r in rs for x in r["answers"]]
            summ["domains"].setdefault(d, {}).update(
                acc=round(sum(flat) / len(flat), 3),
                maj_acc=round(sum(r["majority_correct"] for r in rs) / len(rs), 3),
                pass_any=round(sum(any(r["correct"]) for r in rs) / len(rs), 3),
                no_answer=round(sum(a is None for a in ans) / len(ans), 3))
        json.dump(summ, open(f"{SCREEN}/{tag}.json", "w"), indent=1)
        print(tag, {d: (v.get("acc"), v.get("no_answer")) for d, v in summ["domains"].items()}, flush=True)


if __name__ == "__main__":
    main()
