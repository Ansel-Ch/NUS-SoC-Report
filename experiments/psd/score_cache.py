"""Add canonical answers to cached provider responses. `correct` is added only on labelled splits
(selection, monitor, test); pool records get answers only, so ground truth cannot leak into training.
Usage: python score_cache.py phi4 [qwen7b ...]
"""

import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

from tasks import evaluate_pair, load

LABELLED = ("selection", "monitor", "test")


def main():
    for tag in sys.argv[1:]:
        d_out = os.path.join(os.environ["FYP"], "cache", tag)
        for name in sorted(os.listdir(d_out)):
            if not name.endswith(".jsonl"):
                continue
            domain, split = name[:-len(".jsonl")].split(".")
            path = f"{d_out}/{name}"
            recs = [json.loads(line) for line in open(path)]
            if all("answers" in r for r in recs):
                continue
            items = {it["id"]: it for it in load(domain, split)}  # by id, so --limit caches score too
            jobs = [(items[r["id"]], t) for r in recs for t in r["texts"]]
            with ProcessPoolExecutor(48) as ex:
                scored = list(ex.map(evaluate_pair, jobs, chunksize=8))
            k = 0
            for r in recs:
                s = scored[k:k + len(r["texts"])]
                k += len(r["texts"])
                r["answers"] = [a for a, _ in s]
                if split in LABELLED:
                    r["correct"] = [bool(c) for _, c in s]
            with open(path + ".tmp", "w") as f:
                for r in recs:
                    f.write(json.dumps(r) + "\n")
            os.replace(path + ".tmp", path)
            n = sum(len(r["answers"]) for r in recs)
            msg = f"{tag} {domain}.{split}: no-answer {sum(a is None for r in recs for a in r['answers']) / n:.3f}"
            if split in LABELLED:
                msg += f", acc {sum(c for r in recs for c in r['correct']) / n:.3f}"
            print(msg, flush=True)


if __name__ == "__main__":
    main()
