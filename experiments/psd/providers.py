"""Providers as black boxes: cached text responses, a fixed per-query price, and the reward the
student's rollouts receive from them.

Prices are measured GPU-seconds per response on one L40 (hard-task screen), relative to Qwen-7B,
fixed before any training run (STEP5_DECISIONS.md, final pool).
"""

import json
import os
from collections import Counter

CACHE = os.path.join(os.environ.get("FYP", os.path.expanduser("~/fyp")), "cache")

PRICES = dict(phi4=2.92, qwen7b=1.00, coder7b=0.98, qwen3b=0.50, phi4mini=0.84, phi4_degraded=2.92)
POOL = tuple(PRICES)
DOMAINS = ("countdown3", "math", "kodcode")


def key(a):
    """Canonical answers come back from JSON with tuples turned into lists; make them hashable."""
    if isinstance(a, list):
        return tuple(key(x) for x in a)
    return a


class Provider:
    """Cached responses of one provider. Only canonical answers are exposed for the pool split;
    `selection_majority_accuracy` uses the labelled selection split (allowed: it has ground truth)."""

    def __init__(self, tag, domains=DOMAINS):
        self.tag, self.price = tag, PRICES[tag]
        self.answers, self.texts, self._sel = {}, {}, {}
        for d in domains:
            for split in ("pool", "selection"):
                path = f"{CACHE}/{tag}/{d}.{split}.jsonl"
                if not os.path.exists(path):
                    continue
                for line in open(path):
                    r = json.loads(line)
                    self.answers[r["id"]] = [key(a) for a in r["answers"]]
                    if split == "pool":
                        self.texts[r["id"]] = r["texts"]
                    else:
                        self._sel[r["id"]] = r["correct"]

    def has(self, domain):
        return any(i.startswith(f"{domain}/pool/") for i in self.answers)

    def selection_majority_accuracy(self, domain):
        """M_k,d: accuracy of the provider's modal answer on the selection split."""
        ids = [i for i in self._sel if i.startswith(f"{domain}/")]
        ok = 0
        for i in ids:
            ans, cor = self.answers[i], self._sel[i]
            valid = [a for a in ans if a is not None]
            if valid:
                m = Counter(valid).most_common(1)[0][0]
                ok += any(c for a, c in zip(ans, cor) if a == m)
        return ok / len(ids) if ids else float("nan")


def norm_reward(student_answers, provider_answers):
    """D1: vote share of the student's answer among the provider's m answers, relative to the
    provider's modal answer. 1 for matching the mode, partial credit for minority answers, 0 for
    no answer or no match."""
    counts = Counter(a for a in provider_answers if a is not None)
    top = max(counts.values(), default=0)
    if not top:
        return [0.0] * len(student_answers)
    return [counts.get(a, 0) / top if a is not None else 0.0 for a in student_answers]


def majority_reward(student_answers, provider_answers):
    counts = Counter(a for a in provider_answers if a is not None)
    if not counts:
        return [0.0] * len(student_answers)
    mode = counts.most_common(1)[0][0]
    return [float(a is not None and a == mode) for a in student_answers]


REWARDS = dict(norm=norm_reward, maj=majority_reward)
