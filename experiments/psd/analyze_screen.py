"""Analyse the provider screen: H1 preview, reward-design statistics, and degraded-copy simulation.

Rewards compared, for each student sample with canonical answer s on prompt x:
  corr      1[s is correct]                                   (ground truth; the provider-free control)
  maj_k     1[s == majority answer of provider k's m samples] (binary agreement)
  soft_k    (1/m) * #{provider k samples with answer == s}    (vote share; unbiased estimate of P_k(s|x))

Statistics per (reward, domain):
  informative  fraction of prompts whose G student samples do not all get the same reward
               (GRPO advantage is zero otherwise)
  q            E[r | student sample correct]
  eps          E[r | student sample wrong]          (rewarding a wrong answer)
  gap          q - eps: expected reward gap between correct and wrong samples; scales the useful
               part of the policy gradient
Usage: python analyze_screen.py [--prices tag=price ...]
"""

import argparse
import json
import os
import random
from collections import Counter

from tasks import DOMAINS

SCREEN = os.path.join(os.environ["FYP"], "screen")
PRICES = {}  # filled by measured_prices()
PROVIDERS = ["qwen32b_awq", "phi4", "qwen14b", "coder7b", "qwen7b", "granite8b", "math7b", "qwen3b", "phi4mini"]
PRICE_DOMAINS = ("countdown", "math", "kodcode")


def measured_prices(ref="qwen7b"):
    """Per-query price = GPU-seconds per response on one L40, from the @hard pass:
    mean response length over the hard domains / generation throughput, relative to `ref`."""
    def secs(t):
        s = json.load(open(f"{SCREEN}/{t}@hard.json"))
        return sum(s["domains"][d]["mean_len"] for d in PRICE_DOMAINS) / len(PRICE_DOMAINS) / s["gen_tok_per_s"]
    base = secs(ref)
    return {t: round(secs(t) / base, 2) for t in PROVIDERS if os.path.exists(f"{SCREEN}/{t}@hard.json")}


def key(a):
    return tuple(tuple(x) if isinstance(x, list) else x for x in a) if isinstance(a, list) else a


def load(tag):
    """Records of the base pass, overridden by the @hard pass for prompts in both (longer max_tokens)."""
    recs = {}
    for path in (f"{SCREEN}/{tag}.jsonl", f"{SCREEN}/{tag}@hard.jsonl"):
        if not os.path.exists(path):
            continue
        for line in open(path):
            r = json.loads(line)
            if "answers" not in r:  # not scored yet
                continue
            r["answers"] = [key(a) for a in r["answers"]]
            r["majority"] = key(r["majority"])
            recs[r["id"]] = r
    return recs or None


def load_summary(tag):
    out = None
    for path in (f"{SCREEN}/{tag}.json", f"{SCREEN}/{tag}@hard.json"):
        if os.path.exists(path):
            s = json.load(open(path))
            if out is None:
                out = s
            else:
                out["domains"].update(s["domains"])
                out["max_tokens_hard"] = s["max_tokens"]
    return out


def majority(answers):
    valid = [a for a in answers if a is not None]
    return Counter(valid).most_common(1)[0][0] if valid else None


def reward_stats(student, provider_answers, kind):
    """provider_answers: {id: [answers]} or None for the correctness reward."""
    out = {}
    for d in DOMAINS:
        ids = [i for i, r in student.items() if r["domain"] == d and (provider_answers is None or i in provider_answers)]
        inf, rc, rw = 0, [], []
        for i in ids:
            s = student[i]
            if provider_answers is None:
                rs = [float(c) for c in s["correct"]]
            else:
                pa = provider_answers[i]
                if kind == "maj":
                    m = majority(pa)
                    rs = [float(a is not None and a == m) for a in s["answers"]]
                elif kind == "soft":
                    rs = [sum(a is not None and a == p for p in pa) / len(pa) for a in s["answers"]]
                else:  # "norm": vote share relative to the provider's modal answer
                    top = max(Counter(x for x in pa if x is not None).values(), default=0)
                    rs = [sum(a is not None and a == p for p in pa) / top if top else 0.0 for a in s["answers"]]
            inf += len(set(rs)) > 1
            for r, c in zip(rs, s["correct"]):
                (rc if c else rw).append(r)
        if not ids:
            out[d] = dict(informative=float("nan"), q=float("nan"), eps=float("nan"), gap=float("nan"),
                          n_correct=0, n_wrong=0)
            continue
        q = sum(rc) / len(rc) if rc else float("nan")
        e = sum(rw) / len(rw) if rw else float("nan")
        out[d] = dict(informative=inf / len(ids), q=q, eps=e, gap=q - e, n_correct=len(rc), n_wrong=len(rw))
    return out


def corrupt(recs, p, mode, seed=0):
    """Degraded copy. 'response': each answer independently replaced by a fresh wrong value w.p. p.
    'prompt': w.p. p, all m answers of a prompt replaced by the same wrong value (systematic error)."""
    rng = random.Random(seed)
    out = {}
    for i, r in recs.items():
        a = list(r["answers"])
        if mode == "response":
            a = [("CORRUPT", rng.random()) if rng.random() < p else x for x in a]
        elif rng.random() < p:
            bad = ("CORRUPT", rng.random())
            a = [bad] * len(a)
        out[i] = a
    return out


def maj_acc_of(recs, answers):
    acc = {}
    for d in DOMAINS:
        ids = [i for i, r in recs.items() if r["domain"] == d]
        if not ids:
            acc[d] = float("nan")
            continue
        ok = 0
        for i in ids:
            m = majority(answers[i])
            ok += m is not None and any(c for a, c in zip(recs[i]["answers"], recs[i]["correct"]) if a == m)
        acc[d] = ok / len(ids)
    return acc


def fmt(x):
    return f"{x:.2f}" if x == x else "  - "


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--degrade", default="phi4")
    ap.add_argument("--p", type=float, nargs="+", default=[0.3, 0.5])
    args = ap.parse_args()

    PRICES.update(measured_prices())
    tags = [t for t in PROVIDERS if load(t) and t in PRICES]
    student = load("student")
    providers = {t: load(t) for t in tags}
    summ = {t: load_summary(t) for t in tags + (["student"] if student else [])}
    global DOMAINS
    DOMAINS = [d for d in DOMAINS if student and any(r["domain"] == d for r in student.values())]

    print("## 1. Screen accuracy (selection set, first 200 prompts per domain)\n")
    print("| model | price | " + " | ".join(f"{d} acc / maj@m / no-ans / len" for d in DOMAINS) + " | tok/s |")
    print("|---|---|" + "---|" * len(DOMAINS) + "---|")
    for t, s in summ.items():
        cells = [f"{v['acc']:.2f} / {v['maj_acc']:.2f} / {v['no_answer']:.2f} / {v['mean_len']}"
                 if "acc" in v else "-" for v in (s["domains"].get(d, {}) for d in DOMAINS)]
        print(f"| {t} (n={s['n']}) | {PRICES.get(t, '-')} | " + " | ".join(cells) + f" | {s['gen_tok_per_s']} |")

    if not student:
        return
    print("\n## 2. Reward statistics on the student's own samples (G=%d)\n" % summ["student"]["n"])
    print("informative = share of prompts with non-constant reward across the group; "
          "gap = E[r|correct] - E[r|wrong]\n")
    print("| reward | " + " | ".join(f"{d} inf / q / eps / gap" for d in DOMAINS) + " |")
    print("|---|" + "---|" * len(DOMAINS))
    rows = [("corr (ground truth)", reward_stats(student, None, None))]
    for t, recs in providers.items():
        pa = {i: r["answers"] for i, r in recs.items()}
        rows.append((f"maj_{t}", reward_stats(student, pa, "maj")))
        rows.append((f"soft_{t}", reward_stats(student, pa, "soft")))
        rows.append((f"norm_{t}", reward_stats(student, pa, "norm")))
    if args.degrade in providers:
        base = providers[args.degrade]
        for p in args.p:
            for mode in ("response", "prompt"):
                pa = corrupt(base, p, mode)
                tag = f"{args.degrade}-degr p={p} {mode}"
                rows.append((f"maj_{tag}", reward_stats(student, pa, "maj")))
                rows.append((f"soft_{tag}", reward_stats(student, pa, "soft")))
    for name, st in rows:
        print(f"| {name} | " + " | ".join(
            f"{fmt(st[d]['informative'])} / {fmt(st[d]['q'])} / {fmt(st[d]['eps'])} / {fmt(st[d]['gap'])}"
            for d in DOMAINS) + " |")

    print("\n## 3. Signal per unit price: informative x gap / price (soft reward)\n")
    print("| provider | " + " | ".join(DOMAINS) + " |")
    print("|---|" + "---|" * len(DOMAINS))
    for t, recs in providers.items():
        st = reward_stats(student, {i: r["answers"] for i, r in recs.items()}, "soft")
        print(f"| {t} | " + " | ".join(fmt(st[d]['informative'] * st[d]['gap'] / PRICES[t]) for d in DOMAINS) + " |")

    if args.degrade in providers:
        print(f"\n## 4. Majority-vote accuracy of degraded copies of {args.degrade}\n")
        base = providers[args.degrade]
        print("| variant | " + " | ".join(DOMAINS) + " |")
        print("|---|" + "---|" * len(DOMAINS))
        print(f"| parent | " + " | ".join(fmt(v) for v in maj_acc_of(base, {i: r['answers'] for i, r in base.items()}).values()) + " |")
        for p in args.p:
            for mode in ("response", "prompt"):
                acc = maj_acc_of(base, corrupt(base, p, mode))
                print(f"| p={p} {mode} | " + " | ".join(fmt(v) for v in acc.values()) + " |")

    switch_points(providers, summ)
    shared_errors(student, providers)
    consensus_quality(providers)
    prequery_filter(student, providers)

    print("\n## 5. Student pass-rate distribution (share of prompts by # correct out of G)\n")
    for d in DOMAINS:
        ks = Counter(sum(r["correct"]) for r in student.values() if r["domain"] == d)
        n = sum(ks.values())
        if n:
            print(f"{d:10s} " + " ".join(f"{k}:{ks.get(k, 0) / n:.2f}" for k in range(summ['student']['n'] + 1)))


def switch_points(providers, summ):
    """Ceiling model: under an agreement reward the student's fixed point on a prompt is the provider's
    modal answer, so its accuracy ceiling is roughly the provider's majority-vote accuracy M_k. If
    learning per unit budget is proportional to headroom, rate_k(a) = (M_k - a) / c_k. A pricier,
    better provider e overtakes a cheaper one c once (M_e - a)/c_e > (M_c - a)/c_c, i.e. once
    a > a* = (c_e M_c - c_c M_e) / (c_e - c_c)."""
    print("\n## 6. Switch points under the ceiling model (student accuracy a* above which the pricier provider is better)\n")
    print("| domain | student acc now | cheap -> pricey | M_cheap | M_pricey | a* |")
    print("|---|---|---|---|---|---|")
    stud = summ.get("student")
    for d in DOMAINS:
        ms = {t: summ[t]["domains"].get(d, {}).get("maj_acc") for t in providers}
        ms = {t: m for t, m in ms.items() if m is not None}
        for c in ms:
            for e in ms:
                if PRICES[e] > PRICES[c] and ms[e] > ms[c]:
                    a = (PRICES[e] * ms[c] - PRICES[c] * ms[e]) / (PRICES[e] - PRICES[c])
                    print(f"| {d} | {stud['domains'][d]['acc']:.2f} | {c} -> {e} | {ms[c]:.2f} | {ms[e]:.2f} | {a:.2f} |")


def shared_errors(student, providers):
    """On prompts where provider k's majority answer is wrong: share of the student's wrong (but
    answered) samples that equal it. High values mean the student and provider make the same mistakes,
    so an agreement reward reinforces them."""
    print("\n## 7. Shared errors: P(student wrong answer == provider's wrong majority)\n")
    print("| provider | " + " | ".join(DOMAINS) + " |")
    print("|---|" + "---|" * len(DOMAINS))
    for t, recs in providers.items():
        cells = []
        for d in DOMAINS:
            hit = tot = 0
            for i, r in recs.items():
                if r["domain"] != d or i not in student or r["majority"] is None or r["majority_correct"]:
                    continue
                for a, c in zip(student[i]["answers"], student[i]["correct"]):
                    if a is not None and not c:
                        tot += 1
                        hit += a == r["majority"]
            cells.append(f"{hit / tot:.3f} (n={tot})" if tot else "-")
        print(f"| {t} | " + " | ".join(cells) + " |")


def consensus_quality(providers):
    """Label-free quality estimate: how often provider k's majority equals the plurality of the other
    providers' majorities (leave-one-out). Compared with its true majority-vote accuracy."""
    print("\n## 8. Label-free provider quality: leave-one-out consensus agreement vs true maj accuracy\n")
    print("| provider | " + " | ".join(f"{d} consensus / true" for d in DOMAINS) + " |")
    print("|---|" + "---|" * len(DOMAINS))
    for t, recs in providers.items():
        cells = []
        for d in DOMAINS:
            agree = n = ok = 0
            for i, r in recs.items():
                if r["domain"] != d:
                    continue
                others = [providers[o][i]["majority"] for o in providers if o != t and i in providers[o]
                          and providers[o][i]["majority"] is not None]
                if not others:
                    continue
                n += 1
                agree += r["majority"] is not None and r["majority"] == Counter(others).most_common(1)[0][0]
                ok += r["majority_correct"]
            cells.append(f"{agree / n:.2f} / {ok / n:.2f}" if n else "-")
        print(f"| {t} | " + " | ".join(cells) + " |")


def prequery_filter(student, providers):
    """A group whose G canonical answers are all identical (including all-None) gets a constant
    reward under ANY agreement reward, so it can be skipped before paying for the provider.
    Reports the share of prompts skipped and, per provider, the share of its informative groups kept."""
    print("\n## 9. Pre-query filter: skip prompts whose student answers are all identical\n")
    print("| domain | skipped (budget saved) | informative groups kept, min over providers (soft) |")
    print("|---|---|---|")
    for d in DOMAINS:
        ids = [i for i, r in student.items() if r["domain"] == d]
        if not ids:
            continue
        skip = {i for i in ids if len(set(student[i]["answers"])) == 1}
        kept = []
        for t, recs in providers.items():
            inf = [i for i in ids if i in recs and len({sum(a is not None and a == p for p in recs[i]["answers"])
                                                        for a in student[i]["answers"]}) > 1]
            if inf:
                kept.append(sum(i not in skip for i in inf) / len(inf))
        print(f"| {d} | {len(skip) / len(ids):.2f} | {min(kept):.2f} |" if kept else f"| {d} | {len(skip) / len(ids):.2f} | - |")


if __name__ == "__main__":
    main()
