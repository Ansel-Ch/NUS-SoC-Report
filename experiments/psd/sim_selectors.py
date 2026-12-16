"""Cheap simulation of the selectors in an environment calibrated to the pilot (Chapter 4, Section
Pilot Run). It is a sanity check of selector logic, not evidence for the hypotheses.

Environment: per round on arm (k, d), domain accuracy moves by r_(k,d) * (C_d - acc_d) + noise-free
drift; each block evaluation adds Gaussian measurement noise. Rates on Countdown come from the
single-provider pilot runs (accuracy after 60 Countdown rounds); MATH and code are nearly flat, as
in the pilot. Prices, ceilings, budget, batch, block length and round cap are the real ones.
Usage: python sim_selectors.py [--sims 50]
"""

import argparse
import random
import statistics as st

from arm_selectors import SELECTORS
from providers import PRICES

CEIL = {  # selection-set majority-vote accuracy (Table imp:tab:pool)
    "phi4": (0.874, 0.804, 0.686),
    "qwen7b": (0.810, 0.750, 0.580),
    "coder7b": (0.620, 0.678, 0.612),
    "qwen3b": (0.538, 0.690, 0.462),
    "phi4mini": (0.616, 0.618, 0.558),
    "phi4_degraded": (0.614, 0.532, 0.492),
}
DOMS = ("countdown3", "math", "kodcode")
START = {"countdown3": 0.20, "math": 0.45, "kodcode": 0.42}
CAP = {"countdown3": 0.80, "math": 0.55, "kodcode": 0.50}
# per-round rate towards CAP; Countdown from the pilot, MATH and code nearly zero
RATE = {
    "countdown3": dict(
        qwen3b=0.0072, phi4mini=0.0097, qwen7b=0.0062, coder7b=0.0008, phi4=0.0105, phi4_degraded=0.0070
    ),
    "math": {k: 0.0002 for k in PRICES},
    "kodcode": {k: 0.0003 for k in PRICES},
}


def run(selector, seed, noise=0.03, B=2400, b=8, L=10, T=400):
    rng = random.Random(seed)
    arms = [(k, d) for k in PRICES for d in DOMS]
    kw = dict(seed=seed)
    if selector.startswith("headroom"):
        kw["ceilings"] = {(k, d): CEIL[k][DOMS.index(d)] for k, d in arms}
    sel = SELECTORS[selector](arms, PRICES, **kw)
    true = dict(START)
    meas = lambda: {d: min(max(true[d] + rng.gauss(0, noise), 0), 1) for d in DOMS}  # noqa: E731
    acc, spent, t, spend_by, rounds_cd = meas(), 0.0, 0, {}, 0
    while t < T:
        aff = [a for a in arms if spent + b * PRICES[a[0]] <= B]
        arm = sel.choose(aff, acc)
        if arm is None:
            break
        before, cost, n = acc, 0.0, 0
        for _ in range(L):
            if t >= T or spent + b * PRICES[arm[0]] > B:
                break
            k, d = arm
            true[d] += RATE[d][k] * (CAP[d] - true[d])
            c = b * PRICES[k]
            spent += c
            cost += c
            t += 1
            n += 1
            rounds_cd += d == "countdown3"
            spend_by[arm] = spend_by.get(arm, 0) + c
        acc = meas()
        sel.update(arm, before, acc, cost, rounds=n)
    util = sum(true.values()) / 3
    cd_share = sum(v for (k, d), v in spend_by.items() if d == "countdown3") / max(spent, 1)
    deg_share = sum(v for (k, d), v in spend_by.items() if k == "phi4_degraded") / max(spent, 1)
    return util, true["countdown3"], cd_share, deg_share, t, spent, rounds_cd / max(t, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=50)
    ap.add_argument("--free", action="store_true", help="budget-free setting: T rounds, blocks of L")
    ap.add_argument("--T", type=int, default=1500)
    ap.add_argument("--L", type=int, default=100)
    ap.add_argument("--providers", nargs="+")
    a = ap.parse_args()
    if a.free:
        if a.providers:
            for k in list(PRICES):
                if k not in a.providers:
                    del PRICES[k]
        print(f"budget-free, T={a.T}, block={a.L}, providers={list(PRICES)}")
        for s in ("uniform", "efficiency"):
            res = [run(s, i, noise=0.02, B=float("inf"), L=a.L, T=a.T) for i in range(a.sims)]
            m = lambda j: st.mean(r[j] for r in res)  # noqa: E731
            print(
                f"{s:12s} utility {m(0):.3f} (sd {st.stdev(r[0] for r in res):.3f})  countdown {m(1):.3f}  "
                f"rounds on Countdown {m(6):.0%}"
            )
        raise SystemExit
    print(
        f"{'selector':18s} {'utility':>8s} {'countdown':>9s} {'budget on Countdown':>20s} {'on degraded':>12s} {'rounds':>7s}"
    )
    for s in ("uniform", "headroom", "headroom_learned", "dts", "dts_cost"):
        res = [run(s, i) for i in range(a.sims)]
        m = lambda j: st.mean(r[j] for r in res)  # noqa: E731
        sd = st.stdev(r[0] for r in res)
        print(f"{s:18s} {m(0):8.3f} {m(1):9.3f} {m(2):20.0%} {m(3):12.0%} {m(4):7.0f}   (utility sd {sd:.3f})")
    for k in ("qwen3b", "phi4mini", "qwen7b"):
        res = []
        for i in range(a.sims):
            rng = random.Random(i)
            arms = [(k, d) for d in DOMS]
            true = dict(START)
            t = spent = 0
            while t < 400:
                d = DOMS[(t // 10) % 3]
                if spent + 8 * PRICES[k] > 2400:
                    break
                true[d] += RATE[d][k] * (CAP[d] - true[d])
                spent += 8 * PRICES[k]
                t += 1
            res.append(sum(true.values()) / 3)
        print(f"static {k:11s} {st.mean(res):8.3f}")
