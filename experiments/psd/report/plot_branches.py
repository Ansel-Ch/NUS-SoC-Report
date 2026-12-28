"""Marginal value per provider across checkpoints (H1/H2), from the 216 branch runs.
Writes images/ca_marginal_value.pdf. Usage: python plot_branches.py [--out ~/NUS-SoC-Report/images]
"""

import argparse
import glob
import json
import math
import os
import re
import statistics as st

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_pilot import DOMAINS, INK2, PROVIDERS  # noqa: E402  (same colours and style as the pilot figures)

RUNS = os.path.join(os.environ["FYP"], "runs")
CKPTS = ["c00", "c25", "c50", "c75"]


def ckpt_acc(seed, c):
    f = f"{RUNS}/base_student/summary.json" if c == "c00" else f"{RUNS}/ckpteval_s{seed}_{c}/summary.json"
    return json.load(open(f))["acc"]


def marginal_values():
    """(checkpoint, provider, domain) -> per-seed marginal value, in utility per 1,000 price units."""
    v = {}
    for f in glob.glob(f"{RUNS}/br_s*_c*_*/summary.json"):
        s, c, p, d = re.match(r".*/br_s(\d)_(c\d\d)_(.+)_(countdown3|math|kodcode)/summary.json", f).groups()
        S, b = json.load(open(f)), ckpt_acc(int(s), c)
        gain = sum(S["final_acc"].values()) / 3 - sum(b.values()) / 3
        v.setdefault((c, p, d), []).append(1000 * gain / S["spent"])
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/NUS-SoC-Report/images"))
    a = ap.parse_args()
    v = marginal_values()
    assert len(v) == 72 and all(len(x) == 3 for x in v.values()), "expected 72 cells x 3 seeds"
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    xs = [0, 25, 50, 75]
    for ax, (dom, title) in zip(axes, DOMAINS.items()):
        for i, (p, (label, col, mk)) in enumerate(PROVIDERS.items()):
            off = (i - 2.5) * 1.6
            m = [st.mean(v[(c, p, dom)]) for c in CKPTS]
            se = [st.stdev(v[(c, p, dom)]) / math.sqrt(3) for c in CKPTS]
            ax.errorbar([x + off for x in xs], m, yerr=se, color=col, marker=mk, markersize=4,
                        markeredgecolor="white", markeredgewidth=0.5, linewidth=1.0, elinewidth=0.8,
                        capsize=0, label=label)
        ax.axhline(0, color=INK2, linewidth=0.8)
        ax.set_title(title, fontsize=9)
        ax.set_xticks(xs)
        ax.set_xlabel("checkpoint (% of uniform run)")
    axes[0].set_ylabel("utility gain per 1,000 units")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    out = os.path.join(a.out, "ca_marginal_value.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
