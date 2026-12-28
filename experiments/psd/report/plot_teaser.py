"""Figure 1 of the CA report: test utility of every main condition with 95% bootstrap intervals.
Reads ca_analysis/h3.json (written by ca_analysis/h3.py). Writes images/ca_teaser.pdf.
Usage: python plot_teaser.py [--out ~/NUS-SoC-Report/images]
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from plot_pilot import GRID, INK, INK2  # noqa: E402  (same ink and grid as the other report figures)

# Validated categorical slots 1-3 (all-pairs safe); marker shape is the secondary encoding.
GROUPS = {"static": ("Single provider", "#2a78d6", "o"),
          "adaptive": ("Adaptive selector", "#eb6834", "D"),
          "ref": ("Reference", "#1baf7a", "s"), "control": ("Reference", "#1baf7a", "s")}
LABELS = {"headroomL": "Headroom, learned efficiency (ours)", "static_coder7b": "Qwen2.5-Coder-7B only", "dtscost": "Cost-aware Thompson sampling",
          "ctrl": "Correctness reward, no provider", "sft": "SFT on provider responses"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/NUS-SoC-Report/images"))
    a = ap.parse_args()
    res = json.load(open(os.path.join(os.path.dirname(__file__), "ca_analysis/h3.json")))
    rows = sorted((k for k in res if not k.startswith("_")), key=lambda k: res[k]["mean"])
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    for y, k in enumerate(rows):
        r = res[k]
        _, col, mk = GROUPS[r["group"]]
        lo, hi = r["ci"]
        ax.plot([lo, hi], [y, y], color=col, linewidth=2.0, solid_capstyle="round", zorder=2)
        ax.plot(r["mean"], y, marker=mk, color=col, markersize=7, markeredgecolor="white",
                markeredgewidth=1.0, zorder=3)
        ax.text(0.548, y, f"{r['mean']:.3f}", va="center", ha="right", fontsize=7.5, color=INK2)
    base, best = res["_base"]["mean"], res[res["_best_static"]]["mean"]
    ax.axvline(base, color=INK2, linewidth=0.8, linestyle=(0, (1, 2)), zorder=1)
    ax.text(base + 0.003, -0.75, "untrained student", fontsize=7, color=INK2, va="center")
    ax.axvline(best, color=INK2, linewidth=0.8, linestyle="--", zorder=1)
    ax.text(best - 0.003, -0.75, "best single provider", fontsize=7, color=INK2, va="center", ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABELS.get(k, res[k]["label"]) for k in rows], fontsize=8, color=INK)
    ax.set_xlabel("test utility (mean accuracy over the three domains)")
    ax.set_xlim(base - 0.01, 0.552)
    ax.set_ylim(-1.1, len(rows) - 0.5)
    ax.set_xticks([0.35, 0.40, 0.45, 0.50])
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    handles = [plt.Line2D([], [], color=c, marker=m, linewidth=2, markeredgecolor="white", label=n)
               for n, c, m in [GROUPS["static"], GROUPS["adaptive"], GROUPS["ref"]]]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.6, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(a.out, "ca_teaser.pdf")
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
