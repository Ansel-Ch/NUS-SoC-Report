"""Figures for the pilot section of Chapter 4. Writes vector PDFs into the report's images/ folder.
Usage: python plot_pilot.py [--out ~/NUS-SoC-Report/images]
"""

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RUNS = os.path.join(os.environ["FYP"], "runs")

# Fixed entity -> colour (validated categorical slots 1-6, light mode); never reassigned by rank.
PROVIDERS = {  # tag: (label, colour, marker)
    "qwen3b": ("Qwen2.5-3B", "#2a78d6", "o"),
    "phi4mini": ("Phi-4-mini", "#eb6834", "s"),
    "qwen7b": ("Qwen2.5-7B", "#1baf7a", "^"),
    "coder7b": ("Qwen2.5-Coder-7B", "#eda100", "D"),
    "phi4": ("Phi-4", "#e87ba4", "v"),
    "phi4_degraded": ("Phi-4, degraded", "#008300", "X"),
}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
DOMAINS = {"countdown3": "Countdown", "math": "MATH", "kodcode": "Code"}

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4,
})


def log(run):
    return [json.loads(line) for line in open(f"{RUNS}/{run}/log.jsonl")]


def domain_curve(run, dom):
    """(rounds on dom so far, budget spent on dom so far, accuracy on dom) at every evaluation."""
    n = cost = 0
    pts = []
    for x in log(run):
        if x["kind"] == "round" and x["arm"].endswith(":" + dom):
            n += 1
            cost += x["charge"]
        if x["kind"] == "eval" and x["tag"] in ("start", "block"):
            pts.append((n, cost, x["acc"][dom]))
    # keep one point per distinct x (the evaluation right after rounds on this domain)
    out = [pts[0]]
    for p in pts[1:]:
        if p[0] != out[-1][0]:
            out.append(p)
    return out


def fig_countdown(out):
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.7), sharey=True)
    for tag in ("qwen3b", "phi4mini", "qwen7b", "coder7b", "phi4"):
        name, col, mk = PROVIDERS[tag]
        pts = domain_curve(f"static_{tag}_s0", "countdown3")
        for ax, k in ((axes[0], 0), (axes[1], 1)):
            xs, ys = [p[k] for p in pts], [p[2] for p in pts]
            ax.plot(xs, ys, color=col, marker=mk, markeredgecolor="white", markeredgewidth=0.6, label=name)
    ctrl = domain_curve("ctrl_corr_s0", "countdown3")
    axes[0].plot([p[0] for p in ctrl], [p[2] for p in ctrl], color=INK2, linestyle="--", linewidth=1.3,
                 label="Correctness reward, no provider")
    axes[0].set_xlabel("Rounds on Countdown")
    axes[1].set_xlabel("Budget spent on Countdown (price units)")
    axes[0].set_ylabel("Countdown accuracy (greedy)")
    axes[0].set_ylim(0, 0.85)
    for ax in axes:
        ax.set_xlim(left=0)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    fig.savefig(f"{out}/pilot_countdown_learning.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_headroom(out):
    L = log("headroom_s0")
    evals = [x for x in L if x["kind"] == "eval" and x["tag"] in ("start", "block")]
    blocks = [x for x in L if x["kind"] == "block"]
    fig, (ax, strip) = plt.subplots(2, 1, figsize=(6.3, 3.4), sharex=True,
                                    gridspec_kw=dict(height_ratios=[3, 1.1], hspace=0.08))
    styles = {"countdown3": "-", "math": "--", "kodcode": ":"}
    for d, lbl in DOMAINS.items():
        xs, ys = [e["t"] for e in evals], [e["acc"][d] for e in evals]
        ax.plot(xs, ys, color=INK, linestyle=styles[d], linewidth=1.4, label=lbl)
    ax.axhline(0.266, color=INK2, linewidth=0.8, linestyle=(0, (1, 2)))
    ax.annotate("predicted switch point for Countdown, 0.27", (402, 0.266), xytext=(-2, -9),
                textcoords="offset points", ha="right", fontsize=7.5, color=INK2)
    ax.set_ylabel("Accuracy (greedy)")
    ax.set_ylim(0.1, 0.65)
    ax.legend(loc="upper left", ncol=3, fontsize=8)
    rows = {"countdown3": 2, "math": 1, "kodcode": 0}
    start = 0
    for b in blocks:
        k, d = b["arm"].split(":")
        name, col, _ = PROVIDERS[k]
        strip.barh(rows[d], b["t"] - start, left=start, height=0.7, color=col, edgecolor="white", linewidth=1.0)
        start = b["t"]
    strip.set_yticks([0, 1, 2], ["Code", "MATH", "Countdown"])
    strip.grid(False)
    strip.set_xlabel("Round")
    strip.set_xlim(0, 410)
    used = sorted({b["arm"].split(":")[0] for b in blocks}, key=list(PROVIDERS).index)
    strip.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=PROVIDERS[k][1]) for k in used],
                 labels=[PROVIDERS[k][0] for k in used], loc="upper center", ncol=len(used), fontsize=8,
                 bbox_to_anchor=(0.5, -0.55))
    fig.savefig(f"{out}/pilot_headroom_timeline.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.expanduser("~/NUS-SoC-Report/images"))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fig_countdown(a.out)
    fig_headroom(a.out)
    print("wrote", sorted(f for f in os.listdir(a.out) if f.startswith("pilot_")))
