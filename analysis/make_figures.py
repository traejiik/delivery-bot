"""Make the presentation figures and results table from the TensorBoard logs.

Run from the DeliveryBot folder, with the mlagents conda env active:
    python analysis/make_figures.py

Reads results/<run>/DeliveryBot/events.out.* and writes:
    analysis/figures/*.png      the graphs
    analysis/results.md         the steps-to-90% tables (same numbers as the graphs)
"""
import glob
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "analysis", "figures")
THRESHOLD = 0.90
HOLD = 3          # summaries in a row at or above the threshold
SEEDS = (1, 2, 3)

# Colours: validated categorical palette (slots 1-3). Low / middle / high setting.
# The middle setting is the same runs in both sweeps (lr 3e-4, beta 5e-3), so it keeps one colour.
LOW, MID, HIGH = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

LR_SWEEP = [("1e-4", "lr1e-4", LOW), ("3e-4", "lr3e-4", MID), ("1e-3", "lr1e-3", HIGH)]
BETA_SWEEP = [("1e-3", "beta1e-3", LOW), ("5e-3", "lr3e-4", MID), ("1e-2", "beta1e-2", HIGH)]

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 200, "font.size": 12,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.edgecolor": "#bdbdbd", "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1, "axes.axisbelow": True,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "lines.linewidth": 2, "axes.titlepad": 26,
})


# ---------- reading the logs ----------
_cache = {}

def scalars(run, tag):
    """{step: value} for one TensorBoard tag of one run (all event files merged)."""
    if run not in _cache:
        data = {}
        for f in sorted(glob.glob(os.path.join(RESULTS, run, "DeliveryBot", "events.out.*"))):
            ea = EventAccumulator(f, size_guidance={"scalars": 0})
            ea.Reload()
            for t in ea.Tags()["scalars"]:
                for e in ea.Scalars(t):
                    data.setdefault(t, {})[e.step] = e.value
        if not data:
            raise SystemExit(f"No TensorBoard data for run '{run}' in {RESULTS}")
        _cache[run] = data
    return _cache[run][tag]


def steps_to_threshold(run):
    """First summary step where success >= THRESHOLD for HOLD summaries in a row (None if never)."""
    s = sorted(scalars(run, "Delivery/Success").items())
    for i in range(len(s) - HOLD + 1):
        if all(v >= THRESHOLD for _, v in s[i:i + HOLD]):
            return s[i][0]
    return None


def seed_curves(prefix, tag, max_step=None):
    """Steps and a (seeds x steps) array, keeping only steps every seed logged."""
    runs = [scalars(f"{prefix}_s{s}", tag) for s in SEEDS]
    steps = sorted(set.intersection(*(set(r) for r in runs)))
    if max_step:
        steps = [x for x in steps if x <= max_step]
    return np.array(steps), np.array([[r[x] for x in steps] for r in runs])


# ---------- figure helpers ----------
def k_fmt(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e6:g}M" if v >= 1e6 else f"{v / 1e3:g}k")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def threshold_line(ax):
    ax.axhline(THRESHOLD, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(ax.get_xlim()[1], THRESHOLD + 0.015, "90 % target", color=TEXT2, fontsize=10, ha="right", va="bottom")


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", os.path.relpath(path, ROOT))


def success_curves(sweep, param, title, name, fixed, max_step=500_000):
    """Mean success across seeds (line) with the min-max range of the seeds (band)."""
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for label, prefix, color in sweep:
        x, y = seed_curves(prefix, "Delivery/Success", max_step)
        ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, y.mean(0), color=color, label=f"{param} = {label}")
    ax.set_xlim(0, max_step)
    ax.set_ylim(0, 1.05)
    threshold_line(ax)
    k_fmt(ax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Delivery success rate")
    ax.set_title(title)
    ax.text(0, 1.02, f"Mean of 3 seeds; shaded band = range across seeds. {fixed}; all other settings identical.",
            transform=ax.transAxes, color=TEXT2, fontsize=10, va="bottom")
    ax.legend(loc="lower right")
    save(fig, name)


def threshold_dots(sweep, param, title, name):
    """One row per setting: a dot per seed, a bar for the mean, the min-max range as a line."""
    fig, ax = plt.subplots(figsize=(10, 4.2))
    rows = []
    for i, (label, prefix, color) in enumerate(sweep):
        vals = [steps_to_threshold(f"{prefix}_s{s}") for s in SEEDS]
        ok = [v for v in vals if v is not None]
        y = len(sweep) - 1 - i
        ax.plot([min(ok), max(ok)], [y, y], color=color, linewidth=2, alpha=0.5, solid_capstyle="round")
        ax.scatter(ok, [y] * len(ok), s=90, color=color, edgecolor="white", linewidth=2, zorder=3)
        m = st.mean(ok)
        ax.plot([m, m], [y - 0.22, y + 0.22], color=TEXT, linewidth=2.5, solid_capstyle="round", zorder=4)
        ax.text(max(ok) + 8000, y, f"mean {m / 1000:.0f}k", va="center", color=TEXT, fontsize=11)
        rows.append((label, vals, m, st.stdev(ok) if len(ok) > 1 else 0.0))
    ax.set_yticks(range(len(sweep)))
    ax.set_yticklabels([f"{param} = {lab}" for lab, _, _ in reversed(sweep)])
    ax.set_ylim(-0.6, len(sweep) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(v for r in rows for v in r[1] if v) * 1.2)
    k_fmt(ax)
    ax.set_xlabel(f"Steps until success ≥ {THRESHOLD:.0%} for {HOLD} summaries in a row (lower = faster)")
    ax.set_title(title)
    ax.text(0, 1.02, "Dots = individual seeds, black tick = mean.", transform=ax.transAxes,
            color=TEXT2, fontsize=10, va="bottom")
    save(fig, name)
    return rows


def entropy_panels(name):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
    for ax, (sweep, param, sub) in zip(axes, [(LR_SWEEP, "learning rate", "Learning-rate sweep (beta 5e-3)"),
                                              (BETA_SWEEP, "beta", "Beta sweep (learning rate 3e-4)")]):
        for label, prefix, color in sweep:
            x, y = seed_curves(prefix, "Policy/Entropy")
            ax.fill_between(x, y.min(0), y.max(0), color=color, alpha=0.15, linewidth=0)
            ax.plot(x, y.mean(0), color=color, label=f"{param} = {label}")
        ax.set_xlim(0, x.max())
        k_fmt(ax)
        ax.set_xlabel("Training steps")
        ax.set_title(sub, fontsize=13)
        ax.legend(loc="lower left")
    axes[0].set_ylabel("Policy entropy (exploration)")
    fig.suptitle("Higher learning rate and lower beta both make the agent stop exploring sooner",
                 x=0.01, ha="left", fontsize=15, fontweight="bold", color=TEXT)
    fig.tight_layout()
    save(fig, name)


def oscillation(name):
    """lr1e-3 seed 1 vs seed 2: why the threshold needs several summaries in a row."""
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for run, color, lab in [("lr1e-3_s1", LOW, "seed 1"), ("lr1e-3_s2", HIGH, "seed 2")]:
        s = sorted((k, v) for k, v in scalars(run, "Delivery/Success").items() if k <= 300_000)
        x, y = zip(*s)
        t = steps_to_threshold(run)
        ax.plot(x, y, color=color, marker="o", markersize=5, label=f"{lab} (holds from {t // 1000}k)")
        ax.axvline(t, color=color, linewidth=1, linestyle=(0, (2, 2)))
        ax.text(t + 2500, 0.03, f"{t // 1000}k", color=TEXT, fontsize=10)
    ax.set_xlim(0, 300_000)
    ax.set_ylim(0, 1.05)
    threshold_line(ax)
    k_fmt(ax)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_xlabel("Training steps")
    ax.set_ylabel("Delivery success rate")
    ax.set_title("A high learning rate overshoots: seed 2 hit 90 % first, then kept dipping")
    ax.text(0, 1.02, "Learning rate 1e-3, raw values (no smoothing). Same config, different random seed.",
            transform=ax.transAxes, color=TEXT2, fontsize=10, va="bottom")
    ax.legend(loc="lower right")
    save(fig, name)


def table(rows, param):
    lines = [f"| {param} | seed 1 | seed 2 | seed 3 | mean | SD |", "|---|---|---|---|---|---|"]
    for label, vals, m, sd in rows:
        cells = " | ".join(f"{v // 1000}k" if v else "> budget" for v in vals)
        lines.append(f"| {label} | {cells} | {m / 1000:.0f}k | {sd / 1000:.0f}k |")
    return "\n".join(lines)


if __name__ == "__main__":
    success_curves(LR_SWEEP, "lr", "Learning rate: 1e-4 is clearly slower; 3e-4 and 1e-3 tie", "1_lr_success.png", "Beta fixed at 5e-3")
    lr_rows = threshold_dots(LR_SWEEP, "lr", "Steps to reach 90 % delivery success, by learning rate", "2_lr_steps_to_90.png")
    success_curves(BETA_SWEEP, "beta", "Beta: no measurable effect on learning speed", "3_beta_success.png", "Learning rate fixed at 3e-4")
    beta_rows = threshold_dots(BETA_SWEEP, "beta", "Steps to reach 90 % delivery success, by beta", "4_beta_steps_to_90.png")
    entropy_panels("5_entropy.png")
    oscillation("6_lr1e-3_overshoot.png")

    md = (f"# Results\n\nSteps until `Delivery/Success` ≥ {THRESHOLD:.0%} for {HOLD} summaries in a row "
          f"(summaries every 10k steps, 3 seeds each).\n\n## Learning rate (beta 5e-3)\n\n{table(lr_rows, 'learning rate')}\n\n"
          f"## Beta (learning rate 3e-4)\n\n{table(beta_rows, 'beta')}\n\n"
          "Beta 5e-3 uses the same three runs as learning rate 3e-4.\n")
    with open(os.path.join(ROOT, "analysis", "results.md"), "w") as f:
        f.write(md)
    print("wrote analysis/results.md")
