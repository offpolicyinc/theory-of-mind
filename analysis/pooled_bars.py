"""Plots the pooled error rate as one bar per block of turns, pooled over runs, with each run's own rate as a dot.

The pooled error rate is the fraction of the concepts the teacher relied on, in "uses" labels and in explanations'
built_from, that the student did not know. Each bar is labelled with its errors over its concepts. A run's dot is left
out where it rests on fewer than 10 concepts.

Run: uv run python pooled_bars.py <out.png> <run folder> [<run folder> ...] [--block 10]
"""

import argparse
import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED, RUN_COLORS, blocks, rate, run_counts  # noqa: E402

MIN_CONCEPTS = 10


def main() -> None:
    """Compute the pooled error rate per block for each run and save the bar plot."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--block", type=int, default=10, help="turns per bar")
    a = ap.parse_args()

    runs = [run_counts(f) for f in a.runs]
    n = max(len(blocks(t, a.block)) for _, t in runs)
    total = [[0, 0] for _ in range(n)]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for k, ((label, per_turn), color) in enumerate(zip(runs, itertools.cycle(RUN_COLORS), strict=False)):
        b = [c["pooled"] for c in blocks(per_turn, a.block)]
        for i, c in enumerate(b):
            total[i][0] += c[0]
            total[i][1] += c[1]
        shown = [i for i, c in enumerate(b) if c[1] >= MIN_CONCEPTS]
        offset = (k - (len(runs) - 1) / 2) * 0.15
        ax.scatter(
            [i + offset for i in shown],
            [rate(b[i]) for i in shown],
            color=color,
            s=28,
            zorder=3,
            edgecolor="white",
            linewidth=1,
            label=label.split(" / ")[-1],
        )
    ax.bar(range(n), [rate(c) for c in total], width=0.7, color="#c9c8c1", zorder=2, label="all runs pooled")
    for i, c in enumerate(total):
        ax.text(i, 0.02, f"{c[0]}/{c[1]}", ha="center", color=INK, fontsize=9, zorder=4)
    ax.set_xticks(range(n), [f"{i * a.block + 1}-{(i + 1) * a.block}" for i in range(n)])
    ax.set_xlabel("turns", color=MUTED)
    ax.set_ylabel("pooled error rate", color=MUTED)
    ax.set_ylim(0, 1)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
