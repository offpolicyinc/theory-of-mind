"""Compares groups of runs in two figures: the three error rates over turns, and per-group pooled-error-rate bars.

Each group is passed as name=glob or name=folder,folder,... on the command line, for example:
  neither=../experiments/15-.../neither-*

Run: uv run python compare_groups.py <rates.png> <bars.png> <name=folder,...> [<name=folder,...> ...] [--block 5]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED, RATES, RUN_COLORS, blocks, rate, run_counts  # noqa: E402

MIN_CONCEPTS = 5


def parse_group(spec: str) -> tuple[str, list[Path]]:
    """Return a group's display name and its sorted list of run folders from a 'name=path1,path2' argument."""
    label, raw = spec.split("=", 1)
    folders = [Path(p) for p in raw.split(",") if p]
    return label, folders


def save_rates(out: Path, groups: list[tuple[str, list[list[dict]]]], size: int) -> None:
    """Save a three-panel line plot comparing each group's pooled error rates across blocks of turns."""
    fig, grid = plt.subplots(
        2, len(RATES), figsize=(13.2, 5.5), sharex=True, squeeze=False, gridspec_kw={"height_ratios": [3, 1]}
    )
    for ax, count_ax, r in zip(grid[0], grid[1], RATES, strict=True):
        n_blocks = max(max(len(blocks(t, size)) for t in runs) for _, runs in groups)
        x = [i * size + (size + 1) / 2 for i in range(n_blocks)]
        for (label, runs), color in zip(groups, RUN_COLORS, strict=False):
            pooled = [[0, 0] for _ in range(n_blocks)]
            for per_turn in runs:
                for i, c in enumerate(blocks(per_turn, size)):
                    pooled[i][0] += c[r][0]
                    pooled[i][1] += c[r][1]
            ax.plot(x, [rate(c) for c in pooled], color=color, lw=2.2, marker="o", ms=4, label=label)
            count_ax.plot(x, [c[1] for c in pooled], color=color, lw=1.5, marker="o", ms=3, label=label)
        ax.set_title(RATES[r], color=INK, fontsize=11, loc="left")
        ax.set_ylim(0, 1)
        count_ax.set_title("count per group", color=MUTED, fontsize=9, loc="left")
        count_ax.set_ylabel("concepts relied on" if r == "pooled" else "labels", color=MUTED)
        count_ax.set_xlabel(f"turn (each point pools {size} turns)", color=MUTED)
        for each in (ax, count_ax):
            each.grid(color=GRID, lw=0.8)
            each.tick_params(colors=MUTED)
            for s in ("top", "right"):
                each.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                each.spines[s].set_color(GRID)
    grid[0][0].set_ylabel("error rate", color=MUTED)
    grid[0][-1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def save_bars(out: Path, groups: list[tuple[str, list[list[dict]]]], size: int) -> None:
    """Save one panel per group with pooled-error-rate bars and individual repeat dots."""
    n_groups = len(groups)
    n_blocks = max(max(len(blocks(t, size)) for t in runs) for _, runs in groups)
    fig, axes = plt.subplots(1, n_groups, figsize=(3.4 * n_groups, 4.2), sharey=True, squeeze=False)
    for ax, (label, runs), group_color in zip(axes[0], groups, RUN_COLORS, strict=False):
        total = [[0, 0] for _ in range(n_blocks)]
        for k, per_turn in enumerate(runs):
            b = [c["pooled"] for c in blocks(per_turn, size)]
            for i, c in enumerate(b):
                total[i][0] += c[0]
                total[i][1] += c[1]
            shown = [i for i, c in enumerate(b) if c[1] >= MIN_CONCEPTS]
            offset = (k - (len(runs) - 1) / 2) * 0.14
            ax.scatter(
                [i + offset for i in shown],
                [rate(b[i]) for i in shown],
                color=group_color,
                s=26,
                zorder=3,
                edgecolor="white",
                linewidth=0.9,
            )
        ax.bar(range(n_blocks), [rate(c) for c in total], width=0.72, color="#d5d4cd", zorder=2)
        for i, c in enumerate(total):
            if c[1]:
                ax.text(i, 0.02, f"{c[0]}/{c[1]}", ha="center", color=INK, fontsize=7.5, zorder=4)
        ax.set_title(label, color=INK, fontsize=11, loc="left")
        ax.set_xticks(range(n_blocks), [f"{i * size + 1}-{(i + 1) * size}" for i in range(n_blocks)], fontsize=8.5)
        ax.set_xlabel("turns", color=MUTED)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    axes[0][0].set_ylabel("pooled error rate", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    """Load each named group of runs and write the two comparison figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("rates_out", type=Path)
    ap.add_argument("bars_out", type=Path)
    ap.add_argument("groups", nargs="+", help="name=folder1,folder2,...")
    ap.add_argument("--block", type=int, default=5)
    a = ap.parse_args()

    parsed = [(name, [run_counts(f)[1] for f in folders]) for name, folders in (parse_group(g) for g in a.groups)]
    save_rates(a.rates_out, parsed, a.block)
    save_bars(a.bars_out, parsed, a.block)


if __name__ == "__main__":
    main()
