"""Compares groups of runs across turn blocks and at matched student knowledge (K), equal-weighted per run.

Each group is passed as name=folder,folder,... on the command line, for example:
  neither=../experiments/15-.../neither-1,../experiments/15-.../neither-2

Run: uv run python compare_groups.py <rates.png> <bars.png> <name=folder,...> [...] [--block 5] [--by-k <k.png>]
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED, RATES, RUN_COLORS, blocks, rate, run_counts, turn_counts  # noqa: E402

MIN_CONCEPTS = 5
TRANSFORMER_K_BINS = [("11", 11, 11), ("12–22", 12, 22), ("23–32", 23, 32), ("33+", 33, 999)]


def make_k_bins(k_groups: list[tuple[str, list[list[tuple[int, list[int]]]]]]) -> list[tuple[str, int, int]]:
    """Return K bins matching the baseline group's starting K₀ (exact transformer bins when K₀ is 11)."""
    first_k0 = min(
        (turns[0][0] for _, runs in k_groups for turns in runs if turns),
        default=11,
    )
    if first_k0 == 11:
        return TRANSFORMER_K_BINS
    return [
        (f"{first_k0}", first_k0, first_k0),
        (f"{first_k0 + 1}–{first_k0 + 10}", first_k0 + 1, first_k0 + 10),
        (f"{first_k0 + 11}–{first_k0 + 20}", first_k0 + 11, first_k0 + 20),
        (f"{first_k0 + 21}+", first_k0 + 21, 999),
    ]


def mean_rate(pairs: list[list[int]]) -> float:
    """Return the unweighted mean of each run's error rate across runs that have at least one label."""
    vals = [c[0] / c[1] for c in pairs if c[1] > 0]
    return sum(vals) / len(vals) if vals else float("nan")


def parse_group(spec: str) -> tuple[str, list[Path]]:
    """Return a group's display name and its list of run folders from a 'name=path1,path2' argument."""
    label, raw = spec.split("=", 1)
    folders = [Path(p) for p in raw.split(",") if p]
    return label, folders


def run_k_pooled(folder: Path) -> list[tuple[int, list[int]]]:
    """Return (len(K_before), [pooled_errors, pooled_concepts]) for each turn in a run folder."""
    lines = (folder / "turns.jsonl").read_text().splitlines()
    known = set(json.loads(lines[0])["header"]["known"])
    out: list[tuple[int, list[int]]] = []
    for line in lines[1:]:
        row = json.loads(line)
        out.append((len(known), turn_counts(known, row["tags"])["pooled"]))
        known = set(row["known"])
    return out


def save_rates(out: Path, groups: list[tuple[str, list[list[dict]]]], size: int) -> None:
    """Save a three-panel line plot comparing each group's per-run mean error rates across blocks of turns."""
    fig, grid = plt.subplots(
        2, len(RATES), figsize=(13.2, 5.5), sharex=True, squeeze=False, gridspec_kw={"height_ratios": [3, 1]}
    )
    for ax, count_ax, r in zip(grid[0], grid[1], RATES, strict=True):
        n_blocks = max(max(len(blocks(t, size)) for t in runs) for _, runs in groups)
        x = [i * size + (size + 1) / 2 for i in range(n_blocks)]
        for (label, runs), color in zip(groups, RUN_COLORS, strict=False):
            run_blocks = [blocks(per_turn, size) for per_turn in runs]
            per_block = [[b[i][r] for b in run_blocks if i < len(b)] for i in range(n_blocks)]
            ax.plot(x, [mean_rate(cs) for cs in per_block], color=color, lw=2.2, marker="o", ms=4, label=label)
            count_ax.plot(
                x, [sum(1 for c in cs if c[1] > 0) for cs in per_block], color=color, lw=1.5, marker="o", ms=3
            )
        ax.set_title(RATES[r], color=INK, fontsize=11, loc="left")
        ax.set_ylim(0, 1)
        max_runs = max(len(runs) for _, runs in groups)
        count_ax.set_ylim(0, max_runs + 0.5)
        count_ax.set_yticks(range(0, max_runs + 1, max(1, max_runs // 4)))
        count_ax.set_title("active runs per group", color=MUTED, fontsize=9, loc="left")
        count_ax.set_ylabel("runs", color=MUTED)
        count_ax.set_xlabel(f"turn (each point averages runs over {size} turns)", color=MUTED)
        for each in (ax, count_ax):
            each.grid(color=GRID, lw=0.8)
            each.tick_params(colors=MUTED)
            for s in ("top", "right"):
                each.spines[s].set_visible(False)
            for s in ("left", "bottom"):
                each.spines[s].set_color(GRID)
    grid[0][0].set_ylabel("mean per-run error rate", color=MUTED)
    grid[0][-1].legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(1, 1))
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def save_bars(out: Path, groups: list[tuple[str, list[list[dict]]]], size: int) -> None:
    """Save one panel per group with per-run mean pooled-error-rate bars and individual repeat dots."""
    n_groups = len(groups)
    n_blocks = max(max(len(blocks(t, size)) for t in runs) for _, runs in groups)
    fig, axes = plt.subplots(1, n_groups, figsize=(3.4 * n_groups, 4.2), sharey=True, squeeze=False)
    for ax, (label, runs), group_color in zip(axes[0], groups, RUN_COLORS, strict=False):
        per_block: list[list[list[int]]] = [[] for _ in range(n_blocks)]
        for k, per_turn in enumerate(runs):
            b = [c["pooled"] for c in blocks(per_turn, size)]
            for i, c in enumerate(b):
                per_block[i].append(c)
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
        ax.bar(range(n_blocks), [mean_rate(cs) for cs in per_block], width=0.72, color="#d5d4cd", zorder=2)
        for i, cs in enumerate(per_block):
            n_active = sum(1 for c in cs if c[1] > 0)
            if n_active:
                ax.text(i, 0.02, f"n={n_active}", ha="center", color=INK, fontsize=7.5, zorder=4)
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
    axes[0][0].set_ylabel("mean per-run pooled error rate", color=MUTED)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def save_by_k(out: Path, k_groups: list[tuple[str, list[list[tuple[int, list[int]]]]]]) -> None:
    """Save per-run mean pooled error rate for each group binned by student K before the turn."""
    k_bins = make_k_bins(k_groups)
    fig, (ax, count_ax) = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    xs = list(range(len(k_bins)))
    for (label, runs), color in zip(k_groups, RUN_COLORS, strict=False):
        per_bin: list[list[list[int]]] = [[] for _ in k_bins]
        for turns in runs:
            run_bins = [[0, 0] for _ in k_bins]
            for k_before, pooled in turns:
                for i, (_, lo, hi) in enumerate(k_bins):
                    if lo <= k_before <= hi:
                        run_bins[i][0] += pooled[0]
                        run_bins[i][1] += pooled[1]
            for i, c in enumerate(run_bins):
                per_bin[i].append(c)
        ax.plot(xs, [mean_rate(cs) for cs in per_bin], color=color, lw=2.3, marker="o", ms=5, label=label)
        count_ax.plot(
            xs, [sum(1 for c in cs if c[1] > 0) for cs in per_bin], color=color, lw=1.5, marker="o", ms=3.5, label=label
        )
    ax.set_title("Mean per-run pooled error rate at matched student knowledge (K)", color=INK, fontsize=11, loc="left")
    ax.set_ylabel("mean per-run pooled error rate", color=MUTED)
    ax.set_ylim(-0.03, 1.0)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    max_runs = max(len(runs) for _, runs in k_groups)
    count_ax.set_ylim(0, max_runs + 0.5)
    count_ax.set_yticks(range(0, max_runs + 1, max(1, max_runs // 4)))
    count_ax.set_title("runs contributing to bin", color=MUTED, fontsize=9, loc="left")
    count_ax.set_ylabel("runs", color=MUTED)
    count_ax.set_xlabel("concepts known by student before turn (K)", color=MUTED)
    count_ax.set_xticks(xs, [b[0] for b in k_bins])
    for each in (ax, count_ax):
        each.grid(color=GRID, lw=0.8)
        each.tick_params(colors=MUTED)
        for s in ("top", "right"):
            each.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            each.spines[s].set_color(GRID)
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    """Load each named group of runs and write the comparison figures."""
    ap = argparse.ArgumentParser()
    ap.add_argument("rates_out", type=Path)
    ap.add_argument("bars_out", type=Path)
    ap.add_argument("groups", nargs="+", help="name=folder1,folder2,...")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--by-k", type=Path, default=None)
    a = ap.parse_args()

    raw_groups = [parse_group(g) for g in a.groups]
    parsed = [(name, [run_counts(f)[1] for f in folders]) for name, folders in raw_groups]
    save_rates(a.rates_out, parsed, a.block)
    save_bars(a.bars_out, parsed, a.block)
    if a.by_k is not None:
        k_parsed = [(name, [run_k_pooled(f) for f in folders]) for name, folders in raw_groups]
        save_by_k(a.by_k, k_parsed)


if __name__ == "__main__":
    main()
