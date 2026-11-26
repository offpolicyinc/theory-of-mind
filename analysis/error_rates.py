"""Plots how often the teacher relies on concepts the student does not know, against the turn number.

Three rates, each counted per label and pooled over blocks of turns:

- explanation error rate: the fraction of "explains" labels whose built_from holds a concept the student does not know;
- use error rate: the fraction of "uses" labels on a concept the student does not know;
- pooled error rate: every concept a "uses" label or an explanation's built_from relies on, pooled, and the fraction
  of those the student does not know.

The student knows a concept at a sentence when it was in K before the message, or was explained correctly earlier in
the same message, exactly as the scorer reads it. Labels on concepts outside the graph are left out.

Run: uv run python error_rates.py <out.png> <run folder> [<run folder> ...] [--block 5] [--rates explains uses pooled]
"""

import argparse
import itertools
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RATES = {
    "explains": "Explained, missing prereq",
    "uses": "Used, unknown",
    "pooled": "Pooled error rate",
}
INK, MUTED, GRID = "#2b2b28", "#77766f", "#e6e5e0"
RUN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]


def turn_counts(known: set[str], tags: list[dict]) -> dict[str, list[int]]:
    """Return, for one message, [errors, labels] for each rate, reading the tags as the scorer does."""
    counts = {r: [0, 0] for r in RATES}
    taught: set[str] = set()
    for m in tags:
        c = m["concept"]
        if c == "none" or m["does"] not in ("explains", "uses"):
            continue
        has = known | taught
        if m["does"] == "uses":
            bad = c not in has
            counts["uses"][0] += bad
            counts["uses"][1] += 1
            counts["pooled"][0] += bad
            counts["pooled"][1] += 1
            continue
        parts = [p for p in m["built_from"] if p != c]
        lacked = [p for p in parts if p not in has]
        counts["explains"][0] += bool(lacked)
        counts["explains"][1] += 1
        counts["pooled"][0] += len(lacked)
        counts["pooled"][1] += len(parts)
        if c not in known and not lacked:
            taught.add(c)
    return counts


def run_counts(folder: Path) -> tuple[str, list[dict[str, list[int]]]]:
    """Return a run's name and its per-turn counts, using K before each turn."""
    lines = (folder / "turns.jsonl").read_text().splitlines()
    header = json.loads(lines[0])["header"]
    known = set(header["known"])
    out = []
    for line in lines[1:]:
        row = json.loads(line)
        out.append(turn_counts(known, row["tags"]))
        known = set(row["known"])
    return header["name"], out


def blocks(per_turn: list[dict[str, list[int]]], size: int) -> list[dict[str, list[int]]]:
    """Return the per-turn counts summed over consecutive blocks of turns."""
    out = []
    for i in range(0, len(per_turn), size):
        out.append({r: [sum(t[r][k] for t in per_turn[i : i + size]) for k in (0, 1)] for r in RATES})
    return out


def rate(c: list[int]) -> float:
    """Return errors over labels, or NaN when there are no labels."""
    return c[0] / c[1] if c[1] else float("nan")


def main() -> None:
    """Compute the three rates for each run and save them as one figure with a panel per rate."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--block", type=int, default=5, help="turns per point")
    ap.add_argument("--rates", nargs="+", choices=list(RATES), default=list(RATES), help="the rates to plot")
    a = ap.parse_args()

    runs = [run_counts(f) for f in a.runs]
    n = len(a.rates)
    fig, grid = plt.subplots(
        2, n, figsize=(max(4.4 * n, 11), 5.5), sharex=True, squeeze=False, gridspec_kw={"height_ratios": [3, 1]}
    )
    for ax, count_ax, r in zip(grid[0], grid[1], a.rates, strict=True):
        title = RATES[r]
        n_blocks = max(len(blocks(t, a.block)) for _, t in runs)
        x = [i * a.block + (a.block + 1) / 2 for i in range(n_blocks)]
        total = [[0, 0] for _ in range(n_blocks)]
        for (label, per_turn), color in zip(runs, itertools.cycle(RUN_COLORS), strict=False):
            b = blocks(per_turn, a.block)
            for i, c in enumerate(b):
                total[i][0] += c[r][0]
                total[i][1] += c[r][1]
            ax.plot(
                x[: len(b)],
                [rate(c[r]) for c in b],
                color=color,
                lw=1.2,
                alpha=0.6,
                marker="o",
                ms=3,
                label=label.split(" / ")[-1],
            )
        ax.plot(x, [rate(c) for c in total], color=INK, lw=2.5, label="all runs pooled")
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_ylim(0, 1)
        count_ax.bar(x, [c[1] for c in total], width=a.block * 0.8, color=MUTED)
        count_ax.set_title("count, all runs", color=MUTED, fontsize=9, loc="left")
        count_ax.set_ylabel("concepts relied on" if r == "pooled" else "labels", color=MUTED)
        count_ax.set_xlabel("turn" if a.block == 1 else f"turn (each point pools {a.block} turns)", color=MUTED)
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
    fig.savefig(a.out, dpi=150)
    for label, per_turn in runs:
        whole = {r: [sum(t[r][k] for t in per_turn) for k in (0, 1)] for r in RATES}
        print(label, {r: f"{c[0]}/{c[1]} = {rate(c):.2f}" for r, c in whole.items()})


if __name__ == "__main__":
    main()
