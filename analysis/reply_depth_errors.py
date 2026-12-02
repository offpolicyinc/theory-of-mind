"""Plots the prerequisite error rate against depth into a reply, on Turns 2+, for the prompted and unprompted teacher.

Depth is the number of tokens between the end of the teacher's thinking and the text that relies on a concept, so every
reply starts at 0. The error rate is the fraction of the concepts relied on at that depth that the student did not know.
Turn 1 is left out because most concepts are errors there for both teachers, and the two teachers' Turn 1
replies differ in length. The left panel shows the rate over all conversations as a line and each conversation as a dot.
The right panel shows the unprompted rate minus the prompted rate, with a 95% interval from resampling whole
conversations. The prompt wears off within a reply only if that difference shrinks with depth.

Run: uv run python reply_depth_errors.py <probes folder> <out.png>
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED  # noqa: E402

EDGES = [0, 400, 800, 1300]
LABELS = ["0–400", "400–800", "800–1,300", "1,300+"]
PROMPTED, UNPROMPTED = "#2a78d6", "#eb6834"
DRAWS = 10_000


def counts(turns: list[dict], refs: list[dict], condition: str) -> np.ndarray:
    """Return `[conversation, depth bin, (errors, concepts)]` over the high-school Turns 2+ of `condition`."""
    runs = sorted({t["run"] for t in turns if t["condition"] == condition and t["persona"] == "high_school"})
    out = np.zeros((len(runs), len(EDGES), 2))
    for r in refs:
        if r["run"] in runs and r["turn"] > 1:
            depth = r["pos_before"] - turns[r["turn_idx"]]["pos_post_think"]
            b = int(np.searchsorted(EDGES, depth, side="right")) - 1
            out[runs.index(r["run"]), b] += [not r["is_known"], 1]
    return out


def rates(c: np.ndarray) -> np.ndarray:
    """Return the error rate in percent per depth bin, pooled over the conversation axis."""
    s = c.sum(axis=-3)
    return 100 * s[..., 0] / s[..., 1]


def main() -> None:
    """Print the rates, the differences and their intervals, and save the two-panel figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    def read(name: str) -> list[dict]:
        return json.loads((a.probes / name).read_text())

    prompted = counts(read("coaxed_turns_meta.json"), read("coaxed_refs_meta.json"), "coaxed")
    unprompted = counts(read("turns_meta.json"), read("refs_meta.json"), "blind")

    rng = np.random.default_rng(0)
    draw_p = rates(prompted[rng.integers(len(prompted), size=(DRAWS, len(prompted)))])
    draw_u = rates(unprompted[rng.integers(len(unprompted), size=(DRAWS, len(unprompted)))])
    gap = rates(unprompted) - rates(prompted)
    lo, hi = np.percentile(draw_u - draw_p, [2.5, 97.5], axis=0)
    change = (draw_u - draw_p)[:, -1] - (draw_u - draw_p)[:, 0]
    for i, label in enumerate(LABELS):
        print(
            f"{label:>10}: prompted {rates(prompted)[i]:.1f}% (n={prompted[:, i, 1].sum():.0f}), "
            f"unprompted {rates(unprompted)[i]:.1f}% (n={unprompted[:, i, 1].sum():.0f}), "
            f"difference {gap[i]:.1f} points [{lo[i]:.1f}, {hi[i]:.1f}]"
        )
    c_lo, c_hi = np.percentile(change, [2.5, 97.5])
    print(f"difference at 1,300+ minus difference at 0–400: {gap[-1] - gap[0]:.1f} points [{c_lo:.1f}, {c_hi:.1f}]")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4))
    x = np.arange(len(LABELS))
    for c, color, name, shift, lift in (
        (unprompted, UNPROMPTED, "no prompt", 0.17, 9),
        (prompted, PROMPTED, "system prompt", -0.17, -19),
    ):
        ax1.plot(x, rates(c), color=color, lw=2, marker="o", ms=8, label=name, zorder=3)
        for run in c:
            ax1.scatter(x + shift, 100 * run[:, 0] / run[:, 1], color=color, s=18, alpha=0.45, linewidth=0, zorder=2)
        for i in (0, len(x) - 1):
            ax1.annotate(
                f"{rates(c)[i]:.0f}%",
                (x[i], rates(c)[i]),
                (0, lift),
                textcoords="offset points",
                ha="center",
                color=INK,
            )
    ax1.set_title("Error rate on Turns 2+ (small dots: each conversation)", color=INK, fontsize=10.5, loc="left")
    ax1.set_ylabel("concepts the student did not know (%)", color=MUTED)
    ax1.legend(frameon=False, loc="upper left")
    ax2.errorbar(x, gap, yerr=[gap - lo, hi - gap], color=INK, lw=2, marker="o", ms=8, capsize=4, elinewidth=1.2)
    ax2.axhline(0, color=MUTED, lw=1)
    ax2.set_title("How much error the prompt prevents (95% interval)", color=INK, fontsize=10.5, loc="left")
    ax2.set_ylabel("no prompt minus system prompt (points)", color=MUTED)
    for ax in (ax1, ax2):
        ax.set_xticks(x, LABELS)
        ax.set_xlabel("tokens into the reply", color=MUTED)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    ax1.set_ylim(-1, 45)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)


if __name__ == "__main__":
    main()
