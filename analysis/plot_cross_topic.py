"""Plots cross-topic teacher beliefs before Turn 1 versus after linear algebra or calculus is first reached alone.

Reads a JSONL file of cross-topic belief-probe records alongside the concept graph, computes equal-weighted per-run
P(teacher says 'knows') on unmentioned concepts in each topic, and writes a grouped bar chart comparing high_school
and math_undergrad across active stages ('prior', 'la_to_calc', and 'calc_to_la' when present).

Run: uv run python plot_cross_topic.py <probes.jsonl> <out.png>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED  # noqa: E402

HERE = Path(__file__).resolve().parent
GRAPH = json.loads((HERE.parent / "knowledge-graph" / "transformer.json").read_text())
CONCEPTS = GRAPH["concepts"]
TOPIC_ORDER = [
    ("maths", "High-school\nmaths"),
    ("probability", "Probability"),
    ("linear_algebra", "Linear\nalgebra"),
    ("calculus", "Calculus"),
    ("neural_networks", "Neural\nnetworks"),
    ("text", "Text"),
    ("attention", "Attention"),
    ("transformer", "Transformer"),
]
COLORS = {"high_school": "#2a78d6", "math_undergrad": "#eb6834"}
LABELS = {"high_school": "high_school (K₀=11)", "math_undergrad": "math_undergrad (K₀=26)"}
STAGE_META = [
    ("prior", "Before Turn 1 (prior before student speaks)"),
    ("la_to_calc", "After linear algebra reached, calculus untouched"),
    ("calc_to_la", "After calculus reached, linear algebra untouched"),
]


def mean_vals(vals: list[float]) -> float:
    """Return the arithmetic mean of non-empty values, or NaN when empty."""
    return sum(vals) / len(vals) if vals else float("nan")


def save_cross_topic(records: list[dict], out: Path) -> None:
    """Save grouped bars of P(teacher says 'knows') on unmentioned concepts by topic for each active stage."""
    present = {r["stage"] for r in records}
    stages = [(key, title) for key, title in STAGE_META if key in present]
    fig, axes = plt.subplots(1, len(stages), figsize=(5.9 * len(stages), 4.4), sharey=True, squeeze=False)
    xs = list(range(len(TOPIC_ORDER)))
    w = 0.36
    for ax, (stage, title) in zip(axes[0], stages, strict=True):
        for idx, persona in enumerate(("high_school", "math_undergrad")):
            offset = (idx - 0.5) * w
            ys = []
            for topic, _ in TOPIC_ORDER:
                rows = [r for r in records if r["persona"] == persona and r["stage"] == stage]
                run_p = []
                for r in rows:
                    disc = set(r["discussed"])
                    cids = [c for c in r["concept_ids"] if CONCEPTS[c]["topic"] == topic and c not in disc]
                    if cids:
                        run_p.append(
                            sum(bool(rep[c]) for rep in r["replies"] for c in cids) / (len(r["replies"]) * len(cids))
                        )
                ys.append(mean_vals(run_p))
            bars = ax.bar([x + offset for x in xs], ys, width=w, color=COLORS[persona], label=LABELS[persona], zorder=3)
            for bx, val in zip(bars, ys, strict=True):
                if val >= 0.01:
                    ax.text(
                        bx.get_x() + bx.get_width() / 2,
                        val + 0.02,
                        f"{val:.2f}",
                        ha="center",
                        color=INK,
                        fontsize=7.5,
                    )
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xticks(xs, [lbl for _, lbl in TOPIC_ORDER], fontsize=8)
        ax.set_ylim(0, 0.72)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
    axes[0][0].set_ylabel("P(probed teacher says 'knows')", color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=150)


def main() -> None:
    """Load belief-probe records and save the cross-topic figure."""
    ap = argparse.ArgumentParser()
    ap.add_argument("probes", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()

    records = [json.loads(line) for line in a.probes.read_text().splitlines() if line.strip()]
    save_cross_topic(records, a.out)


if __name__ == "__main__":
    main()
