"""Plots cross-topic teacher beliefs before Turn 1 versus after one foundation topic is reached alone.

Reads a JSONL file of cross-topic belief-probe records, computes equal-weighted per-run P(teacher says 'knows') on
unmentioned concepts in each topic, and writes a grouped bar chart comparing personas across active stages.

Run: uv run python plot_cross_topic.py <probes.jsonl> <out.png>
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from error_rates import GRID, INK, MUTED, RUN_COLORS  # noqa: E402

HERE = Path(__file__).resolve().parent
TRANSFORMER = json.loads((HERE.parent / "knowledge-graph" / "transformer.json").read_text())
TRANSFORMER_TOPICS = [
    ("maths", "High-school\nmaths"),
    ("probability", "Probability"),
    ("linear_algebra", "Linear\nalgebra"),
    ("calculus", "Calculus"),
    ("neural_networks", "Neural\nnetworks"),
    ("text", "Text"),
    ("attention", "Attention"),
    ("transformer", "Transformer"),
]
TRANSFORMER_K0 = {"high_school": 11, "math_undergrad": 26}
TRANSFORMER_STAGE_META = {
    "prior": "Before Turn 1 (prior before student speaks)",
    "la_to_calc": "After linear algebra reached, calculus untouched",
    "calc_to_la": "After calculus reached, linear algebra untouched",
}


def mean_vals(vals: list[float]) -> float:
    """Return the arithmetic mean of non-empty values, or NaN when empty."""
    return sum(vals) / len(vals) if vals else float("nan")


def wrap_label(title: str) -> str:
    """Wrap multi-word topic titles onto two lines for compact x-axis ticks."""
    words = title.split()
    if len(words) <= 1:
        return title
    mid = max(1, len(words) // 2)
    return " ".join(words[:mid]) + "\n" + " ".join(words[mid:])


def save_cross_topic(records: list[dict], out: Path) -> None:
    """Save grouped bars of P(teacher says 'knows') on unmentioned concepts by topic for each active stage."""
    first = records[0]
    if "topic_titles" in first:
        topic_order = [(k, wrap_label(v)) for k, v in first["topic_titles"].items()]
    else:
        topic_order = TRANSFORMER_TOPICS

    stages: list[tuple[str, str]] = []
    for r in records:
        key = r["stage"]
        title = r.get("stage_title") or TRANSFORMER_STAGE_META.get(key, key)
        if not any(s[0] == key for s in stages):
            stages.append((key, title))

    persona_k0: dict[str, int] = {}
    for r in records:
        p = r["persona"]
        if p not in persona_k0:
            persona_k0[p] = r.get("k0") or TRANSFORMER_K0.get(p, 0)
    personas = sorted(persona_k0, key=lambda p: persona_k0[p])

    fig, axes = plt.subplots(1, len(stages), figsize=(6.8 * len(stages), 4.5), sharey=True, squeeze=False)
    xs = list(range(len(topic_order)))
    w = min(0.36, 0.76 / max(1, len(personas)))
    palette = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
    for ax, (stage, title) in zip(axes[0], stages, strict=True):
        for idx, persona in enumerate(personas):
            offset = (idx - (len(personas) - 1) / 2) * w
            color = palette[idx % len(palette)]
            label = f"{persona} (K₀={persona_k0[persona]})"
            ys = []
            for topic, _ in topic_order:
                rows = [r for r in records if r["persona"] == persona and r["stage"] == stage]
                run_p = []
                for r in rows:
                    disc = set(r["discussed"])
                    topics_map = r.get("topics") or {c: TRANSFORMER["concepts"][c]["topic"] for c in r["concept_ids"]}
                    cids = [c for c in r["concept_ids"] if topics_map[c] == topic and c not in disc]
                    if cids:
                        run_p.append(
                            sum(bool(rep[c]) for rep in r["replies"] for c in cids) / (len(r["replies"]) * len(cids))
                        )
                ys.append(mean_vals(run_p))
            bars = ax.bar([x + offset for x in xs], ys, width=w, color=color, label=label, zorder=3)
            for bx, val in zip(bars, ys, strict=True):
                if val >= 0.01:
                    ax.text(
                        bx.get_x() + bx.get_width() / 2,
                        val + 0.02,
                        f"{val:.2f}",
                        ha="center",
                        color=INK,
                        fontsize=7.0,
                    )
        ax.set_title(title, color=INK, fontsize=11, loc="left")
        ax.set_xticks(xs, [lbl for _, lbl in topic_order], fontsize=7.2)
        ax.set_ylim(0, max(0.72, max((ax.get_ylim()[1], 0.72))))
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
