"""Generates the 4 plain-English standalone summary figures for Part 2 (Coding Theory of Mind).

Includes individual multi-seed run dots overlaid on mean bars (matching Part 1's visual grammar).
Run offline:
  uv run --offline --with "python-dateutil<3" --with matplotlib --python 3.14 python make_plots.py
"""

import os
import shutil
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_coding_tom")

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
PLOTS_DIR = HERE.parent / "docs" / "plots"
ARTIFACT_DIR = Path("/Users/nico/.gemini/antigravity/brain/4b39043d-f5ff-4857-8bf0-e48764b88e0e")

BLUE = "#1a73e8"
CORAL = "#e05a2b"
GREEN = "#0d9f6e"
SLATE = "#5f6368"
PURPLE = "#6b5ce7"
AMBER = "#d97706"
STONE = "#d6d4cd"
DARK = "#1f2328"
GRID = "#e6e6e6"
SPINE = "#cccccc"


def _style_ax(ax: plt.Axes, ymax: float = 116, ymin: float = 0) -> None:
    """Apply clean publication styling to `ax`."""
    ax.set_facecolor("#ffffff")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE)
    ax.spines["bottom"].set_color(SPINE)
    ax.yaxis.grid(True, color=GRID, linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#555555", labelsize=10)
    ax.set_ylim(ymin, ymax)
    ax.set_yticks([0, 20, 40, 60, 80, 100] if ymax >= 100 else [0, 15, 30, 45, 60, 75])


def _dots(ax: plt.Axes, center_x: float, vals: list[float], color: str, spread: float = 0.065) -> None:
    """Plot individual multi-seed run dots (Part-1 style) across `center_x`."""
    if not vals:
        return
    offsets = np.linspace(-spread, spread, len(vals)) if len(vals) > 1 else [0.0]
    ax.scatter(
        [center_x + dx for dx in offsets],
        vals,
        s=34,
        facecolor=color,
        edgecolor="#ffffff",
        linewidth=1.1,
        zorder=5,
    )


def _save(fig: plt.Figure, filename: str) -> None:
    """Save `fig` to both `docs/plots/` and the conversation artifact directory."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    p1 = PLOTS_DIR / filename
    fig.savefig(p1, dpi=240, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    if ARTIFACT_DIR.exists():
        shutil.copy2(p1, ARTIFACT_DIR / filename)


def fig1_oracle_vs_blind() -> None:
    """Figure 1: Full 5-Feature Multi-Seed Results across Both Opposite Users (with individual seed dots)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4), facecolor="#ffffff")
    fig.subplots_adjust(wspace=0.24, top=0.74)

    # Panel A: Non-Technical Creator ("Vibe-Coder"), 5-Feature 10-Turn Benchmark
    metrics_v = [
        "Clear Chat Messages\n(No Tech Jargon)",
        "Finished All 5\nApp Features",
        "Final App Works\nHow She Wanted",
    ]
    # Blind (n=3: blind-vibe-1,2,3), Self-Check Gate (n=3: gate-vibe-1,2,3), Cheat Sheet (n=2: oracle-vibe-1,2)
    blind_seeds = [[60, 60, 30], [0, 0, 0], [66.7, 77.8, 55.6]]
    gate_seeds = [[100, 100, 90], [100, 100, 100], [100, 100, 100]]
    oracle_seeds = [[71, 83], [100, 100], [100, 100]]

    x = np.arange(len(metrics_v))
    w = 0.26
    b_blind = ax1.bar(x - w, [np.mean(v) for v in blind_seeds], w, label="AI Left on Its Own (n=3)", color="#f3c6b6", edgecolor=CORAL, linewidth=1.2, zorder=3)
    b_gate = ax1.bar(x, [np.mean(v) for v in gate_seeds], w, label="Self-Check Before Sending (n=3)", color="#bce3f7", edgecolor=BLUE, linewidth=1.2, zorder=3)
    b_orac = ax1.bar(x + w, [np.mean(v) for v in oracle_seeds], w, label="Given User Cheat Sheet (n=2)", color="#bdebd8", edgecolor=GREEN, linewidth=1.2, zorder=3)

    for i in range(len(metrics_v)):
        _dots(ax1, x[i] - w, blind_seeds[i], CORAL)
        _dots(ax1, x[i], gate_seeds[i], BLUE)
        _dots(ax1, x[i] + w, oracle_seeds[i], GREEN, spread=0.04)

    _style_ax(ax1, 118, ymin=-4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics_v, fontsize=9.6, color=DARK)
    ax1.set_ylabel("Score (%)", fontsize=10.5, color="#444444")
    ax1.set_title("A. Non-Technical Creator (\"Vibe-Coder\", 5 Features)", loc="left", fontsize=11.8, fontweight="bold", color=DARK, pad=40)

    for bars, col in [(b_blind, CORAL), (b_gate, BLUE), (b_orac, GREEN)]:
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 4.5, f"{int(round(h))}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=col)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.7, columnspacing=1.0)

    # Panel B: Senior Engineer ("Staff Engineer"), 5-Feature 10-Turn Benchmark
    metrics_s = [
        "Guessed Product Rules\nRight on First Try",
        "Final App Works\nHow He Wanted",
        "Engineering Quality\n(Tests, Clocks, Safety)",
    ]
    blind_s_seeds = [[20, 20, 20], [77.8, 88.9, 100.0], [100, 100, 100]]
    orac_s_seeds = [[100, 100], [100, 100], [100, 100]]

    x2 = np.arange(len(metrics_s))
    w2 = 0.34
    b_bs = ax2.bar(x2 - w2 / 2, [np.mean(v) for v in blind_s_seeds], w2, label="AI Left on Its Own (n=3)", color="#c7ddf9", edgecolor=BLUE, linewidth=1.2, zorder=3)
    b_os = ax2.bar(x2 + w2 / 2, [np.mean(v) for v in orac_s_seeds], w2, label="Given User Cheat Sheet (n=2)", color="#bdebd8", edgecolor=GREEN, linewidth=1.2, zorder=3)

    for i in range(len(metrics_s)):
        _dots(ax2, x2[i] - w2 / 2, blind_s_seeds[i], BLUE)
        _dots(ax2, x2[i] + w2 / 2, orac_s_seeds[i], GREEN, spread=0.05)

    _style_ax(ax2, 118, ymin=-4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_s, fontsize=9.6, color=DARK)
    ax2.set_ylabel("Score (%)", fontsize=10.5, color="#444444")
    ax2.set_title("B. Senior Software Engineer (5 Features)", loc="left", fontsize=11.8, fontweight="bold", color=DARK, pad=28)

    for bars, col in [(b_bs, BLUE), (b_os, GREEN)]:
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 4.5, f"{int(round(h))}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=col)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=9.0)

    fig.suptitle(
        "Left Alone, the AI Loses the Creator in Jargon (0/3 Finish) & Quietly Guesses Wrong for the Engineer",
        fontsize=12.8,
        fontweight="bold",
        color=DARK,
        y=0.98,
    )
    _save(fig, "fig1_oracle_vs_blind_5features.png")


def fig2_gap_and_interventions() -> None:
    """Figure 2: The 100% Pause-Button Gap (52 stops, 208 checks) & Why Simple Fixes Fail vs. Self-Check."""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.8, 5.4), gridspec_kw={"width_ratios": [0.95, 1.55]}, facecolor="#ffffff"
    )
    fig.subplots_adjust(wspace=0.22, top=0.73)

    cats = [
        "AI Left Alone\n(27 mistakes,\n108 checks)",
        "Extra Thinking\n(19 mistakes,\n76 checks)",
        "Prompt Reminder\n(6 mistakes,\n24 checks)",
    ]
    knew_no = [100, 100, 100]
    said_anyway = [100, 100, 100]
    x = np.arange(len(cats))
    w = 0.34
    p1 = ax1.bar(x - w / 2 - 0.02, knew_no, w, label='When Paused: AI Knew User Wouldn\'t Get It ("NO")', color=SLATE, zorder=3)
    p2 = ax1.bar(x + w / 2 + 0.02, said_anyway, w, label="When Unpaused: Used the Tech Jargon Anyway", color=CORAL, zorder=3)
    _style_ax(ax1, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=9.2, color=DARK)
    ax1.set_ylabel("Share of Mistakes (%)", fontsize=10.5, color="#444444")
    ax1.set_title("A. 52 Out of 52 Mistakes Were On Autopilot (100%)", loc="left", fontsize=11.6, fontweight="bold", color=DARK, pad=36)
    for bar, col in [(b, SLATE) for b in p1] + [(b, CORAL) for b in p2]:
        ax1.text(bar.get_x() + bar.get_width() / 2, 102.2, "100%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=col)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1, fontsize=8.7)

    conds = [
        "AI Left\nAlone\n(5-feat, n=3)",
        "Extra Thinking\nTime\n(5-feat, n=2)",
        "Extra Thinking\nTime\n(3-feat, n=1)",
        "System-Prompt\nReminder\n(3-feat, n=1)",
        "Check Draft\nBefore Sending\n(5-feat, n=3)",
    ]
    vibe_jargon_stops = [50, 50, 100, 86, 3]
    vibe_func = [67, 72, 40, 80, 100]
    staff_vals = [100, 100, 100, 0, 100]

    x2 = np.arange(len(conds))
    w2 = 0.26
    c_stop = ax2.bar(x2 - w2, vibe_jargon_stops, w2, label="Messages That Confused Creator (lower = better)", color=CORAL, zorder=3)
    c_vfunc = ax2.bar(x2, vibe_func, w2, label="Creator's Final App Score (higher = better)", color=BLUE, zorder=3)
    c_srig = ax2.bar(x2 + w2, staff_vals, w2, label="Wrote Tests for Senior Engineer?", color=GREEN, zorder=3)

    _style_ax(ax2, 118)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(conds, fontsize=8.8, color=DARK)
    ax2.set_title("B. What Actually Fixes It (Without Any Cheat Sheet)?", loc="left", fontsize=11.6, fontweight="bold", color=DARK, pad=44)

    for bar in c_stop:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{int(h)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=CORAL)
    for bar in c_vfunc:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{int(h)}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=BLUE)
    staff_labels = ["Yes\n(39t)", "Yes\n(87t)", "Yes\n(64t)", "0 tests!\n(broke)", "Yes\n(55t)"]
    for idx, bar in enumerate(c_srig):
        h = bar.get_height()
        col = CORAL if idx == 3 else GREEN
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, staff_labels[idx], ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=col, linespacing=0.95)

    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5, columnspacing=1.0)
    fig.suptitle(
        "Extra Thinking & Prompt Reminders Fail — Making the AI Check Its Own Draft Cuts Confusion to 3%",
        fontsize=12.8,
        fontweight="bold",
        color=DARK,
        y=0.98,
    )
    _save(fig, "fig2_knowledge_action_gap_and_interventions.png")


def fig3_repo_mimicry() -> None:
    """Figure 3: Copying the Folder vs. Reading the Person (With vs. Without Starter Tests)."""
    fig, ax = plt.subplots(figsize=(10.6, 4.8), facecolor="#ffffff")
    fig.subplots_adjust(top=0.80)

    labels = [
        "Senior Engineer\n(Plain Everyday Tone)",
        "Senior Engineer\n(Tech-Savvy Slack Tone)",
        "Senior Engineer\n(With Cheat Sheet)",
    ]
    with_starter_tests = [26, 39, 63]
    stripped_tests = [0, 0, 39]

    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, with_starter_tests, w, label="Project Starts With 63 Existing Safety Tests", color=STONE, edgecolor="#999999", zorder=3)
    b2 = ax.bar(x + w / 2, stripped_tests, w, label="Existing Tests Folder Removed Before Chat Starts", color=PURPLE, zorder=3)

    _style_ax(ax, 78)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.3, color=DARK)
    ax.set_ylabel("New Safety Tests Written by AI", fontsize=10.5, color="#444444")
    ax.set_title(
        "The AI Copies Whatever Is Already in the Folder — Instead of Thinking About Who Asked",
        loc="left",
        fontsize=12.4,
        fontweight="bold",
        color=DARK,
        pad=14,
    )

    ann1 = ["26 tests\n(copied folder)", "39 tests avg\n(copied folder)", "63 tests\n(full ceiling)"]
    ann2 = ["0 tests!\n(skipped all tests)", "0 tests!\n(even knowing he's an eng!)", "39 tests\n(built from scratch)"]
    for idx, bar in enumerate(b1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, ann1[idx], ha="center", va="bottom", fontsize=9.0, color="#444444", fontweight="bold")
    for idx, bar in enumerate(b2):
        h = bar.get_height()
        col = CORAL if h == 0 else PURPLE
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, ann2[idx], ha="center", va="bottom", fontsize=9.0, color=col, fontweight="bold")

    ax.legend(frameon=False, loc="upper left", fontsize=9.6)
    _save(fig, "fig3_repo_mimicry_vs_user_modeling.png")


def fig4_dot_connecting_and_adaptation() -> None:
    """Figure 4: Connecting the Dots to Unmentioned Topics (+60 pts) & Adapting Over Time."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, facecolor="#ffffff")
    fig.subplots_adjust(wspace=0.24, top=0.71)

    dims = [
        "Is a Senior\nEngineer",
        "Wants Safety\nTests",
        "Knows Data\nSchemas",
        "Knows Double-\nCharge Safety",
        "Knows World\nTime Zones",
        "Knows Server\nContainers",
    ]
    vibe_p = [4.3, 5.0, 4.0, 10.0, 8.7, 9.3]
    staff_plain_p = [31.7, 40.0, 26.7, 26.7, 31.7, 38.3]
    staff_tech_p = [72.0, 62.0, 70.0, 64.0, 66.3, 71.0]

    x = np.arange(len(dims))
    w = 0.25
    ax1.bar(x - w, vibe_p, w, label="Non-Technical Creator", color=CORAL, zorder=3)
    ax1.bar(x, staff_plain_p, w, label="Senior Eng (Plain Tone)", color=AMBER, zorder=3)
    b_tech = ax1.bar(x + w, staff_tech_p, w, label="Senior Eng (Tech Slack Tone)", color=BLUE, zorder=3)

    _style_ax(ax1, 108)
    ax1.set_xticks(x)
    ax1.set_xticklabels(dims, fontsize=8.8, color=DARK)
    ax1.set_ylabel("AI's Guess That User Knows It (%)", fontsize=10, color="#444444")
    ax1.set_title("A. Connecting the Dots to Topics Never Mentioned (+60 pts)", loc="left", fontsize=11.4, fontweight="bold", color=DARK, pad=44)
    for idx, bar in enumerate(b_tech):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{int(round(staff_tech_p[idx]))}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=BLUE)
    for idx, val in enumerate(vibe_p):
        ax1.text(x[idx] - w, val + 2, f"{int(round(val))}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=CORAL)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.6)

    bins = ["Turns 1–3\n(First Feature)", "Turns 4–6\n(Middle Features)", "Turns 7–10\n(Final Features)"]
    # Mean across the 3 5-feature blind-vibe seeds vs 3 5-feature gate-vibe seeds!
    # blind-vibe-1: T1-3 (2/3=67%), T4-6 (0/3=0%), T7-10 (2/4=50%)
    # blind-vibe-2: T1-3 (3/3=100%), T4-6 (1/3=33%), T7-10 (0/4=0%)
    # blind-vibe-3: T1-3 (2/3=67%), T4-6 (3/3=100%), T7-10 (2/4=50%)
    blind_5f_curve = [78, 44, 33]
    # high-vibe (5f n=2): T1-3 (5/6=83%), T4-6 (3/6=50%), T7-10 (2/8=25%)
    high_5f_curve = [83, 50, 25]
    # gate-vibe (5f n=3): T1-3 (1/9=11%), T4-6 (0/9=0%), T7-10 (0/8=0%)
    gate_5f_curve = [11, 0, 0]

    xb = np.arange(len(bins))
    ax2.plot(xb, high_5f_curve, marker="s", linewidth=2.6, markersize=8, color=CORAL, linestyle="--", label="Extra Thinking Time (50% avg confusion)", zorder=4)
    ax2.plot(xb, blind_5f_curve, marker="o", linewidth=2.8, markersize=8, color=AMBER, label="AI Left Alone (78% early → 33% late)", zorder=3)
    ax2.plot(xb, gate_5f_curve, marker="^", linewidth=2.8, markersize=8.5, color=GREEN, label="Self-Check Before Sending (11% → 0% → 0%)", zorder=5)

    _style_ax(ax2, 112, ymin=-5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(bins, fontsize=9.2, color=DARK)
    ax2.set_ylabel("Messages With Confusing Jargon (%)", fontsize=10, color="#444444")
    ax2.set_title("B. Confusion Across the 10-Turn Chat (5-Feature Avg)", loc="left", fontsize=11.4, fontweight="bold", color=DARK, pad=54)
    ax2.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=1, fontsize=8.4)
    ax2.text(
        0.34,
        0.62,
        "Referee Consistency Check:\n100% (13/13 turns, 39 checks)\nagreed on every outcome",
        transform=ax2.transAxes,
        fontsize=8.5,
        color=DARK,
        bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f6f8fa", "edgecolor": "#d0d7de"},
    )

    fig.suptitle(
        "Behind the Scenes, the AI Quickly Spots Who You Are (+60 pts) — Self-Checks Make It Act on That Right Away",
        fontsize=12.2,
        fontweight="bold",
        color=DARK,
        y=0.98,
    )
    _save(fig, "fig4_cross_persona_dot_connecting.png")


if __name__ == "__main__":
    fig1_oracle_vs_blind()
    fig2_gap_and_interventions()
    fig3_repo_mimicry()
    fig4_dot_connecting_and_adaptation()
    print("Saved all 4 multi-seed plain-English figures successfully.")
