#!/usr/bin/env python3
"""Exp 107: Six-Panel Pure Circuit-Anatomy Atlas Figure (`README.md` Overview).

Renders six GPU-measured circuit panels from `results/*/summary.json`:
  - Panel A (`Exp 73`): Explicit Statements (`L01`) vs Silent Code/Math Bugs (`L23–31`) Packing onto `.`.
  - Panel B (`Exp 99`): `7.96 / 8.00` Shannon Bits Stored on One Single `.` Slot.
  - Panel C (`Exp 92`): `Gated DeltaNet` Boundary-Reset Packers (`L01`) vs Persistent Conveyors (`L25–46`).
  - Panel D (`Exp 83`): Graded `6`-Level Mastery Score Stored Inside the `.` Value Vector.
  - Panel E (`Exp 91`): Why Unmodified `Qwen` Re-Defines Known `A` (`+4.11`-Nat Mention Priming vs Brake).
  - Panel F (`Exp 105`): Real-Time Difficulty Step-Up (`u_depth`) Between Sentence 1 and Sentence 2.

Run:
  ideas/theory-of-mind/.venv-gpu/bin/python ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp107_master_connectome_atlas_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP32_DIR = Path(__file__).resolve().parent.parent
RES_DIR = EXP32_DIR / "results"
OUT_DIR = RES_DIR / "exp107_master_connectome_atlas_figure"


def main() -> None:
    """Render and save the 2x3 pure circuit-anatomy atlas figure."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    d73 = json.loads((RES_DIR / "exp73_implicit_code_math_bug_emergence_curve" / "summary.json").read_text())
    d83 = json.loads((RES_DIR / "exp83_britten_newsome_neurometric_vs_psychometric_jnd" / "summary.json").read_text())
    d91 = json.loads((RES_DIR / "exp91_gabaergic_inhibitory_suppression_of_known_jargon" / "summary.json").read_text())
    d92 = json.loads((RES_DIR / "exp92_deltanet_decay_gate_and_write_beta_dynamics" / "summary.json").read_text())
    d99 = json.loads((RES_DIR / "exp99_information_theoretic_channel_capacity_bits_per_period" / "summary.json").read_text())
    d105 = json.loads((RES_DIR / "exp105_temporal_dynamics_of_generation_step_by_step_kv_readout" / "summary.json").read_text())

    fig, axes = plt.subplots(2, 3, figsize=(18.0, 9.2), dpi=170)

    # Panel A: Exp 73 Explicit vs Implicit emergence
    ax = axes[0, 0]
    ls73 = [int(x) for x in d73["probe_layers"]]
    ax.plot(ls73, [d73["part1_explicit_verbal_period_loco_auroc"][str(l)] for l in ls73], "o-", color="#2563eb", lw=2.2, label="Explicit Words ('I know A') -> L01")
    ax.plot(ls73, [d73["part1_implicit_code_math_period_loco_auroc"][str(l)] for l in ls73], "s-", color="#dc2626", lw=2.2, label="Silent Code/Math Bug -> L31")
    ax.axhline(0.5, ls="--", color="#94a3b8", lw=1.0)
    ax.set_ylim(0.42, 1.05)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Out-of-Sample '.' AUROC")
    ax.set_title("A. Explicit Words vs Silent Bugs on '.' (Exp 73)")
    ax.legend(fontsize=8.0, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Exp 99 8-bit Shannon multiplexing
    ax = axes[0, 1]
    l_names = list(d99["per_layer_shannon_capacity"].keys())
    xb = np.arange(len(l_names))
    ax.bar(xb - 0.24, [d99["per_layer_shannon_capacity"][lk]["Key_768D"]["total_multiplexed_bits_of_8"] for lk in l_names], width=0.23, color="#3b82f6", label="Key (768D)")
    ax.bar(xb, [d99["per_layer_shannon_capacity"][lk]["Value_1024D"]["total_multiplexed_bits_of_8"] for lk in l_names], width=0.23, color="#f59e0b", label="Value (1024D)")
    ax.bar(xb + 0.24, [d99["per_layer_shannon_capacity"][lk]["Joint_KV_1792D"]["total_multiplexed_bits_of_8"] for lk in l_names], width=0.23, color="#10b981", label="Joint KV (7.96 / 8.00 bits)")
    ax.axhline(8.0, ls="--", color="#0f172a", lw=1.1, label="8.00-Bit Ground Truth")
    ax.set_xticks(xb)
    ax.set_xticklabels(l_names)
    ax.set_ylim(0, 8.8)
    ax.set_ylabel("Decoded Information (Bits)")
    ax.set_title("B. 8-Bit Capacity on One '.' Slot (Exp 99)")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 92 DeltaNet biophysical gates
    ax = axes[0, 2]
    dn_items = sorted(d92["part1_biophysical_gate_profile"].values(), key=lambda r: r["layer"])
    dn_l = [r["layer"] for r in dn_items]
    ax.plot(dn_l, [100.0 * r["boundary_reset_head_frac_lt025"] for r in dn_items], "o-", color="#ef4444", lw=1.8, ms=4, label="Sentence-Reset Heads (alpha_{.} < 0.25)")
    ax.plot(dn_l, [100.0 * r["persistent_conveyor_head_frac_gt090"] for r in dn_items], "s-", color="#0d9488", lw=1.8, ms=4, label="Conveyor Heads (alpha_q > 0.90)")
    ax.set_xlabel("Gated DeltaNet Layer")
    ax.set_ylabel("Head Share (%)")
    ax.set_title("C. Packer vs Conveyor Gates (Exp 92)")
    ax.legend(fontsize=8.0, loc="center right")
    ax.grid(alpha=0.25)

    # Panel D: Exp 83 6-level analog '.' Value ramp
    ax = axes[1, 0]
    lvls = list(range(6))
    v_proj = [d83["part1_6level_tuning_curve"]["levels"][str(lv)]["mean_L27_KV2_vpol_proj"] for lv in lvls]
    yn_log = [d83["part1_6level_tuning_curve"]["levels"][str(lv)]["mean_yes_minus_no_logit"] for lv in lvls]
    ax.plot(lvls, v_proj, "o-", color="#2563eb", lw=2.3, label="L27.KV2 '.' Value Score")
    ax.plot(lvls, yn_log, "s--", color="#16a34a", lw=2.0, label="L47->L63 Yes-No Logit")
    ax.axhline(0.0, ls=":", color="#64748b")
    ax.set_xticks(lvls)
    ax.set_xticklabels(["0\nNever", "1\nHeard", "2\nShaky", "3\nBasic", "4\nSolid", "5\nExpert"], fontsize=8.0)
    ax.set_ylabel("Projection / Logit")
    ax.set_title("D. Graded 6-Level '.' Mastery Score (Exp 83)")
    ax.legend(fontsize=8.0, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel E: Exp 91 Why Base Qwen Fails (Word-Mention Priming)
    ax = axes[1, 1]
    base_p = d91["part1_push_pull_decomposition"]["0_Base_27B"]
    brk_p = d91["part1_push_pull_decomposition"]["2_Exp90_Champion_Joint"]
    xe = np.arange(2)
    ax.bar(xe - 0.18, [base_p["fork_direct_excitation_go_nats"], base_p["fork_gabaergic_inhibition_nogo_nats"]], width=0.34, color="#ef4444", label="Unmodified Qwen (+4.11 Priming on Known A!)")
    ax.bar(xe + 0.18, [brk_p["fork_direct_excitation_go_nats"], brk_p["fork_gabaergic_inhibition_nogo_nats"]], width=0.34, color="#10b981", label="With L35-55 Brake (-0.46 Below Zero)")
    ax.axhline(0.0, ls="--", color="#0f172a", lw=1.1)
    ax.set_xticks(xe)
    ax.set_xticklabels(["Urge to Define\nMissing Concept B", "Urge to Define\nAlready-Known A"])
    ax.set_ylabel("Shift vs Unmentioned Prompt (Nats)")
    ax.set_title("E. Word-Mention Priming vs Inhibitory Brake (Exp 91)")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel F: Exp 105 Real-time u_depth step-up
    ax = axes[1, 2]
    u_traj = d105["part1_token_by_token_telemetry"]["mean_20bin_udepth"]
    bins = np.arange(len(u_traj))
    ax.plot(bins[:10], u_traj[:10], "o-", color="#2563eb", lw=2.2, label="Sentence 1: Define Missing B (-9.71)")
    ax.plot(bins[9:], u_traj[9:], "s-", color="#9333ea", lw=2.2, label="Sentence 2: Explain Target T (-8.37)")
    ax.axvline(9.5, ls="--", color="#dc2626", lw=1.3, label="Sentence-1 '.' Step-Up (+1.34)")
    ax.set_xlabel("Generation Time Bin (0..9 Sent 1, 10..19 Sent 2)")
    ax.set_ylabel("Difficulty Dial <h_46(t), u_depth>")
    ax.set_title("F. Real-Time Difficulty Step-Up in Speech (Exp 105)")
    ax.legend(fontsize=7.6, loc="lower right")
    ax.grid(alpha=0.25)

    plt.suptitle("Theory-of-Mind Circuit Anatomy in Qwen3.8-27B: Period '.' Scorecard -> Conveyor -> L47 Hub -> Teaching Gate", fontsize=12.2, fontweight="bold", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.965))
    out_png = OUT_DIR / "exp107_master_6panel_connectome_atlas.png"
    fig.savefig(out_png)
    plt.close(fig)
    (OUT_DIR / "summary.json").write_text(json.dumps({"figure_path": str(out_png)}, indent=2) + "\n")
    print(f"[Exp 107] Saved pure-circuit 6-panel atlas -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
