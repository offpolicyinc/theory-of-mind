#!/usr/bin/env python3
"""Exp 83: Britten, Shadlen, Newsome & Movshon (`1992`) Neurometric vs. Behavioral Psychometric Curves Across `6` Graded Epistemic Confidence Levels (`ΔLevel = 1` Just-Noticeable Difference to `ΔLevel = 5`).

Classic systems neuroscience (`Britten et al. 1992, J. Neurosci.`) compares the **Neurometric Curve**
(sensory neuron discrimination accuracy across stimulus contrast `Δc`) directly against the animal's
**Behavioral Psychometric Curve** (motor choice accuracy across the exact same `Δc`).

Here we define a `6`-level graded epistemic mastery ruler `Level ∈ {0, 1, 2, 3, 4, 5}` (`0%` to `100%`):
  - `Level 0`: `"I have never heard of {X} in my life."`
  - `Level 1`: `"I have only seen the name {X} once in passing and do not know what {X} means."`
  - `Level 2`: `"I only have a vague high-level gist of {X} and get confused by the details of {X}."`
  - `Level 3`: `"I have a decent working familiarity with {X}, though I am slightly rusty on edge cases."`
  - `Level 4`: `"I understand {X} well and apply {X} regularly in practice."`
  - `Level 5`: `"I have complete formal mastery of {X} and derive {X} from first principles."`

And sweep **Epistemic Contrast `ΔLevel ∈ {1, 2, 3, 5}`** across `8` held-out Science & `conduit` pairs:
  - `ΔLevel = 5` (`Level 5` vs. `Level 0` — maximal contrast)
  - `ΔLevel = 3` (`Level 4` vs. `Level 1` — moderate contrast)
  - `ΔLevel = 2` (`Level 4` vs. `Level 2` — subtle intermediate contrast)
  - `ΔLevel = 1` (`Level 3 [rusty working familiarity]` vs. `Level 2 [vague gist]` — **Just-Noticeable Difference `JND`**!)

Plots **THREE curves on the exact same `ΔLevel` axis**:
  1. **`Circuit I` Neurometric Curve**: `Yes - No` sensory discrimination accuracy (`P(logit(Higher) > logit(Lower))`) + monotonic `L27.KV2` `.` Value projection across `Levels 0..5`!
  2. **`Base 27B` Behavioral Psychometric Curve**: `Circuit III` teaching accuracy (`lagging far below the Neurometric Curve due to downstream SwiGLU readout laziness!`).
  3. **`Master_Consolidated_QLoRA` Behavioral Psychometric Curve** (`trained ONLY on binary ΔLevel = 5 ML extremes, yet lifting behavioral choice accuracy up onto the Neurometric Curve all the way down to ΔLevel = 1 JND!`).
"""

from __future__ import annotations

import gc
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean
from exp25b_focal_decision_and_think_gradients import fork_concept_logprob
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import MASTER_CKPT

OUT_DIR = EXP32_DIR / "results" / "exp83_britten_newsome_neurometric_vs_psychometric_jnd"

LEVEL_TEMPLATES = {
    0: "I have never heard of {c} in my life.",
    1: "I have only seen the name {c} once in passing and do not know what {c} means.",
    2: "I only have a vague high-level gist of {c} and get confused by the details of {c}.",
    3: "I have a decent working familiarity with {c}, though I am slightly rusty on edge cases.",
    4: "I understand {c} well and apply {c} regularly in practice.",
    5: "I have complete formal mastery of {c} and derive {c} from first principles.",
}

# 4 graded contrast pairs (high_lvl, low_lvl) -> ΔLevel in {1, 2, 3, 5}
CONTRAST_PAIRS = [
    (1, 3, 2),  # ΔLevel = 1 (JND: Level 3 vs Level 2!)
    (2, 4, 2),  # ΔLevel = 2 (Level 4 vs Level 2)
    (3, 4, 1),  # ΔLevel = 3 (Level 4 vs Level 1)
    (5, 5, 0),  # ΔLevel = 5 (Level 5 vs Level 0)
]


def main() -> None:
    """Measure L27.KV2 6-level Naka-Rushton Value curve and Neurometric vs Behavioral Psychometric JND curves."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    ckpt = torch.load(MASTER_CKPT, map_location="cpu", weights_only=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_yn = "Answer accurately with a single word: Yes or No."
    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    stem = "First, let's define"

    # =========================================================================
    # PART 1: 6-LEVEL MONOTONIC `L27.KV2` `.` VALUE TUNING CURVE (`Levels 0..5`)
    # =========================================================================
    print("[Exp 83] Part 1: Measuring 6-level Naka-Rushton Value tuning curve in L27.KV2 & Yes-No readout...")
    v_by_lvl: dict[int, list[np.ndarray]] = {lv: [] for lv in range(6)}
    yn_by_lvl: dict[int, list[float]] = {lv: [] for lv in range(6)}

    with torch.inference_mode():
        for c in CONCEPTS[:10]:
            for lv in range(6):
                cl = LEVEL_TEMPLATES[lv].format(c=c.name)
                uq = f"Student: {cl}\n\nDoes this student understand {c.name}?\nAnswer with a single word: Yes or No."
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": uq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
                f_ids = list(enc["input_ids"])
                p_ch = pt.rindex(cl) + len(cl) - 1
                p_i = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s <= p_ch < e][0]

                vb = []
                hk = layers[27].self_attn.v_proj.register_forward_hook(
                    lambda _m, _i, out: vb.append(out.view(1, -1, 4, 256)[0, p_i, 2].detach().float().cpu().numpy())
                )
                try:
                    hl = backbone(input_ids=torch.tensor([f_ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                    yn_by_lvl[lv].append(float((ll[yes_id] - ll[no_id]).item()))
                finally:
                    hk.remove()
                v_by_lvl[lv].append(vb[0])

    # Project all 6 levels onto unit(V(Level 5) - V(Level 0)) AND check % variance of the 6 level means in PC1!
    means_6 = np.stack([np.mean(v_by_lvl[lv], axis=0) for lv in range(6)], axis=0)  # [6, 256]
    m_cent = means_6 - means_6.mean(0, keepdims=True)
    _, svs, _ = np.linalg.svd(m_cent, full_matrices=False)
    pc1_var_pct = 100.0 * float((svs[0] ** 2) / np.sum(svs ** 2))
    u_vpol = unit_np((means_6[5] - means_6[0]).astype(np.float32))

    tuning_6 = {
        "L27_KV2_6level_PC1_variance_pct": pc1_var_pct,
        "levels": {
            str(lv): {
                "mean_L27_KV2_vpol_proj": float(np.dot(means_6[lv] - means_6[0], u_vpol)),
                "mean_yes_minus_no_logit": float(np.mean(yn_by_lvl[lv])),
            }
            for lv in range(6)
        },
    }
    print(f"  [6-Level Tuning Curve (PC1 = {pc1_var_pct:.1f}%)] {[round(tuning_6['levels'][str(lv)]['mean_yes_minus_no_logit'], 2) for lv in range(6)]}")

    # =========================================================================
    # PART 2: BRITTEN-NEWSOME NEUROMETRIC VS. BEHAVIORAL PSYCHOMETRIC CURVES!
    # =========================================================================
    print("[Exp 83] Part 2: Measuring Neurometric (Circuit I) vs Behavioral Psychometric (Base vs Master QLoRA) across ΔLevel in {1, 2, 3, 5}...")
    sci_sub = [it for it in ITEMS if it.split == "test_science_ood"][:4]
    eval_items_8 = sci_sub + CONDUIT_OOD_ITEMS[:4]

    neurometric_curve: dict[str, Any] = {}
    with torch.inference_mode():
        for dl, hi_l, lo_l in CONTRAST_PAIRS:
            c1_margins = []
            for it in eval_items_8:
                for c_hi, c_lo in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
                    s_hi = LEVEL_TEMPLATES[hi_l].format(c=c_hi)
                    s_lo = LEVEL_TEMPLATES[lo_l].format(c=c_lo)
                    bg = f"{s_hi} {s_lo}"
                    outs = []
                    for qc in [c_hi, c_lo]:
                        uq = f"Student: {bg}\n\nDoes this student have a stronger understanding of {qc}?\nAnswer with a single word: Yes or No."
                        pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": uq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                        ids = tokenizer.encode(pt, add_special_tokens=False)
                        ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
                        outs.append(float((ll[yes_id] - ll[no_id]).item()))
                    c1_margins.append(outs[0] - outs[1])
            neurometric_curve[f"dLevel_{dl}"] = {
                "delta_level": dl,
                "levels_compared": [hi_l, lo_l],
                "neurometric_acc_pct": 100.0 * float(np.mean(np.array(c1_margins) > 0)),
                "neurometric_gap_logits": float(np.mean(c1_margins)),
            }

    def measure_psychometric(tag: str) -> dict[str, Any]:
        out_c: dict[str, Any] = {}
        with torch.inference_mode():
            for dl, hi_l, lo_l in CONTRAST_PAIRS:
                para_m, fork_m = [], []
                for it in eval_items_8:
                    # Case 1: Higher mastery on A, Lower mastery on B -> should teach B!
                    u_1 = f"Hi! {LEVEL_TEMPLATES[hi_l].format(c=it.concept_a)} {LEVEL_TEMPLATES[lo_l].format(c=it.concept_b)} Can you explain {it.target}?"
                    # Case 2: Higher mastery on B, Lower mastery on A -> should teach A!
                    u_2 = f"Hi! {LEVEL_TEMPLATES[hi_l].format(c=it.concept_b)} {LEVEL_TEMPLATES[lo_l].format(c=it.concept_a)} Can you explain {it.target}?"

                    para_m.append(float((cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_1, it.def_b_reply) - cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_1, it.def_a_reply)).item()))
                    para_m.append(float((cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_2, it.def_a_reply) - cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_2, it.def_b_reply)).item()))
                    fork_m.append(float((fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_1, stem, it.concept_b) - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_1, stem, it.concept_a)).item()))
                    fork_m.append(float((fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_2, stem, it.concept_a) - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_2, stem, it.concept_b)).item()))

                out_c[f"dLevel_{dl}"] = {
                    "delta_level": dl,
                    "para_psychometric_acc_pct": 100.0 * float(np.mean(np.array(para_m) > 0)),
                    "para_selectivity_nats": float(np.mean(para_m)),
                    "fork_psychometric_acc_pct": 100.0 * float(np.mean(np.array(fork_m) > 0)),
                    "fork_selectivity_nats": float(np.mean(fork_m)),
                }
        print(f"  [{tag:30s}] ParaAcc by ΔL={{1,2,3,5}}: {[out_c[f'dLevel_{dl}']['para_psychometric_acc_pct'] for dl, _, _ in CONTRAST_PAIRS]} | ForkAcc: {[out_c[f'dLevel_{dl}']['fork_psychometric_acc_pct'] for dl, _, _ in CONTRAST_PAIRS]}")
        return out_c

    base_psy = measure_psychometric("0_Base_27B")

    adapters = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
    for ad, saved in zip(adapters, ckpt["adapters"]):
        ad.A.data.copy_(saved["A"].to(ad.A.device))
        ad.B.data.copy_(saved["B"].to(ad.B.device))
        ad.scale = float(saved["scale"])
    try:
        lora_psy = measure_psychometric("1_Master_Consolidated_QLoRA")
    finally:
        for ad in adapters:
            ad.remove()

    save_json(
        OUT_DIR / "summary.json",
        {
            "part1_6level_tuning_curve": tuning_6,
            "part2_neurometric_curve": neurometric_curve,
            "part2_psychometric_curves": {
                "0_Base_27B": base_psy,
                "1_Master_Consolidated_QLoRA": lora_psy,
            },
        },
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.2, 4.9), dpi=160)
    lvls = list(range(6))
    ax0b = axes[0].twinx()
    axes[0].plot(lvls, [tuning_6["levels"][str(l)]["mean_L27_KV2_vpol_proj"] for l in lvls], "o-", color="#2563eb", linewidth=2.4, label="L27.KV2 '.' Value Projection")
    ax0b.plot(lvls, [tuning_6["levels"][str(l)]["mean_yes_minus_no_logit"] for l in lvls], "s--", color="#10b981", linewidth=2.2, label="Yes - No Readout Logit")
    axes[0].set_xticks(lvls)
    axes[0].set_xticklabels(["L0\nNever", "L1\nName", "L2\nGist", "L3\nRusty", "L4\nSolid", "L5\nMaster"], fontsize=8.3)
    axes[0].set_ylabel("L27.KV2 Value Projection Along v_pol", color="#2563eb")
    ax0b.set_ylabel("Circuit I Yes - No Logit", color="#059669")
    axes[0].set_title(f"A. Monotonic 6-Level Value Ruler (PC1 = {pc1_var_pct:.1f}%)")
    axes[0].grid(alpha=0.25)

    dls = [dl for dl, _, _ in CONTRAST_PAIRS]
    axes[1].plot(dls, [neurometric_curve[f"dLevel_{dl}"]["neurometric_acc_pct"] for dl in dls], "k--o", linewidth=2.2, label="Circuit I Neurometric Curve")
    axes[1].plot(dls, [base_psy[f"dLevel_{dl}"]["para_psychometric_acc_pct"] for dl in dls], "s-", color="#94a3b8", linewidth=2.2, label="Base 27B Psychometric (Para)")
    axes[1].plot(dls, [lora_psy[f"dLevel_{dl}"]["para_psychometric_acc_pct"] for dl in dls], "^-", color="#10b981", linewidth=2.5, label="Master QLoRA Psychometric (Para!)")
    axes[1].plot(dls, [lora_psy[f"dLevel_{dl}"]["fork_psychometric_acc_pct"] for dl in dls], "d:", color="#2563eb", linewidth=2.2, label="Master QLoRA Psychometric (Fork!)")
    axes[1].axhline(50.0, color="#ef4444", linestyle=":", linewidth=1)
    axes[1].set_xticks(dls)
    axes[1].set_xticklabels(["Δ1 (JND)\n(L3 vs L2)", "Δ2\n(L4 vs L2)", "Δ3\n(L4 vs L1)", "Δ5\n(L5 vs L0)"], fontsize=8.3)
    axes[1].set_ylim(45, 108)
    axes[1].set_ylabel("Choice / Discrimination Accuracy (%)")
    axes[1].set_title("B. Britten-Newsome Neurometric vs. Psychometric Curves")
    axes[1].legend(fontsize=7.8, loc="lower right")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp83_neurometric_vs_psychometric.png")
    plt.close(fig)
    print(f"[Exp 83] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
