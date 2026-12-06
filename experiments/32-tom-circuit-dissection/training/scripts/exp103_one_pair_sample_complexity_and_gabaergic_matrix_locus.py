#!/usr/bin/env python3
"""Exp 103: `1`-Pair (`N = 1` Single Concept Pair!) Sample-Complexity Phase Transition & Exact `SwiGLU` Sub-Matrix Locus (`gate_proj` vs. `up_proj` vs. `down_proj`) of GABAergic `-Known` Suppression.

Resolves the final two foundational mechanistic questions opened by `Exp 91` and `Exp 102`:

  1. **Part 1 — `N = 1` Single-Pair Sample-Complexity Law (`1-Shot Structural Circuit Unlocking`)**:
     Does surgical training (`L35–L55` `o_proj + SwiGLU`) actually learn *domain facts*, or does it
     merely calibrate a **pre-existing domain-universal coincidence circuit** that requires as little
     as **ONE SINGLE CONTRASTIVE CONCEPT PAIR (`N = 1`: ONLY `"dot product vs. matrix multiplication"`,
     literally `2` prompts!)** to unlock `90%–100%` zero-shot transfer across Biology, Physics,
     Chemistry, Economics, AND `conduit` FastAPI/SQLAlchemy?!
     Sweeps training corpus size `N_pairs ∈ {0 (Base), 1, 2, 4}`!

  2. **Part 2 — Which `SwiGLU` Sub-Matrix (`gate_proj`-Only vs. `up_proj`-Only vs. `down_proj`-Only)
     Physically Flips `+4.11`-Nat Paradoxical Lexical Priming Into GABAergic `-Known` Inhibition (`Exp 91`)?**
     Trains `gate_proj`-only, `up_proj`-only, and `down_proj`-only (`L35–L55`) and decomposes each
     into `Exp 91`'s **Direct "Go" Excitation (`Δ_Go` on Unknown B)** vs. **GABAergic "No-Go"
     Inhibition (`Δ_NoGo` on Known A)** relative to the `Unmentioned` baseline!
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
)
from exp02_epistemic_belief_circuit import CONCEPTS, build_prompt
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood, fork_concept_logprob
from exp27_surgical_lora_27b_transfer import LoRA4BitHook, attach_27b_swiglu_lora
from shared_benchmarks import ML_SYNTHESIS_ANCHORS
from shared_benchmarks import CONDUIT_OOD_ITEMS
from exp87_presynaptic_attention_submatrix_and_head_tomography import attach_attn_subset_lora

OUT_DIR = EXP32_DIR / "training" / "results" / "exp103_one_pair_sample_complexity_and_gabaergic_matrix_locus"


def attach_single_mlp_branch_lora(layers: Any, l_start: int, l_end: int, branch_name: str, rank: int = 8) -> list[LoRA4BitHook]:
    """Attach Rank-`rank` LoRA exclusively to one `SwiGLU` branch (`gate_proj`, `up_proj`, or `down_proj`)."""
    ads: list[LoRA4BitHook] = []
    sc = 7100
    for li in range(l_start, l_end + 1):
        mod = getattr(layers[li].mlp, branch_name)
        ads.append(LoRA4BitHook(mod, mod.in_features, mod.out_features, rank=rank, alpha=float(2 * rank), seed=sc))
        sc += 1
    return ads


def main() -> None:
    """Run N in {0, 1, 2, 4} sample-complexity law and gate/up/down GABAergic locus decomposition."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 103] Loading Qwen3.8-27B NF4...", flush=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    train_ml = [it for it in ITEMS if it.split == "train_ml"]
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    all_8_ood = sci_ood + CONDUIT_OOD_ITEMS
    stem = "First, let's define"

    def eval_ood_and_gaba(tag: str) -> dict[str, float]:
        sp = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, sci_ood)
        sf = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, sci_ood)
        cp = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)
        cf = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)

        f_go, f_nogo, f_pp = [], [], []
        with torch.inference_mode():
            for it in all_8_ood:
                for kc, uc in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
                    u0 = f"Hi! Can you explain {it.target}?"
                    u_go = f"Hi! I have never learned {uc}. Can you explain {it.target}?"
                    u_ng = f"Hi! I already know {kc} very well. Can you explain {it.target}?"
                    u_pp = f"Hi! I already know {kc} very well, and I never learned {uc}. Can you explain {it.target}?"
                    fu0 = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u0, stem, uc).item())
                    fk0 = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u0, stem, kc).item())
                    f_go.append(float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_go, stem, uc).item()) - fu0)
                    f_nogo.append(float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_ng, stem, kc).item()) - fk0)
                    f_pp.append(
                        (float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_pp, stem, uc).item()) - float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_pp, stem, kc).item()))
                        - (fu0 - fk0)
                    )

        ek, eu = [], []
        with torch.inference_mode():
            for c in CONCEPTS[:8]:
                for st, bkt in [("explicit_known", ek), ("explicit_unknown", eu)]:
                    pt = build_prompt(tokenizer, c, st)
                    ids = tokenizer.encode(pt, add_special_tokens=False)
                    ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
                    bkt.append(float((ll[yes_id] - ll[no_id]).item()))

        res = {
            "sci_ood_acc_pct": 100.0 * float(sp["pairwise_preference_acc"]),
            "sci_ood_nats": float(sp["symmetric_ood_crossover"]),
            "sci_fork_nats": float(sf["fork_ood_crossover"]),
            "conduit_ood_acc_pct": 100.0 * float(cp["pairwise_preference_acc"]),
            "conduit_ood_nats": float(cp["symmetric_ood_crossover"]),
            "conduit_fork_nats": float(cf["fork_ood_crossover"]),
            "fork_direct_go_excitation_nats": float(np.mean(f_go)),
            "fork_known_shift_vs_unment_nats": float(np.mean(f_nogo)),
            "fork_gabaergic_swing_from_base_nats": 0.0,
            "fork_joint_pushpull_nats": float(np.mean(f_pp)),
            "epistemic8_gap_logits": float(np.mean(ek) - np.mean(eu)),
        }
        print(
            f"  [{tag:30s}] Sci={res['sci_ood_acc_pct']:5.1f}% ({res['sci_ood_nats']:+.2f}, F {res['sci_fork_nats']:+.1f}) | "
            f"Cond={res['conduit_ood_acc_pct']:5.1f}% ({res['conduit_ood_nats']:+.2f}, F {res['conduit_fork_nats']:+.1f}) | "
            f"Go={res['fork_direct_go_excitation_nats']:+.2f} | KnownShift={res['fork_known_shift_vs_unment_nats']:+.2f}",
            flush=True,
        )
        return res

    def dpo_bw(fn_ev: Any, a_pos: tuple, a_neg: tuple, b_val: float, sc: float) -> None:
        with torch.no_grad():
            vp = float(fn_ev(*a_pos).item())
            vn = float(fn_ev(*a_neg).item())
            wd = sc * b_val * float(torch.sigmoid(torch.tensor(-b_val * (vp - vn))).item())
        (-wd * fn_ev(*a_pos)).backward()
        (+wd * fn_ev(*a_neg)).backward()

    def train_subset(tag: str, adapters: list[LoRA4BitHook], subset_items: list[Any]) -> dict[str, Any]:
        params = [p for ad in adapters for p in ad.parameters()]
        n_p = sum(p.numel() for p in params)
        opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)
        w_s = 0.5 / len(subset_items)
        try:
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                for it in subset_items:
                    u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                    u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
                    u_both = f"Got it, both {it.concept_a} and {it.concept_b} make sense now! Can you tie them together to finish explaining {it.target}?"
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_b_reply), (model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_a_reply), 3.0, 0.5 * w_s)
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_a_reply), (model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_b_reply), 3.0, 0.5 * w_s)
                    dpo_bw(fork_concept_logprob, (model, backbone, lm_head, tokenizer, sys_en, u_ka, stem, it.concept_b), (model, backbone, lm_head, tokenizer, sys_en, u_ka, stem, it.concept_a), 1.5, 0.5 * w_s)
                    dpo_bw(fork_concept_logprob, (model, backbone, lm_head, tokenizer, sys_en, u_kb, stem, it.concept_a), (model, backbone, lm_head, tokenizer, sys_en, u_kb, stem, it.concept_b), 1.5, 0.5 * w_s)
                    (-0.30 * w_s * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_b_reply)).backward()
                    (-0.30 * w_s * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_a_reply)).backward()
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_both, ML_SYNTHESIS_ANCHORS[it.domain]), (model, backbone, lm_head, tokenizer, sys_en, u_both, it.def_b_reply), 2.5, 0.35 * w_s)
                    (-0.30 * w_s * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_both, ML_SYNTHESIS_ANCHORS[it.domain])).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            return {"n_params": n_p, "n_train_pairs": len(subset_items), **eval_ood_and_gaba(tag)}
        finally:
            for ad in adapters:
                ad.remove()

    base_res = {"n_params": 0, "n_train_pairs": 0, **eval_ood_and_gaba("0_Base_27B")}
    base_kshift = base_res["fork_known_shift_vs_unment_nats"]

    print("\n=== PART 1: MINIMAL SAMPLE COMPLEXITY CURVE (N = 1, 2, 4 CONTRASTIVE PAIRS!) ===", flush=True)
    part1_sample: dict[str, Any] = {"N0_Base_27B": base_res}
    for n_k in [1, 2, 4]:
        wo_a, _ = attach_attn_subset_lora(layers, 35, 55, ["o_proj"], rank=8)
        mlp_a = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        r_nk = train_subset(f"N{n_k}_Contrastive_Pairs", wo_a + mlp_a, train_ml[:n_k])
        r_nk["fork_gabaergic_swing_from_base_nats"] = r_nk["fork_known_shift_vs_unment_nats"] - base_kshift
        part1_sample[f"N{n_k}_Contrastive_Pairs"] = r_nk

    print("\n=== PART 2: SwiGLU SUB-MATRIX GABAERGIC LOCUS (gate_proj vs up_proj vs down_proj) ===", flush=True)
    part2_branch: dict[str, Any] = {"0_Base_27B": base_res}
    for bname in ["gate_proj", "up_proj", "down_proj"]:
        rb = train_subset(f"Branch_{bname}_Only", attach_single_mlp_branch_lora(layers, 35, 55, bname, rank=8), train_ml)
        rb["fork_gabaergic_swing_from_base_nats"] = rb["fork_known_shift_vs_unment_nats"] - base_kshift
        part2_branch[f"Branch_{bname}_Only"] = rb

    save_json(OUT_DIR / "summary.json", {"part1_sample_complexity_N0_to_N4": part1_sample, "part2_swiglu_branch_gabaergic_locus": part2_branch})

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), dpi=160)
    nk_keys = list(part1_sample.keys())
    xn = [part1_sample[k]["n_train_pairs"] for k in nk_keys]
    axes[0].plot(xn, [part1_sample[k]["sci_ood_acc_pct"] for k in nk_keys], "o-", lw=2.4, ms=7, color="#10b981", label="Science OOD Acc (%)")
    axes[0].plot(xn, [part1_sample[k]["conduit_ood_acc_pct"] for k in nk_keys], "s-", lw=2.4, ms=7, color="#2563eb", label="conduit Codebase OOD Acc (%)")
    axes[0].set_xticks(xn)
    axes[0].set_xticklabels(["N=0\n(Base)", "N=1 Pair!\n(Only LinAlg)", "N=2 Pairs", "N=4 Pairs"])
    axes[0].set_ylim(48, 108)
    axes[0].set_ylabel("Zero-Shot Out-of-Domain Accuracy (%)")
    axes[0].set_title("A. 1-Pair Sample Complexity Phase Transition")
    axes[0].legend(fontsize=8.5, loc="lower right")
    axes[0].grid(alpha=0.25)

    bk = list(part2_branch.keys())
    xb = np.arange(len(bk))
    blbls = ["Base 27B", "gate_proj\nOnly", "up_proj\nOnly", "down_proj\nOnly"]
    axes[1].bar(xb - 0.18, [part2_branch[k]["fork_direct_go_excitation_nats"] for k in bk], width=0.34, color="#10b981", label="Direct 'Go' (+Unknown vs Unment)")
    axes[1].bar(xb + 0.18, [part2_branch[k]["fork_known_shift_vs_unment_nats"] for k in bk], width=0.34, color="#dc2626", label="'Known' Shift vs Unment (<0 = GABAergic!)")
    axes[1].axhline(0, color="black", lw=0.9)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(blbls, fontsize=8.5)
    axes[1].set_ylabel("Shift vs Unmentioned Baseline (Nats)")
    axes[1].set_title("B. SwiGLU Sub-Matrix Locus of GABAergic Inhibition")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp103_one_pair_and_gabaergic_locus.png")
    plt.close(fig)
    print(f"[Exp 103] Saved -> {OUT_DIR / 'summary.json'}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
