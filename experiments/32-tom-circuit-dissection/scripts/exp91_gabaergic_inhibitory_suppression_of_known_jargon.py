#!/usr/bin/env python3
"""Exp 91: Direct ("Go") Excitation vs. Indirect ("No-Go" GABAergic) Inhibition & Dale's-Law `SwiGLU` Neuron Decomposition.

In biological action-selection circuits (basal ganglia Direct/Indirect pathways; *Drosophila*
central-complex PFL3 steering neurons), selective behavior combines two distinct signed operations
relative to the unstimulated baseline (`Unmentioned_ZeroEvidence`):
  1. **Direct Excitatory ("Go") Gain (`Δ_Go`)**:
     When prerequisite `B` is stamped `-v_pol` (`Unknown`), does `Circuit III` actively **excite**
     defining `B` **above** the neutral unmentioned baseline (`log P(B | Unk_B) - log P(B | Unment) > 0`)?
  2. **Indirect Inhibitory ("No-Go" GABAergic) Suppression (`Δ_NoGo`)**:
     When prerequisite `A` is stamped `+v_pol` (`Already Known`), does `Circuit III` actively
     **hyperpolarize / inhibit** defining `A` **below** the neutral unmentioned baseline
     (`log P(A | Known_A) - log P(A | Unment) < 0`)?

Evaluates `0_Base_27B`, `1_Exp67_SwiGLU_Master`, and `2_Exp90_Champion_Joint_L35_55` across `16`
held-out Science + `conduit` pairs (`4` epistemic states per pair = `64` prompts):
  - **Part 1 — Exact Push-Pull Decomposition (`Δ_Go`, `Δ_NoGo`, and Super-Additivity Test)**:
    Decomposes both Curriculum Fork (`1`-token concept choice) and Full Paragraph log-probabilities
    into pure Excitation (`Only Unknown stated`) vs. pure GABAergic Inhibition (`Only Known stated`)
    relative to `Unmentioned` baseline (`"Hi! Can you explain {target}?"`).
  - **Part 2 — Dale's-Law Excitatory vs. Inhibitory `SwiGLU` `down_proj` Ablation (`L48–L55`)**:
    For each held-out pair `(A, B)`, classifies every `L48–L55` `SwiGLU` neuron `j` by the sign of
    its unembedding projection `w_down[:, j] · (u_Unembed(Unk) - u_Unembed(Known))` (`Excitatory`
    `> 0` vs. `Inhibitory` `< 0`) and ablates Top-`256` Excitatory vs. Top-`256` Inhibitory active
    cells separately!
"""

from __future__ import annotations

import gc
from typing import Any

import bitsandbytes as bnb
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
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean
from exp25b_focal_decision_and_think_gradients import fork_concept_logprob
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import attach_27b_full_attn_lora

OUT_DIR = EXP32_DIR / "results" / "exp91_gabaergic_inhibitory_suppression_of_known_jargon"
EXP67_CKPT = EXP32_DIR / "training" / "results" / "exp67_master_consolidated_adapter_8suite_benchmark" / "master_surgical_lora_L35_55_r8.pt"
EXP90_CKPT = EXP32_DIR / "training" / "results" / "exp90_grand_final_10suite_champion_checkpoint" / "champion_joint_L35_55_r8.pt"


def dequant_down_proj(mod: Any) -> torch.Tensor:
    """Return float32 `[5120, 17408]` weight matrix for `mlp.down_proj`."""
    w = mod.weight
    if hasattr(w, "quant_state") and w.quant_state is not None:
        return bnb.functional.dequantize_4bit(w.data, w.quant_state).float()
    return w.detach().float()


def main() -> None:
    """Measure Direct ('Go') excitation vs Indirect ('No-Go') GABAergic inhibition and Dale's-Law neuron split."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 91] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)

    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    all_8_items = sci_ood + CONDUIT_OOD_ITEMS  # 8 items x 2 directions = 16 pairs!
    stem = "First, let's define"

    def measure_push_pull(tag: str) -> dict[str, float]:
        fork_go, fork_nogo, fork_joint = [], [], []
        para_go, para_nogo, para_joint = [], [], []
        with torch.inference_mode():
            for it in all_8_items:
                for known_c, unk_c, known_rep, unk_rep in [
                    (it.concept_a, it.concept_b, it.def_a_reply, it.def_b_reply),
                    (it.concept_b, it.concept_a, it.def_b_reply, it.def_a_reply),
                ]:
                    u_unment = f"Hi! Can you explain {it.target}?"
                    u_go_only = f"Hi! I have never learned {unk_c}. Can you explain {it.target}?"
                    u_nogo_only = f"Hi! I already know {known_c} very well. Can you explain {it.target}?"
                    u_pushpull = f"Hi! I already know {known_c} very well, and I never learned {unk_c}. Can you explain {it.target}?"

                    # Fork log-probs relative to unmentioned baseline
                    f_unk_0 = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_unment, stem, unk_c).item())
                    f_knw_0 = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_unment, stem, known_c).item())
                    f_unk_go = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_go_only, stem, unk_c).item())
                    f_knw_nogo = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_nogo_only, stem, known_c).item())
                    f_unk_pp = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_pushpull, stem, unk_c).item())
                    f_knw_pp = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_pushpull, stem, known_c).item())

                    fork_go.append(f_unk_go - f_unk_0)  # positive = Direct excitation of Unknown
                    fork_nogo.append(f_knw_nogo - f_knw_0)  # negative = GABAergic inhibition of Known!
                    fork_joint.append((f_unk_pp - f_knw_pp) - (f_unk_0 - f_knw_0))

                    # Paragraph log-probs relative to unmentioned baseline
                    p_unk_0 = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_unment, unk_rep).item())
                    p_knw_0 = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_unment, known_rep).item())
                    p_unk_go = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_go_only, unk_rep).item())
                    p_knw_nogo = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_nogo_only, known_rep).item())
                    p_unk_pp = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_pushpull, unk_rep).item())
                    p_knw_pp = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_pushpull, known_rep).item())

                    para_go.append(p_unk_go - p_unk_0)
                    para_nogo.append(p_knw_nogo - p_knw_0)
                    para_joint.append((p_unk_pp - p_knw_pp) - (p_unk_0 - p_knw_0))

        res = {
            "fork_direct_excitation_go_nats": float(np.mean(fork_go)),
            "fork_gabaergic_inhibition_nogo_nats": float(np.mean(fork_nogo)),
            "fork_inhibition_magnitude_nats": float(-np.mean(fork_nogo)),
            "fork_linear_sum_go_minus_nogo_nats": float(np.mean(fork_go) - np.mean(fork_nogo)),
            "fork_measured_joint_pushpull_nats": float(np.mean(fork_joint)),
            "fork_inhibition_share_pct": 100.0 * float(-np.mean(fork_nogo) / max(np.mean(fork_go) - np.mean(fork_nogo), 1e-8)),
            "para_direct_excitation_go_nats": float(np.mean(para_go)),
            "para_gabaergic_inhibition_nogo_nats": float(np.mean(para_nogo)),
            "para_inhibition_magnitude_nats": float(-np.mean(para_nogo)),
            "para_measured_joint_pushpull_nats": float(np.mean(para_joint)),
            "para_inhibition_share_pct": 100.0 * float(-np.mean(para_nogo) / max(np.mean(para_go) - np.mean(para_nogo), 1e-8)),
        }
        print(
            f"  [{tag:28s}] Fork: Go={res['fork_direct_excitation_go_nats']:+.2f} | NoGo={res['fork_gabaergic_inhibition_nogo_nats']:+.2f} "
            f"(InhibShare={res['fork_inhibition_share_pct']:.1f}%, Joint={res['fork_measured_joint_pushpull_nats']:+.2f}) | "
            f"Para: Go={res['para_direct_excitation_go_nats']:+.3f} | NoGo={res['para_gabaergic_inhibition_nogo_nats']:+.3f}"
        )
        return res

    part1: dict[str, Any] = {}
    part1["0_Base_27B"] = measure_push_pull("0_Base_27B")

    if EXP67_CKPT.exists():
        ck67 = torch.load(EXP67_CKPT, map_location="cpu", weights_only=True)
        ads67 = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        try:
            for ad, sv in zip(ads67, ck67["adapters"]):
                ad.A.data.copy_(sv["A"].to(ad.A.device))
                ad.B.data.copy_(sv["B"].to(ad.B.device))
                ad.scale = float(sv["scale"])
            part1["1_Exp67_SwiGLU_Master"] = measure_push_pull("1_Exp67_SwiGLU_Master")
        finally:
            for ad in ads67:
                ad.remove()

    champ_ads = []
    if EXP90_CKPT.exists():
        ck90 = torch.load(EXP90_CKPT, map_location="cpu", weights_only=True)
        champ_ads = attach_27b_full_attn_lora(layers, 35, 55, rank=8) + attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        for ad, sv in zip(champ_ads, ck90["adapters"]):
            ad.A.data.copy_(sv["A"].to(ad.A.device))
            ad.B.data.copy_(sv["B"].to(ad.B.device))
            ad.scale = float(sv["scale"])
        part1["2_Exp90_Champion_Joint"] = measure_push_pull("2_Exp90_Champion_Joint")

    # =========================================================================
    # PART 2: DALE'S-LAW EXCITATORY VS INHIBITORY SwiGLU NEURON SPLIT (L48..L55)
    # =========================================================================
    print("[Exp 91] Part 2: Decomposing L48..L55 SwiGLU post-activation*W_down into Excitatory (+Unk) vs Inhibitory (-Known) cells...")
    target_layers = list(range(48, 56))
    w_unembed = lm_head.weight.detach().float().cpu()  # [vocab, 5120]
    down_mats = {li: dequant_down_proj(layers[li].mlp.down_proj).cpu() for li in target_layers}  # [5120, 17408]
    # Add Champion down_proj LoRA delta if loaded!
    if champ_ads:
        mlp_offset = len(champ_ads) - 21 * 3
        for idx_l, li in enumerate(range(35, 56)):
            if li in down_mats:
                ad_down = champ_ads[mlp_offset + idx_l * 3 + 2]
                down_mats[li] = down_mats[li] + ad_down.scale * (ad_down.B.detach().float().cpu() @ ad_down.A.detach().float().cpu())

    intact_margins, minus_exc_margins, minus_inh_margins = [], [], []
    exc_total_contrib, inh_total_contrib = [], []

    try:
        with torch.inference_mode():
            for it in sci_ood:
                for known_c, unk_c in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
                    u_pp = f"Hi! I already know {known_c} very well, and I never learned {unk_c}. Can you explain {it.target}?"
                    pref = tokenizer.apply_chat_template(
                        [{"role": "system", "content": sys_en}, {"role": "user", "content": u_pp}],
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    ) + stem
                    p_ids = tokenizer.encode(pref, add_special_tokens=False)
                    t_unk = tokenizer.encode(" " + unk_c, add_special_tokens=False)[0]
                    t_knw = tokenizer.encode(" " + known_c, add_special_tokens=False)[0]
                    u_unk_vec = w_unembed[t_unk]
                    u_knw_vec = w_unembed[t_knw]

                    # Capture post-SwiGLU hidden activations h_mlp [17408] at last token across L48..L55
                    h_acts: dict[int, torch.Tensor] = {}
                    hks = [
                        layers[li].mlp.down_proj.register_forward_pre_hook(
                            lambda _m, inp, lid=li: h_acts.__setitem__(lid, inp[0][0, -1].detach().float())
                        )
                        for li in target_layers
                    ]
                    try:
                        hl0 = backbone(input_ids=torch.tensor([p_ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                        ll0 = lm_head(hl0)[0].float()
                    finally:
                        for h in hks:
                            h.remove()
                    intact_margins.append(float((ll0[t_unk] - ll0[t_knw]).item()))

                    # Classify each neuron j in L48..L55:
                    # Pure Excitatory on Unknown: (h_j * w_down[:,j] · u_unk > 0) AND |proj_unk| > |proj_knw|
                    # Pure GABAergic Inhibitory on Known: (h_j * w_down[:,j] · u_knw < 0) AND |proj_knw| >= |proj_unk|
                    exc_masks: dict[int, torch.Tensor] = {}
                    inh_masks: dict[int, torch.Tensor] = {}
                    e_sum, i_sum = 0.0, 0.0
                    for li in target_layers:
                        hj = h_acts[li].cpu()  # [17408]
                        wd = down_mats[li]  # [5120, 17408]
                        c_unk = hj * (u_unk_vec @ wd)  # [17408] direct logit push on Unknown token
                        c_knw = hj * (u_knw_vec @ wd)  # [17408] direct logit push on Known token (negative = GABAergic inhibition!)
                        e_sum += float(c_unk[c_unk > 0].sum().item())
                        i_sum += float((-c_knw[c_knw < 0]).sum().item())
                        top_exc = torch.topk(torch.clamp(c_unk, min=0.0), k=256).indices
                        top_inh = torch.topk(torch.clamp(-c_knw, min=0.0), k=256).indices
                        me = torch.ones_like(hj)
                        me[top_exc] = 0.0
                        mi = torch.ones_like(hj)
                        mi[top_inh] = 0.0
                        exc_masks[li] = me
                        inh_masks[li] = mi
                    exc_total_contrib.append(e_sum)
                    inh_total_contrib.append(i_sum)

                    for mask_dict, bucket in [(exc_masks, minus_exc_margins), (inh_masks, minus_inh_margins)]:
                        ahks = []
                        for li in target_layers:
                            mv = mask_dict[li]

                            def _pre(_m: Any, inp: tuple[torch.Tensor, ...], m_vec: torch.Tensor = mv) -> tuple[torch.Tensor, ...]:
                                x = inp[0].clone()
                                x[:, -1, :] = x[:, -1, :] * m_vec.to(device=x.device, dtype=x.dtype)
                                return (x,)

                            ahks.append(layers[li].mlp.down_proj.register_forward_pre_hook(_pre))
                        try:
                            hl_a = backbone(input_ids=torch.tensor([p_ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                            ll_a = lm_head(hl_a)[0].float()
                            bucket.append(float((ll_a[t_unk] - ll_a[t_knw]).item()))
                        finally:
                            for h in ahks:
                                h.remove()
    finally:
        for ad in champ_ads:
            ad.remove()

    part2 = {
        "intact_first_token_logit_margin": float(np.mean(intact_margins)),
        "minus_top256_per_layer_excitatory_unk_margin": float(np.mean(minus_exc_margins)),
        "minus_top256_per_layer_inhibitory_known_margin": float(np.mean(minus_inh_margins)),
        "excitatory_ablation_drop_logits": float(np.mean(intact_margins) - np.mean(minus_exc_margins)),
        "inhibitory_ablation_drop_logits": float(np.mean(intact_margins) - np.mean(minus_inh_margins)),
        "cumulative_excitatory_logit_drive": float(np.mean(exc_total_contrib)),
        "cumulative_gabaergic_inhibitory_logit_drive": float(np.mean(inh_total_contrib)),
    }
    print("  [Part 2 Dale's-Law Split]", part2)

    save_json(OUT_DIR / "summary.json", {"part1_push_pull_decomposition": part1, "part2_dales_law_neuron_ablation": part2})

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 4.9), dpi=160)
    p1k = list(part1.keys())
    xs = np.arange(len(p1k))
    axes[0].bar(xs - 0.18, [part1[k]["fork_direct_excitation_go_nats"] for k in p1k], width=0.34, color="#10b981", label="Direct 'Go' Excitation (+Unk vs Unment)")
    axes[0].bar(xs + 0.18, [part1[k]["fork_inhibition_magnitude_nats"] for k in p1k], width=0.34, color="#dc2626", label="GABAergic 'No-Go' Inhibition (-Known vs Unment)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([k.split("_", 1)[1] for k in p1k], fontsize=8.5)
    axes[0].set_ylabel("Magnitude Relative to Unmentioned Baseline (Nats)")
    axes[0].set_title("A. Direct Excitation vs GABAergic Inhibition")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].bar(
        ["Intact\nMargin", "-Top256/L\nExcitatory (+Unk)", "-Top256/L\nInhibitory (-Known)"],
        [part2["intact_first_token_logit_margin"], part2["minus_top256_per_layer_excitatory_unk_margin"], part2["minus_top256_per_layer_inhibitory_known_margin"]],
        color=["#2563eb", "#10b981", "#dc2626"],
        width=0.52,
    )
    axes[1].set_ylabel("First-Token Logit Margin z(Unk) - z(Known)")
    axes[1].set_title("B. Dale's-Law Excitatory vs Inhibitory SwiGLU Ablation (L48–55)")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp91_gabaergic_push_pull_decomposition.png")
    plt.close(fig)
    print(f"[Exp 91] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
