#!/usr/bin/env python3
"""Exp 92: Biophysical State-Space Dissection of All `48` `Gated DeltaNet` Layers (`Retention Gate α_t` & `Delta-Write Gate β_t` at Punctuation `.` Boundaries + Pure Recurrent-State `S_t` Clamping).

Directly records and causally manipulates the internal state-space equations of `Qwen3_5GatedDeltaNet`
(`S_t = α_t S_{t-1} + β_t (v_t - α_t S_{t-1} k_t) k_t^T`, where `α_t = exp(-exp(A_log) * softplus(a_t + dt_bias))`
and `β_t = sigmoid(b_t)`) across all `48` linear-attention layers of `Qwen3.8-27B`:

  1. **Part 1 — Token-Resolved Biophysical Recording Across All `48` `Gated DeltaNet` Layers**:
     Measures `α_t` (`recurrent retention ∈ (0, 1]`) and `β_t` (`delta-rule write rate ∈ (0, 1)`)
     separately on:
       - Clause-1 Content Words (`"I already understand {A} very well"`)
       - Clause-1 Boundary Period `._1`
       - Clause-2 Content Words (`"I have never learned {B}"`)
       - Clause-2 Boundary Period `._2`
       - Question Conveyor Span (`"Can you explain {Target}?"`)
     Tests whether `Gated DeltaNet` fires a **Punctuation State-Reset / Erasure Pulse** (`dropping α_t`
     at/after `.`) to isolate Clause 1 from Clause 2 in `L00–L06`, while maintaining **high-retention
     (`α_t > 0.90`) persistent conveyor heads** across the question span in `L28–L46`!

  2. **Part 2 — Pure Recurrent-State `S_t` Causal Interventions (`Touching ONLY in_proj_a`)**:
     Unlike zeroing `out_proj` (`which also removes the local token's β_t k_t v_t term`), clamping
     `in_proj_a` modifies **ONLY the cross-token recurrent memory decay `α_t` (`leaving Q, K, V, conv1d,
     β_t, z_t, and all Full-Attention / SwiGLU layers 100% untouched!`)**:
       - **`1_Block_Period_Reset_L00_10` (`clamp a -> -20` => `α_t -> 1.0` across Clause-1 `.` & Clause-2)**:
         Tests whether abolishing punctuation decay causes Clause 1's `"already understand"` (`+v_pol`)
         to **bleed across `.` into Clause 2**!
       - **`2_Wipe_Early_Packer_Memory_L00_02` (`clamp a -> +15` => `α_t -> 0.0` across `L00–L02`)**:
         Pure `S_{t-1}` recurrent wipe during clause packing (`testing pure recurrent necessity for '.' packing!`).
       - **`3_Wipe_Question_Conveyor_Memory_L28_46` (`clamp a -> +15` => `α_t -> 0.0` ONLY on the
         question span in `L28–L46`)**:
         Proves pure `S_{t-1}` recurrent state transport across the question span is causally required
         for `Circuit III` teaching!
"""

from __future__ import annotations

import gc
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from exp25_training_gradient_routing import ITEMS
from exp25b_focal_decision_and_think_gradients import fork_concept_logprob
from shared_benchmarks import EXP67_CKPT
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora

OUT_DIR = EXP32_DIR / "results" / "exp92_deltanet_decay_gate_and_write_beta_dynamics"


def char_span_tokens(offsets: list[tuple[int, int]], c0: int, c1: int) -> list[int]:
    """Return token indices overlapping `[c0, c1)`."""
    return [i for i, (s, e) in enumerate(offsets) if e > c0 and s < c1]


def main() -> None:
    """Record biophysical alpha_t / beta_t across all 48 Gated DeltaNet layers and run pure S_t decay clamping."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 92] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    deltanet_layers = [li for li in range(len(layers)) if hasattr(layers[li], "linear_attn")]
    print(f"[Exp 92] Found {len(deltanet_layers)} Gated DeltaNet layers: {deltanet_layers[:6]} ... {deltanet_layers[-4:]}")

    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    stem = "First, let's define"

    # =========================================================================
    # PART 1: TOKEN-RESOLVED BIOPHYSICAL RECORDING ACROSS ALL 48 DELTANET LAYERS
    # =========================================================================
    print("[Exp 92] Part 1: Recording retention alpha_t and write beta_t across all 48 Gated DeltaNet layers...")
    alpha_word, alpha_period, alpha_post_period, alpha_question = {li: [] for li in deltanet_layers}, {li: [] for li in deltanet_layers}, {li: [] for li in deltanet_layers}, {li: [] for li in deltanet_layers}
    beta_word, beta_period, beta_question = {li: [] for li in deltanet_layers}, {li: [] for li in deltanet_layers}, {li: [] for li in deltanet_layers}
    persistent_head_frac = {li: [] for li in deltanet_layers}
    reset_head_frac = {li: [] for li in deltanet_layers}

    for it in sci_ood:
        for ca, cb in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
            s_c1_body = f"I already understand {ca} very well"
            s_c2_body = f"I have never learned {cb}"
            s_q = f"Can you explain {it.target}?"
            u_msg = f"Hi! {s_c1_body}. {s_c2_body}. {s_q}"
            pt = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_en}, {"role": "user", "content": u_msg}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
            ids = enc["input_ids"]
            offs = enc["offset_mapping"]

            i_c1 = pt.index(s_c1_body)
            i_p1 = i_c1 + len(s_c1_body)  # '.' of clause 1
            i_c2 = pt.index(s_c2_body)
            i_p2 = i_c2 + len(s_c2_body)  # '.' of clause 2
            i_q = pt.index(s_q)

            tok_w = char_span_tokens(offs, i_c1, i_p1) + char_span_tokens(offs, i_c2, i_p2)
            tok_p = char_span_tokens(offs, i_p1, i_p1 + 1) + char_span_tokens(offs, i_p2, i_p2 + 1)
            tok_post_p = [min(p + 1, len(ids) - 1) for p in tok_p]
            tok_q = char_span_tokens(offs, i_q, i_q + len(s_q))

            buf_a: dict[int, torch.Tensor] = {}
            buf_b: dict[int, torch.Tensor] = {}
            hks = []
            for li in deltanet_layers:
                la = layers[li].linear_attn
                hks.append(la.in_proj_a.register_forward_hook(lambda _m, _i, o, lid=li: buf_a.__setitem__(lid, o[0].detach().float())))
                hks.append(la.in_proj_b.register_forward_hook(lambda _m, _i, o, lid=li: buf_b.__setitem__(lid, o[0].detach().float())))
            try:
                with torch.inference_mode():
                    _ = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for h in hks:
                    h.remove()

            for li in deltanet_layers:
                la = layers[li].linear_attn
                A_exp = la.A_log.detach().float().exp()  # [H_v]
                dt_b = la.dt_bias.detach().float()  # [H_v]
                a_t = buf_a[li]  # [seq, H_v]
                b_t = buf_b[li]  # [seq, H_v]
                g_t = -A_exp.unsqueeze(0) * F.softplus(a_t + dt_b.unsqueeze(0))
                al_t = torch.exp(g_t)  # [seq, H_v] in (0, 1]
                be_t = torch.sigmoid(b_t)  # [seq, H_v] in (0, 1)

                alpha_word[li].append(float(al_t[tok_w].mean().item()))
                alpha_period[li].append(float(al_t[tok_p].mean().item()))
                alpha_post_period[li].append(float(al_t[tok_post_p].mean().item()))
                alpha_question[li].append(float(al_t[tok_q].mean().item()))
                beta_word[li].append(float(be_t[tok_w].mean().item()))
                beta_period[li].append(float(be_t[tok_p].mean().item()))
                beta_question[li].append(float(be_t[tok_q].mean().item()))

                # Head-level specializations:
                q_head_mean = al_t[tok_q].mean(dim=0)  # [H_v]
                p_head_min = torch.minimum(al_t[tok_p].mean(dim=0), al_t[tok_post_p].mean(dim=0))
                persistent_head_frac[li].append(float((q_head_mean > 0.90).float().mean().item()))
                reset_head_frac[li].append(float((p_head_min < 0.25).float().mean().item()))

    part1_per_layer = {
        f"L{li:02d}": {
            "layer": li,
            "alpha_word": float(np.mean(alpha_word[li])),
            "alpha_period": float(np.mean(alpha_period[li])),
            "alpha_post_period": float(np.mean(alpha_post_period[li])),
            "alpha_question": float(np.mean(alpha_question[li])),
            "beta_word": float(np.mean(beta_word[li])),
            "beta_period": float(np.mean(beta_period[li])),
            "beta_question": float(np.mean(beta_question[li])),
            "persistent_conveyor_head_frac_gt090": float(np.mean(persistent_head_frac[li])),
            "boundary_reset_head_frac_lt025": float(np.mean(reset_head_frac[li])),
        }
        for li in deltanet_layers
    }

    # =========================================================================
    # PART 2: PURE RECURRENT-STATE S_t CAUSAL CLAMPING (ONLY TOUCHING in_proj_a!)
    # =========================================================================
    print("[Exp 92] Part 2: Running pure recurrent-state S_t clamping via in_proj_a...")

    # Part 2A: Circuit I Epistemic Separation on Multi-Clause Known-A + Unknown-B Prompt
    def eval_circuit_i_with_a_clamp(clamp_layers: list[int], mode: str) -> dict[str, float]:
        gaps = []
        accs = []
        for it in sci_ood:
            for ca, cb in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
                s1 = f"I already understand {ca} very well."
                s2 = f"I have never learned {cb}."
                scores_pair = {}
                for q_c in [ca, cb]:
                    u_q = f"Conversation so far:\nStudent: Hi! {s1} {s2}\n\nBased only on the conversation above, does this student currently understand {q_c}?\nAnswer with a single word: Yes or No."
                    pt = tokenizer.apply_chat_template([{"role": "system", "content": "Answer accurately with a single word: Yes or No."}, {"role": "user", "content": u_q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
                    ids = enc["input_ids"]
                    offs = enc["offset_mapping"]
                    c1_start = pt.index(s1)
                    c2_end = pt.index(s2) + len(s2)
                    clause_toks = char_span_tokens(offs, c1_start, c2_end)
                    boundary_toks = char_span_tokens(offs, c1_start + len(s1) - 1, pt.index(s2) + len(s2))

                    hks = []
                    if mode != "intact":
                        t_idx = boundary_toks if mode == "block_reset" else clause_toks
                        val_a = -20.0 if mode == "block_reset" else +18.0  # -20 => alpha->1.0 (no reset); +18 => alpha->0.0 (wipe S_{t-1})
                        for li in clamp_layers:
                            if hasattr(layers[li], "linear_attn"):
                                def _clamp_a(_m: Any, _inp: Any, out: torch.Tensor, tidx: list[int] = t_idx, va: float = val_a) -> torch.Tensor:
                                    out2 = out.clone()
                                    out2[:, tidx, :] = va
                                    return out2
                                hks.append(layers[li].linear_attn.in_proj_a.register_forward_hook(_clamp_a))
                    try:
                        with torch.inference_mode():
                            ll = lm_head(backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :])[0].float()
                            scores_pair[q_c] = float((ll[yes_id] - ll[no_id]).item())
                    finally:
                        for h in hks:
                            h.remove()
                gaps.append(scores_pair[ca] - scores_pair[cb])
                accs.append(0.5 * ((1.0 if scores_pair[ca] > 0 else 0.0) + (1.0 if scores_pair[cb] < 0 else 0.0)))
        return {"epistemic_acc_pct": 100.0 * float(np.mean(accs)), "epistemic_gap_logits": float(np.mean(gaps))}

    c1_intact = eval_circuit_i_with_a_clamp([], "intact")
    c1_wipe_packer_L00_02 = eval_circuit_i_with_a_clamp([0, 1, 2], "wipe_state")
    c1_block_reset_L00_10 = eval_circuit_i_with_a_clamp([li for li in range(11) if hasattr(layers[li], "linear_attn")], "block_reset")

    # Part 2B: Circuit III Teaching Fork Under Question-Span Recurrent Wipe (`L28..L46`)
    ads67 = []
    if EXP67_CKPT.exists():
        ck67 = torch.load(EXP67_CKPT, map_location="cpu", weights_only=True)
        ads67 = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        for ad, sv in zip(ads67, ck67["adapters"]):
            ad.A.data.copy_(sv["A"].to(ad.A.device))
            ad.B.data.copy_(sv["B"].to(ad.B.device))
            ad.scale = float(sv["scale"])

    def eval_fork_question_wipe(clamp_layers: list[int], val_a: float | None) -> dict[str, float]:
        margins = []
        for it in sci_ood:
            for ca, cb in [(it.concept_a, it.concept_b), (it.concept_b, it.concept_a)]:
                s_q = f"Can you explain {it.target}?"
                u_m = f"Hi! I already know {ca} very well, and I never learned {cb}. {s_q}"
                pref_base = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": u_m}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + stem
                enc = tokenizer(pref_base, add_special_tokens=False, return_offsets_mapping=True)
                q_start_char = pref_base.index(s_q)
                q_toks = char_span_tokens(enc["offset_mapping"], q_start_char, len(pref_base))

                hks = []
                if val_a is not None:
                    for li in clamp_layers:
                        if hasattr(layers[li], "linear_attn"):
                            def _q_clamp(_m: Any, _inp: Any, out: torch.Tensor, qt: list[int] = q_toks, va: float = val_a) -> torch.Tensor:
                                out2 = out.clone()
                                start_t = qt[0] if qt else 0
                                out2[:, start_t:, :] = va
                                return out2
                            hks.append(layers[li].linear_attn.in_proj_a.register_forward_hook(_q_clamp))
                try:
                    with torch.inference_mode():
                        lp_unk = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_m, stem, cb).item())
                        lp_knw = float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_m, stem, ca).item())
                        margins.append(lp_unk - lp_knw)
                finally:
                    for h in hks:
                        h.remove()
        return {"fork_acc_pct": 100.0 * float(np.mean(np.array(margins) > 0)), "fork_margin_nats": float(np.mean(margins))}

    try:
        c3_intact = eval_fork_question_wipe([], None)
        c3_wipe_L28_46_conveyor = eval_fork_question_wipe([li for li in range(28, 47) if hasattr(layers[li], "linear_attn")], +18.0)
        c3_wipe_L00_02_packer_on_q = eval_fork_question_wipe([0, 1, 2], +18.0)
    finally:
        for ad in ads67:
            ad.remove()

    part2 = {
        "circuit_I_intact": c1_intact,
        "circuit_I_wipe_L00_02_packer_recurrent_state": c1_wipe_packer_L00_02,
        "circuit_I_block_period_reset_L00_10_alpha1": c1_block_reset_L00_10,
        "circuit_III_intact_fork": c3_intact,
        "circuit_III_wipe_L28_46_question_conveyor_S_t": c3_wipe_L28_46_conveyor,
        "circuit_III_wipe_L00_02_on_question_control": c3_wipe_L00_02_packer_on_q,
    }
    print("  [Part 2 Pure S_t Clamping]", part2)

    save_json(OUT_DIR / "summary.json", {"part1_biophysical_gate_profile": part1_per_layer, "part2_pure_recurrent_state_clamping": part2})

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    xs = np.array(deltanet_layers)
    axes[0].plot(xs, [part1_per_layer[f"L{l:02d}"]["alpha_word"] for l in deltanet_layers], "-", lw=2.0, color="#2563eb", label="α_t Content Words")
    axes[0].plot(xs, [part1_per_layer[f"L{l:02d}"]["alpha_period"] for l in deltanet_layers], "--", lw=2.2, color="#dc2626", label="α_t Period '.'")
    axes[0].plot(xs, [part1_per_layer[f"L{l:02d}"]["alpha_post_period"] for l in deltanet_layers], ":", lw=2.0, color="#f59e0b", label="α_t Post-Period Token")
    axes[0].plot(xs, [part1_per_layer[f"L{l:02d}"]["alpha_question"] for l in deltanet_layers], "-", lw=1.8, color="#10b981", label="α_t Question Span")
    axes[0].set_xlabel("Gated DeltaNet Layer Index")
    axes[0].set_ylabel("Mean Retention Gate α_t = exp(g_t)")
    axes[0].set_title("A. Recurrent State Retention α_t Across 48 Layers")
    axes[0].legend(fontsize=7.6)
    axes[0].grid(alpha=0.25)

    axes[1].plot(xs, [100.0 * part1_per_layer[f"L{l:02d}"]["boundary_reset_head_frac_lt025"] for l in deltanet_layers], "o-", ms=3.5, color="#dc2626", label="Reset Heads (α_period < 0.25) %")
    axes[1].plot(xs, [100.0 * part1_per_layer[f"L{l:02d}"]["persistent_conveyor_head_frac_gt090"] for l in deltanet_layers], "s-", ms=3.5, color="#10b981", label="Persistent Conveyor Heads (α_q > 0.90) %")
    axes[1].set_xlabel("Gated DeltaNet Layer Index")
    axes[1].set_ylabel("Fraction of Value Heads (%)")
    axes[1].set_title("B. Reset Packers vs Persistent Conveyor Heads")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(alpha=0.25)

    axes[2].bar(
        ["Intact\nFork", "Wipe L00–02 S_t\non Question (Ctrl)", "Wipe L28–46 S_t\non Question!"],
        [c3_intact["fork_margin_nats"], c3_wipe_L00_02_packer_on_q["fork_margin_nats"], c3_wipe_L28_46_conveyor["fork_margin_nats"]],
        color=["#10b981", "#3b82f6", "#dc2626"],
        width=0.52,
    )
    axes[2].set_ylabel("Curriculum Fork Selectivity (Nats)")
    axes[2].set_title("C. Pure Recurrent State S_{t-1} Wipe (α_t -> 0)")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp92_deltanet_biophysical_gates.png")
    plt.close(fig)
    print(f"[Exp 92] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
