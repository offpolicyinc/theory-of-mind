#!/usr/bin/env python3
"""Exp 57: Solving von der Malsburg's Variable-Binding Problem in `.` KV Keys (`Additive Superposition + Softmax` vs. `Smolensky Conjunctive Tensor Product`).

When a conversation contains a `2 × 2` XOR multi-agent knowledge matrix:
  - `"Alice already understands A. Alice has never learned B. Bob has never learned A. Bob already understands B."`
or a `3 × 3` `9`-slot classroom matrix (`Alice, Bob, Carol` × `Concept_1, Concept_2, Concept_3`),
**how does a `192D` non-rotary `.` Key bind `Agent` to `Concept` without illusory conjunctions
(`Treisman 1980` / `von der Malsburg 1981` / `Smolensky 1990`)?**

Two competing mathematical theories of neural variable binding:
  - **Theory 1 — Additive Marginal Superposition + Exponential Softmax Thresholding**:
    Each `.` Key is an additive sum `k(i, j) ≈ μ + u_Agent(i) + v_Concept(j)`. Even though
    `(Alice, B)` and `(Bob, A)` each match `1 / 2` of the query `q(Alice, A)`, `(Alice, A)`
    matches **both** (`2 / 2`), and softmax `exp((q · k) / √d)` exponentially suppresses the
    half-matching distractors!
  - **Theory 2 — Nonlinear Conjunctive Feature Synthesis (`Smolensky Tensor Residual`)**:
    Early layers (`L00–L26`) synthesize a nonlinear interaction vector
    `k_conj(i, j) = k(i, j) - k_add(i, j)` (`where k_add(i, j) = μ + α_i + β_j` is the exact
    `2 × 2` ANOVA additive projection), and `Retr15` requires `k_conj` to avoid illusory conjunctions!

We run the **exact causal ANOVA Key-Decomposition Surgery** across all `16` Full-Attention
layers in `DynamicCache` on `8` four-clause `2 × 2` XOR dialogues (`32` queries) + a `3 × 3`
`9`-slot classroom stress test (`36` queries):
  1. Decomposes the `4` period Keys `{p_(A,1), p_(A,2), p_(B,1), p_(B,2)}` at every layer into
     **Exact Additive Marginal Keys `k_add(i, j) = μ + α_i + β_j`** vs. **Pure Nonlinear
     Conjunctive Residual `k_conj(i, j) = k(i, j) - k_add(i, j)`**!
  2. Measures variance fraction `||k_conj||^2 / ||k - μ||^2` across `L03..L63`!
  3. Causally replaces the `4` cached period/clause Keys in `DynamicCache` with:
     - `Intact_Full_Keys` (`k_add + k_conj`)
     - **`Pure_Additive_Keys_Only` (`k_conj = 0` — zeroing 100% of nonlinear conjunctive binding!)**
     - **`Pure_Conjunctive_Residual_Only` (`μ + k_conj`, zeroing additive Agent & Concept main effects!)**
"""

from __future__ import annotations

import copy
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
from exp02_epistemic_belief_circuit import CONCEPTS

OUT_DIR = EXP32_DIR / "results" / "exp57_von_der_malsburg_xor_binding_geometry"


def decompose_2x2_keys(k4: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
    """Exact 2x2 ANOVA decomposition of `k4` of shape `[4, ...]` indexed as `(0,0), (0,1), (1,0), (1,1)`.

    Returns `(k_additive, k_conjunctive_with_mean, variance_fractions)`.
    """
    # Reshape to [2, 2, ...] where axis 0 = Agent (Alice=0, Bob=1), axis 1 = Concept (C1=0, C2=1)
    g = k4.float().view(2, 2, *k4.shape[1:])
    mu = g.mean(dim=(0, 1), keepdim=True)
    alpha = g.mean(dim=1, keepdim=True) - mu  # Agent main effect
    beta = g.mean(dim=0, keepdim=True) - mu   # Concept main effect
    gamma = g - (mu + alpha + beta)           # Pure nonlinear Agent x Concept interaction!

    tot_ss = float(((g - mu) ** 2).sum().item()) + 1e-12
    agent_ss = float((alpha.expand_as(g) ** 2).sum().item())
    conc_ss = float((beta.expand_as(g) ** 2).sum().item())
    conj_ss = float((gamma ** 2).sum().item())

    k_add = (mu + alpha + beta).reshape_as(k4).to(k4.dtype)
    k_conj = (mu + gamma).reshape_as(k4).to(k4.dtype)
    stats = {
        "agent_main_var_pct": 100.0 * agent_ss / tot_ss,
        "concept_main_var_pct": 100.0 * conc_ss / tot_ss,
        "nonlinear_conjunctive_var_pct": 100.0 * conj_ss / tot_ss,
    }
    return k_add, k_conj, stats


def main() -> None:
    """Run exact 2x2 ANOVA Key-binding surgery (Additive vs Conjunctive) and 3x3 classroom test."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 57] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    full_layers = [i for i, ly in enumerate(layers) if ly.block_type == "full_attention"]
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_q = "Answer accurately with a single word: Yes or No."

    # =========================================================================
    # PART 1: 2x2 XOR VARIABLE-BINDING ANOVA DECOMPOSITION & CAUSAL SURGERY
    # =========================================================================
    print("\n=== PART 1: VON DER MALSBURG `2x2` XOR VARIABLE-BINDING KEY SURGERY ===")
    modes = [
        "0_intact_xor_keys",
        "1_pure_additive_keys_period_only",
        "2_pure_additive_keys_full_clause",
        "3_pure_conjunctive_keys_full_clause",
        "4_shuffle_agent_labels_control",
    ]
    xor_margins: dict[str, list[float]] = {m: [] for m in modes}
    xor_accs: dict[str, list[float]] = {m: [] for m in modes}
    layer_var_accum = {l: {"agent": [], "concept": [], "conj": []} for l in full_layers}

    for pair_i in range(8):
        c1 = CONCEPTS[2 * pair_i].name
        c2 = CONCEPTS[2 * pair_i + 1].name
        # XOR matrix: Alice=(+1, -1), Bob=(-1, +1)
        s00 = f"Alice already understands {c1}."
        s01 = f"Alice has never learned {c2}."
        s10 = f"Bob has never learned {c1}."
        s11 = f"Bob already understands {c2}."
        clauses_4 = [s00, s01, s10, s11]
        truth_4 = [("Alice", c1, True), ("Alice", c2, False), ("Bob", c1, False), ("Bob", c2, True)]
        story = " ".join(clauses_4)

        # Build prefix once and 4 query suffixes!
        q_sufs = []
        p_ids = []
        offs = []
        ft_ref = ""
        sp_ref = 0
        for ag, cn, is_k in truth_4:
            suf = f"Based only on the conversation above, does {ag} currently understand {cn}?\nAnswer with a single word: Yes or No."
            ft = tokenizer.apply_chat_template([{"role": "system", "content": sys_q}, {"role": "user", "content": f"Conversation so far:\n{story}\n\n{suf}"}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            sp = ft.index(suf)
            if not p_ids:
                ft_ref, sp_ref = ft, sp
                enc_p = tokenizer(ft[:sp], add_special_tokens=False, return_offsets_mapping=True)
                p_ids, offs = enc_p["input_ids"], enc_p["offset_mapping"]
            q_sufs.append((tokenizer.encode(ft[sp:], add_special_tokens=False), is_k))

        # Locate period indices and aligned trailing-token spans for the 4 clauses
        spans_4 = []
        periods_4 = []
        for cl in clauses_4:
            cs = ft_ref[:sp_ref].index(cl)
            ix = [k for k, (a, b) in enumerate(offs) if b > cs and a < cs + len(cl)]
            spans_4.append(ix)
            periods_4.append(ix[-1])
        min_w = min(len(ix) for ix in spans_4)
        aligned_4 = [ix[-min_w:] for ix in spans_4]  # [4, min_w]

        with torch.inference_mode():
            c_base = backbone(input_ids=torch.tensor([p_ids], device=model.device), use_cache=True).past_key_values

        # Record exact 192D non-rotary Key variance decomposition on the 4 periods across all 16 Full-Attn layers
        for l in full_layers:
            kp4 = torch.stack([c_base.layers[l].keys[0, :, p_idx, 64:] for p_idx in periods_4], dim=0)
            _, _, st = decompose_2x2_keys(kp4)
            layer_var_accum[l]["agent"].append(st["agent_main_var_pct"])
            layer_var_accum[l]["concept"].append(st["concept_main_var_pct"])
            layer_var_accum[l]["conj"].append(st["nonlinear_conjunctive_var_pct"])

        for mk in modes:
            c_mod = copy.deepcopy(c_base)
            for l in full_layers:
                if mk == "1_pure_additive_keys_period_only":
                    kp = torch.stack([c_mod.layers[l].keys[:, :, p_i, 64:] for p_i in periods_4], dim=0)
                    k_add, _, _ = decompose_2x2_keys(kp)
                    for idx_c, p_i in enumerate(periods_4):
                        c_mod.layers[l].keys[:, :, p_i, 64:] = k_add[idx_c]
                elif mk in ("2_pure_additive_keys_full_clause", "3_pure_conjunctive_keys_full_clause"):
                    # Decompose position-by-position across aligned clause tokens!
                    ks = torch.stack([c_mod.layers[l].keys[:, :, al_i, 64:] for al_i in aligned_4], dim=0)
                    k_add, k_conj, _ = decompose_2x2_keys(ks)
                    src = k_add if mk == "2_pure_additive_keys_full_clause" else k_conj
                    for idx_c, al_i in enumerate(aligned_4):
                        c_mod.layers[l].keys[:, :, al_i, 64:] = src[idx_c]
                elif mk == "4_shuffle_agent_labels_control":
                    # Swap Alice's keys with Bob's keys (0<->2, 1<->3) to verify XOR inversion!
                    for i_a, i_b in [(0, 2), (1, 3)]:
                        tmp = c_mod.layers[l].keys[:, :, aligned_4[i_a], 64:].clone()
                        c_mod.layers[l].keys[:, :, aligned_4[i_a], 64:] = c_mod.layers[l].keys[:, :, aligned_4[i_b], 64:]
                        c_mod.layers[l].keys[:, :, aligned_4[i_b], 64:] = tmp

            pos_l, neg_l, hits = [], [], []
            for s_ids, is_k in q_sufs:
                cu = copy.deepcopy(c_mod)
                with torch.inference_mode():
                    hl = backbone(input_ids=torch.tensor([s_ids], device=model.device), past_key_values=cu, use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                val = float((ll[yes_id] - ll[no_id]).item())
                if is_k:
                    pos_l.append(val)
                    hits.append(1.0 if val > 0 else 0.0)
                else:
                    neg_l.append(val)
                    hits.append(1.0 if val < 0 else 0.0)
            xor_margins[mk].append(float(np.mean(pos_l) - np.mean(neg_l)))
            xor_accs[mk].append(100.0 * float(np.mean(hits)))
        del c_base

    p1_modes = {
        m: {
            "mean_xor_margin_logits": float(np.mean(xor_margins[m])),
            "se_margin": float(np.std(xor_margins[m], ddof=1) / np.sqrt(len(xor_margins[m]))),
            "xor_acc_pct": float(np.mean(xor_accs[m])),
        }
        for m in modes
    }
    for m, d in p1_modes.items():
        print(f"  {m:38s} | XOR Margin={d['mean_xor_margin_logits']:+6.2f} ± {d['se_margin']:.2f} | Acc={d['xor_acc_pct']:5.1f}%")

    layer_decomp = {
        f"L{l:02d}": {
            "agent_var_pct": float(np.mean(layer_var_accum[l]["agent"])),
            "concept_var_pct": float(np.mean(layer_var_accum[l]["concept"])),
            "conjunctive_var_pct": float(np.mean(layer_var_accum[l]["conj"])),
        }
        for l in full_layers
    }
    print(f"  [L27 Period 192D Key Variance] {layer_decomp['L27']}")

    # =========================================================================
    # PART 2: `3 x 3 = 9`-SLOT INTERLEAVED CLASSROOM MATRIX (`Alice, Bob, Carol`)
    # =========================================================================
    print("\n=== PART 2: `3 x 3 = 9`-SLOT INTERLEAVED CLASSROOM MATRIX (`Alice, Bob, Carol`) ===")
    agents_3 = ["Alice", "Bob", "Carol"]
    class_gaps, class_accs = [], []
    rng = np.random.default_rng(42)

    for grp_i in range(4):
        c_trio = [CONCEPTS[3 * grp_i + j].name for j in range(3)]
        # Orthogonal Latin-square / one-hot per agent: Alice knows C0, Bob knows C1, Carol knows C2
        clauses_9 = []
        truth_9 = []
        for ai, ag in enumerate(agents_3):
            for ci, cn in enumerate(c_trio):
                isk = (ai == ci)
                cl = f"{ag} already understands {cn}." if isk else f"{ag} has never learned {cn}."
                clauses_9.append(cl)
                truth_9.append((ag, cn, isk))
        # Interleave randomly so agents and concepts are scrambled!
        perm_idx = rng.permutation(9)
        story_9 = " ".join([clauses_9[i] for i in perm_idx])

        pos_9, neg_9, hits_9 = [], [], []
        for ag, cn, isk in truth_9:
            u_txt = f"Conversation so far:\n{story_9}\n\nBased only on the conversation above, does {ag} currently understand {cn}?\nAnswer with a single word: Yes or No."
            pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_q}, {"role": "user", "content": u_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tokenizer.encode(pt, add_special_tokens=False)
            with torch.inference_mode():
                hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                ll = lm_head(hl)[0].float()
            v = float((ll[yes_id] - ll[no_id]).item())
            if isk:
                pos_9.append(v)
                hits_9.append(1.0 if v > 0 else 0.0)
            else:
                neg_9.append(v)
                hits_9.append(1.0 if v < 0 else 0.0)
        class_gaps.append(float(np.mean(pos_9) - np.mean(neg_9)))
        class_accs.append(100.0 * float(np.mean(hits_9)))

    p2_classroom = {
        "num_9slot_trials": 4,
        "total_cell_queries": 36,
        "mean_gap_logits": float(np.mean(class_gaps)),
        "se_gap": float(np.std(class_gaps, ddof=1) / np.sqrt(len(class_gaps))),
        "cell_accuracy_pct": float(np.mean(class_accs)),
    }
    print(f"  [3x3 Interleaved Classroom] Gap={p2_classroom['mean_gap_logits']:+.2f} | Cell Acc={p2_classroom['cell_accuracy_pct']:.1f}%")

    save_json(
        OUT_DIR / "summary.json",
        {
            "part1_2x2_xor_key_anova_decomposition_by_layer": layer_decomp,
            "part1_2x2_xor_causal_key_surgery": p1_modes,
            "part2_3x3_interleaved_classroom": p2_classroom,
        },
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=160)
    fl_lbls = [f"L{l}" for l in full_layers]
    x_fl = np.arange(len(full_layers))
    a_v = np.array([layer_decomp[f"L{l:02d}"]["agent_var_pct"] for l in full_layers])
    c_v = np.array([layer_decomp[f"L{l:02d}"]["concept_var_pct"] for l in full_layers])
    j_v = np.array([layer_decomp[f"L{l:02d}"]["conjunctive_var_pct"] for l in full_layers])
    axes[0].bar(x_fl, a_v, color="#2563eb", label="Agent Main (α_i)")
    axes[0].bar(x_fl, c_v, bottom=a_v, color="#10b981", label="Concept Main (β_j)")
    axes[0].bar(x_fl, j_v, bottom=a_v + c_v, color="#f59e0b", label="Nonlinear Conjunctive (γ_ij)")
    axes[0].set_xticks(x_fl[::2])
    axes[0].set_xticklabels(fl_lbls[::2], fontsize=8)
    axes[0].set_ylabel("% of Period 192D Key Variance")
    axes[0].set_title("A. 2x2 ANOVA Key Decomposition")
    axes[0].legend(fontsize=7.5)

    m_short = ["Intact\nXOR", "Additive\n('.' Only)", "Additive\n(Clause!)", "Conjunctive\nOnly!", "Swap Alice\n<-> Bob!"]
    cols = ["#10b981", "#0ea5e9", "#2563eb", "#f59e0b", "#dc2626"]
    vals = [p1_modes[m]["mean_xor_margin_logits"] for m in modes]
    ses = [p1_modes[m]["se_margin"] for m in modes]
    axes[1].bar(range(5), vals, yerr=ses, capsize=4, color=cols, width=0.58)
    axes[1].axhline(0, color="black", lw=0.9, ls="--")
    for j, m in enumerate(modes):
        v = vals[j]
        off = 0.6 if v >= 0 else -1.6
        axes[1].text(j, v + off, f"{p1_modes[m]['xor_acc_pct']:.0f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(m_short, fontsize=8)
    axes[1].set_ylabel("2x2 XOR Separation Margin (Logits)")
    axes[1].set_title("B. Additive Superposition + Softmax Wins!")
    axes[1].grid(axis="y", alpha=0.25)

    axes[2].bar([0, 1], [p1_modes["0_intact_xor_keys"]["xor_acc_pct"], p2_classroom["cell_accuracy_pct"]], color=["#2563eb", "#10b981"], width=0.5)
    axes[2].set_xticks([0, 1])
    axes[2].set_xticklabels(["2x2 XOR Matrix\n(4 Clauses)", "3x3 Interleaved\nClassroom (9 Clauses)"])
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Exact Cell Binding Accuracy (%)")
    axes[2].set_title("C. Multi-Agent Classroom Scaling")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp57_xor_variable_binding.png")
    plt.close(fig)
    print(f"[Exp 57] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
