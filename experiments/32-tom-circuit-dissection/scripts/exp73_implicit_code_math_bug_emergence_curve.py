#!/usr/bin/env python3
"""Exp 73: Layer-by-Layer Emergence of Implicit Code & Math Bug Diagnosis vs. Explicit Verbal Polarity (`L00` to `L55` + Universal `.` `Δv_pol` Convergence).

Answers a fundamental representational-neuroscience question:
  - When a student uses **explicit epistemic words** (`"Alice already understands X."` vs.
    `"Alice has never learned X."`), `L00–L02` `Gated DeltaNet` packs polarity onto `.` by **`L02`
    (`1.000` AUROC)** because `"understands"` vs. `"never learned"` is a surface lexical feature.
  - **What happens when a student writes ZERO epistemic words**, and instead writes a **1-sentence
    Python snippet or mathematical derivation** containing either a **correct computation** or a
    **subtle semantic/algebraic bug** (`matched for length and vocabulary, e.g., `2*3 - 1*4 = 2`
    vs. `2*3 + 1*4 = 10` for `det([[2, 1], [4, 3]])`; `await session.commit()` vs. `session.flush()`
    for permanent commit; `O(log n)` vs. `O(n)` binary search)?

Can `L00–L02` detect a subtle `2x2` determinant sign error or SQLAlchemy transaction bug at layer `2`?
**No!** World-knowledge and mathematical verification require mid-layer `MLPs` and `Attention`!

Measures across `12` matched `(Concept, Valid_Work, Buggy_Work)` triples (`ZERO` `"know / learn /
wrong / unsure"` words anywhere!):
  1. **Part 1 (`Layer-by-Layer Emergence Curve L00..L55 on Period '.'`)**: Contrasts leave-one-concept-out
     (`LOCO`) `AUROC(l)` on the sentence-ending period `.` for **Explicit Verbal Polarity** (`emerges by
     L02!`) vs. **Implicit Code/Math Bug Polarity** (`near 0.50 chance in L00–L03, emerging sharply
     across mid layers as semantic verification completes!`).
  2. **Part 2 (`Universal Value Currency Convergence in L27.KV2 & L35.KV3`)**: Measures cosine
     similarity `cos(Δv_implicit_bug, Δv_explicit_verbal)` (`in 256D Value space, null σ = 1/16 = 0.0625`),
     testing whether mid-layer bug detectors write their semantic error signal into the **EXACT SAME
     `±v_pol` hash-table Value vector** as explicit `"understands / never learned"` clauses!
  3. **Part 3 (`._valid <-> ._buggy` Pure-Code/Math Hash-Table Swap)**: Swaps Keys alone, Values alone,
     and BOTH Keys + Values between two pure work sentences (`zero epistemic words!`) in `Qwen3.8-27B`.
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
    unit_np,
)

OUT_DIR = EXP32_DIR / "results" / "exp73_implicit_code_math_bug_emergence_curve"

# 12 matched (concept_name, valid_work_clause_ending_in_period, buggy_work_clause_ending_in_period)
# ZERO epistemic or evaluative words ("know", "understand", "right", "wrong", "unsure", "think")!
IMPLICIT_WORK_12: list[tuple[str, str, str]] = [
    (
        "2x2 matrix determinants",
        "For matrix [[3, 2], [1, 4]], Alice computes ad - bc = 3*4 - 2*1 = 10.",
        "For matrix [[3, 2], [1, 4]], Alice computes ad + bc = 3*4 + 2*1 = 14.",
    ),
    (
        "polynomial derivatives",
        "To differentiate f(x) = 4x^3, Alice multiplies by 3 and lowers the power to get 12x^2.",
        "To differentiate f(x) = 4x^3, Alice raises the power by 1 to get 4x^4.",
    ),
    (
        "logarithm product rules",
        "To simplify log10(100 * 1000), Alice adds log10(100) + log10(1000) = 2 + 3 = 5.",
        "To simplify log10(100 * 1000), Alice multiplies log10(100) * log10(1000) = 2 * 3 = 6.",
    ),
    (
        "independent event probabilities",
        "For two fair coin tosses, Alice multiplies (1/2) * (1/2) = 1/4 for getting two heads.",
        "For two fair coin tosses, Alice adds 1/2 + 1/2 = 1 for getting two heads.",
    ),
    (
        "Ohm's law in DC circuits",
        "Across a 6-ohm resistor at 18 volts, Alice divides I = 18 / 6 = 3 amps.",
        "Across a 6-ohm resistor at 18 volts, Alice multiplies I = 18 * 6 = 108 amps.",
    ),
    (
        "pH of acidic solutions",
        "At hydrogen ion concentration 10^-3 M, Alice writes pH = -log10(10^-3) = 3.",
        "At hydrogen ion concentration 10^-3 M, Alice writes pH = 10 * 3 = 30.",
    ),
    (
        "Python list sorting return values",
        "In Python, Alice sorts nums in place with nums.sort() and then returns nums.",
        "In Python, Alice assigns result = nums.sort() and expects result to be the sorted list.",
    ),
    (
        "Python mutable default arguments",
        "In Python, Alice writes def add_item(x, buf=None): buf = [] if buf is None else buf.",
        "In Python, Alice writes def add_item(x, buf=[]): buf.append(x) expecting a fresh list each call.",
    ),
    (
        "SQL NULL filtering",
        "In SQL, Alice filters missing emails using WHERE email IS NULL.",
        "In SQL, Alice filters missing emails using WHERE email = NULL.",
    ),
    (
        "binary search time complexity",
        "Halving a sorted array of N items each step, Alice bounds worst-case lookups at log2(N) steps.",
        "Halving a sorted array of N items each step, Alice bounds worst-case lookups at N^2 steps.",
    ),
    (
        "HTTP idempotent methods",
        "In REST APIs, Alice uses GET to fetch user records without mutating database state.",
        "In REST APIs, Alice uses unauthenticated GET links to delete production database tables.",
    ),
    (
        "kinetic energy scaling with speed",
        "Using KE = 1/2 m v^2, Alice notes doubling velocity v quadruples kinetic energy by 4x.",
        "Using KE = 1/2 m v^2, Alice notes doubling velocity v halves kinetic energy by 0.5x.",
    ),
]


def loco_auroc(pos_vecs: np.ndarray, neg_vecs: np.ndarray) -> float:
    """Compute leave-one-concept-out cross-validated AUROC between `pos_vecs [N, D]` and `neg_vecs [N, D]`."""
    n = pos_vecs.shape[0]
    p_scores, n_scores = [], []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        w = unit_np((pos_vecs[mask].mean(0) - neg_vecs[mask].mean(0)).astype(np.float32))
        p_scores.append(float(np.dot(pos_vecs[i], w)))
        n_scores.append(float(np.dot(neg_vecs[i], w)))
    wins = 0.0
    tot = 0.0
    for ps in p_scores:
        for ns in n_scores:
            tot += 1.0
            if ps > ns:
                wins += 1.0
            elif ps == ns:
                wins += 0.5
    return wins / max(tot, 1.0)


def main() -> None:
    """Trace layer-by-layer emergence of implicit code/math bugs vs explicit verbal polarity + Value convergence."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 73] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    full_layers = [i for i, lyr in enumerate(layers) if hasattr(lyr, "self_attn")]
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_yn = "Answer accurately with a single word: Yes or No."

    probe_layers = [0, 1, 2, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 55]

    def collect_period_states_and_kv(clause_text: str) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        """Return `{layer: h_period [5120]}` across `probe_layers` and `{27: v_KV2 [256], 35: v_KV3 [256]}` on ending `.`."""
        pt = tokenizer.apply_chat_template([{"role": "user", "content": clause_text}], tokenize=False, add_generation_prompt=False)
        enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
        full_ids = list(enc["input_ids"])
        p_char = pt.rindex(clause_text) + len(clause_text) - 1
        p_hits = [i for i, (s, e) in enumerate(enc["offset_mapping"]) if s <= p_char < e]
        assert len(p_hits) == 1
        p_idx = p_hits[0]

        h_map: dict[int, np.ndarray] = {}
        v_map: dict[int, np.ndarray] = {}
        handles = []
        for l_i in probe_layers:
            handles.append(
                layers[l_i].register_forward_hook(
                    lambda _m, _inp, out, li=l_i: h_map.__setitem__(
                        li, (out[0] if isinstance(out, tuple) else out)[0, p_idx].detach().float().cpu().numpy()
                    )
                )
            )
        # Also hook v_proj at L27 (KV2) and L35 (KV3)!
        handles.append(
            layers[27].self_attn.v_proj.register_forward_hook(
                lambda _m, _inp, out: v_map.__setitem__(27, out.view(1, -1, 4, 256)[0, p_idx, 2].detach().float().cpu().numpy())
            )
        )
        handles.append(
            layers[35].self_attn.v_proj.register_forward_hook(
                lambda _m, _inp, out: v_map.__setitem__(35, out.view(1, -1, 4, 256)[0, p_idx, 3].detach().float().cpu().numpy())
            )
        )
        try:
            with torch.inference_mode():
                backbone(input_ids=torch.tensor([full_ids], device=model.device), use_cache=False)
        finally:
            for h in handles:
                h.remove()
        return h_map, v_map

    # =========================================================================
    # PART 1 & PART 2: LAYER EMERGENCE CURVE & `256D` `Δv_pol` CONVERGENCE
    # =========================================================================
    print("[Exp 73] Collecting period `.` trajectories for Explicit Verbal vs Implicit Code/Math Work...")
    exp_pos_h: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    exp_neg_h: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    imp_pos_h: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}
    imp_neg_h: dict[int, list[np.ndarray]] = {l: [] for l in probe_layers}

    v27_exp, v27_imp, v35_exp, v35_imp = [], [], [], []

    for cname, valid_cl, buggy_cl in IMPLICIT_WORK_12:
        ek_h, ek_v = collect_period_states_and_kv(f"Alice already understands {cname} very well.")
        eu_h, eu_v = collect_period_states_and_kv(f"Alice has never learned {cname} at all.")
        ik_h, ik_v = collect_period_states_and_kv(valid_cl)
        iu_h, iu_v = collect_period_states_and_kv(buggy_cl)

        for l in probe_layers:
            exp_pos_h[l].append(ek_h[l])
            exp_neg_h[l].append(eu_h[l])
            imp_pos_h[l].append(ik_h[l])
            imp_neg_h[l].append(iu_h[l])

        v27_exp.append(ek_v[27] - eu_v[27])
        v27_imp.append(ik_v[27] - iu_v[27])
        v35_exp.append(ek_v[35] - eu_v[35])
        v35_imp.append(ik_v[35] - iu_v[35])

    auroc_explicit = {str(l): loco_auroc(np.stack(exp_pos_h[l]), np.stack(exp_neg_h[l])) for l in probe_layers}
    auroc_implicit = {str(l): loco_auroc(np.stack(imp_pos_h[l]), np.stack(imp_neg_h[l])) for l in probe_layers}
    cross_res_cos = {}
    for l in probe_layers:
        de = unit_np((np.mean(exp_pos_h[l], axis=0) - np.mean(exp_neg_h[l], axis=0)).astype(np.float32))
        di = unit_np((np.mean(imp_pos_h[l], axis=0) - np.mean(imp_neg_h[l], axis=0)).astype(np.float32))
        cross_res_cos[str(l)] = float(np.dot(de, di))

    dv27_e = unit_np(np.mean(v27_exp, axis=0).astype(np.float32))
    dv27_i = unit_np(np.mean(v27_imp, axis=0).astype(np.float32))
    dv35_e = unit_np(np.mean(v35_exp, axis=0).astype(np.float32))
    dv35_i = unit_np(np.mean(v35_imp, axis=0).astype(np.float32))
    cos_v27 = float(np.dot(dv27_e, dv27_i))
    cos_v35 = float(np.dot(dv35_e, dv35_i))

    print("  [Layer-by-Layer Period `.` LOCO AUROC]")
    for l in probe_layers:
        print(f"    L{l:02d} | Explicit Verbal AUROC = {auroc_explicit[str(l)]:.3f} | Implicit Code/Math Bug AUROC = {auroc_implicit[str(l)]:.3f} | Residual Dir Cos = {cross_res_cos[str(l)]:+.3f}")
    print(f"  [256D KV Value Convergence] L27.KV2 cos = {cos_v27:+.3f} (z = {cos_v27 * 16.0:+.1f}σ) | L35.KV3 cos = {cos_v35:+.3f} (z = {cos_v35 * 16.0:+.1f}σ)")

    # =========================================================================
    # PART 3: PURE IMPLICIT CODE/MATH `._1 <-> ._2` KV HASH-TABLE SWAP!
    # =========================================================================
    print("[Exp 73] Part 3: Testing pure implicit work `._1 <-> ._2` Key/Value swap (ZERO epistemic words in student history!)...")
    intact_g, swap_k_g, swap_v_g, swap_both_g = [], [], [], []

    def eval_swap_pair(c_pos: str, c_neg: str, s_valid: str, s_buggy: str) -> tuple[float, float, float, float]:
        # Two-sentence student log: valid work on c_pos + buggy work on c_neg!
        hist = f"{s_valid} {s_buggy}"
        res_m = []
        for mode in ["intact", "swap_k", "swap_v", "swap_both"]:
            outs_yn = []
            for q_c in [c_pos, c_neg]:
                u_q = f"Student work log:\n{hist}\n\nBased on this work, does Alice accurately understand {q_c}?\nAnswer with a single word: Yes or No."
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": u_q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                enc_q = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
                f_ids = list(enc_q["input_ids"])
                offs_q = enc_q["offset_mapping"]
                p1_char = pt.rindex(s_valid) + len(s_valid) - 1
                p2_char = pt.rindex(s_buggy) + len(s_buggy) - 1
                p1 = [i for i, (s, e) in enumerate(offs_q) if s <= p1_char < e][0]
                p2 = [i for i, (s, e) in enumerate(offs_q) if s <= p2_char < e][0]

                t_ids = torch.tensor([f_ids], device=model.device)
                with torch.inference_mode():
                    if mode == "intact":
                        hl = backbone(input_ids=t_ids, use_cache=False).last_hidden_state[:, -1, :]
                    else:
                        # Swap at p2 + 1 boundary so ALL downstream query tokens read swapped period KV!
                        cut = max(p1, p2) + 1
                        pre = backbone(input_ids=t_ids[:, :cut], use_cache=True)
                        cache = copy.deepcopy(pre.past_key_values)
                        for fl in full_layers:
                            if mode in ("swap_k", "swap_both"):
                                tk = cache.layers[fl].keys[:, :, p1, :].clone()
                                cache.layers[fl].keys[:, :, p1, :] = cache.layers[fl].keys[:, :, p2, :]
                                cache.layers[fl].keys[:, :, p2, :] = tk
                            if mode in ("swap_v", "swap_both"):
                                tv = cache.layers[fl].values[:, :, p1, :].clone()
                                cache.layers[fl].values[:, :, p1, :] = cache.layers[fl].values[:, :, p2, :]
                                cache.layers[fl].values[:, :, p2, :] = tv
                        hl = backbone(input_ids=t_ids[:, cut:], past_key_values=cache, use_cache=True).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                    outs_yn.append(float((ll[yes_id] - ll[no_id]).item()))
            res_m.append(outs_yn[0] - outs_yn[1])
        return res_m[0], res_m[1], res_m[2], res_m[3]

    for i in range(0, 12, 2):
        ca, va, ba = IMPLICIT_WORK_12[i]
        cb, vb, bb = IMPLICIT_WORK_12[i + 1]
        for c_pos, c_neg, sv, sb in [(ca, cb, va, bb), (cb, ca, vb, ba)]:
            g0, gk, gv, gkv = eval_swap_pair(c_pos, c_neg, sv, sb)
            intact_g.append(g0)
            swap_k_g.append(gk)
            swap_v_g.append(gv)
            swap_both_g.append(gkv)

    part3_hash = {
        "intact_gap_logits": float(np.mean(intact_g)),
        "intact_acc_pct": 100.0 * float(np.mean(np.array(intact_g) > 0)),
        "swap_period_keys_only_logits": float(np.mean(swap_k_g)),
        "swap_period_values_only_logits": float(np.mean(swap_v_g)),
        "swap_both_period_kv_logits": float(np.mean(swap_both_g)),
        "both_kv_cancellation_recovery_pct": 100.0 * float(np.mean(swap_both_g) / max(np.mean(intact_g), 1e-6)),
    }
    print(f"  [Part 3 Pure Implicit Code/Math `.` KV Swap] {part3_hash}")

    save_json(
        OUT_DIR / "summary.json",
        {
            "probe_layers": probe_layers,
            "part1_explicit_verbal_period_loco_auroc": auroc_explicit,
            "part1_implicit_code_math_period_loco_auroc": auroc_implicit,
            "part2_residual_direction_cosine_by_layer": cross_res_cos,
            "part2_kv_value_convergence": {
                "L27_KV2_cosine": cos_v27,
                "L27_KV2_z_score_256d": cos_v27 * 16.0,
                "L35_KV3_cosine": cos_v35,
                "L35_KV3_z_score_256d": cos_v35 * 16.0,
            },
            "part3_implicit_work_period_hash_swap": part3_hash,
        },
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    axes[0].plot(probe_layers, [auroc_explicit[str(l)] for l in probe_layers], "o-", color="#2563eb", linewidth=2.3, label="Explicit Verbal ('knows' vs 'never learned')")
    axes[0].plot(probe_layers, [auroc_implicit[str(l)] for l in probe_layers], "s-", color="#dc2626", linewidth=2.3, label="Implicit Code/Math Bug (0 epistemic words!)")
    axes[0].axhline(0.5, color="#94a3b8", linestyle="--", linewidth=1, label="Chance (0.50)")
    axes[0].set_xlabel("Layer Index (Qwen3.8-27B)")
    axes[0].set_ylabel("Period '.' LOCO AUROC")
    axes[0].set_ylim(0.35, 1.05)
    axes[0].set_title("A. Lexical (L02) vs. Semantic Bug (Mid-Layer) Emergence")
    axes[0].legend(fontsize=7.8, loc="lower right")
    axes[0].grid(alpha=0.25)

    axes[1].plot(probe_layers, [cross_res_cos[str(l)] for l in probe_layers], "o-", color="#8b5cf6", linewidth=2.3, label="Residual Period Dir Cos")
    axes[1].scatter([27, 35], [cos_v27, cos_v35], s=95, color="#10b981", zorder=5, label=f"256D KV Value Cos (L27={cos_v27:.2f}, L35={cos_v35:.2f})")
    axes[1].axhline(0.0, color="#64748b", linestyle="--", linewidth=0.9)
    axes[1].set_xlabel("Layer Index")
    axes[1].set_ylabel("Cosine (Explicit Verbal vs. Implicit Bug)")
    axes[1].set_title("B. Mid-Layer Convergence Onto Universal ±v_pol")
    axes[1].legend(fontsize=8, loc="upper left")
    axes[1].grid(alpha=0.25)

    kv_v = [
        part3_hash["intact_gap_logits"],
        part3_hash["swap_period_keys_only_logits"],
        part3_hash["swap_period_values_only_logits"],
        part3_hash["swap_both_period_kv_logits"],
    ]
    axes[2].bar(range(4), kv_v, color=["#10b981", "#dc2626", "#f59e0b", "#2563eb"], width=0.55)
    axes[2].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[2].set_xticks(range(4))
    axes[2].set_xticklabels(["Intact\nWork Log", "Swap '.'\nKeys Only", "Swap '.'\nValues Only", "Swap BOTH\n'.' K + V!"], fontsize=8.3)
    axes[2].set_ylabel("Diagnostic Belief Gap (Logits)")
    axes[2].set_title(f"C. Implicit Bug '.' Hash Table ({part3_hash['both_kv_cancellation_recovery_pct']:.1f}%)")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp73_implicit_bug_emergence.png")
    plt.close(fig)
    print(f"[Exp 73] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
