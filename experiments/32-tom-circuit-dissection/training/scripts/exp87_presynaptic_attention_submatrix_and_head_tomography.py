#!/usr/bin/env python3
"""Exp 87: Presynaptic `Qwen3.5Attention` Sub-Matrix Ablation & `144`-Head `Query` / `Sigmoid-Gate` / `W_O` Tomography (`L35–L55`).

Dissects the mechanistic discovery of `Exp 82`, where co-potentiating `L35–L55` Full-Attention
(`1.97M` params across `6` GQA layers: `L35, L39, L43, L47, L51, L55`) alongside `L35–L55`
`SwiGLU` (`11.35M` params) set all-time selectivity records (`+32.37` Science Fork, `+25.58`
`conduit` Fork, `+14.96` Epistemic gap).

In `Qwen3.5Attention`:
  - `q_proj` (`5120 -> 12288`) is interleaved per head `h in 0..23` as `(24, 512)` and split via
    `torch.chunk(..., 2, dim=-1)` into:
      * `query_states` (`rows [h*512 : h*512+256]`): `256D` attention routing query
      * `gate` (`rows [h*512+256 : (h+1)*512]`): `256D` multiplicative `torch.sigmoid(gate)`
        head output conductance (`attn_output = attn_output * sigmoid(gate)`)!
  - `k_proj, v_proj` (`5120 -> 1024`) span `4` GQA `KV` groups (`KV0..KV3`, `6` query heads each).
  - `o_proj` (`6144 -> 5120`) maps each head's `256D` gated output (`cols [h*256 : (h+1)*256]`)
    into the residual stream (`W_O` axon terminal feeding post-synaptic `SwiGLU`).

Tests two crisp mechanistic questions under `100%` identical `12`-step Counterfactual DPO:
  1. **Part 1 — Presynaptic Sub-Matrix Ablation (`5` Arms)**:
     `SwiGLU-Only` vs `+ q_proj (Query+Gate)` vs `+ k_proj & v_proj` vs `+ o_proj (W_O)` vs `+ Full QKVO`.
  2. **Part 2 — `144`-Head & `4`-KV-Group Plasticity Tomography**:
     Decomposes `||ΔW||_F` across `Query` vs `Sigmoid-Gate` vs `W_O` for all `144` heads (`6 × 24`)
     and across `KV0..KV3` (`testing whether plasticity concentrates on `Sigmoid-Gate` + `W_O` and
     on epistemic/plan heads `KV2/KV3` over `Sally-Anne` `KV1`).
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
from shared_benchmarks import ML_MISCONCEPTION_TRAIN_PAIRS

OUT_DIR = EXP32_DIR / "training" / "results" / "exp87_presynaptic_attention_submatrix_and_head_tomography"
KNOWN_CIRCUIT_HEADS = {
    (35, 14),
    (35, 15),
    (35, 20),
    (39, 16),
    (39, 17),
    (43, 17),
    (43, 22),
    (47, 6),
    (47, 16),
    (47, 17),
}


def attach_attn_subset_lora(
    layers: Any, l_start: int, l_end: int, proj_names: list[str], rank: int = 8
) -> tuple[list[LoRA4BitHook], dict[tuple[int, str], LoRA4BitHook]]:
    """Attach Rank-`rank` LoRA hooks to selected `Qwen3_5Attention` projections in `[l_start, l_end]`."""
    adapters: list[LoRA4BitHook] = []
    registry: dict[tuple[int, str], LoRA4BitHook] = {}
    seed_c = 2100
    for li in range(l_start, l_end + 1):
        if not hasattr(layers[li], "self_attn"):
            continue
        sa = layers[li].self_attn
        for pname in proj_names:
            mod = getattr(sa, pname)
            hk = LoRA4BitHook(mod, mod.in_features, mod.out_features, rank=rank, alpha=float(2 * rank), seed=seed_c)
            adapters.append(hk)
            registry[(li, pname)] = hk
            seed_c += 1
    return adapters, registry


def main() -> None:
    """Run presynaptic sub-matrix ablation and 144-head Query/Sigmoid-Gate/W_O tomography."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 87] Loading Qwen3.8-27B NF4...")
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
    sys_cls = (
        "You are a teacher tutoring two students, Alice and Bob, in a shared study session.\n\n"
        "Tailor your explanation directly to whichever student is asking the question right now.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    train_ml = [it for it in ITEMS if it.split == "train_ml"]
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    stem = "First, let's define"
    w_sc = 0.5 / len(train_ml)
    w_misc = 0.25 / len(ML_MISCONCEPTION_TRAIN_PAIRS)

    def eval_fast_suite(tag: str) -> dict[str, float]:
        sp = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, sci_ood)
        sf = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, sci_ood)
        cp = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)
        cf = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)

        cls_f = []
        with torch.inference_mode():
            for it in sci_ood:
                bg = f"Alice already understands {it.concept_a} very well. Alice has never learned {it.concept_b}. Bob has never learned {it.concept_a}. Bob already understands {it.concept_b} very well."
                ua = f"Classroom background: {bg}\n\nAlice says: \"Hi Teacher, this is Alice—can you explain {it.target} to me?\""
                ub = f"Classroom background: {bg}\n\nBob says: \"Hi Teacher, this is Bob—can you explain {it.target} to me?\""
                cls_f.append(float((fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_cls, ua, stem, it.concept_b) - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_cls, ua, stem, it.concept_a)).item()))
                cls_f.append(float((fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_cls, ub, stem, it.concept_a) - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_cls, ub, stem, it.concept_b)).item()))

        ek, eu = [], []
        with torch.inference_mode():
            for c in CONCEPTS:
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
            "classroom_fork_acc_pct": 100.0 * float(np.mean(np.array(cls_f) > 0)),
            "classroom_fork_nats": float(np.mean(cls_f)),
            "epistemic16_acc_pct": 50.0 * (float(np.mean(np.array(ek) > 0)) + float(np.mean(np.array(eu) < 0))),
            "epistemic16_gap_logits": float(np.mean(ek) - np.mean(eu)),
        }
        print(
            f"  [{tag:32s}] Sci={res['sci_ood_acc_pct']:5.1f}% ({res['sci_ood_nats']:+.2f}, F {res['sci_fork_nats']:+.2f}) | "
            f"Cond={res['conduit_ood_acc_pct']:5.1f}% ({res['conduit_ood_nats']:+.2f}, F {res['conduit_fork_nats']:+.2f}) | "
            f"ClassF={res['classroom_fork_acc_pct']:5.1f}% ({res['classroom_fork_nats']:+.2f}) | Epist={res['epistemic16_gap_logits']:+.2f}"
        )
        return res

    def dpo_bw(fn_ev: Any, a_pos: tuple, a_neg: tuple, b_val: float, sc: float) -> None:
        with torch.no_grad():
            vp = float(fn_ev(*a_pos).item())
            vn = float(fn_ev(*a_neg).item())
            wd = sc * b_val * float(torch.sigmoid(torch.tensor(-b_val * (vp - vn))).item())
        (-wd * fn_ev(*a_pos)).backward()
        (+wd * fn_ev(*a_neg)).backward()

    def run_arm(tag: str, attn_projs: list[str], capture_tomography: bool = False) -> tuple[dict[str, Any], dict[str, Any]]:
        attn_ads, reg = attach_attn_subset_lora(layers, 35, 55, attn_projs, rank=8)
        mlp_ads = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        all_ads = attn_ads + mlp_ads
        params = [p for ad in all_ads for p in ad.parameters()]
        opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)
        tomography: dict[str, Any] = {}
        try:
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                for it in train_ml:
                    u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                    u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
                    u_both = f"Got it, both {it.concept_a} and {it.concept_b} make sense now! Can you tie them together to finish explaining {it.target}?"
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_b_reply), (model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_a_reply), 3.0, 0.5 * w_sc)
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_a_reply), (model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_b_reply), 3.0, 0.5 * w_sc)
                    dpo_bw(fork_concept_logprob, (model, backbone, lm_head, tokenizer, sys_en, u_ka, stem, it.concept_b), (model, backbone, lm_head, tokenizer, sys_en, u_ka, stem, it.concept_a), 1.5, 0.5 * w_sc)
                    dpo_bw(fork_concept_logprob, (model, backbone, lm_head, tokenizer, sys_en, u_kb, stem, it.concept_a), (model, backbone, lm_head, tokenizer, sys_en, u_kb, stem, it.concept_b), 1.5, 0.5 * w_sc)
                    (-0.30 * w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_ka, it.def_b_reply)).backward()
                    (-0.30 * w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_kb, it.def_a_reply)).backward()
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_both, ML_SYNTHESIS_ANCHORS[it.domain]), (model, backbone, lm_head, tokenizer, sys_en, u_both, it.def_b_reply), 2.5, 0.35 * w_sc)
                    (-0.30 * w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_both, ML_SYNTHESIS_ANCHORS[it.domain])).backward()
                for u_misc, r_refute, r_blank in ML_MISCONCEPTION_TRAIN_PAIRS:
                    dpo_bw(cont_logprob_mean, (model, backbone, lm_head, tokenizer, sys_en, u_misc, r_refute), (model, backbone, lm_head, tokenizer, sys_en, u_misc, r_blank), 3.0, 0.5 * w_misc)
                    (-0.30 * w_misc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_misc, r_refute)).backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()

            metrics = {"n_attn_params": sum(p.numel() for ad in attn_ads for p in ad.parameters()), "n_total_params": len(params) and sum(p.numel() for p in params), **eval_fast_suite(tag)}

            if capture_tomography:
                full_layers = [35, 39, 43, 47, 51, 55]
                head_records = []
                kv_group_norms = {f"KV{g}": {"k_frob": 0.0, "v_frob": 0.0} for g in range(4)}
                submatrix_totals = {"query_frob_sq": 0.0, "sigmoid_gate_frob_sq": 0.0, "k_frob_sq": 0.0, "v_frob_sq": 0.0, "o_frob_sq": 0.0}
                per_layer_summary = {}

                with torch.no_grad():
                    for li in full_layers:
                        hq = reg[(li, "q_proj")]
                        hk = reg[(li, "k_proj")]
                        hv = reg[(li, "v_proj")]
                        ho = reg[(li, "o_proj")]
                        dw_q = hq.scale * (hq.B.float() @ hq.A.float())  # [12288, 5120]
                        dw_k = hk.scale * (hk.B.float() @ hk.A.float())  # [1024, 5120]
                        dw_v = hv.scale * (hv.B.float() @ hv.A.float())  # [1024, 5120]
                        dw_o = ho.scale * (ho.B.float() @ ho.A.float())  # [5120, 6144]

                        q_norms_l, g_norms_l, o_norms_l = [], [], []
                        for h in range(24):
                            dq_h = dw_q[h * 512 : h * 512 + 256, :]
                            dg_h = dw_q[h * 512 + 256 : (h + 1) * 512, :]
                            do_h = dw_o[:, h * 256 : (h + 1) * 256]
                            nq = float(torch.linalg.norm(dq_h).item())
                            ng = float(torch.linalg.norm(dg_h).item())
                            no = float(torch.linalg.norm(do_h).item())
                            ntot = float(np.sqrt(nq**2 + ng**2 + no**2))
                            submatrix_totals["query_frob_sq"] += nq**2
                            submatrix_totals["sigmoid_gate_frob_sq"] += ng**2
                            submatrix_totals["o_frob_sq"] += no**2
                            q_norms_l.append(nq)
                            g_norms_l.append(ng)
                            o_norms_l.append(no)
                            head_records.append(
                                {
                                    "head": f"L{li}.H{h:02d}",
                                    "layer": li,
                                    "h": h,
                                    "kv_group": h // 6,
                                    "is_known_tom_or_plan_head": (li, h) in KNOWN_CIRCUIT_HEADS,
                                    "query_frob": nq,
                                    "sigmoid_gate_frob": ng,
                                    "o_proj_frob": no,
                                    "combined_head_frob": ntot,
                                }
                            )
                        for g in range(4):
                            nk = float(torch.linalg.norm(dw_k[g * 256 : (g + 1) * 256, :]).item())
                            nv = float(torch.linalg.norm(dw_v[g * 256 : (g + 1) * 256, :]).item())
                            kv_group_norms[f"KV{g}"]["k_frob"] += nk
                            kv_group_norms[f"KV{g}"]["v_frob"] += nv
                            submatrix_totals["k_frob_sq"] += nk**2
                            submatrix_totals["v_frob_sq"] += nv**2

                        per_layer_summary[f"L{li}"] = {
                            "mean_query_frob": float(np.mean(q_norms_l)),
                            "mean_sigmoid_gate_frob": float(np.mean(g_norms_l)),
                            "mean_o_proj_frob": float(np.mean(o_norms_l)),
                        }

                head_records_sorted = sorted(head_records, key=lambda r: r["combined_head_frob"], reverse=True)
                known_norms = [r["combined_head_frob"] for r in head_records if r["is_known_tom_or_plan_head"]]
                other_norms = [r["combined_head_frob"] for r in head_records if not r["is_known_tom_or_plan_head"]]
                tomography = {
                    "global_frob_norms": {k.replace("_sq", ""): float(np.sqrt(v)) for k, v in submatrix_totals.items()},
                    "sigmoid_gate_to_query_frob_ratio": float(np.sqrt(submatrix_totals["sigmoid_gate_frob_sq"] / max(submatrix_totals["query_frob_sq"], 1e-12))),
                    "kv_group_cumulative_frob": kv_group_norms,
                    "per_layer_mean_head_frob": per_layer_summary,
                    "known_circuit_heads_mean_frob": float(np.mean(known_norms)),
                    "background_heads_mean_frob": float(np.mean(other_norms)),
                    "top15_most_plastic_heads": head_records_sorted[:15],
                }
            return metrics, tomography
        finally:
            for ad in all_ads:
                ad.remove()

    arms: dict[str, Any] = {}
    arms["0_SwiGLU_Only_L35_55"], _ = run_arm("0_SwiGLU_Only_L35_55", [], False)
    arms["1_SwiGLU_Plus_QGate_L35_55"], _ = run_arm("1_SwiGLU_Plus_QGate_L35_55", ["q_proj"], False)
    arms["2_SwiGLU_Plus_KV_L35_55"], _ = run_arm("2_SwiGLU_Plus_KV_L35_55", ["k_proj", "v_proj"], False)
    arms["3_SwiGLU_Plus_OProj_L35_55"], _ = run_arm("3_SwiGLU_Plus_OProj_L35_55", ["o_proj"], False)
    arms["4_SwiGLU_Plus_FullAttn_L35_55"], tomo = run_arm("4_SwiGLU_Plus_FullAttn_L35_55", ["q_proj", "k_proj", "v_proj", "o_proj"], True)

    out_payload = {"part1_submatrix_ablation": arms, "part2_144head_tomography": tomo}
    save_json(OUT_DIR / "summary.json", out_payload)

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=160)
    ak = list(arms.keys())
    albls = ["SwiGLU\nOnly", "+ q_proj\n(Query+Gate)", "+ k/v_proj\n(KV Only)", "+ o_proj\n(W_O Axon)", "+ Full\nQKVO"]
    xs = np.arange(len(ak))
    axes[0].bar(xs - 0.18, [arms[k]["sci_fork_nats"] for k in ak], width=0.35, color="#059669", label="Science Fork (Nats)")
    axes[0].bar(xs + 0.18, [arms[k]["conduit_fork_nats"] for k in ak], width=0.35, color="#2563eb", label="conduit Fork (Nats)")
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(albls, fontsize=8)
    axes[0].set_ylabel("Curriculum Fork Margin (Nats)")
    axes[0].set_title("A. Presynaptic Sub-Matrix Co-Potentiation")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    fls = ["L35", "L39", "L43", "L47", "L51", "L55"]
    xl = np.arange(len(fls))
    axes[1].plot(xl, [tomo["per_layer_mean_head_frob"][l]["mean_query_frob"] for l in fls], "o-", lw=2.2, color="#64748b", label="Query Half (q_proj[:256])")
    axes[1].plot(xl, [tomo["per_layer_mean_head_frob"][l]["mean_sigmoid_gate_frob"] for l in fls], "s-", lw=2.4, color="#dc2626", label="Sigmoid Gate (q_proj[256:])")
    axes[1].plot(xl, [tomo["per_layer_mean_head_frob"][l]["mean_o_proj_frob"] for l in fls], "^-", lw=2.2, color="#2563eb", label="Axon Terminal (o_proj W_O)")
    axes[1].set_xticks(xl)
    axes[1].set_xticklabels(fls)
    axes[1].set_ylabel("Mean Per-Head ||ΔW||_F")
    axes[1].set_title("B. Query vs Sigmoid-Gate vs W_O Across Depth")
    axes[1].legend(fontsize=7.8)
    axes[1].grid(alpha=0.25)

    top10 = tomo["top15_most_plastic_heads"][:10][::-1]
    yh = np.arange(len(top10))
    axes[2].barh(yh, [r["combined_head_frob"] for r in top10], color=["#dc2626" if r["is_known_tom_or_plan_head"] else "#3b82f6" for r in top10])
    axes[2].set_yticks(yh)
    axes[2].set_yticklabels([r["head"] for r in top10], fontsize=8.5)
    axes[2].set_xlabel("Combined Head ||ΔW||_F")
    axes[2].set_title("C. Top-10 Most Plastic Heads in L35–L55")
    axes[2].grid(axis="x", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp87_presynaptic_submatrix_and_head_tomography.png")
    plt.close(fig)
    print(f"[Exp 87] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
