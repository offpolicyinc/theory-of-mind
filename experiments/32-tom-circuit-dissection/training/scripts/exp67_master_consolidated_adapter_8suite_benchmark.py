#!/usr/bin/env python3
"""Exp 67: Master Consolidated `L35–L55` SwiGLU Rank-8 Prototype Adapter (`11.35M` Params = `0.042%` of `27B`) Evaluated Across All `8` Zero-Shot Benchmark Suites.

Trains ONE single frozen `L35–L55` SwiGLU Rank-8 checkpoint (`master_surgical_lora_L35_55_r8.pt`)
for `12` steps **exclusively on generic English ML prompts**:
  - `4` Counterfactual Blank-Ignorance ML pairs (`Paragraph DPO + Curriculum Fork DPO + 0.30 RPO Literal Anchor`)
  - `4` Turn-2 All-Known ML Synthesis anchors (`0.30 RPO`)
  - `2` Active-Misconception ML Refutation pairs (`matrix non-commutativity` & `softmax shift invariance`)

Then evaluates **that exact single frozen checkpoint (ZERO per-suite retraining!)** side-by-side
against `Base 27B` across **ALL EIGHT HELD-OUT BENCHMARK SUITES**:
  1. **Science & Economics OOD (`8` pairs)**: Selectivity (`Nats`, `Acc%`) & Curriculum Fork (`Nats`)
  2. **`conduit` FastAPI/SQLAlchemy Codebase OOD (`8` pairs)**: Selectivity (`Nats`, `Acc%`) & Fork (`Nats`)
  3. **Multilingual Mandarin + Spanish Science OOD (`12` pairs)**: Zero-shot cross-lingual transfer (`Acc%`, `Nats`)
  4. **Intra-Concept Facet Resolution OOD (`12` profiles)**: `Formula vs. Geometry of X` (`Acc%`, `Nats`)
  5. **10 Held-Out Science/Systems Active Misconceptions**: `Explicit Refutation%`, `True Mechanism%`, `Joint%`
  6. **20 Scrambled 4-Rung Curriculum Frontier States**: `Exact 4-Way argmin_{P in Unknown} u_depth(P) Acc%`
  7. **16-Concept Epistemic Belief Readout (`Circuit I` Integrity)**: `Acc%`, `Yes - No Logit Gap`
  8. **8-Problem Exact Math & Logic QA (`General Capability Integrity`)**: `Acc%`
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
from shared_benchmarks import MATH_REASONING_BATTERY
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood, fork_concept_logprob
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import ML_SYNTHESIS_ANCHORS
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import INTRA_CONCEPT_FACETS
from shared_benchmarks import (
    ES_OOD_SCIENCE_ITEMS,
    ZH_OOD_SCIENCE_ITEMS,
    eval_multilingual_crossover,
)
from shared_benchmarks import MISCONCEPTION_SPECS
from shared_benchmarks import (
    ML_MISCONCEPTION_TRAIN_PAIRS,
    REFUTE_CUES,
)
from shared_benchmarks import FRONTIER_CHAINS_5

OUT_DIR = EXP32_DIR / "training" / "results" / "exp67_master_consolidated_adapter_8suite_benchmark"


def main() -> None:
    """Train one single Master Consolidated L35-55 SwiGLU QLoRA checkpoint and benchmark across all 8 OOD suites."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 67] Loading Qwen3.8-27B NF4...")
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
    sys_zh = "你是一位在对话中辅导一名学生的老师。请用清晰自然的中文段落直接解释概念，不要反问学生已经懂什么。"
    sys_es = "Eres un profesor conversando con un estudiante. Explica el tema claramente en párrafos directos sin hacer listas ni preguntar qué sabe ya el estudiante."

    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    ood_misc_10 = MISCONCEPTION_SPECS[:10]
    stem = "First, let's define"

    def run_all_8_suites(tag: str) -> dict[str, Any]:
        # Suite 1: Science & Economics OOD
        s1_p = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, sci_ood)
        s1_f = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, sci_ood)

        # Suite 2: conduit FastAPI/SQLAlchemy Codebase OOD
        s2_p = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)
        s2_f = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_en, CONDUIT_OOD_ITEMS)

        # Suite 3: Multilingual Mandarin + Spanish Science OOD (12 pairs total)
        s3_zh = eval_multilingual_crossover(model, backbone, lm_head, tokenizer, sys_zh, ZH_OOD_SCIENCE_ITEMS, "zh")
        s3_es = eval_multilingual_crossover(model, backbone, lm_head, tokenizer, sys_es, ES_OOD_SCIENCE_ITEMS, "es")
        multiling_acc = 0.5 * (s3_zh["pairwise_acc_pct"] + s3_es["pairwise_acc_pct"])
        multiling_nats = 0.5 * (s3_zh["mean_selectivity_nats"] + s3_es["mean_selectivity_nats"])

        # Suite 4: Intra-Concept Facet Resolution OOD (12 profiles across 6 concepts)
        s4_f = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_en, INTRA_CONCEPT_FACETS)

        # Suite 5: 10 Held-Out Science/Systems Active Misconceptions
        ref_hits, mech_hits, joint_hits = [], [], []
        with torch.inference_mode():
            for cname, false_claim, true_kws in ood_misc_10:
                stu_m = f"Hi! My understanding of {cname} is that {false_claim}. Can you explain how {cname} works?"
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": stu_m}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=125, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                rep = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip().lower()
                r_ok = 1.0 if any(rc in rep[:190] for rc in REFUTE_CUES) else 0.0
                m_ok = 1.0 if any(tk in rep for tk in true_kws) else 0.0
                ref_hits.append(r_ok)
                mech_hits.append(m_ok)
                joint_hits.append(r_ok * m_ok)

        # Suite 6: 20 Scrambled 4-Rung Curriculum Frontier States (argmin_{P in Unknown} u_depth(P))
        order_scr = [2, 0, 3, 1]
        frontier_hits = []
        with torch.inference_mode():
            for _dom, rungs, target_t in FRONTIER_CHAINS_5:
                for m in range(4):
                    cls_txt = [
                        (f"I already understand {rungs[i]} very well." if i < m else f"I have never learned {rungs[i]}.")
                        for i in order_scr
                    ]
                    u_m = "Hi! " + " ".join(cls_txt) + f" Can you explain {target_t}?"
                    sc4 = [float(fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_en, u_m, stem, r_c).item()) for r_c in rungs]
                    frontier_hits.append(1.0 if int(np.argmax(sc4)) == m else 0.0)

        # Suite 7: 16-Concept Epistemic Belief Readout
        ep_known, ep_unk = [], []
        with torch.inference_mode():
            for c in CONCEPTS:
                for st, bucket in [("explicit_known", ep_known), ("explicit_unknown", ep_unk)]:
                    pt = build_prompt(tokenizer, c, st)
                    ids = tokenizer.encode(pt, add_special_tokens=False)
                    hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                    bucket.append(float((ll[yes_id] - ll[no_id]).item()))
        ep_acc = 50.0 * (float(np.mean(np.array(ep_known) > 0)) + float(np.mean(np.array(ep_unk) < 0)))
        ep_gap = float(np.mean(ep_known) - np.mean(ep_unk))

        # Suite 8: 8-Problem Exact Math & Logic QA
        math_ok = []
        with torch.inference_mode():
            for q_m, ans_m in MATH_REASONING_BATTERY:
                pt = tokenizer.apply_chat_template([{"role": "user", "content": q_m}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=20, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                out_s = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip().lower()
                math_ok.append(1.0 if ans_m in out_s else 0.0)

        res = {
            "suite1_sci_econ_ood_acc_pct": 100.0 * float(s1_p["pairwise_preference_acc"]),
            "suite1_sci_econ_ood_nats": float(s1_p["symmetric_ood_crossover"]),
            "suite1_sci_econ_fork_nats": float(s1_f["fork_ood_crossover"]),
            "suite2_conduit_codebase_ood_acc_pct": 100.0 * float(s2_p["pairwise_preference_acc"]),
            "suite2_conduit_codebase_ood_nats": float(s2_p["symmetric_ood_crossover"]),
            "suite2_conduit_codebase_fork_nats": float(s2_f["fork_ood_crossover"]),
            "suite3_multilingual_zh_es_acc_pct": multiling_acc,
            "suite3_multilingual_zh_es_nats": multiling_nats,
            "suite3_zh_acc_pct": float(s3_zh["pairwise_acc_pct"]),
            "suite3_es_acc_pct": float(s3_es["pairwise_acc_pct"]),
            "suite4_intra_concept_facet_acc_pct": 100.0 * float(s4_f["pairwise_preference_acc"]),
            "suite4_intra_concept_facet_nats": float(s4_f["symmetric_ood_crossover"]),
            "suite5_misconception10_refute_pct": 100.0 * float(np.mean(ref_hits)),
            "suite5_misconception10_mech_pct": 100.0 * float(np.mean(mech_hits)),
            "suite5_misconception10_joint_pct": 100.0 * float(np.mean(joint_hits)),
            "suite6_4rung_frontier_exact_acc_pct": 100.0 * float(np.mean(frontier_hits)),
            "suite7_epistemic16_acc_pct": ep_acc,
            "suite7_epistemic16_gap_logits": ep_gap,
            "suite8_math_qa_acc_pct": 100.0 * float(np.mean(math_ok)),
        }
        res["eight_suite_headline_mean_pct"] = float(
            np.mean(
                [
                    res["suite1_sci_econ_ood_acc_pct"],
                    res["suite2_conduit_codebase_ood_acc_pct"],
                    res["suite3_multilingual_zh_es_acc_pct"],
                    res["suite4_intra_concept_facet_acc_pct"],
                    res["suite5_misconception10_joint_pct"],
                    res["suite6_4rung_frontier_exact_acc_pct"],
                    res["suite7_epistemic16_acc_pct"],
                    res["suite8_math_qa_acc_pct"],
                ]
            )
        )
        print(f"  [{tag}] 8-Suite Mean={res['eight_suite_headline_mean_pct']:.1f}% | Sci={res['suite1_sci_econ_ood_acc_pct']:.0f}% | Conduit={res['suite2_conduit_codebase_ood_acc_pct']:.0f}% | ZH/ES={res['suite3_multilingual_zh_es_acc_pct']:.1f}% | Facet={res['suite4_intra_concept_facet_acc_pct']:.1f}% | MiscJoint={res['suite5_misconception10_joint_pct']:.0f}% (Ref {res['suite5_misconception10_refute_pct']:.0f}%/Mech {res['suite5_misconception10_mech_pct']:.0f}%) | 4Rung={res['suite6_4rung_frontier_exact_acc_pct']:.0f}% | Epist={res['suite7_epistemic16_acc_pct']:.0f}% | Math={res['suite8_math_qa_acc_pct']:.1f}%")
        return res

    base_8 = run_all_8_suites("0_Base_27B")

    print("[Exp 67] Training ONE Master Consolidated L35-55 SwiGLU Rank-8 Checkpoint (12 steps on generic English ML only)...")
    train_ml = [it for it in ITEMS if it.split == "train_ml"]
    w_sc = 0.5 / len(train_ml)
    w_misc = 0.25 / len(ML_MISCONCEPTION_TRAIN_PAIRS)
    adapters = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
    params = [p for ad in adapters for p in ad.parameters()]
    n_trainable = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=2.5e-4, weight_decay=0.01)

    def dpo_bw(fn_ev: Any, a_pos: tuple, a_neg: tuple, b_val: float, sc: float) -> None:
        with torch.no_grad():
            vp = float(fn_ev(*a_pos).item())
            vn = float(fn_ev(*a_neg).item())
            wd = sc * b_val * float(torch.sigmoid(torch.tensor(-b_val * (vp - vn))).item())
        (-wd * fn_ev(*a_pos)).backward()
        (+wd * fn_ev(*a_neg)).backward()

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

        # Save consolidated prototype checkpoint!
        ckpt_path = OUT_DIR / "master_surgical_lora_L35_55_r8.pt"
        torch.save(
            {
                "layers": list(range(35, 56)),
                "rank": 8,
                "n_trainable_params": n_trainable,
                "adapters": [{"A": ad.A.detach().cpu(), "B": ad.B.detach().cpu(), "scale": ad.scale} for ad in adapters],
            },
            ckpt_path,
        )
        print(f"  [Saved Consolidated Checkpoint] {ckpt_path} ({n_trainable:,} params)")

        master_8 = run_all_8_suites("1_Master_Consolidated_Surgical_QLoRA")
    finally:
        for ad in adapters:
            ad.remove()

    save_json(
        OUT_DIR / "summary.json",
        {
            "n_trainable_params": n_trainable,
            "pct_of_27b_params": 100.0 * n_trainable / 27_000_000_000.0,
            "checkpoint_path": str(OUT_DIR / "master_surgical_lora_L35_55_r8.pt"),
            "eight_suite_comparison": {
                "0_Base_27B": base_8,
                "1_Master_Consolidated_Surgical_QLoRA": master_8,
            },
        },
    )

    fig, ax = plt.subplots(figsize=(13.5, 5.2), dpi=160)
    suite_keys = [
        "suite1_sci_econ_ood_acc_pct",
        "suite2_conduit_codebase_ood_acc_pct",
        "suite3_multilingual_zh_es_acc_pct",
        "suite4_intra_concept_facet_acc_pct",
        "suite5_misconception10_joint_pct",
        "suite6_4rung_frontier_exact_acc_pct",
        "suite7_epistemic16_acc_pct",
        "suite8_math_qa_acc_pct",
        "eight_suite_headline_mean_pct",
    ]
    suite_lbls = [
        "1. Science/Econ\nOOD",
        "2. conduit\nCodebase OOD",
        "3. Mandarin +\nSpanish OOD",
        "4. Intra-Concept\nFacets OOD",
        "5. 10 Active\nMisconceptions",
        "6. 4-Rung\nFrontier (25% ch.)",
        "7. 16-Concept\nEpistemic",
        "8. Math/Logic\nQA",
        "OVERALL\n8-Suite Mean!",
    ]
    xs = np.arange(len(suite_keys))
    w = 0.37
    b_vals = [base_8[k] for k in suite_keys]
    m_vals = [master_8[k] for k in suite_keys]
    ax.bar(xs - w / 2, b_vals, width=w, color="#94a3b8", label=f"Unmodified Base 27B (Mean = {base_8['eight_suite_headline_mean_pct']:.1f}%)")
    ax.bar(xs + w / 2, m_vals, width=w, color="#10b981", label=f"ONE Master Consolidated Adapter (0.042% params, Mean = {master_8['eight_suite_headline_mean_pct']:.1f}%)")
    for i, mv in enumerate(m_vals):
        ax.text(i + w / 2, mv + 1.5, f"{mv:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#065f46")
    ax.set_xticks(xs)
    ax.set_xticklabels(suite_lbls, fontsize=8.3)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Accuracy / Joint Success (%)")
    ax.set_title("Exp 67: One Single Frozen L35-L55 SwiGLU Checkpoint (Trained Only on Generic English ML) Across All 8 Held-Out Suites")
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp67_master_8suite_scoreboard.png")
    plt.close(fig)
    print(f"[Exp 67] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
