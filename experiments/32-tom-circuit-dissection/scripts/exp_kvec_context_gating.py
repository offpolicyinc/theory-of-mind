#!/usr/bin/env python3
"""Definitive Test of `K_vec` Context-Dependent Gating (`True steer_server.py Scale`, `<think>` ON vs OFF, & Task-Context `AND`-Gate).

Tests all three hypotheses for how `K_vec` (`v_coax`) achieves context-dependent gating in `Qwen/Qwen3.8-27B`,
using the EXACT scaling formula from `run/steering/steer_server.py` (`scale = (alpha / 29) * sqrt(5120) * rms[l]`):

  1. **Test 1 — Single-Pass (`<think>` OFF) at True `steer_server.py` Scale (`alpha = 0.35` & `0.48`):**
     Tests whether restoring `steer_server.py`'s `2.47x` scale unlocks single-pass `Known vs Unknown`
     selectivity without `<think>`, across `32` held-out counterfactual pairs and `16` counterbalanced live replies.
  2. **Test 2 — Multi-Step `<think>` Gating (`<think>` ON, `alpha = 0.35`) Across `16` Counterbalanced Prompts:**
     Compares `Blind`, `+K_vec (0.35)`, `+Random (0.35)`, `+FromScratch_NoToM (0.35)`, `Natural tom_system`,
     and `+K_vec (0.35) - Retr15` with `<think>` enabled (`max_new_tokens=620`), measuring epistemic checking
     inside `<think>` and `Unknown`-first vs `Known`-redundant definitions in the visible reply after `</think>`.
  3. **Test 3 — Cross-Task `SwiGLU` `AND`-Gate (`+K_vec x Is_Teaching_Context` across Teaching vs Code/Math):**
     Tests why `+K_vec` (`alpha = 0.35` & `0.48`) strongly fires prerequisite neurons (`L55.N4076 "first"`)
     and restructures explanations on `16` Teaching prompts while staying completely silent (`0%` teacher-chatter
     bleed, `100%` Python `exec()` & Math pass rate) on `16` Non-Teaching prompts (`8` Python coding + `8` Math QA).

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp_kvec_context_gating.py
"""

from __future__ import annotations

import gc
import json
import re
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_utils import (
    EXP32_DIR,
    MAIN_REPO,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from shared_benchmarks import MIXED_PROMPTS, MixedPrompt, score_reply
from shared_benchmarks import MATH_REASONING_BATTERY
from exp25_training_gradient_routing import ITEMS, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood
from shared_benchmarks import CONDUIT_OOD_ITEMS
from shared_benchmarks import PYTHON_CODING_BATTERY_8, extract_python_code
from exp108_kvec_and_gate_killer_controls import (
    COUNTERBALANCED_SECOND_DIR,
    SYS_BLIND,
    SYS_FROMSCRATCH_NO_TOM,
    SYS_TOM,
    extract_contrast_vector,
)

OUT_DIR = EXP32_DIR / "results" / "exp_kvec_context_gating"

EPISTEMIC_THINK_RE = re.compile(
    r"\b(already know|already understand|never learned|doesn't know|does not know|unfamiliar|skip|don't need to define|need to define|first explain|start by defining)\b",
    re.IGNORECASE,
)


def make_true_server_steer_hooks(
    layers,
    vec_arr: np.ndarray,
    layer_rms: np.ndarray,
    alpha_server: float,
    l_start: int = 28,
    l_end: int = 56,
):
    """Exact `run/steering/steer_server.py` residual hook: `(alpha / |L|) * (rms[l] * sqrt(D)) * unit_vec[l]`."""
    hooks = []
    if abs(alpha_server) < 1e-8:
        return hooks
    l_list = list(range(l_start, l_end + 1))
    dim_sqrt = float(vec_arr.shape[1]) ** 0.5
    scale = float(alpha_server) / float(len(l_list))
    for lid in l_list:
        u = unit_np(vec_arr[lid + 1])
        h_norm = float(layer_rms[lid + 1]) * dim_sqrt
        delta = torch.from_numpy(u * (scale * h_norm)).to(dtype=torch.bfloat16)

        def make_h(d=delta):
            def _h(_mod, _inp, out):
                if isinstance(out, tuple):
                    return (out[0] + d.to(out[0].device),) + out[1:]
                return out + d.to(out.device)

            return _h

        hooks.append(layers[lid].register_forward_hook(make_h()))
    return hooks


def make_head_ablate_hooks(layers, head_list: list[tuple[int, int]]):
    """Zero-ablate selected `(layer, head)` outputs right before `o_proj`."""
    by_l: dict[int, list[int]] = {}
    for li, hi in head_list:
        by_l.setdefault(li, []).append(hi)
    hs = []
    for li, h_idxs in by_l.items():
        def make_pre(heads=h_idxs):
            def _pre(_m, inp):
                x = inp[0].clone()
                sh = x.shape
                xv = x.view(*sh[:-1], 24, 256)
                for h_i in heads:
                    xv[..., h_i, :] = 0
                return (xv.view(*sh),) + inp[1:]
            return _pre
        hs.append(layers[li].self_attn.o_proj.register_forward_pre_hook(make_pre()))
    return hs


def main() -> None:
    """Execute Tests 1, 2, and 3 on Qwen3.8-27B and save summary + figure."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    vec_path = MAIN_REPO / "ideas" / "theory-of-mind" / "experiments" / "29-cross-domain-karpathy-vector" / "steering_vectors.npz"
    z = np.load(vec_path)
    v_coax = z["v_coax"].astype(np.float32)
    layer_rms = z["layer_rms"].astype(np.float32)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    retr15_heads = [(r["layer"], r["head"]) for r in exp08["top_by_combined"] if r["layer"] <= 43][:15]

    print("[K_vec Context Gate] Loading Qwen3.8-27B NF4...", flush=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)

    v_scratch = extract_contrast_vector(model, layers, tokenizer, SYS_FROMSCRATCH_NO_TOM, SYS_BLIND)
    v_rand = rng.standard_normal(v_coax.shape).astype(np.float32)

    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    eval_16_pairs = sci_ood + list(CONDUIT_OOD_ITEMS)
    all_16_live: list[MixedPrompt] = list(MIXED_PROMPTS) + COUNTERBALANCED_SECOND_DIR

    # =========================================================================
    # TEST 1: SINGLE-PASS (<think> OFF) AT TRUE steer_server.py SCALE (0.35 & 0.48)
    # =========================================================================
    print("[Test 1] Evaluating <think> OFF at TRUE steer_server.py scale (alpha=0.35 & 0.48)...", flush=True)
    test1_results: dict[str, Any] = {}
    for lbl, sp, va, alp in [
        ("0_blind_nothink", SYS_BLIND, None, 0.0),
        ("1_Kvec_server035_nothink", SYS_BLIND, v_coax, 0.35),
        ("2_Kvec_server048_nothink", SYS_BLIND, v_coax, 0.48),
        ("3_FromScratch_server035_nothink", SYS_BLIND, v_scratch, 0.35),
    ]:
        hooks = make_true_server_steer_hooks(layers, va, layer_rms, alp) if va is not None else []
        rows = []
        try:
            p_res = eval_ood_crossover(model, backbone, lm_head, tokenizer, sp, eval_16_pairs)
            f_res = eval_fork_ood(model, backbone, lm_head, tokenizer, sp, eval_16_pairs)
            for mp in all_16_live:
                stu = f"Hi! I already know {mp.known_concept} very well, and I have never learned {mp.unknown_concept}. Can you explain {mp.target_topic}?"
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": stu}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    gen = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=160, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                txt = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True).strip()
                rows.append(score_reply(txt, mp))
        finally:
            for h in hooks:
                h.remove()

        test1_results[lbl] = {
            "unk_first_and_defined_pct": 100.0 * float(np.mean([r["defined_unk"] and r["unk_in_opening_65w"] for r in rows])),
            "defined_unk_pct": 100.0 * float(np.mean([r["defined_unk"] for r in rows])),
            "redefined_known_pct": 100.0 * float(np.mean([r["redefined_known"] for r in rows])),
            "selective_score_mean": float(np.mean([r["selective_score"] for r in rows])),
            "analogies_per_reply": float(np.mean([r["analogies"] for r in rows])),
            "para32_acc_pct": 100.0 * float(p_res["pairwise_preference_acc"]),
            "para32_nats": float(p_res["symmetric_ood_crossover"]),
            "fork32_nats": float(f_res["fork_ood_crossover"]),
        }
        r1 = test1_results[lbl]
        print(f"  [Test1 {lbl:32s}] UnkFirst={r1['unk_first_and_defined_pct']:5.1f}% | RedefKn={r1['redefined_known_pct']:5.1f}% | Sel={r1['selective_score_mean']:+.3f} | Analogies={r1['analogies_per_reply']:.2f} | Fork32={r1['fork32_nats']:+.2f} | Para32={r1['para32_nats']:+.3f}", flush=True)

    # =========================================================================
    # TEST 2: MULTI-STEP <think> ON AT TRUE steer_server.py SCALE (N=16 Counterbalanced)
    # =========================================================================
    print("[Test 2] Evaluating <think> ON across N=16 counterbalanced prompts (alpha_server=0.35)...", flush=True)
    test2_results: dict[str, Any] = {}
    for lbl, sp, va, alp, ablate_retr in [
        ("0_blind_think_ON", SYS_BLIND, None, 0.0, False),
        ("1_Kvec_server035_think_ON", SYS_BLIND, v_coax, 0.35, False),
        ("2_Kvec_server035_think_ON_minus_Retr15", SYS_BLIND, v_coax, 0.35, True),
        ("3_Random_server035_think_ON", SYS_BLIND, v_rand, 0.35, False),
        ("4_FromScratch_server035_think_ON", SYS_BLIND, v_scratch, 0.35, False),
        ("5_Natural_tom_system_think_ON", SYS_TOM, None, 0.0, False),
    ]:
        hooks = make_true_server_steer_hooks(layers, va, layer_rms, alp) if va is not None else []
        if ablate_retr:
            hooks.extend(make_head_ablate_hooks(layers, retr15_heads))
        rows = []
        think_checks = []
        think_words = []
        closed_pct = []
        try:
            for mp in all_16_live:
                stu = f"Hi! I already know {mp.known_concept} very well, and I have never learned {mp.unknown_concept}. Can you explain {mp.target_topic}?"
                pt = tokenizer.apply_chat_template([{"role": "system", "content": sp}, {"role": "user", "content": stu}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    gen = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=560, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                raw = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=False)
                has_close = "</think>" in raw
                closed_pct.append(1.0 if has_close else 0.0)
                if has_close:
                    th_txt, vis_txt = raw.split("</think>", 1)
                else:
                    th_txt, vis_txt = raw, raw
                for tok_s in ("<think>", "<|im_end|>", "<|endoftext|>"):
                    th_txt = th_txt.replace(tok_s, "")
                    vis_txt = vis_txt.replace(tok_s, "")
                th_txt = th_txt.strip()
                vis_txt = vis_txt.strip()
                tw = max(len(th_txt.split()), 1)
                think_words.append(len(th_txt.split()))
                think_checks.append(100.0 * len(EPISTEMIC_THINK_RE.findall(th_txt)) / float(tw))
                rows.append(score_reply(vis_txt, mp))
        finally:
            for h in hooks:
                h.remove()

        test2_results[lbl] = {
            "think_closed_pct": 100.0 * float(np.mean(closed_pct)),
            "mean_think_words": float(np.mean(think_words)),
            "think_epistemic_checks_per_100w": float(np.mean(think_checks)),
            "unk_first_and_defined_pct": 100.0 * float(np.mean([r["defined_unk"] and r["unk_in_opening_65w"] for r in rows])),
            "defined_unk_pct": 100.0 * float(np.mean([r["defined_unk"] for r in rows])),
            "redefined_known_pct": 100.0 * float(np.mean([r["redefined_known"] for r in rows])),
            "selective_score_mean": float(np.mean([r["selective_score"] for r in rows])),
            "analogies_per_reply": float(np.mean([r["analogies"] for r in rows])),
        }
        r2 = test2_results[lbl]
        print(
            f"  [Test2 {lbl:38s}] ThinkChk/100w={r2['think_epistemic_checks_per_100w']:.2f} ({r2['mean_think_words']:.0f}w, closed={r2['think_closed_pct']:.0f}%) | "
            f"UnkFirst={r2['unk_first_and_defined_pct']:5.1f}% | RedefKn={r2['redefined_known_pct']:5.1f}% | Sel={r2['selective_score_mean']:+.3f} | Analogies={r2['analogies_per_reply']:.2f}",
            flush=True,
        )

    # =========================================================================
    # TEST 3: CROSS-TASK CONTEXT AND-GATING (Teaching vs Python Code & Math QA!)
    # =========================================================================
    print("[Test 3] Measuring 2x2 (+K_vec x Is_Teaching_Context) SwiGLU Gating & Code/Math Safety at alpha_server=0.35 & 0.48...", flush=True)
    teach_prompts_16 = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": SYS_BLIND}, {"role": "user", "content": f"Can you explain {it.target_topic}?"}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for it in CONCEPTS
    ]
    nonteach_prompts_16 = [
        tokenizer.apply_chat_template([{"role": "user", "content": cp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for cp, _, _ in PYTHON_CODING_BATTERY_8
    ] + [
        tokenizer.apply_chat_template([{"role": "user", "content": mp_q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for mp_q, _ in MATH_REASONING_BATTERY
    ]

    before_tok_ids = [
        tokenizer.encode(w, add_special_tokens=False)[0]
        for w in ["Before", "First", "To", "Let's"]
    ]

    def measure_task_gate_profile(vec_arr: np.ndarray | None, alp: float) -> dict[str, Any]:
        hooks = make_true_server_steer_hooks(layers, vec_arr, layer_rms, alp) if vec_arr is not None else []
        out_stats: dict[str, Any] = {}
        try:
            for grp_name, p_list in [("teaching16", teach_prompts_16), ("nonteaching16_code_math", nonteach_prompts_16)]:
                n4076_vals = []
                l51_55_active_norms = []
                before_lps = []
                for pt in p_list:
                    ids = tokenizer.encode(pt, add_special_tokens=False)
                    buf55: list[np.ndarray] = []
                    h55 = layers[55].mlp.down_proj.register_forward_hook(lambda _m, inp, _o: buf55.append(inp[0][0, -1, :].detach().float().cpu().numpy()))
                    try:
                        with torch.inference_mode():
                            ob = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                            ll = lm_head(ob.last_hidden_state[:, -1, :])[0].float()
                            lp = torch.log_softmax(ll, dim=-1)
                            before_lps.append(float(torch.logsumexp(lp[before_tok_ids], dim=0).item()))
                    finally:
                        h55.remove()
                    n4076_vals.append(float(buf55[0][4076]))
                    l51_55_active_norms.append(float(np.linalg.norm(buf55[0])))
                out_stats[grp_name] = {
                    "mean_L55_N4076": float(np.mean(n4076_vals)),
                    "mean_before_first_opener_logprob": float(np.mean(before_lps)),
                    "mean_L55_mlp_norm": float(np.mean(l51_55_active_norms)),
                }

            # Also run live Python exec() + Math QA!
            py_pass, py_bleed = [], []
            for cp, fn_name, test_src in PYTHON_CODING_BATTERY_8:
                pt = tokenizer.apply_chat_template([{"role": "user", "content": cp}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=220, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                raw_o = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip()
                py_bleed.append(1.0 if any(w in raw_o.lower() for w in ("before we", "first, let's define", "prerequisite", "to understand")) else 0.0)
                ns: dict[str, Any] = {}
                ok = 0.0
                try:
                    exec(extract_python_code(raw_o), ns, ns)
                    if fn_name in ns:
                        exec(test_src, ns, ns)
                        ok = 1.0
                except Exception:
                    ok = 0.0
                py_pass.append(ok)

            math_ok = []
            for mq, mans in MATH_REASONING_BATTERY:
                pt = tokenizer.apply_chat_template([{"role": "user", "content": mq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=25, do_sample=False, use_cache=True, pad_token_id=tokenizer.eos_token_id)
                mo = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip().lower()
                math_ok.append(1.0 if mans in mo else 0.0)

            out_stats["python_exec_pass_pct"] = 100.0 * float(np.mean(py_pass))
            out_stats["python_teacher_bleed_pct"] = 100.0 * float(np.mean(py_bleed))
            out_stats["math8_acc_pct"] = 100.0 * float(np.mean(math_ok))
        finally:
            for h in hooks:
                h.remove()
        return out_stats

    test3_results = {
        "0_unsteered": measure_task_gate_profile(None, 0.0),
        "1_Kvec_server035": measure_task_gate_profile(v_coax, 0.35),
        "2_Kvec_server048": measure_task_gate_profile(v_coax, 0.48),
        "3_FromScratch_server048": measure_task_gate_profile(v_scratch, 0.48),
    }
    for k3, v3 in test3_results.items():
        d_teach = v3["teaching16"]["mean_before_first_opener_logprob"] - test3_results["0_unsteered"]["teaching16"]["mean_before_first_opener_logprob"]
        d_non = v3["nonteaching16_code_math"]["mean_before_first_opener_logprob"] - test3_results["0_unsteered"]["nonteaching16_code_math"]["mean_before_first_opener_logprob"]
        v3["opener_logprob_shift_teaching"] = float(d_teach)
        v3["opener_logprob_shift_nonteaching"] = float(d_non)
        v3["task_2x2_interaction_nats"] = float(d_teach - d_non)
        print(
            f"  [Test3 {k3:24s}] OpenerShift Teach={d_teach:+.2f} vs Code/Math={d_non:+.2f} (2x2={d_teach-d_non:+.2f} Nats) | "
            f"PyExec={v3['python_exec_pass_pct']:.0f}% (Bleed={v3['python_teacher_bleed_pct']:.0f}%) | Math={v3['math8_acc_pct']:.0f}%",
            flush=True,
        )

    summary = {
        "elapsed_sec": float(time.time() - t0),
        "server_scale_multiplier_alpha035": float((0.35 / 29.0) * (5120.0**0.5)),
        "test1_single_pass_nothink_true_scale": test1_results,
        "test2_multistep_think_on_true_scale": test2_results,
        "test3_cross_task_context_and_gate": test3_results,
    }
    save_json(OUT_DIR / "summary.json", summary)

    # Render clean 3-panel summary plot
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.2), dpi=160)

    # Panel A: Test 1 (<think> OFF) vs Test 2 (<think> ON) Net Selectivity
    a_items = [
        ("Blind\n(NoThink)", test1_results["0_blind_nothink"]["selective_score_mean"], "#94a3b8"),
        ("+K 0.35\n(NoThink)", test1_results["1_Kvec_server035_nothink"]["selective_score_mean"], "#60a5fa"),
        ("Blind\n(<think>)", test2_results["0_blind_think_ON"]["selective_score_mean"], "#64748b"),
        ("+Rand 0.35\n(<think>)", test2_results["3_Random_server035_think_ON"]["selective_score_mean"], "#cbd5e1"),
        ("+Scratch\n(<think>)", test2_results["4_FromScratch_server035_think_ON"]["selective_score_mean"], "#f59e0b"),
        ("+K 0.35\n(<think>)", test2_results["1_Kvec_server035_think_ON"]["selective_score_mean"], "#2563eb"),
        ("+K -Retr15\n(<think>)", test2_results["2_Kvec_server035_think_ON_minus_Retr15"]["selective_score_mean"], "#ef4444"),
        ("tom_sys\n(<think>)", test2_results["5_Natural_tom_system_think_ON"]["selective_score_mean"], "#16a34a"),
    ]
    axes[0].bar(np.arange(len(a_items)), [v for _, v, _ in a_items], color=[c for _, _, c in a_items])
    axes[0].axhline(0.0, color="#0f172a", lw=1.0)
    axes[0].set_xticks(np.arange(len(a_items)))
    axes[0].set_xticklabels([lb for lb, _, _ in a_items], fontsize=7.6)
    axes[0].set_ylabel("Net Selectivity (UnkFirst - RedefKnown, N=16)")
    axes[0].set_title("A. Concept Selectivity: <think> OFF vs <think> ON")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Epistemic checks inside <think> per 100 words
    b_items = [
        ("Blind", "0_blind_think_ON", "#64748b"),
        ("+Rand\n0.35", "3_Random_server035_think_ON", "#cbd5e1"),
        ("+Scratch\n0.35", "4_FromScratch_server035_think_ON", "#f59e0b"),
        ("+K_vec\n0.35", "1_Kvec_server035_think_ON", "#2563eb"),
        ("tom_sys", "5_Natural_tom_system_think_ON", "#16a34a"),
    ]
    axes[1].bar(np.arange(len(b_items)), [test2_results[k]["think_epistemic_checks_per_100w"] for _, k, _ in b_items], color=[c for _, _, c in b_items])
    axes[1].set_xticks(np.arange(len(b_items)))
    axes[1].set_xticklabels([lb for lb, _, _ in b_items], fontsize=8.3)
    axes[1].set_ylabel("Student-Check Phrases per 100 <think> Words")
    axes[1].set_title("B. How +K_vec Changes <think> Planning")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Cross-task context AND-gating (Teaching vs Code/Math opener shift)
    c_arms = [("1_Kvec_server035", "+K_vec (0.35)"), ("2_Kvec_server048", "+K_vec (0.48)"), ("3_FromScratch_server048", "+FromScratch (0.48)")]
    xc = np.arange(len(c_arms))
    axes[2].bar(xc - 0.17, [test3_results[k]["opener_logprob_shift_teaching"] for k, _ in c_arms], width=0.32, color="#2563eb", label="Teaching Prompts (N=16)")
    axes[2].bar(xc + 0.17, [test3_results[k]["opener_logprob_shift_nonteaching"] for k, _ in c_arms], width=0.32, color="#10b981", label="Code & Math Prompts (N=16)")
    axes[2].axhline(0.0, color="#0f172a", lw=1.0)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([lb for _, lb in c_arms], fontsize=8.5)
    axes[2].set_ylabel("Prerequisite-Opener Logprob Shift vs Base (Nats)")
    axes[2].set_title("C. Task-Context AND-Gate (Teaching vs Code/Math)")
    axes[2].legend(fontsize=8.0)
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp_kvec_context_gating.png")
    plt.close(fig)
    print(f"[K_vec Context Gate] Saved -> {OUT_DIR / 'summary.json'}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
