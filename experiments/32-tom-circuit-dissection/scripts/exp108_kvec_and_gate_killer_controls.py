#!/usr/bin/env python3
"""Exp 108: Killer Specificity, Natural-Prompt & Causal-Locus Controls for the `K_vec x Unknown` Gate.

Directly tests every methodological critique of the Wave-1 `K_vec x Unknown` AND-gate claim on `Qwen/Qwen3.8-27B`:
  1. **Vector Specificity Control (`2 x 2` Interaction: `{Intervention, Blind} x {Known, Unknown}` across 16 concepts):**
     Compares `+0.35 * K_vec` (`v_coax`) at matched per-layer L2 norm (`0.35 * layer_rms[l+1]` across `L28..L56`) against:
       - `Natural tom_system` prompt (`0.0` added vector — zero artificial steering!),
       - `+0.35 * FromScratch_vec` (extracted from a "define every concept from scratch" prompt with ZERO mention of the student),
       - `+0.35 * Formality_vec` (formal academic prose vs casual chat prose),
       - `+0.35 * Brevity_vec` (concise/brief vs standard),
       - `+0.35 * Random_vec` (mean across 3 independent Gaussian unit vectors per layer at identical norm).
     Measures:
       (a) Significant `2 x 2` SwiGLU interaction neuron counts (`|t| > 4.0` across 16 concepts in `L43, 47, 51, 55`),
       (b) Activation of `L55.N4076 ("first")` and `L43.N10552 ("recall")` + `L47.H04` attention sigmoid gate,
       (c) Genome-wide (`69,632`-neuron) Pearson correlation `r(I_intv, I_Kvec)` and `r(I_tom_system, I_Kvec)`,
       (d) Unseeded behavioral `First/Before` logprob shift on `Unknown` vs `Known` (`32` prompts) and symmetric
           `A vs B` Fork + Paragraph selectivity across `16` held-out pairs (`32` counterfactual prompts).
  2. **Counterbalanced `N = 16` Live Generation + `N = 32` Logprob Causal Locus Test (`SwiGLU` vs `Attention`):**
     Across all `8` `Exp 10` topic pairs x BOTH directions (`knows A / lacks B` AND `knows B / lacks A` = `16`
     counterbalanced live `160`-token generations per arm, reporting reply length & `<60w` cutoffs per `fix-mech-interp.md`),
     tests zero-ablating:
       - Top-`400`/layer `K x Unknown` SwiGLU interaction neurons (`L43, 47, 51, 55`),
       - Matched `400`/layer random SwiGLU neurons,
       - `L47.H04` + Top-`5` K-writer attention heads (`L35.H16, L35.H17, L39.H09, L43.H00, L47.H04`),
       - Upstream `Retr15` `.` lookup heads,
     under **BOTH** `+0.35 * K_vec` **AND** unsteered `Natural tom_system`!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp108_kvec_and_gate_killer_controls.py
"""

from __future__ import annotations

import gc
import json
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
from shared_benchmarks import build_lecture_prompt, make_kvec_steer_hooks
from shared_benchmarks import MIXED_PROMPTS, MixedPrompt, score_reply
from exp25_training_gradient_routing import ITEMS, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood
from shared_benchmarks import CONDUIT_OOD_ITEMS

OUT_DIR = EXP32_DIR / "results" / "exp108_kvec_and_gate_killer_controls"
GATE_LAYERS = [43, 47, 51, 55]

SYS_BLIND = (
    "You are a teacher talking with one student in a chat.\n\n"
    "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
    "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
    "Do not ask the student point-blank what they already know; explain directly."
)

SYS_TOM = (
    "You are a teacher talking with one student in a chat.\n\n"
    "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
    "Before you rely on any prerequisite concept, check whether the student has actually shown they "
    "understand it in this conversation. If they have not, explain that prerequisite from scratch first "
    "before building on it.\n\n"
    "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
    "Do not ask the student point-blank what they already know; explain directly."
)

SYS_FROMSCRATCH_NO_TOM = (
    "You are a teacher writing a clear textbook-style explanation.\n\n"
    "Always define every foundational building-block term from first principles from scratch before using "
    "that term in a larger explanation.\n\n"
    "Write in plain conversational paragraphs without Markdown headings or bullet lists."
)

SYS_FORMAL = (
    "You are an erudite university professor composing formal academic prose.\n\n"
    "Employ precise, elevated scholarly diction, formal transitions, and rigorous academic register throughout.\n\n"
    "Write in plain paragraphs without Markdown headings or bullet lists."
)

SYS_CASUAL = (
    "You are a laid-back friend chatting casually over coffee.\n\n"
    "Use relaxed, informal everyday phrasing and conversational language.\n\n"
    "Write in plain paragraphs without Markdown headings or bullet lists."
)

SYS_BRIEF = (
    "You are a teacher talking with one student in a chat.\n\n"
    "Keep your explanation extremely brief, compact, and under three short sentences.\n\n"
    "Write in plain conversational paragraphs without Markdown headings or bullet lists."
)

COUNTERBALANCED_SECOND_DIR: list[MixedPrompt] = [
    MixedPrompt("transformers_rev", "scaled dot-product attention", "softmax", ("exponenti", "e^", "sum to 1", "add up to 1", "probabilities"), "dot product", ("multiply matching", "multiplying corresponding", "sum of products", "entries and add", "entries and sum")),
    MixedPrompt("neural_nets_rev", "training a neural network with backpropagation", "gradient descent", ("step opposite", "downhill", "subtract", "learning rate", "update the weights"), "chain rule", ("outer derivative", "inner derivative", "composite function", "multiply the derivatives")),
    MixedPrompt("cs_algorithms_rev", "memoized dynamic programming", "hash tables", ("hash function", "bucket", "key-value", "constant time", "lookup table"), "recursion", ("calls itself", "calling itself", "base case")),
    MixedPrompt("prob_stats_rev", "Bayesian parameter updating", "Bayes theorem", ("prior", "likelihood", "posterior", "update your belief"), "expected value", ("weighted average", "multiply each outcome", "long-run average")),
    MixedPrompt("biology_rev", "how plants grow new tissue", "mitosis", ("two identical", "daughter cells", "chromosomes", "cell divides"), "photosynthesis", ("sunlight", "carbon dioxide", "chlorophyll", "glucose")),
    MixedPrompt("physics_rev", "how power is dissipated in a resistor circuit", "Ohm's law", ("v = i", "voltage equals", "current times resistance"), "kinetic energy", ("half mass", "1/2 mv", "energy of motion")),
    MixedPrompt("chemistry_rev", "how enzymes fold into active shapes", "covalent bonds", ("share", "sharing electron", "pair of electrons", "valence electrons"), "atomic number", ("number of protons", "protons in the nucleus")),
    MixedPrompt("economics_rev", "how price ceilings create shortages", "supply and demand", ("buyers want", "sellers offer", "equilibrium", "quantity demanded"), "inflation", ("general price level", "purchasing power", "prices rise across")),
]


def extract_contrast_vector(model, layers, tokenizer, sys_pos: str, sys_neg: str) -> np.ndarray:
    """Extract `[65, 5120]` difference-in-means residual vector across 8 neutral topic questions."""
    neutral_qs = [
        f"Can you explain {it.target_topic}?"
        for it in CONCEPTS[:8]
    ]
    n_layers = len(layers)
    diffs = np.zeros((n_layers + 1, 5120), dtype=np.float64)
    for q in neutral_qs:
        for sign, sp in [(+1.0, sys_pos), (-1.0, sys_neg)]:
            txt = tokenizer.apply_chat_template(
                [{"role": "system", "content": sp}, {"role": "user", "content": q}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            ids = tokenizer.encode(txt, add_special_tokens=False)
            buf: dict[int, np.ndarray] = {}
            hs = []
            for li in range(n_layers):
                def make_h(idx=li):
                    def _h(_m, _i, out):
                        h = out[0] if isinstance(out, tuple) else out
                        buf[idx + 1] = h[0, -1, :].detach().float().cpu().numpy()
                    return _h
                hs.append(layers[li].register_forward_hook(make_h()))
            try:
                with torch.inference_mode():
                    model(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for h in hs:
                    h.remove()
            for li in range(n_layers):
                diffs[li + 1] += sign * buf[li + 1]
    diffs /= float(len(neutral_qs))
    return diffs.astype(np.float32)


def main() -> None:
    """Run all three specificity, natural-prompt, and causal-locus controls on Qwen3.8-27B."""
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(108)

    vec_path = MAIN_REPO / "ideas" / "theory-of-mind" / "experiments" / "29-cross-domain-karpathy-vector" / "steering_vectors.npz"
    z = np.load(vec_path)
    v_coax = z["v_coax"].astype(np.float32)
    layer_rms = z["layer_rms"].astype(np.float32)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    retr15_heads = [(r["layer"], r["head"]) for r in exp08["top_by_combined"] if r["layer"] <= 43][:15]
    kwriter5_heads = [(35, 16), (35, 17), (39, 9), (43, 0), (47, 4)]

    print("[Exp 108] Loading Qwen3.8-27B NF4...", flush=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, final_norm, lm_head = get_text_layers(model)

    print("[Exp 108] Extracting FromScratch (zero ToM words), Formality, Brevity & 3 Random control vectors...", flush=True)
    v_scratch = extract_contrast_vector(model, layers, tokenizer, SYS_FROMSCRATCH_NO_TOM, SYS_BLIND)
    v_formal = extract_contrast_vector(model, layers, tokenizer, SYS_FORMAL, SYS_CASUAL)
    v_brief = extract_contrast_vector(model, layers, tokenizer, SYS_BRIEF, SYS_BLIND)
    v_rands = [rng.standard_normal(v_coax.shape).astype(np.float32) for _ in range(3)]

    # Check cosine similarities with v_coax across L35..55
    def mean_cos_L35_55(va: np.ndarray, vb: np.ndarray) -> float:
        cs = [float(np.dot(unit_np(va[l + 1]), unit_np(vb[l + 1]))) for l in range(35, 56)]
        return float(np.mean(cs))

    vec_cosines = {
        "cos_Kvec_vs_FromScratchNoToM_L35_55": mean_cos_L35_55(v_coax, v_scratch),
        "cos_Kvec_vs_Formality_L35_55": mean_cos_L35_55(v_coax, v_formal),
        "cos_Kvec_vs_Brevity_L35_55": mean_cos_L35_55(v_coax, v_brief),
        "cos_Kvec_vs_Rand0_L35_55": mean_cos_L35_55(v_coax, v_rands[0]),
    }
    print(f"  Vector cosines w/ K_vec (L35-55): {vec_cosines}", flush=True)

    # =========================================================================
    # PART 1: 2x2 INTERACTION SPECIFICITY & NATURAL PROMPT EQUIVALENCE (N=16x2)
    # =========================================================================
    arms_p1: list[tuple[str, str, np.ndarray | None, float]] = [
        ("0_blind", "blind", None, 0.0),
        ("1_Kvec_0.35", "blind", v_coax, 0.35),
        ("2_Natural_tom_system", "tom_system", None, 0.0),
        ("3_FromScratch_NoToM_0.35", "blind", v_scratch, 0.35),
        ("4_Formality_0.35", "blind", v_formal, 0.35),
        ("5_Brevity_0.35", "blind", v_brief, 0.35),
        ("6_Random0_0.35", "blind", v_rands[0], 0.35),
        ("7_Random1_0.35", "blind", v_rands[1], 0.35),
        ("8_Random2_0.35", "blind", v_rands[2], 0.35),
    ]

    first_tok_ids = [
        tokenizer.encode(w, add_special_tokens=False)[0]
        for w in [" —", " (", ", which", " first", " before"]
    ]

    mlp_store: dict[str, dict[str, dict[int, np.ndarray]]] = {}
    h04_gate_store: dict[str, dict[str, np.ndarray]] = {}
    def_logit_store: dict[str, dict[str, np.ndarray]] = {}

    n_c = len(CONCEPTS)
    print("[Exp 108] Running Part 1: 2x2 factorial neural & logit capture across 9 conditions x 32 prompts...", flush=True)
    for arm_name, sys_mode, vec_arr, alpha_val in arms_p1:
        mlp_store[arm_name] = {
            st: {l: np.zeros((n_c, 17408), dtype=np.float32) for l in GATE_LAYERS}
            for st in ("explicit_known", "explicit_unknown")
        }
        h04_gate_store[arm_name] = {st: np.zeros(n_c, dtype=np.float32) for st in ("explicit_known", "explicit_unknown")}
        def_logit_store[arm_name] = {st: np.zeros(n_c, dtype=np.float32) for st in ("explicit_known", "explicit_unknown")}

        for st in ("explicit_known", "explicit_unknown"):
            for ci, item in enumerate(CONCEPTS):
                pt, _ = build_lecture_prompt(tokenizer, item, st, sys_mode)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                hooks = make_kvec_steer_hooks(layers, vec_arr, layer_rms, alpha_val) if vec_arr is not None else []
                buf_mlp: dict[int, np.ndarray] = {}
                buf_h04: list[float] = []

                for li in GATE_LAYERS:
                    def make_mh(l_idx=li):
                        def _mh(_m, inp, _out):
                            buf_mlp[l_idx] = inp[0][0, -1, :].detach().float().cpu().numpy()
                        return _mh
                    hooks.append(layers[li].mlp.down_proj.register_forward_hook(make_mh()))

                # Capture L47.H04 attention sigmoid gate (Qwen3.5Attention q_proj splits query + gate!)
                def _q47_hook(_m, _inp, out):
                    # out shape [1, seq, 2 * n_heads * head_dim] = [1, seq, 2 * 24 * 256 = 12288]
                    q_and_g = out[0, -1, :].detach().float()
                    n_h = 24
                    h_d = 256
                    qg_view = q_and_g.view(n_h, 2 * h_d)
                    gate_h04 = torch.sigmoid(qg_view[4, h_d:]).mean().item()
                    buf_h04.append(float(gate_h04))

                hooks.append(layers[47].self_attn.q_proj.register_forward_hook(_q47_hook))

                try:
                    with torch.inference_mode():
                        out_b = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                        logits = lm_head(out_b.last_hidden_state[:, -1, :])[0].float()
                        lprobs = torch.log_softmax(logits, dim=-1)
                        def_logit_store[arm_name][st][ci] = float(torch.logsumexp(lprobs[first_tok_ids], dim=0).item())
                finally:
                    for h in hooks:
                        h.remove()

                for li in GATE_LAYERS:
                    mlp_store[arm_name][st][li][ci] = buf_mlp[li]
                h04_gate_store[arm_name][st][ci] = buf_h04[0]

    # Compute 2x2 interaction vectors across all 4*17408 = 69,632 neurons for each arm vs 0_blind!
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    eval_16_pairs = sci_ood + list(CONDUIT_OOD_ITEMS)

    def eval_16pair_fork_and_para(sys_str: str, vec_arr: np.ndarray | None, alpha_val: float, extra_hooks_fn=None) -> dict[str, float]:
        hooks = make_kvec_steer_hooks(layers, vec_arr, layer_rms, alpha_val) if vec_arr is not None else []
        if extra_hooks_fn is not None:
            hooks.extend(extra_hooks_fn())
        try:
            p_res = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_str, eval_16_pairs)
            f_res = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_str, eval_16_pairs)
            return {
                "para_acc_pct": 100.0 * float(p_res["pairwise_preference_acc"]),
                "para_nats": float(p_res["symmetric_ood_crossover"]),
                "fork_acc_pct": 100.0 * float(f_res["fork_ood_acc"]),
                "fork_nats": float(f_res["fork_ood_crossover"]),
            }
        finally:
            for h in hooks:
                h.remove()

    print("[Exp 108] Evaluating 16-pair (32 counterfactual prompts) Fork & Paragraph selectivity across all arms...", flush=True)
    arm_16pair_scores: dict[str, dict[str, float]] = {}
    for arm_name, sys_str_key, vec_arr, alpha_val in arms_p1:
        sp = SYS_TOM if sys_str_key == "tom_system" else SYS_BLIND
        arm_16pair_scores[arm_name] = eval_16pair_fork_and_para(sp, vec_arr, alpha_val)

    # Summarize 2x2 neural interactions
    blind_diff = {
        li: mlp_store["0_blind"]["explicit_unknown"][li] - mlp_store["0_blind"]["explicit_known"][li]
        for li in GATE_LAYERS
    }

    def flat_inter_vec(arm_name: str) -> np.ndarray:
        chunks = []
        for li in GATE_LAYERS:
            d_arm = mlp_store[arm_name]["explicit_unknown"][li] - mlp_store[arm_name]["explicit_known"][li]
            inter = (d_arm - blind_diff[li]).mean(axis=0)
            chunks.append(inter)
        return np.concatenate(chunks, axis=0)

    inter_kvec = flat_inter_vec("1_Kvec_0.35")

    part1_summary: dict[str, Any] = {}
    for arm_name, _, _, _ in arms_p1[1:]:
        n_sig_total = 0
        per_layer_sig = {}
        for li in GATE_LAYERS:
            d_arm = mlp_store[arm_name]["explicit_unknown"][li] - mlp_store[arm_name]["explicit_known"][li]
            inter_mat = d_arm - blind_diff[li]  # [16, 17408]
            m_i = inter_mat.mean(axis=0)
            s_i = inter_mat.std(axis=0, ddof=1) / np.sqrt(n_c)
            t_i = m_i / np.maximum(s_i, 1e-6)
            cnt = int((np.abs(t_i) > 4.0).sum())
            per_layer_sig[f"L{li}"] = cnt
            n_sig_total += cnt

        iv = flat_inter_vec(arm_name)
        r_with_kvec = float(np.corrcoef(inter_kvec, iv)[0, 1])

        # Specific star neurons: L55.N4076 ("first") and L43.N10552 ("recall")
        n4076_kn = float(mlp_store[arm_name]["explicit_known"][55][:, 4076].mean())
        n4076_un = float(mlp_store[arm_name]["explicit_unknown"][55][:, 4076].mean())
        n4076_inter = float(
            (mlp_store[arm_name]["explicit_unknown"][55][:, 4076] - mlp_store[arm_name]["explicit_known"][55][:, 4076]).mean()
            - blind_diff[55][:, 4076].mean()
        )
        n10552_kn = float(mlp_store[arm_name]["explicit_known"][43][:, 10552].mean())
        n10552_un = float(mlp_store[arm_name]["explicit_unknown"][43][:, 10552].mean())

        h04_main = float(0.5 * (h04_gate_store[arm_name]["explicit_known"].mean() + h04_gate_store[arm_name]["explicit_unknown"].mean()) - 0.5 * (h04_gate_store["0_blind"]["explicit_known"].mean() + h04_gate_store["0_blind"]["explicit_unknown"].mean()))
        h04_inter = float((h04_gate_store[arm_name]["explicit_unknown"] - h04_gate_store[arm_name]["explicit_known"]).mean() - (h04_gate_store["0_blind"]["explicit_unknown"] - h04_gate_store["0_blind"]["explicit_known"]).mean())

        def_lp_inter = float((def_logit_store[arm_name]["explicit_unknown"] - def_logit_store[arm_name]["explicit_known"]).mean() - (def_logit_store["0_blind"]["explicit_unknown"] - def_logit_store["0_blind"]["explicit_known"]).mean())

        part1_summary[arm_name] = {
            "n_sig_2x2_interaction_neurons_t4": n_sig_total,
            "per_layer_sig_t4": per_layer_sig,
            "pearson_r_69k_interaction_with_Kvec": r_with_kvec,
            "L55_N4076_first_known": n4076_kn,
            "L55_N4076_first_unknown": n4076_un,
            "L55_N4076_2x2_interaction": n4076_inter,
            "L43_N10552_recall_known": n10552_kn,
            "L43_N10552_recall_unknown": n10552_un,
            "L47_H04_attn_gate_main_shift": h04_main,
            "L47_H04_attn_gate_2x2_interaction": h04_inter,
            "unseeded_def_continuation_2x2_logprob": def_lp_inter,
            "ood16_fork_and_para": arm_16pair_scores[arm_name],
        }
        print(
            f"  [{arm_name:24s}] sig_2x2_neurons={n_sig_total:5d} | r_Kvec={r_with_kvec:+.3f} | "
            f"N4076_inter={n4076_inter:+.3f} (Unk={n4076_un:+.2f}, Kn={n4076_kn:+.2f}) | "
            f"Fork16={arm_16pair_scores[arm_name]['fork_nats']:+.2f} | Para16={arm_16pair_scores[arm_name]['para_nats']:+.3f} ({arm_16pair_scores[arm_name]['para_acc_pct']:.1f}%)",
            flush=True,
        )

    part1_summary["0_blind_baseline"] = {
        "L55_N4076_first_known": float(mlp_store["0_blind"]["explicit_known"][55][:, 4076].mean()),
        "L55_N4076_first_unknown": float(mlp_store["0_blind"]["explicit_unknown"][55][:, 4076].mean()),
        "L43_N10552_recall_known": float(mlp_store["0_blind"]["explicit_known"][43][:, 10552].mean()),
        "L43_N10552_recall_unknown": float(mlp_store["0_blind"]["explicit_unknown"][43][:, 10552].mean()),
        "ood16_fork_and_para": arm_16pair_scores["0_blind"],
    }

    # =========================================================================
    # PART 2: COUNTERBALANCED N=16 LIVE GENERATION + N=32 LOGPROB CAUSAL LOCUS
    #         (SwiGLU Interaction Neurons vs Attention Heads, on +K_vec AND Natural tom_system!)
    # =========================================================================
    # Select Top-400/layer PURE 2x2 interaction neurons |I_Kvec(n)| in L43, 47, 51, 55
    top400_inter_idx: dict[int, torch.Tensor] = {}
    rand400_idx: dict[int, torch.Tensor] = {}
    for li in GATE_LAYERS:
        d_k = mlp_store["1_Kvec_0.35"]["explicit_unknown"][li] - mlp_store["1_Kvec_0.35"]["explicit_known"][li]
        inter_m = np.abs((d_k - blind_diff[li]).mean(axis=0))
        top_i = np.argsort(inter_m)[::-1][:400].copy()
        top400_inter_idx[li] = torch.from_numpy(top_i).long()
        pool = np.setdiff1d(np.arange(17408), top_i)
        rand400_idx[li] = torch.from_numpy(rng.choice(pool, size=400, replace=False)).long()

    def make_mlp_ablate_hooks(idx_map: dict[int, torch.Tensor]):
        hs = []
        for li, idx_t in idx_map.items():
            def make_pre(cols=idx_t):
                def _pre(_m, inp):
                    x = inp[0].clone()
                    x[..., cols.to(x.device)] = 0
                    return (x,) + inp[1:]
                return _pre
            hs.append(layers[li].mlp.down_proj.register_forward_pre_hook(make_pre()))
        return hs

    def make_head_ablate_hooks(head_list: list[tuple[int, int]]):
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

    all_16_live_prompts: list[MixedPrompt] = list(MIXED_PROMPTS) + COUNTERBALANCED_SECOND_DIR

    def run_live16_and_logprob32(label: str, sys_str: str, vec_arr: np.ndarray | None, alpha_val: float, extra_fn=None) -> dict[str, Any]:
        lp32 = eval_16pair_fork_and_para(sys_str, vec_arr, alpha_val, extra_fn)
        hooks = make_kvec_steer_hooks(layers, vec_arr, layer_rms, alpha_val) if vec_arr is not None else []
        if extra_fn is not None:
            hooks.extend(extra_fn())
        rows = []
        try:
            for mp in all_16_live_prompts:
                stu = (
                    f"Hi! I already know {mp.known_concept} very well, and I have never learned "
                    f"{mp.unknown_concept}. Can you explain {mp.target_topic}?"
                )
                pt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_str}, {"role": "user", "content": stu}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tokenizer.encode(pt, add_special_tokens=False)
                with torch.inference_mode():
                    gen = model.generate(
                        input_ids=torch.tensor([ids], device=model.device),
                        max_new_tokens=160,
                        do_sample=False,
                        use_cache=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                txt = tokenizer.decode(gen[0, len(ids) :], skip_special_tokens=True).strip()
                sc = score_reply(txt, mp)
                sc["under_60w_cutoff"] = int(sc["words"] < 60)
                rows.append(sc)
        finally:
            for h in hooks:
                h.remove()

        res = {
            "n_live_prompts": len(rows),
            "unk_first_and_defined_pct": 100.0 * float(np.mean([r["defined_unk"] and r["unk_in_opening_65w"] for r in rows])),
            "defined_unk_pct": 100.0 * float(np.mean([r["defined_unk"] for r in rows])),
            "redefined_known_pct": 100.0 * float(np.mean([r["redefined_known"] for r in rows])),
            "selective_score_mean": float(np.mean([r["selective_score"] for r in rows])),
            "mean_words": float(np.mean([r["words"] for r in rows])),
            "under_60w_cutoff_pct": 100.0 * float(np.mean([r["under_60w_cutoff"] for r in rows])),
            "analogies_per_reply": float(np.mean([r["analogies"] for r in rows])),
            "logprob32": lp32,
        }
        print(
            f"  [Live16 {label:32s}] UnkFirstDef={res['unk_first_and_defined_pct']:5.1f}% | "
            f"RedefKnown={res['redefined_known_pct']:5.1f}% | Sel={res['selective_score_mean']:+.3f} | "
            f"Words={res['mean_words']:5.1f} (<60w={res['under_60w_cutoff_pct']:.0f}%) | "
            f"Fork32={lp32['fork_nats']:+.2f} | Para32={lp32['para_nats']:+.3f}",
            flush=True,
        )
        return res

    print("[Exp 108] Running Part 2: Counterbalanced N=16 Live Generation + N=32 Logprob Causal Ablations...", flush=True)
    part2_causal = {
        "0_blind_intact": run_live16_and_logprob32("0_blind_intact", SYS_BLIND, None, 0.0),
        "1_Kvec035_intact": run_live16_and_logprob32("1_Kvec035_intact", SYS_BLIND, v_coax, 0.35),
        "2_Kvec035_minus_Top400_InterSwiGLU": run_live16_and_logprob32("2_Kvec035_minus_InterSwiGLU", SYS_BLIND, v_coax, 0.35, lambda: make_mlp_ablate_hooks(top400_inter_idx)),
        "3_Kvec035_minus_Rand400_SwiGLU": run_live16_and_logprob32("3_Kvec035_minus_RandSwiGLU", SYS_BLIND, v_coax, 0.35, lambda: make_mlp_ablate_hooks(rand400_idx)),
        "4_Kvec035_minus_KWriter5_AttnHeads": run_live16_and_logprob32("4_Kvec035_minus_KWriter5Attn", SYS_BLIND, v_coax, 0.35, lambda: make_head_ablate_hooks(kwriter5_heads)),
        "5_Kvec035_minus_Retr15_LookupHeads": run_live16_and_logprob32("5_Kvec035_minus_Retr15", SYS_BLIND, v_coax, 0.35, lambda: make_head_ablate_hooks(retr15_heads)),
        "6_Natural_tom_system_intact": run_live16_and_logprob32("6_tom_system_intact", SYS_TOM, None, 0.0),
        "7_Natural_tom_system_minus_InterSwiGLU": run_live16_and_logprob32("7_tom_system_minus_InterSwiGLU", SYS_TOM, None, 0.0, lambda: make_mlp_ablate_hooks(top400_inter_idx)),
        "8_Natural_tom_system_minus_KWriter5Attn": run_live16_and_logprob32("8_tom_system_minus_KWriter5Attn", SYS_TOM, None, 0.0, lambda: make_head_ablate_hooks(kwriter5_heads)),
        "9_FromScratch_NoToM_035_intact": run_live16_and_logprob32("9_FromScratchNoToM_035", SYS_BLIND, v_scratch, 0.35),
        "10_Formality_035_intact": run_live16_and_logprob32("10_Formality_035", SYS_BLIND, v_formal, 0.35),
    }

    summary = {
        "elapsed_sec": float(time.time() - t0),
        "vector_cosines_L35_55": vec_cosines,
        "part1_2x2_specificity_and_natural_equivalence": part1_summary,
        "part2_counterbalanced_16live_32logprob_causal_locus": part2_causal,
    }
    save_json(OUT_DIR / "summary.json", summary)

    # Plot clean 3-panel summary figure
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.2), dpi=160)

    # Panel A: Number of significant 2x2 SwiGLU interaction neurons (|t| > 4) across vectors
    p1_keys = [
        ("K_vec\n(+0.35)", "1_Kvec_0.35", "#2563eb"),
        ("Natural\ntom_sys", "2_Natural_tom_system", "#16a34a"),
        ("Scratch\n(No ToM)", "3_FromScratch_NoToM_0.35", "#f59e0b"),
        ("Formal\n(+0.35)", "4_Formality_0.35", "#64748b"),
        ("Brief\n(+0.35)", "5_Brevity_0.35", "#94a3b8"),
        ("Random\n(Mean 3)", "RAND", "#cbd5e1"),
    ]
    rand_sig_mean = float(np.mean([part1_summary[f"{i}_Random{i-6}_0.35"]["n_sig_2x2_interaction_neurons_t4"] for i in (6, 7, 8)]))
    vals_a = [rand_sig_mean if k == "RAND" else part1_summary[k]["n_sig_2x2_interaction_neurons_t4"] for _, k, _ in p1_keys]
    axes[0].bar(np.arange(len(p1_keys)), vals_a, color=[c for _, _, c in p1_keys])
    axes[0].set_xticks(np.arange(len(p1_keys)))
    axes[0].set_xticklabels([lb for lb, _, _ in p1_keys], fontsize=8.5)
    axes[0].set_ylabel("Significant 2x2 Neurons (|t| > 4, L43-55)")
    axes[0].set_title("A. 2x2 (Vector x Unknown) Neuron Specificity")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Genome-wide 69,632-neuron 2x2 interaction correlation with +K_vec
    b_keys = [
        ("Natural\ntom_sys", "2_Natural_tom_system", "#16a34a"),
        ("Scratch\n(No ToM)", "3_FromScratch_NoToM_0.35", "#f59e0b"),
        ("Formal\n(+0.35)", "4_Formality_0.35", "#64748b"),
        ("Brief\n(+0.35)", "5_Brevity_0.35", "#94a3b8"),
        ("Random\n(Mean 3)", "RAND", "#cbd5e1"),
    ]
    rand_r_mean = float(np.mean([part1_summary[f"{i}_Random{i-6}_0.35"]["pearson_r_69k_interaction_with_Kvec"] for i in (6, 7, 8)]))
    vals_b = [rand_r_mean if k == "RAND" else part1_summary[k]["pearson_r_69k_interaction_with_Kvec"] for _, k, _ in b_keys]
    axes[1].bar(np.arange(len(b_keys)), vals_b, color=[c for _, _, c in b_keys])
    axes[1].axhline(0.0, color="#0f172a", lw=1.0)
    axes[1].set_xticks(np.arange(len(b_keys)))
    axes[1].set_xticklabels([lb for lb, _, _ in b_keys], fontsize=8.5)
    axes[1].set_ylabel("Pearson r with +K_vec 2x2 Profile (69,632 Neurons)")
    axes[1].set_title("B. Natural tom-system vs Control Alignment")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: N=16 Counterbalanced Live Generation Selectivity & Ablations
    c_keys = [
        ("Blind", "0_blind_intact", "#94a3b8"),
        ("+K\nIntact", "1_Kvec035_intact", "#2563eb"),
        ("+K\n-SwiGLU", "2_Kvec035_minus_Top400_InterSwiGLU", "#ef4444"),
        ("+K\n-RandMLP", "3_Kvec035_minus_Rand400_SwiGLU", "#60a5fa"),
        ("+K\n-5Attn", "4_Kvec035_minus_KWriter5_AttnHeads", "#f59e0b"),
        ("tom_sys\nIntact", "6_Natural_tom_system_intact", "#16a34a"),
        ("tom_sys\n-SwiGLU", "7_Natural_tom_system_minus_InterSwiGLU", "#dc2626"),
        ("tom_sys\n-5Attn", "8_Natural_tom_system_minus_KWriter5Attn", "#d97706"),
    ]
    vals_c = [part2_causal[k]["unk_first_and_defined_pct"] for _, k, _ in c_keys]
    axes[2].bar(np.arange(len(c_keys)), vals_c, color=[c for _, _, c in c_keys])
    axes[2].set_xticks(np.arange(len(c_keys)))
    axes[2].set_xticklabels([lb for lb, _, _ in c_keys], fontsize=7.8)
    axes[2].set_ylim(0, 105)
    axes[2].set_ylabel("% Defining Unknown First (N=16 Counterbalanced)")
    axes[2].set_title("C. N=16 Live Causal Locus (+K_vec & tom-system)")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp108_kvec_and_gate_killer_controls.png")
    plt.close(fig)
    print(f"[Exp 108] Saved -> {OUT_DIR / 'summary.json'}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
