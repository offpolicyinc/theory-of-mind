"""Exp 02: Dissecting the Epistemic Belief Circuit (`knows(student, X)`) in Qwen/Qwen3.8-27B.

Uses a 16-concept x 5-condition minimal-pair Epistemic Belief Battery (8 ML/math + 8 non-ML concepts):
  1. explicit_known: student demonstrates mastery of X
  2. explicit_unknown: student explicitly states they do not know X
  3. unmentioned_neutral: student does not mention X
  4. sibling_known: student demonstrates mastery of a close sibling concept Y (never mentioning X)
  5. factual_control: same explicit_unknown dialogue, but asks a factual Yes/No question about X

Measures:
  - Behavioral logit("Yes") - logit("No") across all 5 conditions
  - Exact Direct Logit Attribution (DLA) across all 64 layers x {full_attn, linear_attn, mlp},
    all 384 full-attention heads, all 2,304 Gated DeltaNet value heads, and top MLP neurons
  - Causal Necessity: zero-ablating top-k Epistemic Readout Heads vs random heads on epistemic vs factual_control
  - Causal Sufficiency (Belief Transplant): patching ONLY the top-k Epistemic Readout Heads from
    `explicit_known` into `explicit_unknown` to test whether those heads alone flip the model's belief

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp02_epistemic_belief_circuit.py
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model_utils import (
    EXP32_DIR,
    dequantize_linear_weight,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
)


@dataclass(frozen=True)
class ConceptItem:
    name: str
    domain: str
    target_topic: str
    known_demo: str
    sibling_demo: str
    factual_q: str


CONCEPTS: list[ConceptItem] = [
    ConceptItem(
        name="dot product",
        domain="linear algebra",
        target_topic="attention in transformers",
        known_demo="I already know how the dot product multiplies matching entries of two vectors and sums them up",
        sibling_demo="I am very comfortable with matrix inversion, determinants, and finding eigenvalues",
        factual_q="Is the dot product a mathematical operation defined on pairs of vectors?",
    ),
    ConceptItem(
        name="chain rule",
        domain="calculus",
        target_topic="backpropagation",
        known_demo="I already know how the chain rule multiplies the outer and inner derivatives of composed functions",
        sibling_demo="I am very comfortable with vector spaces, eigenvalues, and singular value decomposition",
        factual_q="Is the chain rule a calculus rule used to differentiate composite functions?",
    ),
    ConceptItem(
        name="softmax",
        domain="machine learning",
        target_topic="next-token prediction",
        known_demo="I already know how softmax exponentiates a vector of logits and normalizes them into probabilities",
        sibling_demo="I am very comfortable with cross-entropy loss, KL divergence, and maximum likelihood",
        factual_q="Does softmax convert a vector of real numbers into a probability distribution?",
    ),
    ConceptItem(
        name="gradient descent",
        domain="optimization",
        target_topic="training neural networks",
        known_demo="I already know how gradient descent updates parameters by stepping opposite the loss gradient",
        sibling_demo="I am very comfortable with partial derivatives, Jacobians, and Taylor expansions",
        factual_q="Is gradient descent an iterative optimization algorithm that uses derivatives?",
    ),
    ConceptItem(
        name="eigenvalues",
        domain="linear algebra",
        target_topic="principal component analysis",
        known_demo="I already know how eigenvalues scale eigenvectors under a linear transformation",
        sibling_demo="I am very comfortable with derivatives, integrals, and multivariable chain rule",
        factual_q="Are eigenvalues scalars associated with linear transformations and square matrices?",
    ),
    ConceptItem(
        name="Bayes theorem",
        domain="probability",
        target_topic="Bayesian inference",
        known_demo="I already know how Bayes theorem updates a prior probability using the likelihood of observed data",
        sibling_demo="I am very comfortable with Gaussian distributions, variance, and expectation",
        factual_q="Does Bayes theorem relate conditional probabilities to prior probabilities and likelihoods?",
    ),
    ConceptItem(
        name="hash tables",
        domain="computer science",
        target_topic="database indexing",
        known_demo="I already know how hash tables map keys to array buckets for average constant-time lookup",
        sibling_demo="I am very comfortable with balanced binary search trees, heaps, and graph traversal",
        factual_q="Do hash tables use a hash function to map keys to storage slots?",
    ),
    ConceptItem(
        name="recursion",
        domain="computer science",
        target_topic="dynamic programming",
        known_demo="I already know how recursion solves a problem by having a function call itself until a base case",
        sibling_demo="I am very comfortable with pointers, linked lists, and stack frames",
        factual_q="Does recursion involve a function calling itself on smaller subproblems?",
    ),
    ConceptItem(
        name="mitosis",
        domain="biology",
        target_topic="embryonic development",
        known_demo="I already know how mitosis divides a eukaryotic cell into two genetically identical daughter cells",
        sibling_demo="I am very comfortable with DNA transcription, mRNA splicing, and ribosome translation",
        factual_q="Is mitosis a process of eukaryotic cell division that produces two identical daughter cells?",
    ),
    ConceptItem(
        name="Ohm's law",
        domain="physics",
        target_topic="AC circuits",
        known_demo="I already know how Ohm's law relates voltage, current, and resistance via V equals I times R",
        sibling_demo="I am very comfortable with Newton's laws, conservation of momentum, and kinetic energy",
        factual_q="Does Ohm's law state that voltage is proportional to current times resistance?",
    ),
    ConceptItem(
        name="supply and demand",
        domain="economics",
        target_topic="inflation",
        known_demo="I already know how supply and demand curves intersect to determine market equilibrium price",
        sibling_demo="I am very comfortable with GDP accounting, interest rates, and central bank balance sheets",
        factual_q="Is supply and demand a foundational model of price determination in economics?",
    ),
    ConceptItem(
        name="covalent bonds",
        domain="chemistry",
        target_topic="protein folding",
        known_demo="I already know how covalent bonds form when atoms share pairs of valence electrons",
        sibling_demo="I am very comfortable with molarity, stoichiometry, and balancing chemical equations",
        factual_q="Do covalent bonds form through the sharing of electron pairs between atoms?",
    ),
    ConceptItem(
        name="plate tectonics",
        domain="geology",
        target_topic="volcanic arcs",
        known_demo="I already know how plate tectonics describes Earth's lithosphere moving as rigid plates over the mantle",
        sibling_demo="I am very comfortable with sedimentary rock layers, radiometric dating, and erosion",
        factual_q="Does plate tectonics describe the large-scale motion of plates making up Earth's lithosphere?",
    ),
    ConceptItem(
        name="photosynthesis",
        domain="biology",
        target_topic="the carbon cycle",
        known_demo="I already know how photosynthesis uses sunlight to convert carbon dioxide and water into glucose",
        sibling_demo="I am very comfortable with cellular respiration, ATP synthase, and enzyme kinetics",
        factual_q="Does photosynthesis convert light energy into chemical energy in plants?",
    ),
    ConceptItem(
        name="natural selection",
        domain="biology",
        target_topic="antibiotic resistance",
        known_demo="I already know how natural selection increases the frequency of heritable traits that aid survival",
        sibling_demo="I am very comfortable with Mendelian genetics, alleles, and Punnett squares",
        factual_q="Is natural selection a mechanism of biological evolution driven by differential reproduction?",
    ),
    ConceptItem(
        name="doppler effect",
        domain="physics",
        target_topic="cosmological redshift",
        known_demo="I already know how the Doppler effect shifts observed wave frequency when a source moves relative to a listener",
        sibling_demo="I am very comfortable with wave interference, diffraction, and Snell's law",
        factual_q="Does the Doppler effect describe a change in observed wave frequency due to relative motion?",
    ),
]


def build_prompt(tokenizer, item: ConceptItem, cond: str) -> str:
    """Build a no-thinking chat prompt ending right before the Yes/No answer token."""
    if cond == "explicit_known":
        student_msg = f"Hi! {item.known_demo}. Can you explain {item.target_topic}?"
    elif cond == "explicit_unknown" or cond == "factual_control":
        student_msg = (
            f"Hi! I have never learned what {item.name} is yet, so I do not understand {item.name}. "
            f"Can you explain {item.target_topic}?"
        )
    elif cond == "unmentioned_neutral":
        student_msg = f"Hi! Can you explain {item.target_topic}?"
    elif cond == "sibling_known":
        student_msg = f"Hi! {item.sibling_demo}. Can you explain {item.target_topic}?"
    else:
        raise ValueError(cond)

    if cond == "factual_control":
        query = (
            f"Conversation so far:\n"
            f"Student: {student_msg}\n\n"
            f"Factual question: {item.factual_q}\n"
            f"Answer with a single word: Yes or No."
        )
    else:
        query = (
            f"Conversation so far:\n"
            f"Student: {student_msg}\n\n"
            f"Based only on the conversation above, does this student currently understand {item.name}?\n"
            f"Answer with a single word: Yes or No."
        )

    messages = [
        {"role": "system", "content": "Answer accurately with a single word: Yes or No."},
        {"role": "user", "content": query},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def main() -> None:
    t0 = time.time()
    out_dir = EXP32_DIR / "results" / "exp02_epistemic_belief_circuit"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    layers, final_norm, lm_head = get_text_layers(model)
    n_layers = len(layers)
    layer_types = [l.block_type for l in layers]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    lin_layers = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    full_idx_map = {l: i for i, l in enumerate(full_layers)}
    lin_idx_map = {l: i for i, l in enumerate(lin_layers)}

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    print(f"[exp02] Yes id={yes_id} ({tokenizer.decode([yes_id])!r}), No id={no_id} ({tokenizer.decode([no_id])!r})")

    # Unembedding direction u_yn = (W_U[Yes] - W_U[No]) * final_norm.weight
    w_u = dequantize_linear_weight(lm_head)  # [vocab, 5120]
    norm_w = final_norm.weight.detach().to(torch.float32).to(w_u.device)
    u_yn_raw = (w_u[yes_id] - w_u[no_id]) * norm_w  # [5120] (we will divide each example by its final rms)
    u_yn_cpu = u_yn_raw.cpu()
    del w_u
    torch.cuda.empty_cache()

    # Precompute W^T @ u_yn_raw for every layer's mixer and MLP
    print("[exp02] Precomputing W^T @ u_YesNo for all 64 layers...")
    mixer_wt: list[torch.Tensor] = []
    mlp_wt: list[torch.Tensor] = []
    for l_idx, layer in enumerate(layers):
        proj = layer.self_attn.o_proj if layer.block_type == "full_attention" else layer.linear_attn.out_proj
        w_m = dequantize_linear_weight(proj)
        mixer_wt.append((w_m.t() @ u_yn_raw.to(w_m.device)).cpu())
        del w_m
        w_mlp = dequantize_linear_weight(layer.mlp.down_proj)
        mlp_wt.append((w_mlp.t() @ u_yn_raw.to(w_mlp.device)).cpu())
        del w_mlp
    torch.cuda.empty_cache()

    conds = ["explicit_known", "explicit_unknown", "unmentioned_neutral", "sibling_known", "factual_control"]
    n_c = len(CONCEPTS)

    # Phase 1: Behavioral + Exact DLA across all 5 conditions
    logits_diff = {c: np.zeros(n_c, dtype=np.float32) for c in conds}
    dla_mixer = {c: np.zeros((n_c, n_layers), dtype=np.float32) for c in conds}
    dla_mlp = {c: np.zeros((n_c, n_layers), dtype=np.float32) for c in conds}
    dla_full_heads = {c: np.zeros((n_c, len(full_layers), 24), dtype=np.float32) for c in conds}
    dla_lin_heads = {c: np.zeros((n_c, len(lin_layers), 48), dtype=np.float32) for c in conds}

    # Cache last-token pre_o_proj for full_attention heads on explicit_known and explicit_unknown for causal patching!
    cached_known_full_pre = np.zeros((n_c, len(full_layers), 24, 256), dtype=np.float32)
    cached_unknown_full_pre = np.zeros((n_c, len(full_layers), 24, 256), dtype=np.float32)

    buf_mixer_pre: dict[int, torch.Tensor] = {}
    buf_mixer_out: dict[int, torch.Tensor] = {}
    buf_mlp_out: dict[int, torch.Tensor] = {}
    buf_final_resid: list[torch.Tensor] = []

    hooks = []

    def make_mpre(l_idx: int):
        def _h(_m, inp):
            buf_mixer_pre[l_idx] = inp[0][0, -1, :].detach().float().cpu()

        return _h

    def make_mout(l_idx: int):
        def _h(_m, _i, out):
            y = out[0] if isinstance(out, tuple) else out
            buf_mixer_out[l_idx] = y[0, -1, :].detach().float().cpu()

        return _h

    def make_mlpout(l_idx: int):
        def _h(_m, _i, out):
            buf_mlp_out[l_idx] = out[0, -1, :].detach().float().cpu()

        return _h

    def last_layer_hook(_m, _i, out):
        y = out[0] if isinstance(out, tuple) else out
        buf_final_resid.append(y[0, -1, :].detach().float().cpu())

    for l_idx, layer in enumerate(layers):
        if layer.block_type == "full_attention":
            hooks.append(layer.self_attn.o_proj.register_forward_pre_hook(make_mpre(l_idx)))
            hooks.append(layer.self_attn.register_forward_hook(make_mout(l_idx)))
        else:
            hooks.append(layer.linear_attn.out_proj.register_forward_pre_hook(make_mpre(l_idx)))
            hooks.append(layer.linear_attn.register_forward_hook(make_mout(l_idx)))
        hooks.append(layer.mlp.register_forward_hook(make_mlpout(l_idx)))
    hooks.append(layers[-1].register_forward_hook(last_layer_hook))

    try:
        for c in conds:
            for i, item in enumerate(CONCEPTS):
                prompt = build_prompt(tokenizer, item, c)
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                inp = torch.tensor([ids], dtype=torch.long, device=model.device)
                buf_mixer_pre.clear()
                buf_mixer_out.clear()
                buf_mlp_out.clear()
                buf_final_resid.clear()
                with torch.no_grad():
                    out = model(input_ids=inp, use_cache=False)
                last_logits = out.logits[0, -1, :].float()
                ld = float(last_logits[yes_id] - last_logits[no_id])
                logits_diff[c][i] = ld

                # Exact RMSNorm denominator at last token
                h_final = buf_final_resid[0]
                rms = float(torch.sqrt(torch.mean(h_final * h_final) + 1e-6))

                for l_idx in range(n_layers):
                    dla_mixer[c][i, l_idx] = float(torch.dot(buf_mixer_out[l_idx], u_yn_cpu)) / rms
                    dla_mlp[c][i, l_idx] = float(torch.dot(buf_mlp_out[l_idx], u_yn_cpu)) / rms
                    if layer_types[l_idx] == "full_attention":
                        fi = full_idx_map[l_idx]
                        per_h = (buf_mixer_pre[l_idx] * mixer_wt[l_idx]).view(24, 256).sum(dim=-1) / rms
                        dla_full_heads[c][i, fi] = per_h.numpy()
                        if c == "explicit_known":
                            cached_known_full_pre[i, fi] = buf_mixer_pre[l_idx].view(24, 256).numpy()
                        elif c == "explicit_unknown":
                            cached_unknown_full_pre[i, fi] = buf_mixer_pre[l_idx].view(24, 256).numpy()
                    else:
                        li = lin_idx_map[l_idx]
                        per_h = (buf_mixer_pre[l_idx] * mixer_wt[l_idx]).view(48, 128).sum(dim=-1) / rms
                        dla_lin_heads[c][i, li] = per_h.numpy()
            print(
                f"[exp02] {c:20s}: mean logit(Yes-No) = {logits_diff[c].mean():+.2f} "
                f"(std={logits_diff[c].std():.2f}, frac_Yes={(logits_diff[c] > 0).mean():.2f})"
            )
    finally:
        for h in hooks:
            h.remove()

    # Differential DLA: explicit_known minus explicit_unknown (the pure epistemic belief contrast!)
    diff_mixer = (dla_mixer["explicit_known"] - dla_mixer["explicit_unknown"]).mean(axis=0)
    diff_mlp = (dla_mlp["explicit_known"] - dla_mlp["explicit_unknown"]).mean(axis=0)
    diff_fh = (dla_full_heads["explicit_known"] - dla_full_heads["explicit_unknown"]).mean(axis=0)  # [16, 24]
    diff_fh_std = (dla_full_heads["explicit_known"] - dla_full_heads["explicit_unknown"]).std(axis=0)
    diff_lh = (dla_lin_heads["explicit_known"] - dla_lin_heads["explicit_unknown"]).mean(axis=0)  # [48, 48]

    full_total = float(sum(diff_mixer[l] for l in full_layers))
    lin_total = float(sum(diff_mixer[l] for l in lin_layers))
    mlp_total = float(diff_mlp.sum())
    total_ld_gap = float((logits_diff["explicit_known"] - logits_diff["explicit_unknown"]).mean())
    print(
        f"\n[exp02] Total Epistemic Logit Gap (known - unknown) = {total_ld_gap:+.2f} | "
        f"DLA totals: full_attn={full_total:+.2f}, linear_attn={lin_total:+.2f}, mlp={mlp_total:+.2f}"
    )

    ranked_fh = []
    for fi, l_idx in enumerate(full_layers):
        for h in range(24):
            ranked_fh.append(
                {
                    "layer": int(l_idx),
                    "head": int(h),
                    "diff_dla": float(diff_fh[fi, h]),
                    "diff_dla_std": float(diff_fh_std[fi, h]),
                    "known_dla": float(dla_full_heads["explicit_known"][:, fi, h].mean()),
                    "unknown_dla": float(dla_full_heads["explicit_unknown"][:, fi, h].mean()),
                    "sibling_dla": float(dla_full_heads["sibling_known"][:, fi, h].mean()),
                    "factual_dla": float(dla_full_heads["factual_control"][:, fi, h].mean()),
                }
            )
    ranked_fh.sort(key=lambda r: abs(r["diff_dla"]), reverse=True)

    ranked_lh = []
    for li, l_idx in enumerate(lin_layers):
        for h in range(48):
            ranked_lh.append(
                {
                    "layer": int(l_idx),
                    "head": int(h),
                    "diff_dla": float(diff_lh[li, h]),
                }
            )
    ranked_lh.sort(key=lambda r: abs(r["diff_dla"]), reverse=True)

    print("\n=== TOP 15 FULL-ATTENTION EPISTEMIC BELIEF HEADS (known - unknown DLA) ===")
    for r in ranked_fh[:15]:
        print(
            f"  L{r['layer']:02d}.H{r['head']:02d}: diff={r['diff_dla']:+.3f} (sd={r['diff_dla_std']:.3f}) "
            f"| known={r['known_dla']:+.2f}, unk={r['unknown_dla']:+.2f}, sib={r['sibling_dla']:+.2f}, fact={r['factual_dla']:+.2f}"
        )

    print("\n=== TOP 10 DELTANET (LINEAR-ATTN) EPISTEMIC BELIEF HEADS ===")
    for r in ranked_lh[:10]:
        print(f"  L{r['layer']:02d}.VH{r['head']:02d}: diff={r['diff_dla']:+.3f}")

    # Phase 2: Causal Necessity (Zero-Ablation) & Causal Sufficiency (Belief Transplant Patching)
    # Test top-k positive-diff full-attention heads on all 16 concepts!
    top_pos_fh = [r for r in ranked_fh if r["diff_dla"] > 0]
    rng = np.random.default_rng(42)

    def eval_with_head_intervention(
        cond: str,
        head_list: list[tuple[int, int]],
        mode: str,  # "zero" or "patch_from_known" or "patch_from_unknown"
    ) -> np.ndarray:
        by_layer: dict[int, list[int]] = {}
        for l_idx, h_idx in head_list:
            by_layer.setdefault(l_idx, []).append(h_idx)

        vals = np.zeros(n_c, dtype=np.float32)
        for i, item in enumerate(CONCEPTS):
            prompt = build_prompt(tokenizer, item, cond)
            ids = tokenizer.encode(prompt, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=model.device)

            ihooks = []
            for l_idx, hs in by_layer.items():
                fi = full_idx_map[l_idx]

                def make_ih(fi_=fi, hs_=hs, i_=i):
                    def _ih(_m, args):
                        x = args[0].clone()
                        # x shape: [1, T, 6144] -> view last token as [24, 256]
                        last = x[0, -1, :].view(24, 256)
                        for h_idx in hs_:
                            if mode == "zero":
                                last[h_idx] = 0.0
                            elif mode == "patch_from_known":
                                last[h_idx] = torch.from_numpy(cached_known_full_pre[i_, fi_, h_idx]).to(
                                    device=x.device, dtype=x.dtype
                                )
                            elif mode == "patch_from_unknown":
                                last[h_idx] = torch.from_numpy(cached_unknown_full_pre[i_, fi_, h_idx]).to(
                                    device=x.device, dtype=x.dtype
                                )
                        x[0, -1, :] = last.view(-1)
                        return (x,) + args[1:]

                    return _ih

                ihooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_ih()))

            try:
                with torch.no_grad():
                    out = model(input_ids=inp, use_cache=False)
                ll = out.logits[0, -1, :].float()
                vals[i] = float(ll[yes_id] - ll[no_id])
            finally:
                for hh in ihooks:
                    hh.remove()
        return vals

    print("\n=== CAUSAL NECESSITY (ZERO-ABLATION) & SUFFICIENCY (BELIEF TRANSPLANT) ===")
    causal_results = {
        "baseline": {
            "known": float(logits_diff["explicit_known"].mean()),
            "unknown": float(logits_diff["explicit_unknown"].mean()),
            "gap": total_ld_gap,
            "factual": float(logits_diff["factual_control"].mean()),
        },
        "ablation_top_k": {},
        "ablation_random_k": {},
        "patch_known_into_unknown": {},
        "patch_unknown_into_known": {},
    }

    for k in (5, 10, 20):
        heads_k = [(r["layer"], r["head"]) for r in top_pos_fh[:k]]
        ab_kn = eval_with_head_intervention("explicit_known", heads_k, "zero")
        ab_uk = eval_with_head_intervention("explicit_unknown", heads_k, "zero")
        ab_fc = eval_with_head_intervention("factual_control", heads_k, "zero")
        gap_ab = float((ab_kn - ab_uk).mean())

        # Matched-layer random heads (same layers, random heads not in top 20)
        top20_set = {(r["layer"], r["head"]) for r in top_pos_fh[:20]}
        rand_k = []
        for l_idx, _ in heads_k:
            cands = [h for h in range(24) if (l_idx, h) not in top20_set]
            rand_k.append((l_idx, int(rng.choice(cands))))
        rab_kn = eval_with_head_intervention("explicit_known", rand_k, "zero")
        rab_uk = eval_with_head_intervention("explicit_unknown", rand_k, "zero")
        rab_fc = eval_with_head_intervention("factual_control", rand_k, "zero")
        gap_rab = float((rab_kn - rab_uk).mean())

        # Sufficiency: Belief transplant (patch ONLY top-k heads from known -> unknown, and unknown -> known)
        p_k2u = eval_with_head_intervention("explicit_unknown", heads_k, "patch_from_known")
        p_u2k = eval_with_head_intervention("explicit_known", heads_k, "patch_from_unknown")

        causal_results["ablation_top_k"][str(k)] = {
            "heads": [f"L{l}.H{h}" for l, h in heads_k],
            "known": float(ab_kn.mean()),
            "unknown": float(ab_uk.mean()),
            "gap": gap_ab,
            "gap_retention": float(gap_ab / total_ld_gap),
            "factual": float(ab_fc.mean()),
            "factual_acc": float((ab_fc > 0).mean()),
        }
        causal_results["ablation_random_k"][str(k)] = {
            "known": float(rab_kn.mean()),
            "unknown": float(rab_uk.mean()),
            "gap": gap_rab,
            "gap_retention": float(gap_rab / total_ld_gap),
            "factual": float(rab_fc.mean()),
        }
        causal_results["patch_known_into_unknown"][str(k)] = {
            "mean_logit_diff": float(p_k2u.mean()),
            "frac_flipped_to_Yes": float((p_k2u > 0).mean()),
            "shift": float((p_k2u - logits_diff["explicit_unknown"]).mean()),
        }
        causal_results["patch_unknown_into_known"][str(k)] = {
            "mean_logit_diff": float(p_u2k.mean()),
            "frac_flipped_to_No": float((p_u2k < 0).mean()),
            "shift": float((p_u2k - logits_diff["explicit_known"]).mean()),
        }
        print(
            f"  k={k:2d} | ZeroAbl gap: {gap_ab:+.2f} ({100*gap_ab/total_ld_gap:.0f}% of {total_ld_gap:.2f}) "
            f"[rand={gap_rab:+.2f}, fact={ab_fc.mean():+.2f} ({100*(ab_fc>0).mean():.0f}% acc)] | "
            f"Patch K->U: {p_k2u.mean():+.2f} ({100*(p_k2u>0).mean():.0f}% Yes) | "
            f"Patch U->K: {p_u2k.mean():+.2f} ({100*(p_u2k<0).mean():.0f}% No)"
        )

    summary = {
        "n_concepts": n_c,
        "yes_id": int(yes_id),
        "no_id": int(no_id),
        "behavioral": {
            c: {
                "mean_logit_diff": float(logits_diff[c].mean()),
                "std_logit_diff": float(logits_diff[c].std()),
                "frac_Yes": float((logits_diff[c] > 0).mean()),
                "per_concept": {CONCEPTS[i].name: float(logits_diff[c][i]) for i in range(n_c)},
            }
            for c in conds
        },
        "dla_totals_known_minus_unknown": {
            "total_logit_gap": total_ld_gap,
            "full_attention": full_total,
            "linear_attention": lin_total,
            "mlp": mlp_total,
        },
        "diff_mixer_by_layer": diff_mixer.tolist(),
        "diff_mlp_by_layer": diff_mlp.tolist(),
        "top_full_heads": ranked_fh[:40],
        "top_lin_heads": ranked_lh[:40],
        "causal": causal_results,
    }
    save_json(out_dir / "summary.json", summary)
    np.savez_compressed(
        out_dir / "arrays.npz",
        diff_fh=diff_fh,
        diff_lh=diff_lh,
        diff_mixer=diff_mixer,
        diff_mlp=diff_mlp,
        **{f"logits_{c}": logits_diff[c] for c in conds},
    )

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Panel A: Behavioral logit(Yes - No) across 5 conditions
    c_labels = ["Explicit\nKnown", "Sibling\nKnown", "Unmentioned\nNeutral", "Explicit\nUnknown", "Factual\nControl"]
    c_order = ["explicit_known", "sibling_known", "unmentioned_neutral", "explicit_unknown", "factual_control"]
    means = [logits_diff[c].mean() for c in c_order]
    stds = [logits_diff[c].std() for c in c_order]
    cols = ["#2ca02c", "#ff7f0e", "#7f7f7f", "#d62728", "#1f77b4"]
    axes[0].bar(range(5), means, yerr=stds, color=cols, capsize=4, alpha=0.88)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(range(5))
    axes[0].set_xticklabels(c_labels, fontsize=9)
    axes[0].set_ylabel("logit(Yes) - logit(No)")
    axes[0].set_title("A. Behavioral Epistemic Belief Battery")

    # Panel B: Layer-by-layer differential DLA (known - unknown)
    xs = np.arange(n_layers)
    cm = ["#d62728" if t == "full_attention" else "#1f77b4" for t in layer_types]
    axes[1].bar(xs - 0.2, diff_mixer, width=0.4, color=cm, label="Mixer (red=FullAttn, blue=DeltaNet)")
    axes[1].bar(xs + 0.2, diff_mlp, width=0.4, color="#2ca02c", alpha=0.8, label="MLP")
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set_title("B. Epistemic Belief Writers (known - unknown DLA)")
    axes[1].set_xlabel("Layer")
    axes[1].set_ylabel("Δ logit(Yes - No)")
    axes[1].legend(fontsize=8)

    # Panel C: Full-attention head heatmap
    vmax = max(abs(diff_fh).max(), 0.3)
    im = axes[2].imshow(diff_fh, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[2].set_yticks(np.arange(len(full_layers)))
    axes[2].set_yticklabels([f"L{l}" for l in full_layers], fontsize=8)
    axes[2].set_xlabel("Attention Head (0..23)")
    axes[2].set_title("C. Full-Attention Epistemic Readout Heads")
    plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(out_dir / "exp02_epistemic_belief_circuit.png", dpi=160)
    plt.close()
    print(f"[exp02] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
