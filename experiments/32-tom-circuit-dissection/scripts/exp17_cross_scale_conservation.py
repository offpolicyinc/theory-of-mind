"""Exp 17: Comparative Neuroanatomy Across Scales & Architectures (Exact `bfloat16` 4B, 9B, and Pure-Attn 8B).

Tests evolutionary and architectural conservation of the Theory of Mind circuit across FOUR species
(3 evaluated here in EXACT unquantized `torch.bfloat16` + `Qwen3.8-27B` reference from Exp 01-12):
  1. `Qwen/Qwen3.5-4B`  (32L Hybrid DeltaNet + Full-Attn, d=2560, exact bf16)
  2. `Qwen/Qwen3.5-9B`  (32L Hybrid DeltaNet + Full-Attn, d=4096, exact bf16)
  3. `Qwen/Qwen3-8B`    (36L PURE Full-Attention Transformer, ZERO DeltaNet layers!, d=4096, exact bf16)

Measures 5 core structure-function motifs in every model:
  - **Motif 1 (Local Clause Packing onto `.` in `L00..L03`):**
    How does pure Full-Attention (`Qwen3-8B`) pack `"I [already know / never learned] [X]"` onto `.`
    compared to `L00-L02` Gated DeltaNet (`Qwen3.5-4B`, `Qwen3.5-9B`, `Qwen3.8-27B`)?
  - **Motif 2 (Permutation-Invariant `Key=Address / Value=Payload` Period-Slot Hash Table):**
    Tests `intact`, `swap_K_only`, `swap_V_only`, and `swap_BOTH_KV` (`._1 <-> ._2`) in exact unquantized `bf16`!
  - **Motif 3 (Native K-Vector Extraction & Epistemic Double Dissociation):**
    Extracts each model's own native K Vector across 20 OOD pairs (all 10 domains) and tests `-0.75*K_native`
    and `+0.35*K_native` on epistemic belief queries (`explicit_known` vs `explicit_unknown`).
  - **Motif 4 (Exact `bfloat16` SwiGLU `w_gate x w_up` Dendritic Multiplication vs `SiLU` Kink):**
    Verifies in unquantized 16-bit weights that `90%+` of intrinsic AND-gate interaction comes from `w_gate x w_up`
    cross-dendrite multiplication rather than `SiLU` threshold rectification!
  - **Motif 5 (Exact PyTorch Autograd Attribution Patching `g * Δa` on `Qwen3.5-4B` bf16):**
    Computes exact backward gradients across all 128 Full-Attention query heads on `Qwen3.5-4B` and validates
    single-head Pearson `r` and top-5 causal ablation against exact autograd predictions!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp17_cross_scale_conservation.py
"""

from __future__ import annotations

from collections import defaultdict
import copy
import gc
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from model_utils import (
    EXP32_DIR,
    TOM_DIR,
    find_model_snapshot,
    get_text_layers,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS, build_prompt
from shared_benchmarks import build_lecture_prompt, make_kvec_steer_hooks

SPECIES = [
    ("Qwen3.5-4B", "Qwen--Qwen3.5-4B", "hybrid_deltanet"),
    ("Qwen3.5-9B", "Qwen--Qwen3.5-9B", "hybrid_deltanet"),
    ("Qwen3-8B", "Qwen--Qwen3-8B", "pure_full_attention"),
]


def load_bf16_species(repo_tag: str):
    """Load a local HuggingFace model snapshot in exact unquantized `torch.bfloat16` on CUDA."""
    snap = find_model_snapshot(repo_tag)
    tokenizer = AutoTokenizer.from_pretrained(snap, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        snap,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
        local_files_only=True,
    )
    if hasattr(model, "model") and hasattr(model.model, "visual"):
        del model.model.visual
        torch.cuda.empty_cache()
    model.eval()
    return model, tokenizer


def swap_within_cache(
    cache: DynamicCache,
    layer_indices: list[int],
    idx1: list[int],
    idx2: list[int],
    swap_k: bool,
    swap_v: bool,
) -> DynamicCache:
    """Swap Keys and/or Values between `idx1` and `idx2` inside `cache` across `layer_indices`."""
    c = copy.deepcopy(cache)
    t1 = torch.tensor(idx1, dtype=torch.long)
    t2 = torch.tensor(idx2, dtype=torch.long)
    for l_idx in layer_indices:
        lyr = c.layers[l_idx]
        d1, d2 = t1.to(lyr.keys.device), t2.to(lyr.keys.device)
        if swap_k:
            tk = lyr.keys[:, :, d1, :].clone()
            lyr.keys[:, :, d1, :] = lyr.keys[:, :, d2, :]
            lyr.keys[:, :, d2, :] = tk
        if swap_v:
            tv = lyr.values[:, :, d1, :].clone()
            lyr.values[:, :, d1, :] = lyr.values[:, :, d2, :]
            lyr.values[:, :, d2, :] = tv
    return c


def evaluate_species(label: str, repo_tag: str, arch_kind: str, ood_pairs: list[tuple[dict, dict]]) -> dict:
    """Run all 5 comparative circuit motifs on a single model in exact `bfloat16`."""
    ts = time.time()
    print(f"\n==================== LOADING {label} ({arch_kind}, exact bf16) ====================")
    model, tokenizer = load_bf16_species(repo_tag)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    n_layers = len(layers)
    d_model = int(backbone.embed_tokens.weight.shape[-1])
    full_layers = [i for i, lyr in enumerate(layers) if getattr(lyr, "block_type", "full_attention") == "full_attention"]

    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_q = "Answer accurately with a single word: Yes or No."

    # ------------------------------------------------------------------
    # MOTIF 1: Local Clause Packing onto '.' across L00..L03 (and mid layer)
    # ------------------------------------------------------------------
    n_c1 = 8
    per_resids = np.zeros((n_c1, 2, n_layers, d_model), dtype=np.float32)
    for ci in range(n_c1):
        item = CONCEPTS[ci]
        for pol_i, pol_str in [(0, "never learned"), (1, "already know")]:
            txt = f"Student: Hi! I {pol_str} {item.name}."
            ids = tokenizer.encode(txt, add_special_tokens=False)
            buf = {}
            hooks = []
            for l_idx in range(n_layers):
                def make_rh(lid=l_idx):
                    def _h(_m, _i, out):
                        y = out[0] if isinstance(out, tuple) else out
                        buf[lid] = y[0, -1, :].detach().float().cpu().numpy()

                    return _h

                hooks.append(layers[l_idx].register_forward_hook(make_rh()))
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for hh in hooks:
                    hh.remove()
            for l_idx in range(n_layers):
                per_resids[ci, pol_i, l_idx] = buf[l_idx]

    c_acc = []
    p_auc = []
    for l_idx in range(n_layers):
        u_u = unit_np(per_resids[:, 0, l_idx])
        u_k = unit_np(per_resids[:, 1, l_idx])
        sim = u_k @ u_u.T
        c_acc.append(0.5 * float((sim.argmax(axis=1) == np.arange(n_c1)).mean() + (sim.argmax(axis=0) == np.arange(n_c1)).mean()))
        su, sk = [], []
        for ci in range(n_c1):
            m = np.arange(n_c1) != ci
            w = unit_np(per_resids[m, 1, l_idx].mean(axis=0) - per_resids[m, 0, l_idx].mean(axis=0))
            su.append(float(per_resids[ci, 0, l_idx] @ w))
            sk.append(float(per_resids[ci, 1, l_idx] @ w))
        p_auc.append(float(roc_auc_score([0] * n_c1 + [1] * n_c1, su + sk)))

    print(
        f"  [Motif 1: Period '.' Packing] L00..L03 Concept Acc = {[round(x, 3) for x in c_acc[:4]]} | "
        f"Polarity AUROC = {[round(x, 3) for x in p_auc[:4]]}"
    )

    # ------------------------------------------------------------------
    # MOTIF 2: Permutation-Invariant `Key=Address / Value=Payload` Hash Table (`._1 <-> ._2`)
    # ------------------------------------------------------------------
    ht_scores = {m: {"A": [], "B": []} for m in ("intact", "swap_K_only", "swap_V_only", "swap_BOTH_KV")}
    for p_idx in range(8):
        a, b = CONCEPTS[2 * p_idx], CONCEPTS[2 * p_idx + 1]
        msg = f"Hi! I already know {a.name}. I never learned {b.name}. Can you help me?"

        def prep_q(q_name: str):
            suf = f"Based only on the conversation above, does this student currently understand {q_name}?\nAnswer with a single word: Yes or No."
            ft = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_q}, {"role": "user", "content": f"Conversation so far:\nStudent: {msg}\n\n{suf}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sp = ft.index(suf)
            enc_p = tokenizer(ft[:sp], add_special_tokens=False, return_offsets_mapping=True)
            s_ids = tokenizer.encode(ft[sp:], add_special_tokens=False)
            c1 = ft[:sp].index(f"{a.name}.") + len(a.name)
            c2 = ft[:sp].index(f"{b.name}.") + len(b.name)
            i1 = [next(k for k, (sa, sb) in enumerate(enc_p["offset_mapping"]) if sa <= c1 < sb)]
            i2 = [next(k for k, (sa, sb) in enumerate(enc_p["offset_mapping"]) if sa <= c2 < sb)]
            return enc_p["input_ids"], s_ids, i1, i2

        pref_ids, suf_a, per1, per2 = prep_q(a.name)
        _, suf_b, _, _ = prep_q(b.name)
        with torch.inference_mode():
            c_base = backbone(input_ids=torch.tensor([pref_ids], device=model.device), use_cache=True).past_key_values

        for m, sk_f, sv_f in [("intact", False, False), ("swap_K_only", True, False), ("swap_V_only", False, True), ("swap_BOTH_KV", True, True)]:
            cm = swap_within_cache(c_base, full_layers, per1, per2, sk_f, sv_f) if (sk_f or sv_f) else c_base
            for qk, s_ids in [("A", suf_a), ("B", suf_b)]:
                c_run = copy.deepcopy(cm)
                with torch.inference_mode():
                    hl = backbone(input_ids=torch.tensor([s_ids], device=model.device), past_key_values=c_run, use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                ht_scores[m][qk].append(float(ll[yes_id] - ll[no_id]))

    ht_sum = {
        m: {
            "query_A": float(np.mean(ht_scores[m]["A"])),
            "query_B": float(np.mean(ht_scores[m]["B"])),
            "gap_A_minus_B": float(np.mean(ht_scores[m]["A"]) - np.mean(ht_scores[m]["B"])),
        }
        for m in ht_scores
    }
    intact_gap = ht_sum["intact"]["gap_A_minus_B"]
    both_pct = 100.0 * ht_sum["swap_BOTH_KV"]["gap_A_minus_B"] / max(intact_gap, 1e-6)
    print(
        f"  [Motif 2: Hash Table ._1<->._2] Intact A-B={intact_gap:+.2f} | K-only={ht_sum['swap_K_only']['gap_A_minus_B']:+.2f} | "
        f"V-only={ht_sum['swap_V_only']['gap_A_minus_B']:+.2f} | BOTH K+V={ht_sum['swap_BOTH_KV']['gap_A_minus_B']:+.2f} ({both_pct:.1f}% preserved!)"
    )

    # ------------------------------------------------------------------
    # MOTIF 3: Native K-Vector Extraction (20 OOD pairs) & Epistemic Double Dissociation
    # ------------------------------------------------------------------
    v_sum = np.zeros((n_layers + 1, d_model), dtype=np.float64)
    rms_sum = np.zeros(n_layers + 1, dtype=np.float64)
    for rb, rt in ood_pairs:
        for sign, row in [(-1.0, rb), (+1.0, rt)]:
            pref_t = tokenizer.apply_chat_template(
                [{"role": "system", "content": row["system"]}, {"role": "user", "content": row["question"]}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            full_t = pref_t + f"{row['thinking']}</think>\n\n"
            ids = tokenizer.encode(full_t, add_special_tokens=False)
            with torch.inference_mode():
                out = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False, output_hidden_states=True)
            for li, hs in enumerate(out.hidden_states):
                v = hs[0, -1, :].float().cpu().numpy()
                v_sum[li] += sign * v / len(ood_pairs)
                if sign < 0:
                    rms_sum[li] += float(np.linalg.norm(v)) / len(ood_pairs)

    v_coax_nat = v_sum.astype(np.float32)
    layer_rms_nat = rms_sum.astype(np.float32)
    rel_k_strength = (np.linalg.norm(v_coax_nat, axis=-1) / np.maximum(layer_rms_nat, 1e-6)).tolist()

    l_st = int(round(0.44 * n_layers))
    l_en = int(round(0.88 * n_layers))
    dd_res = {}
    for sname, alpha in [("kneg_m0.75", -0.75), ("unsteered", 0.0), ("kpos_p0.35", +0.35)]:
        yk, yu = [], []
        for item in CONCEPTS:
            for cond_c, st in [("explicit_known", yk), ("explicit_unknown", yu)]:
                pt = build_prompt(tokenizer, item, cond_c)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                hooks = make_kvec_steer_hooks(layers, v_coax_nat, layer_rms_nat, alpha, l_start=l_st, l_end=l_en)
                try:
                    with torch.inference_mode():
                        hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                        ll = lm_head(hl)[0].float()
                    st.append(float(ll[yes_id] - ll[no_id]))
                finally:
                    for hh in hooks:
                        hh.remove()
        dd_res[sname] = {
            "known_logit": float(np.mean(yk)),
            "unknown_logit": float(np.mean(yu)),
            "belief_gap": float(np.mean(yk) - np.mean(yu)),
            "acc": 0.5 * float(np.mean([x > 0 for x in yk]) + np.mean([x < 0 for x in yu])),
        }
    print(
        f"  [Motif 3: Double Dissociation] unsteered gap={dd_res['unsteered']['belief_gap']:+.2f} ({100*dd_res['unsteered']['acc']:.1f}%) | "
        f"-0.75*K gap={dd_res['kneg_m0.75']['belief_gap']:+.2f} ({100*dd_res['kneg_m0.75']['acc']:.1f}%) | "
        f"+0.35*K gap={dd_res['kpos_p0.35']['belief_gap']:+.2f}"
    )

    # ------------------------------------------------------------------
    # MOTIF 4: Exact `bfloat16` SwiGLU `w_gate x w_up` vs `SiLU` Kink across Fractional Depths
    # ------------------------------------------------------------------
    probe_ls = sorted(set([int(round(f * (n_layers - 1))) for f in (0.55, 0.68, 0.80, 0.88)]))
    mlp_in = {l: {c: np.zeros((len(CONCEPTS), d_model), dtype=np.float32) for c in ("BK", "BU", "KK", "KU")} for l in probe_ls}
    for cell, sc_m, alpha in [("BK", "explicit_known", 0.0), ("BU", "explicit_unknown", 0.0), ("KK", "explicit_known", +0.35), ("KU", "explicit_unknown", +0.35)]:
        for i, item in enumerate(CONCEPTS):
            p, _ = build_lecture_prompt(tokenizer, item, sc_m, "blind")
            ids = tokenizer.encode(p, add_special_tokens=False)
            hooks = make_kvec_steer_hooks(layers, v_coax_nat, layer_rms_nat, alpha, l_start=l_st, l_end=l_en)
            mb = {}
            for l in probe_ls:
                def make_m(lid=l):
                    def _hm(_m, args):
                        mb[lid] = args[0][0, -1, :].detach().float().cpu().numpy()

                    return _hm

                hooks.append(layers[l].mlp.register_forward_pre_hook(make_m()))
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
            finally:
                for hh in hooks:
                    hh.remove()
            for l in probe_ls:
                mlp_in[l][cell][i] = mb[l]

    swiglu_sum = {}
    for l in probe_ls:
        wg = layers[l].mlp.gate_proj.weight.detach().float()
        wu = layers[l].mlp.up_proj.weight.detach().float()
        dev = wg.device
        xbk = torch.from_numpy(mlp_in[l]["BK"]).to(dev)
        xbu = torch.from_numpy(mlp_in[l]["BU"]).to(dev)
        xkk = torch.from_numpy(mlp_in[l]["KK"]).to(dev)
        xku = torch.from_numpy(mlp_in[l]["KU"]).to(dev)
        xadd = xbk + (xbu - xbk) + (xkk - xbk)
        with torch.no_grad():
            gbk, ubk = xbk @ wg.T, xbk @ wu.T
            gbu, ubu = xbu @ wg.T, xbu @ wu.T
            gkk, ukk = xkk @ wg.T, xkk @ wu.T
            gku, uku = xku @ wg.T, xku @ wu.T
            gadd, uadd = xadd @ wg.T, xadd @ wu.T
            abk, abu = F.silu(gbk) * ubk, F.silu(gbu) * ubu
            akk, aku = F.silu(gkk) * ukk, F.silu(gku) * uku
            aadd = F.silu(gadd) * uadd
            itot = ((aku - akk) - (abu - abk)).cpu().numpy()
            iint = ((aadd - akk) - (abu - abk)).cpu().numpy()
            ikink = ((F.silu(gadd) - F.silu(gkk) - F.silu(gbu) + F.silu(gbk)) * ubk).cpu().numpy()
            icross = iint - ikink

        t_s = itot.mean(axis=0) / np.maximum(itot.std(axis=0, ddof=1) / np.sqrt(len(CONCEPTS)), 1e-6)
        sig = np.abs(t_s) > 4.0
        n_sig = int(sig.sum())
        if n_sig > 0:
            tm = itot[:, sig].mean(axis=0)
            sg = np.sign(tm)
            den = float(np.sum(np.abs(tm))) + 1e-8
            f_int = float(np.sum(iint[:, sig].mean(axis=0) * sg) / den)
            f_kink = float(np.sum(ikink[:, sig].mean(axis=0) * sg) / den)
            f_cross = float(np.sum(icross[:, sig].mean(axis=0) * sg) / den)
        else:
            f_int, f_kink, f_cross = 0.0, 0.0, 0.0
        swiglu_sum[f"L{l:02d}_d{l/(n_layers-1):.2f}"] = {
            "layer": l,
            "frac_depth": round(l / (n_layers - 1), 3),
            "n_sig_t4": n_sig,
            "frac_intrinsic": f_int,
            "frac_silu_kink": f_kink,
            "frac_wgate_x_wup_cross": f_cross,
            "cross_share_of_intrinsic": f_cross / max(f_int, 1e-6),
        }
        del wg, wu
    print(f"  [Motif 4: Exact bf16 SwiGLU] " + " | ".join(f"{k}: sig={v['n_sig_t4']}, cross/int={100*v['cross_share_of_intrinsic']:.1f}%" for k, v in swiglu_sum.items()))

    # ------------------------------------------------------------------
    # MOTIF 5: Exact PyTorch Autograd Attribution Patching on `Qwen3.5-4B` (bf16)!
    # ------------------------------------------------------------------
    autograd_sum = None
    if label == "Qwen3.5-4B":
        n_q_heads = int(backbone.config.num_attention_heads)
        h_dim = int(layers[full_layers[0]].self_attn.o_proj.in_features // n_q_heads)
        attr_scores = np.zeros((len(full_layers), n_q_heads), dtype=np.float64)

        for item in CONCEPTS[:8]:
            pk = build_prompt(tokenizer, item, "explicit_known")
            pu = build_prompt(tokenizer, item, "explicit_unknown")
            ik = tokenizer.encode(pk, add_special_tokens=False)
            iu = tokenizer.encode(pu, add_special_tokens=False)

            # Capture clean `known` pre-o_proj activations at final token
            ak_buf = {}
            hk_list = []
            for li_pos, l_idx in enumerate(full_layers):
                def make_cap(lp=li_pos):
                    def _hc(_m, args):
                        ak_buf[lp] = args[0][0, -1, :].detach().float()

                    return _hc

                hk_list.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_cap()))
            try:
                with torch.inference_mode():
                    backbone(input_ids=torch.tensor([ik], device=model.device), use_cache=False)
            finally:
                for hh in hk_list:
                    hh.remove()

            # Exact backward pass on `unknown` prompt!
            au_tensors = {}
            hu_list = []
            for li_pos, l_idx in enumerate(full_layers):
                def make_grad_cap(lp=li_pos):
                    def _hg(_m, args):
                        x = args[0].detach().requires_grad_(True)
                        au_tensors[lp] = x
                        return (x,) + args[1:]

                    return _hg

                hu_list.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_grad_cap()))
            try:
                model.zero_grad(set_to_none=True)
                hl = backbone(input_ids=torch.tensor([iu], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                ll = lm_head(hl)[0].float()
                metric = ll[yes_id] - ll[no_id]
                metric.backward()
                for li_pos in range(len(full_layers)):
                    grad_last = au_tensors[li_pos].grad[0, -1, :].float()  # [H*hd]
                    da = (ak_buf[li_pos] - au_tensors[li_pos][0, -1, :].detach().float())
                    per_h = (grad_last * da).view(n_q_heads, h_dim).sum(dim=-1).cpu().numpy()
                    attr_scores[li_pos] += per_h / 8.0
            finally:
                for hh in hu_list:
                    hh.remove()
                model.zero_grad(set_to_none=True)

        flat_order = np.argsort(-attr_scores.ravel())
        top5_heads = [(full_layers[int(idx // n_q_heads)], int(idx % n_q_heads), float(attr_scores.ravel()[idx])) for idx in flat_order[:5]]

        # Validate: ablate ONLY those top-5 autograd heads (`3.9%` of 128 full-attn heads) vs 5 random heads!
        rng = np.random.default_rng(99)
        top5_set = set((l, h) for l, h, _ in top5_heads)
        all_cand = [(l, h) for l in full_layers for h in range(n_q_heads) if (l, h) not in top5_set]
        rand5_heads = [all_cand[j] for j in rng.choice(len(all_cand), size=5, replace=False)]

        def eval_ablate_4b(hlist: list[tuple[int, int]]) -> float:
            by_l: dict[int, list[int]] = {}
            for l, h in hlist:
                by_l.setdefault(l, []).append(h)
            yk, yu = [], []
            for item in CONCEPTS[:8]:
                for cond_c, st in [("explicit_known", yk), ("explicit_unknown", yu)]:
                    ids = tokenizer.encode(build_prompt(tokenizer, item, cond_c), add_special_tokens=False)
                    hks = []
                    for l_idx, hs in by_l.items():
                        def make_z(hs_=hs):
                            def _hz(_m, args):
                                x = args[0].clone()
                                b, t, _ = x.shape
                                v = x.view(b, t, n_q_heads, h_dim)
                                for hi in hs_:
                                    v[:, :, hi, :] = 0.0
                                return (v.view(b, t, -1),) + args[1:]

                            return _hz

                        hks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_z()))
                    try:
                        with torch.inference_mode():
                            hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                            ll = lm_head(hl)[0].float()
                        st.append(float(ll[yes_id] - ll[no_id]))
                    finally:
                        for hh in hks:
                            hh.remove()
            return float(np.mean(yk) - np.mean(yu))

        gap_intact = eval_ablate_4b([])
        gap_ablate_top5 = eval_ablate_4b([(l, h) for l, h, _ in top5_heads])
        gap_ablate_rand5 = eval_ablate_4b(rand5_heads)
        autograd_sum = {
            "top5_autograd_heads": [{"layer": l, "head": h, "attr_logits": s} for l, h, s in top5_heads],
            "intact_belief_gap": gap_intact,
            "ablate_top5_autograd_gap": gap_ablate_top5,
            "ablate_rand5_gap": gap_ablate_rand5,
            "pct_gap_collapsed_by_top5": 100.0 * (1.0 - gap_ablate_top5 / max(gap_intact, 1e-6)),
        }
        print(
            f"  [Motif 5: Exact Autograd on 4B] Top heads={[(f'L{l}.H{h}', round(s, 2)) for l, h, s in top5_heads[:3]]} | "
            f"Intact={gap_intact:+.2f} -> Ablate Top5={gap_ablate_top5:+.2f} (-{autograd_sum['pct_gap_collapsed_by_top5']:.1f}%) vs Rand5={gap_ablate_rand5:+.2f}"
        )

    del model, backbone, layers, lm_head
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{label}] Completed in {time.time() - ts:.1f}s")

    return {
        "arch_kind": arch_kind,
        "n_layers": n_layers,
        "d_model": d_model,
        "motif1_period_packing": {
            "concept_acc_L00_L05": c_acc[:6],
            "polarity_auroc_L00_L05": p_auc[:6],
        },
        "motif2_hash_table": ht_sum,
        "motif2_both_kv_preserved_pct": both_pct,
        "motif3_kvec_rel_strength_curve": rel_k_strength,
        "motif3_double_dissociation": dd_res,
        "motif4_exact_bf16_swiglu": swiglu_sum,
        "motif5_exact_autograd_4b": autograd_sum,
    }


def main() -> None:
    """Run comparative circuit conservation across Qwen3.5-4B, Qwen3.5-9B, and pure-attention Qwen3-8B."""
    t0 = time.time()
    out_dir = EXP32_DIR / "results" / "exp17_cross_scale_conservation"
    out_dir.mkdir(parents=True, exist_ok=True)

    ood_path = TOM_DIR / "experiments" / "29-cross-domain-karpathy-vector" / "ood_pairs.jsonl"
    by_dom: dict[str, list[int]] = defaultdict(list)
    by_id: dict[int, dict[str, dict]] = defaultdict(dict)
    with open(ood_path) as f:
        for line in f:
            row = json.loads(line)
            oid = int(row["id"])
            by_id[oid][row["condition"]] = row
            if row["condition"] == "blind":
                by_dom[row["domain"]].append(oid)

    ood_pairs = []
    for dom in sorted(by_dom.keys()):
        for oid in sorted(by_dom[dom])[:2]:
            ood_pairs.append((by_id[oid]["blind"], by_id[oid]["tom_system"]))

    all_res = {}
    for label, repo_tag, arch_kind in SPECIES:
        all_res[label] = evaluate_species(label, repo_tag, arch_kind, ood_pairs)

    # Include Qwen3.8-27B measured reference numbers for unified 4-species comparison!
    exp11_27b = json.loads((EXP32_DIR / "results" / "exp11_kv_address_vs_payload" / "summary.json").read_text())
    exp12_27b = json.loads((EXP32_DIR / "results" / "exp12_swiglu_synaptic_weights" / "summary.json").read_text())
    save_json(
        out_dir / "summary.json",
        {
            "species_bf16": all_res,
            "qwen38_27b_reference": {
                "motif1_concept_acc_L00_L03": exp11_27b["part3_period_birth"]["concept_acc_by_layer"][:4],
                "motif1_polarity_auroc_L00_L03": exp11_27b["part3_period_birth"]["polarity_auroc_by_layer"][:4],
                "motif2_hash_table": exp11_27b["part1b_within_prompt_cross_swap"],
                "motif4_L51_cross_over_intrin": exp12_27b["layers"]["L51"]["frac_cross_dendrite"]
                / exp12_27b["layers"]["L51"]["frac_intrinsic_mlp"],
            },
        },
    )

    # 3-panel 4-species comparative neuroanatomy plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.4))
    sp_names = ["Qwen3.5-4B\n(bf16 Hybrid)", "Qwen3.5-9B\n(bf16 Hybrid)", "Qwen3-8B\n(bf16 Pure-Attn)", "Qwen3.8-27B\n(Hybrid Ref)"]
    xs = np.arange(4)
    w = 0.2

    # Panel A: Motif 2 Hash Table across all 4 species
    m2_modes = ["intact", "swap_K_only", "swap_V_only", "swap_BOTH_KV"]
    m2_27_keys = ["intact", "cross_swap_K_only", "cross_swap_V_only", "cross_swap_BOTH_KV"]
    cols = ["#7f7f7f", "#d62728", "#ff7f0e", "#2ca02c"]
    for mi, (mk, mk27, col, lb) in enumerate(zip(m2_modes, m2_27_keys, cols, ["Intact", "Swap K Only", "Swap V Only", "Swap K+V Both"])):
        vals = [all_res[s]["motif2_hash_table"][mk]["gap_A_minus_B"] for s, _, _ in SPECIES] + [
            exp11_27b["part1b_within_prompt_cross_swap"][mk27]["contrast_A_minus_B"]
        ]
        axes[0].bar(xs + (mi - 1.5) * w, vals, width=w, color=col, label=lb)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels(sp_names, fontsize=8.5)
    axes[0].set_ylabel("Query(A) - Query(B) Logits")
    axes[0].set_title("A. Conserved Period-Slot `Key=Address / Value=Payload` Hash Table")
    axes[0].legend(fontsize=8)

    # Panel B: Motif 1 L00..L05 Period Packing (Hybrid DeltaNet vs Pure Full-Attention!)
    l6 = np.arange(6)
    for (s, _, _), col, ls_ in zip(SPECIES, ["#1f77b4", "#2ca02c", "#d62728"], ["-", "-", "--"]):
        axes[1].plot(l6, all_res[s]["motif1_period_packing"]["polarity_auroc_L00_L05"], marker="o", lw=2, ls=ls_, color=col, label=f"{s} Polarity AUROC")
    axes[1].plot(
        l6,
        exp11_27b["part3_period_birth"]["polarity_auroc_by_layer"][:6],
        marker="s",
        lw=2,
        color="#9467bd",
        label="Qwen3.8-27B Polarity AUROC",
    )
    axes[1].set_xticks(l6)
    axes[1].set_xticklabels([f"L0{i}" for i in l6])
    axes[1].set_ylim(0.4, 1.05)
    axes[1].set_ylabel("LOCO Polarity AUROC on Period '.'")
    axes[1].set_title("B. Clause Packing onto `.`: Hybrid DeltaNet vs Pure Attention")
    axes[1].legend(fontsize=8)

    # Panel C: Motif 4 Cross-Dendrite `w_gate x w_up` Share of Intrinsic Nonlinearity (~0.80 depth)
    c_shares = []
    for s, _, _ in SPECIES:
        sw = list(all_res[s]["motif4_exact_bf16_swiglu"].values())
        c_shares.append(100.0 * sw[2]["cross_share_of_intrinsic"])
    c_shares.append(
        100.0 * exp12_27b["layers"]["L51"]["frac_cross_dendrite"] / exp12_27b["layers"]["L51"]["frac_intrinsic_mlp"]
    )
    axes[2].bar(xs, c_shares, color=["#1f77b4", "#2ca02c", "#d62728", "#9467bd"])
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels(sp_names, fontsize=8.5)
    axes[2].set_ylim(0, 108)
    axes[2].axhline(90, color="black", ls="--", lw=0.8)
    axes[2].set_ylabel("% of Intrinsic Interaction from `w_gate x w_up`")
    axes[2].set_title("C. Conserved Multiplicative SwiGLU Coincidence Detection")

    plt.tight_layout()
    plt.savefig(out_dir / "exp17_cross_scale_conservation.png", dpi=160)
    plt.close()
    print(f"[exp17] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
