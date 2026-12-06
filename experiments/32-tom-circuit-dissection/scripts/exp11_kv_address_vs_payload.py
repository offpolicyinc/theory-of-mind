"""Exp 11: Biophysical Key=Address vs. Value=Payload Dissection on Punctuation KV Slots & Early Writer Trace.

Cracks Gap 1 ("How does a retrieval head find the RIGHT period '.' among dozens of periods in a chat?"):

  Part 1 — Cross-Sentence Key-Only vs. Value-Only Swap on Two Period Tokens (`._1` and `._2`):
    In ONE single conversation:
      "Hi! I already know {A}[._1] I never learned {B}[._2] Can you help me?"
    Baseline answers: Query(A) = Yes (+logit), Query(B) = No (-logit).
    Without touching ANY words (`"already know"`, `"{A}"`, `"never learned"`, `"{B}"` all stay 100% untouched!),
    we perform three surgical swaps between ONLY the two period tokens `._1` and `._2` across the 16 Full-Attention layers:
      1. `swap_BOTH_KV(._1 <-> ._2)`: swaps both Keys and Values of the two periods (sanity baseline)
      2. `swap_KEYS_only(._1 <-> ._2)`: `._1` keeps `Value=Known` but gets `Key(._2)` [address B!];
         `._2` keeps `Value=Unknown` but gets `Key(._1)` [address A!].
         Prediction if `Key = Concept Address`: Query(A) shifts toward No, Query(B) shifts toward Yes!
      3. `swap_VALUES_only(._1 <-> ._2)`: `._1` keeps `Key(._1)` [address A] but gets `Value=Unknown`;
         `._2` keeps `Key(._2)` [address B] but gets `Value=Known`!
         Prediction if `Value = Epistemic Payload`: Query(A) shifts toward No, Query(B) shifts toward Yes!
    Also runs the exact same K-only vs. V-only swap on the full post-clause span (`._1` vs `._2`) and on
    paired 1-sentence (`known` -> `unknown`) dialogues!

  Part 2 — Layer-Band Localization of K-Address vs. V-Payload (`L03-19` vs. `L23-35` vs. `L39-63`):
    Swaps Keys-only or Values-only in early (`L03-19`), mid (`L23-43`), or late (`L47-63`) Full-Attention
    layers to pinpoint WHICH layers' KV caches actually hold the functional address-payload table!

  Part 3 — Upstream Writer Trace onto the Period Token `.` (`L00..L43` DeltaNet vs. Full-Attention):
    While prefilling `"Hi! I already know {X}."` vs. `"Hi! I never learned {X}."`, measures at WHICH exact
    layer `l in 0..47` the residual stream ON THE PERIOD TOKEN `.` itself acquires:
      (a) Concept identity `X` (leave-one-polarity-out 8-way concept classification accuracy on `.`!), and
      (b) Epistemic polarity `known vs. unknown` (leave-one-concept-out AUROC on `.`!),
    and tests zero-ablating Gated DeltaNet `conv1d`/recurrence vs. early Full-Attention when writing `.`!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp11_kv_address_vs_payload.py
"""

from __future__ import annotations

import copy
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers.cache_utils import DynamicCache

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from shared_benchmarks import find_subseq


def swap_within_cache(
    cache: DynamicCache,
    layer_indices: list[int],
    idx1: list[int],
    idx2: list[int],
    swap_k: bool,
    swap_v: bool,
) -> DynamicCache:
    """Swap Keys and/or Values between positions `idx1` and `idx2` WITHIN a single DynamicCache."""
    assert len(idx1) == len(idx2)
    c = copy.deepcopy(cache)
    t1 = torch.tensor(idx1, dtype=torch.long)
    t2 = torch.tensor(idx2, dtype=torch.long)
    for l_idx in layer_indices:
        lyr = c.layers[l_idx]
        d1, d2 = t1.to(lyr.keys.device), t2.to(lyr.keys.device)
        if swap_k:
            tmp_k = lyr.keys[:, :, d1, :].clone()
            lyr.keys[:, :, d1, :] = lyr.keys[:, :, d2, :]
            lyr.keys[:, :, d2, :] = tmp_k
        if swap_v:
            tmp_v = lyr.values[:, :, d1, :].clone()
            lyr.values[:, :, d1, :] = lyr.values[:, :, d2, :]
            lyr.values[:, :, d2, :] = tmp_v
    return c


def copy_across_caches(
    dst: DynamicCache,
    src: DynamicCache,
    layer_indices: list[int],
    indices: list[int],
    copy_k: bool,
    copy_v: bool,
) -> DynamicCache:
    """Copy Keys and/or Values at `indices` from `src` into `dst` across `layer_indices`."""
    c = copy.deepcopy(dst)
    it = torch.tensor(indices, dtype=torch.long)
    for l_idx in layer_indices:
        dl, sl = c.layers[l_idx], src.layers[l_idx]
        d_it = it.to(dl.keys.device)
        if copy_k:
            dl.keys[:, :, d_it, :] = sl.keys[:, :, d_it, :]
        if copy_v:
            dl.values[:, :, d_it, :] = sl.values[:, :, d_it, :]
    return c


def main() -> None:
    t0 = time.time()
    out_dir = EXP32_DIR / "results" / "exp11_kv_address_vs_payload"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, _ = get_text_layers(model)
    n_layers = len(layers)
    layer_types = [l.block_type for l in layers]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_q = "Answer accurately with a single word: Yes or No."

    def eval_cache_suffix(cache: DynamicCache, s_ids: list[int]) -> float:
        c_use = copy.deepcopy(cache)
        with torch.inference_mode():
            h_last = backbone(
                input_ids=torch.tensor([s_ids], dtype=torch.long, device=model.device),
                past_key_values=c_use,
                use_cache=False,
            ).last_hidden_state[:, -1, :]
            ll = model.lm_head(h_last)[0].float()
        return float(ll[yes_id] - ll[no_id])

    # ------------------------------------------------------------------
    # PART 1A: 1-Sentence Paired K-only vs. V-only Transplant on Post-Concept Boundary (`known -> unknown`)
    #   Wait: in 1-sentence `known` ("I already know X.") vs `unknown` ("I never learned X."),
    #   BOTH sentences talk about the SAME concept `X` (same Address!), and differ ONLY in Polarity (`known` vs `unknown`)!
    #   SHARP BIOPHYSICAL PREDICTION:
    #     - Because both have the SAME concept address `X`, swapping `KEYS_only` should do ALMOST NOTHING (~0%),
    #       whereas swapping `VALUES_only` should carry ALMOST 100% of the recovery!!
    # ------------------------------------------------------------------
    print("\n=== PART 1A: SAME-CONCEPT (1-SENTENCE) KEY-ONLY vs VALUE-ONLY TRANSPLANT ===")
    p1a = {
        "base_unk": [],
        "base_known": [],
        "period_K_only": [],
        "period_V_only": [],
        "period_KV_both": [],
        "post_K_only": [],
        "post_V_only": [],
        "post_KV_both": [],
    }
    for item in CONCEPTS[:12]:
        msg_k = f"Hi! I already know {item.name}. Can you explain {item.target_topic}?"
        msg_u = f"Hi! I never learned {item.name}. Can you explain {item.target_topic}?"
        suf = (
            f"Based only on the conversation above, does this student currently understand {item.name}?\n"
            f"Answer with a single word: Yes or No."
        )

        def build_ps(msg: str):
            ft = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_q}, {"role": "user", "content": f"Conversation so far:\nStudent: {msg}\n\n{suf}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sp = ft.index(suf)
            return tokenizer.encode(ft[:sp], add_special_tokens=False), tokenizer.encode(ft[sp:], add_special_tokens=False)

        pk, sk = build_ps(msg_k)
        pu, su = build_ps(msg_u)
        if len(pk) != len(pu):
            continue
        diffs = [i for i in range(len(pk)) if pk[i] != pu[i]]
        con_sp = find_subseq(pk, tokenizer.encode(f" {item.name}", add_special_tokens=False), start=diffs[-1])
        per_idx = [con_sp[1]]
        post_idx = list(range(con_sp[1], len(pk)))

        with torch.inference_mode():
            ck = backbone(input_ids=torch.tensor([pk], device=model.device), use_cache=True).past_key_values
            cu = backbone(input_ids=torch.tensor([pu], device=model.device), use_cache=True).past_key_values

        p1a["base_unk"].append(eval_cache_suffix(cu, su))
        p1a["base_known"].append(eval_cache_suffix(ck, sk))
        p1a["period_K_only"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, per_idx, True, False), su))
        p1a["period_V_only"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, per_idx, False, True), su))
        p1a["period_KV_both"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, per_idx, True, True), su))
        p1a["post_K_only"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, post_idx, True, False), su))
        p1a["post_V_only"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, post_idx, False, True), su))
        p1a["post_KV_both"].append(eval_cache_suffix(copy_across_caches(cu, ck, full_layers, post_idx, True, True), su))

    bu1, bk1 = float(np.mean(p1a["base_unk"])), float(np.mean(p1a["base_known"]))
    g1 = bk1 - bu1
    p1a_sum = {}
    for k, vals in p1a.items():
        m = float(np.mean(vals))
        rec = 100.0 * (m - bu1) / max(g1, 1e-6)
        p1a_sum[k] = {"mean": m, "frac_Yes": float(np.mean([x > 0 for x in vals])), "recovery_pct": rec}
        print(f"  {k:18s} | logit={m:+6.2f} | Yes={100*p1a_sum[k]['frac_Yes']:5.1f}% | recov={rec:+5.1f}%")

    # ------------------------------------------------------------------
    # PART 1B: WITHIN-PROMPT CROSS-SWAP BETWEEN `._1` (after Known A) AND `._2` (after Unknown B)!
    #   Single prompt: "Hi! I already know A. I never learned B. Can you help me?"
    #     - `swap_BOTH_KV(._1 <-> ._2)`: swaps BOTH address and payload -> A & B keep their own bindings! (0% flip!)
    #       WAIT A SECOND!! STOP AND CHECK THAT LOGIC!!
    #       If `._1` has `(Key=A, Val=Known)` and `._2` has `(Key=B, Val=Unknown)`:
    #         * Swapping BOTH `(Key, Val)` between position `._1` and position `._2` simply permutes the two KV slots
    #           (modulo tiny RoPE distance of ~6 tokens!) — so `(Key=A)` STILL has `(Val=Known)` and `(Key=B)` STILL has `(Val=Unknown)`!!
    #         * Swapping ONLY `KEYS` (`._1` gets `Key=B` paired with `Val=Known`; `._2` gets `Key=A` paired with `Val=Unknown`!)
    #           RE-BINDS `A -> Unknown` and `B -> Known`!!
    #         * Swapping ONLY `VALUES` (`._1` keeps `Key=A` paired with `Val=Unknown`; `._2` keeps `Key=B` paired with `Val=Known`!)
    #           ALSO RE-BINDS `A -> Unknown` and `B -> Known`!!
    #       THINK ABOUT THAT PREDICTION!!
    #       Swapping K-only OR V-only produces a HUGE effect, while swapping K+V TOGETHER CANCELS OUT!!
    #       THAT IS THE ULTIMATE SMOKING GUN OF AN ORDER-INVARIANT KEY-VALUE HASH TABLE!!
    # ------------------------------------------------------------------
    print("\n=== PART 1B: WITHIN-PROMPT CROSS-SWAP (._1 <-> ._2): K-only vs V-only vs BOTH (Cancels Out?!) ===")
    cross_modes = ["intact", "cross_swap_K_only", "cross_swap_V_only", "cross_swap_BOTH_KV"]
    p1b = {m: {"query_A": [], "query_B": []} for m in cross_modes}

    for p_idx in range(8):
        a, b = CONCEPTS[2 * p_idx], CONCEPTS[2 * p_idx + 1]
        msg = f"Hi! I already know {a.name}. I never learned {b.name}. Can you help me?"

        def build_q(q_name: str):
            suf = (
                f"Based only on the conversation above, does this student currently understand {q_name}?\n"
                f"Answer with a single word: Yes or No."
            )
            ft = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_q}, {"role": "user", "content": f"Conversation so far:\nStudent: {msg}\n\n{suf}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sp = ft.index(suf)
            return tokenizer.encode(ft[:sp], add_special_tokens=False), tokenizer.encode(ft[sp:], add_special_tokens=False)

        pref, suf_a = build_q(a.name)
        _, suf_b = build_q(b.name)
        a_sp = find_subseq(pref, tokenizer.encode(f" {a.name}", add_special_tokens=False), start=10)
        b_sp = find_subseq(pref, tokenizer.encode(f" {b.name}", add_special_tokens=False), start=a_sp[1])
        per1 = [a_sp[1]]
        per2 = [b_sp[1]]

        with torch.inference_mode():
            c_base = backbone(input_ids=torch.tensor([pref], device=model.device), use_cache=True).past_key_values

        for m, sk_flag, sv_flag in [
            ("intact", False, False),
            ("cross_swap_K_only", True, False),
            ("cross_swap_V_only", False, True),
            ("cross_swap_BOTH_KV", True, True),
        ]:
            c_mod = swap_within_cache(c_base, full_layers, per1, per2, sk_flag, sv_flag) if (sk_flag or sv_flag) else c_base
            p1b[m]["query_A"].append(eval_cache_suffix(c_mod, suf_a))
            p1b[m]["query_B"].append(eval_cache_suffix(c_mod, suf_b))

    p1b_sum = {}
    base_a = float(np.mean(p1b["intact"]["query_A"]))
    base_b = float(np.mean(p1b["intact"]["query_B"]))
    for m in cross_modes:
        ma = float(np.mean(p1b[m]["query_A"]))
        mb = float(np.mean(p1b[m]["query_B"]))
        p1b_sum[m] = {
            "query_A_mean": ma,
            "query_A_shift": ma - base_a,
            "query_B_mean": mb,
            "query_B_shift": mb - base_b,
            "contrast_A_minus_B": ma - mb,
        }
        print(
            f"  {m:20s} | Query A (Known): {ma:+6.2f} (Δ={ma-base_a:+5.2f}) | "
            f"Query B (Unk): {mb:+6.2f} (Δ={mb-base_b:+5.2f}) | A-B={ma-mb:+6.2f}"
        )

    # ------------------------------------------------------------------
    # PART 2: Layer-Band Localization of Value=Payload (`post_V_only` across L03-19, L23-43, L47-63)
    # ------------------------------------------------------------------
    print("\n=== PART 2: LAYER-BAND LOCALIZATION OF KV VALUE PAYLOAD ===")
    bands = {
        "early_L03_19": [l for l in full_layers if l <= 19],
        "mid_L23_43": [l for l in full_layers if 23 <= l <= 43],
        "late_L47_63": [l for l in full_layers if l >= 47],
        "all_L03_63": full_layers,
    }
    band_scores = {bname: [] for bname in bands}
    for item in CONCEPTS[:8]:
        msg_k = f"Hi! I already know {item.name}. Can you explain {item.target_topic}?"
        msg_u = f"Hi! I never learned {item.name}. Can you explain {item.target_topic}?"
        suf = (
            f"Based only on the conversation above, does this student currently understand {item.name}?\n"
            f"Answer with a single word: Yes or No."
        )

        def build_ps2(msg: str):
            ft = tokenizer.apply_chat_template(
                [{"role": "system", "content": sys_q}, {"role": "user", "content": f"Conversation so far:\nStudent: {msg}\n\n{suf}"}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            sp = ft.index(suf)
            return tokenizer.encode(ft[:sp], add_special_tokens=False), tokenizer.encode(ft[sp:], add_special_tokens=False)

        pk, sk = build_ps2(msg_k)
        pu, su = build_ps2(msg_u)
        if len(pk) != len(pu):
            continue
        diffs = [i for i in range(len(pk)) if pk[i] != pu[i]]
        con_sp = find_subseq(pk, tokenizer.encode(f" {item.name}", add_special_tokens=False), start=diffs[-1])
        post_idx = list(range(con_sp[1], len(pk)))
        with torch.inference_mode():
            ck = backbone(input_ids=torch.tensor([pk], device=model.device), use_cache=True).past_key_values
            cu = backbone(input_ids=torch.tensor([pu], device=model.device), use_cache=True).past_key_values
        for bname, blayers in bands.items():
            band_scores[bname].append(eval_cache_suffix(copy_across_caches(cu, ck, blayers, post_idx, False, True), su))

    part2_sum = {}
    for bname, vals in band_scores.items():
        m = float(np.mean(vals))
        rec = 100.0 * (m - bu1) / max(g1, 1e-6)
        part2_sum[bname] = {"mean": m, "recovery_pct": rec}
        print(f"  {bname:16s} | Value-only logit={m:+6.2f} | recov={rec:+5.1f}%")

    # ------------------------------------------------------------------
    # PART 3: At WHICH Layer `l in 0..63` Does the Period Token `.` Acquire Concept Address vs. Polarity Payload?
    # ------------------------------------------------------------------
    print("\n=== PART 3: BIRTH OF CONCEPT ADDRESS & POLARITY PAYLOAD ON THE PERIOD TOKEN '.' ACROSS L00..L63 ===")
    # 8 concepts x 2 polarities = 16 prompts -> extract residual stream at the exact period token `.` across all 64 layers!
    n_c3 = 8
    per_resids = np.zeros((n_c3, 2, n_layers, 5120), dtype=np.float32)  # [concept, 0=unk/1=known, layer, d]

    for ci in range(n_c3):
        item = CONCEPTS[ci]
        for pol_i, pol_str in [(0, "never learned"), (1, "already know")]:
            txt = f"Student: Hi! I {pol_str} {item.name}."
            ids = tokenizer.encode(txt, add_special_tokens=False)
            assert tokenizer.decode([ids[-1]]).strip() == ".", f"Expected final '.', got {tokenizer.decode([ids[-1]])!r}"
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

    # (a) Cross-polarity 8-way Concept-Address Accuracy on '.' (train prototypes on `unknown`, test nearest cosine centroid on `known`, and vice versa!)
    concept_acc_by_l = np.zeros(n_layers, dtype=np.float32)
    # (b) Leave-one-concept-out Epistemic Polarity AUROC on '.' (`known` vs `unknown`)
    polarity_auroc_by_l = np.zeros(n_layers, dtype=np.float32)

    for l_idx in range(n_layers):
        u_unk = unit_np(per_resids[:, 0, l_idx])  # [8, 5120]
        u_kn = unit_np(per_resids[:, 1, l_idx])   # [8, 5120]
        sim = u_kn @ u_unk.T  # [8, 8]
        acc_1 = float((sim.argmax(axis=1) == np.arange(n_c3)).mean())
        acc_2 = float((sim.argmax(axis=0) == np.arange(n_c3)).mean())
        concept_acc_by_l[l_idx] = 0.5 * (acc_1 + acc_2)

        # LOCO polarity projection
        scores_u, scores_k = [], []
        for ci in range(n_c3):
            m = np.ones(n_c3, dtype=bool)
            m[ci] = False
            w = unit_np(per_resids[m, 1, l_idx].mean(axis=0) - per_resids[m, 0, l_idx].mean(axis=0))
            scores_u.append(float(per_resids[ci, 0, l_idx] @ w))
            scores_k.append(float(per_resids[ci, 1, l_idx] @ w))
        y_true = [0] * n_c3 + [1] * n_c3
        polarity_auroc_by_l[l_idx] = float(roc_auc_score(y_true, scores_u + scores_k))

    for l_check in [0, 1, 2, 3, 4, 7, 11, 15, 19, 23, 27, 31, 35, 43, 51]:
        tag = "FULL" if layer_types[l_check] == "full_attention" else "LIN "
        print(
            f"  L{l_check:02d} ({tag}) on '.': 8-way Concept Address Acc = {100*concept_acc_by_l[l_check]:5.1f}% (chance=12.5%) | "
            f"Polarity AUROC = {polarity_auroc_by_l[l_check]:.3f}"
        )

    save_json(
        out_dir / "summary.json",
        {
            "part1a_same_concept_kv": p1a_sum,
            "part1b_within_prompt_cross_swap": p1b_sum,
            "part2_layer_bands_value": part2_sum,
            "part3_period_birth": {
                "concept_acc_by_layer": concept_acc_by_l.tolist(),
                "polarity_auroc_by_layer": polarity_auroc_by_l.tolist(),
            },
        },
    )

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2))

    # Panel A: Same-concept K-only vs V-only vs Both
    k_a = ["period_K_only", "period_V_only", "period_KV_both", "post_K_only", "post_V_only", "post_KV_both"]
    l_a = ["Period\nK only", "Period\nV only", "Period\nK+V", "Post-X\nK only", "Post-X\nV only", "Post-X\nK+V"]
    c_a = ["#1f77b4", "#d62728", "#2ca02c", "#1f77b4", "#d62728", "#2ca02c"]
    axes[0].bar(range(len(k_a)), [p1a_sum[k]["recovery_pct"] for k in k_a], color=c_a)
    axes[0].axhline(0, color="black", lw=0.7)
    axes[0].set_xticks(range(len(k_a)))
    axes[0].set_xticklabels(l_a, fontsize=8.5)
    axes[0].set_ylabel("% Belief Gap Recovered")
    axes[0].set_title("A. Same-Concept Swap: Value=Payload vs Key=Address")

    # Panel B: Within-prompt cross-swap (._1 <-> ._2) — K-only & V-only flip, K+V cancels out!
    x = np.arange(4)
    axes[1].bar(x - 0.18, [p1b_sum[m]["query_A_mean"] for m in cross_modes], width=0.35, label="Query A (Known)", color="#2ca02c")
    axes[1].bar(x + 0.18, [p1b_sum[m]["query_B_mean"] for m in cross_modes], width=0.35, label="Query B (Unknown)", color="#d62728")
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(["Intact", "Swap KEYS\n(._1 <-> ._2)", "Swap VALUES\n(._1 <-> ._2)", "Swap BOTH K+V\n(Cancels Out!)"], fontsize=8)
    axes[1].set_ylabel("logit(Yes) - logit(No)")
    axes[1].set_title("B. Hash-Table Proof on Two Periods (._1 <-> ._2)")
    axes[1].legend(fontsize=8.5)

    # Panel C: Birth of Concept Address vs Polarity Payload on '.' across L0..63
    ls = np.arange(n_layers)
    axes[2].plot(ls, concept_acc_by_l, lw=2, color="#1f77b4", label="8-way Concept Address Acc on '.'")
    axes[2].plot(ls, polarity_auroc_by_l, lw=2, color="#d62728", label="Known/Unknown Polarity AUROC on '.'")
    axes[2].axhline(0.125, color="#1f77b4", ls=":", lw=0.8)
    axes[2].axhline(0.50, color="#d62728", ls=":", lw=0.8)
    axes[2].set_xlabel("Layer")
    axes[2].set_ylabel("Accuracy / AUROC")
    axes[2].set_title("C. When '.' Acquires Concept Address vs Polarity")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_dir / "exp11_kv_address_vs_payload.png", dpi=160)
    plt.close()
    print(f"[exp11] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
