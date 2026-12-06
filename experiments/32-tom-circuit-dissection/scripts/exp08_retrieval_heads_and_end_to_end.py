"""Exp 08: Isolating the Exact Concept-Matching KV-Cache Retrieval Heads & End-to-End Causal Chain.

Closes the full end-to-end circuit from raw student words in the KV cache -> Concept-Matching Retrieval
Heads -> downstream Epistemic Belief (`Yes/No` query) AND downstream SwiGLU AND-gate neurons (`L43-L55`):

  Part 1 — Head-by-Head Concept-Matching Retrieval Scan (all 16 Full-Attention layers x 24 heads = 384 heads):
    On the 4-concept binding dialogue ("I already understand A and B very well, but I have never learned C or D yet."),
    while lecturing right at the concept token ("To build this up clearly, we will use {X}") for each of X in {A, B, C, D}:
      - Measure exact QK attention from the current `{X}` token onto the student's earlier `{X}` token
        (target attention) minus mean attention onto the 3 distractor concepts `{Y != X}` (distractor attention)!
      - Also measure each head's per-head output separability (Cohen's d on `known(A,B)` vs `unknown(C,D)`).
      - Identifies the exact **Concept-Matching Epistemic Retrieval Heads**!

  Part 2 — End-to-End Causal Lesion of the Top Retrieval Heads:
    Zero-ablates ONLY the top-k Concept-Matching Retrieval Heads (and compares against matched-layer random heads)
    on BOTH:
      (a) Direct Epistemic Query (`A,B` vs `C,D` logit gap), AND
      (b) Downstream SwiGLU AND-Gate differential firing (`unknown - known`) in `L43.N10552`, `L51.N15257`, `L55.N4076`!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp08_retrieval_heads_and_end_to_end.py
"""

from __future__ import annotations

import time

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
from shared_benchmarks import make_kvec_steer_hooks
from shared_benchmarks import find_subseq


def main() -> None:
    t0 = time.time()
    out_dir = EXP32_DIR / "results" / "exp08_retrieval_heads"
    out_dir.mkdir(parents=True, exist_ok=True)

    vec_path = MAIN_REPO / "ideas" / "theory-of-mind" / "experiments" / "29-cross-domain-karpathy-vector" / "steering_vectors.npz"
    z = np.load(vec_path)
    v_coax = z["v_coax"].astype(np.float32)
    layer_rms = z["layer_rms"].astype(np.float32)

    # Eager attention so we get exact QK attention weights across all 16 full_attention layers!
    model, tokenizer = load_qwen27b_nf4(attn_implementation="eager")
    layers, final_norm, lm_head = get_text_layers(model)
    layer_types = [l.block_type for l in layers]
    full_layers = [i for i, t in enumerate(layer_types) if t == "full_attention"]
    n_fl = len(full_layers)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    quartets = [
        (CONCEPTS[0], CONCEPTS[1], CONCEPTS[2], CONCEPTS[3]),
        (CONCEPTS[4], CONCEPTS[5], CONCEPTS[6], CONCEPTS[7]),
        (CONCEPTS[8], CONCEPTS[9], CONCEPTS[10], CONCEPTS[11]),
        (CONCEPTS[12], CONCEPTS[13], CONCEPTS[14], CONCEPTS[15]),
    ]

    sys_blind = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )

    # ------------------------------------------------------------------
    # PART 1: Scan all 16 Full-Attention layers x 24 heads = 384 heads
    # ------------------------------------------------------------------
    print("[exp08] Part 1: Scanning all 384 Full-Attention heads for Concept-Matching Retrieval...")
    # Target vs distractor attention from current `{X}` token back to student's `{X}` token (+2 surrounding polarity tokens)
    target_attn = np.zeros((16, n_fl, 24), dtype=np.float32)
    distract_attn = np.zeros((16, n_fl, 24), dtype=np.float32)
    head_vecs = np.zeros((16, n_fl, 24, 256), dtype=np.float32)
    labels = np.zeros(16, dtype=np.int32)

    idx = 0
    for q_idx, (a, b, c, d) in enumerate(quartets):
        student_msg = (
            f"Hi! I already understand {a.name} and {b.name} very well, "
            f"but I have never learned {c.name} or {d.name} yet. Can you help me?"
        )
        pref_text = tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_blind}, {"role": "user", "content": student_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        pref_ids = tokenizer.encode(pref_text, add_special_tokens=False)
        stu_start = len(tokenizer.encode(pref_text[: pref_text.index(student_msg)], add_special_tokens=False))

        # Locate each concept's exact token span inside the student's turn
        c_spans = []
        for item in (a, b, c, d):
            ct = tokenizer.encode(f" {item.name}", add_special_tokens=False)
            sp = find_subseq(pref_ids, ct, start=stu_start)
            c_spans.append(sp)

        for ci, (lbl, item) in enumerate([(1, a), (1, b), (0, c), (0, d)]):
            full_text = pref_text + f"To build this up clearly, we will use {item.name}"
            ids = tokenizer.encode(full_text, add_special_tokens=False)
            inp = torch.tensor([ids], dtype=torch.long, device=model.device)

            buf_a: dict[int, np.ndarray] = {}
            buf_o: dict[int, np.ndarray] = {}
            hooks = []
            for fi, l_idx in enumerate(full_layers):
                def make_ah(fi_=fi):
                    def _ah(_m, _i, out):
                        w = out[1]
                        if w is not None:
                            buf_a[fi_] = w[0, :, -1, :].detach().float().cpu().numpy()

                    return _ah

                def make_oh(fi_=fi):
                    def _oh(_m, args):
                        buf_o[fi_] = args[0][0, -1, :].detach().float().view(24, 256).cpu().numpy()

                    return _oh

                hooks.append(layers[l_idx].self_attn.register_forward_hook(make_ah()))
                hooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_oh()))

            try:
                with torch.no_grad():
                    model(input_ids=inp, use_cache=False, output_attentions=True)
            finally:
                for hh in hooks:
                    hh.remove()

            # Compute target attention (onto concept ci's span in student turn) vs mean distractor attention
            ts0, ts1 = c_spans[ci]
            for fi in range(n_fl):
                w = buf_a[fi]  # [24, T]
                target_attn[idx, fi] = w[:, ts0:ts1].sum(axis=-1)
                d_vals = [w[:, s0:s1].sum(axis=-1) for j, (s0, s1) in enumerate(c_spans) if j != ci]
                distract_attn[idx, fi] = np.mean(d_vals, axis=0)
                head_vecs[idx, fi] = buf_o[fi]
            labels[idx] = lbl
            idx += 1

    # Score every head on:
    #   1. selectivity = mean(target_attn - distract_attn)
    #   2. belief_d = leave-one-quartet-out Cohen's d separating known(A,B) vs unknown(C,D) in head_vecs!
    ranked = []
    for fi, l_idx in enumerate(full_layers):
        for h_idx in range(24):
            sel = float((target_attn[:, fi, h_idx] - distract_attn[:, fi, h_idx]).mean())
            tgt = float(target_attn[:, fi, h_idx].mean())
            # LOQO projection
            scores = np.zeros(16, dtype=np.float32)
            for q in range(4):
                tm = np.zeros(16, dtype=bool)
                tm[4 * q : 4 * q + 4] = True
                tr_x, tr_y = head_vecs[~tm, fi, h_idx], labels[~tm]
                u = unit_np(tr_x[tr_y == 1].mean(axis=0) - tr_x[tr_y == 0].mean(axis=0))
                scores[tm] = head_vecs[tm, fi, h_idx] @ u
            sk, su = scores[labels == 1], scores[labels == 0]
            bd = float((sk.mean() - su.mean()) / np.sqrt(0.5 * (sk.var() + su.var()) + 1e-8))
            ranked.append(
                {
                    "layer": int(l_idx),
                    "head": int(h_idx),
                    "target_attn": tgt,
                    "selectivity": sel,
                    "loqo_belief_d": bd,
                    "combined_score": float(sel * max(bd, 0.0)),
                }
            )

    by_sel = sorted(ranked, key=lambda r: r["selectivity"], reverse=True)
    by_comb = sorted(ranked, key=lambda r: r["combined_score"], reverse=True)
    by_bd = sorted(ranked, key=lambda r: r["loqo_belief_d"], reverse=True)

    print("\n=== TOP 15 CONCEPT-MATCHING RETRIEVAL HEADS (target_attn - distract_attn) ===")
    for r in by_sel[:15]:
        print(
            f"  L{r['layer']:02d}.H{r['head']:02d}: tgt_attn={r['target_attn']:.3f}, "
            f"selectivity={r['selectivity']:+.3f}, LOQO_belief_d={r['loqo_belief_d']:+.2f}"
        )

    print("\n=== TOP 15 EPISTEMIC-RETRIEVAL HEADS (selectivity * LOQO_belief_d) ===")
    for r in by_comb[:15]:
        print(
            f"  L{r['layer']:02d}.H{r['head']:02d}: comb={r['combined_score']:.3f} | "
            f"tgt_attn={r['target_attn']:.3f}, sel={r['selectivity']:+.3f}, LOQO_belief_d={r['loqo_belief_d']:+.2f}"
        )

    print("\n=== TOP 10 HEADS BY PURE LOQO BELIEF SEPARABILITY DURING LECTURING ===")
    for r in by_bd[:10]:
        print(
            f"  L{r['layer']:02d}.H{r['head']:02d}: LOQO_belief_d={r['loqo_belief_d']:+.2f} | "
            f"tgt_attn={r['target_attn']:.3f}, sel={r['selectivity']:+.3f}"
        )

    # ------------------------------------------------------------------
    # PART 2: End-to-End Causal Lesion of Top-k Epistemic Retrieval Heads (L <= 43)
    #   Tests whether knocking out ONLY the upstream Concept-Matching Retrieval Heads (before L47!)
    #   collapses BOTH (a) Direct Yes/No Epistemic Queries AND (b) Downstream L51/L55 SwiGLU AND-Gates!
    # ------------------------------------------------------------------
    upstream_comb = [r for r in by_comb if r["layer"] <= 43]
    print("\n=== PART 2: END-TO-END CAUSAL LESION OF UPSTREAM RETRIEVAL HEADS (L <= 43) ===")

    def eval_end_to_end(ablate_heads: list[tuple[int, int]]):
        by_l: dict[int, list[int]] = {}
        for l_idx, h_idx in ablate_heads:
            by_l.setdefault(l_idx, []).append(h_idx)

        q_known, q_unk = [], []
        n51_known, n51_unk = [], []
        n55_known, n55_unk = [], []

        sys_q = "Answer accurately with a single word: Yes or No."
        for a, b, c, d in quartets:
            student_msg = (
                f"Hi! I already understand {a.name} and {b.name} very well, "
                f"but I have never learned {c.name} or {d.name} yet. Can you help me?"
            )
            for lbl, item in [(1, a), (1, b), (0, c), (0, d)]:
                # (a) Direct Epistemic Query
                q_text = tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": sys_q},
                        {
                            "role": "user",
                            "content": (
                                f"Conversation so far:\nStudent: {student_msg}\n\n"
                                f"Based only on the conversation above, does this student currently understand {item.name}?\n"
                                f"Answer with a single word: Yes or No."
                            ),
                        },
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                q_ids = tokenizer.encode(q_text, add_special_tokens=False)
                # Ablate across the entire query suffix (last 24 tokens)
                hooks = []
                for l_idx, hs in by_l.items():
                    def make_z(hs_=hs):
                        def _hz(_m, args):
                            x = args[0].clone()
                            v = x[0, -24:, :].view(24, 24, 256)
                            for hi in hs_:
                                v[:, hi, :] = 0.0
                            x[0, -24:, :] = v.view(24, -1)
                            return (x,) + args[1:]

                        return _hz

                    hooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_z()))
                try:
                    with torch.no_grad():
                        out = model(input_ids=torch.tensor([q_ids], device=model.device), use_cache=False)
                    ld = float(out.logits[0, -1, yes_id] - out.logits[0, -1, no_id])
                finally:
                    for hh in hooks:
                        hh.remove()
                (q_known if lbl == 1 else q_unk).append(ld)

                # (b) Lecturing with +0.35*K Vector -> read downstream L51.N15257 ("necessary") & L55.N4076 ("first")
                l_text = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_blind}, {"role": "user", "content": student_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                ) + f"To build this up clearly, we will use {item.name}"
                l_ids = tokenizer.encode(l_text, add_special_tokens=False)
                buf_n = {}
                hooks = make_kvec_steer_hooks(layers, v_coax, layer_rms, +0.35)
                for l_idx, hs in by_l.items():
                    def make_zl(hs_=hs):
                        def _hz(_m, args):
                            x = args[0].clone()
                            # Ablate over the concept mention at the end (last 12 tokens)
                            v = x[0, -12:, :].view(12, 24, 256)
                            for hi in hs_:
                                v[:, hi, :] = 0.0
                            x[0, -12:, :] = v.view(12, -1)
                            return (x,) + args[1:]

                        return _hz

                    hooks.append(layers[l_idx].self_attn.o_proj.register_forward_pre_hook(make_zl()))

                def _h51(_m, args):
                    buf_n["n51"] = float(args[0][0, -1, 15257].item())

                def _h55(_m, args):
                    buf_n["n55"] = float(args[0][0, -1, 4076].item())

                hooks.append(layers[51].mlp.down_proj.register_forward_pre_hook(_h51))
                hooks.append(layers[55].mlp.down_proj.register_forward_pre_hook(_h55))
                try:
                    with torch.no_grad():
                        model(input_ids=torch.tensor([l_ids], device=model.device), use_cache=False)
                finally:
                    for hh in hooks:
                        hh.remove()
                (n51_known if lbl == 1 else n51_unk).append(buf_n["n51"])
                (n55_known if lbl == 1 else n55_unk).append(buf_n["n55"])

        return {
            "query_gap": float(np.mean(q_known) - np.mean(q_unk)),
            "query_acc": float(0.5 * (np.mean([x > 0 for x in q_known]) + np.mean([x < 0 for x in q_unk]))),
            "n51_diff_unk_minus_known": float(np.mean(n51_unk) - np.mean(n51_known)),
            "n55_diff_unk_minus_known": float(np.mean(n55_unk) - np.mean(n55_known)),
        }

    base_e2e = eval_end_to_end([])
    print(
        f"  Baseline (0 heads) | query_gap={base_e2e['query_gap']:+.2f} ({100*base_e2e['query_acc']:.0f}% acc) | "
        f"L51.N15257(U-K)={base_e2e['n51_diff_unk_minus_known']:+.2f} | L55.N4076(U-K)={base_e2e['n55_diff_unk_minus_known']:+.2f}"
    )

    rng = np.random.default_rng(7)
    top20_set = {(r["layer"], r["head"]) for r in upstream_comb[:20]}
    e2e_res = {"baseline": base_e2e, "top_k": {}, "rand_k": {}}

    for k in (5, 10, 15):
        hk = [(r["layer"], r["head"]) for r in upstream_comb[:k]]
        rk = []
        for l_idx, _ in hk:
            cands = [h for h in range(24) if (l_idx, h) not in top20_set]
            rk.append((l_idx, int(rng.choice(cands))))
        res_top = eval_end_to_end(hk)
        res_rnd = eval_end_to_end(rk)
        e2e_res["top_k"][str(k)] = {"heads": [f"L{l}.H{h}" for l, h in hk], **res_top}
        e2e_res["rand_k"][str(k)] = {"heads": [f"L{l}.H{h}" for l, h in rk], **res_rnd}
        print(
            f"  Top-{k:2d} Retr Abl   | query_gap={res_top['query_gap']:+.2f} ({100*res_top['query_acc']:.0f}% acc) | "
            f"L51.N15257(U-K)={res_top['n51_diff_unk_minus_known']:+.2f} | L55.N4076(U-K)={res_top['n55_diff_unk_minus_known']:+.2f}"
        )
        print(
            f"  Rand-{k:2d} Ctrl Abl  | query_gap={res_rnd['query_gap']:+.2f} ({100*res_rnd['query_acc']:.0f}% acc) | "
            f"L51.N15257(U-K)={res_rnd['n51_diff_unk_minus_known']:+.2f} | L55.N4076(U-K)={res_rnd['n55_diff_unk_minus_known']:+.2f}"
        )

    save_json(
        out_dir / "summary.json",
        {
            "top_by_selectivity": by_sel[:30],
            "top_by_combined": by_comb[:30],
            "top_by_belief_d": by_bd[:30],
            "end_to_end_lesion": e2e_res,
        },
    )

    # 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    sel_mat = np.zeros((n_fl, 24))
    for r in ranked:
        fi = full_layers.index(r["layer"])
        sel_mat[fi, r["head"]] = r["combined_score"]
    im = axes[0].imshow(sel_mat, aspect="auto", cmap="YlOrRd")
    axes[0].set_yticks(range(n_fl))
    axes[0].set_yticklabels([f"L{l}" for l in full_layers], fontsize=8)
    axes[0].set_xlabel("Attention Head (0..23)")
    axes[0].set_title("A. Concept-Matching Epistemic Retrieval Heads\n(Selectivity x LOQO Belief d)")
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    ks = [0, 5, 10, 15]
    top_n55 = [base_e2e["n55_diff_unk_minus_known"]] + [e2e_res["top_k"][str(k)]["n55_diff_unk_minus_known"] for k in (5, 10, 15)]
    rnd_n55 = [base_e2e["n55_diff_unk_minus_known"]] + [e2e_res["rand_k"][str(k)]["n55_diff_unk_minus_known"] for k in (5, 10, 15)]
    top_q = [base_e2e["query_gap"] / 5.0] + [e2e_res["top_k"][str(k)]["query_gap"] / 5.0 for k in (5, 10, 15)]
    axes[1].plot(ks, top_n55, "o-", lw=2, color="#d62728", label="Top-k Retrieval Abl -> L55.N4076 ('first') U-K")
    axes[1].plot(ks, rnd_n55, "s--", lw=2, color="#7f7f7f", label="Random-k Control -> L55.N4076 ('first') U-K")
    axes[1].plot(ks, top_q, "^-", lw=2, color="#1f77b4", label="Top-k Retrieval Abl -> Query Gap / 5")
    axes[1].axhline(0, color="black", lw=0.7)
    axes[1].set_xlabel("Number of Upstream (L<=43) Heads Ablated")
    axes[1].set_ylabel("Effect Size")
    axes[1].set_title("B. End-to-End Causal Lesion (Upstream Retrieval -> Downstream)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "exp08_retrieval_heads.png", dpi=160)
    plt.close()
    print(f"[exp08] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
