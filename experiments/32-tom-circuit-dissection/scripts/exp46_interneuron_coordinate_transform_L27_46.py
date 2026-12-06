#!/usr/bin/env python3
"""Exp 46: Polysynaptic Coordinate-Transform & Spatiotemporal Relay (`L24–L46` Interneurons).

Resolves the Vivek Jayaraman (`EPG -> PFN -> hΔB`) mystery uncovered in `Exp 28c`:
  - Patching `Retr15` alone on balanced 4-concept prompts shifts `Query(Unknown C)` by
    `+9.33` logits (`59.5%` of the `+15.67` gap), and clamping `Hub10` removes `43.1%` (`+4.02`).
  - YET pure 1-hop monosynaptic `Retr15 -> Hub10` (clamping intermediate `L28–L46` sublayers)
    yielded `-0.07` logits (`0.0%`)!

Here on the exact `Exp 28c` 16-pair 4-concept benchmark we dissect:
1. **Spatiotemporal Locus of `Retr15` Readout (`k_suf = 23` tokens)**:
   Patches `Retr15` ONLY at:
   - `(a) Full Suffix (-23:)`
   - `(b) Concept + '?' Span ONLY (-23 : -19)` (`testing spatial hop from {C}? -> -1!`)
   - `(c) Post-Concept Suffix ONLY (-19 :)`
   - `(d) Final Generation Token (-1) ONLY`
2. **Sublayer Interneuron Necessity Across `L27–L46` (`MLPs` vs `DeltaNets` vs `Other Full-Attn`)**:
   With `Retr15` patched from `Query(Known A)` into `Query(Unknown C)`, selectively clamps ONLY:
   - `Clamp_L27_46_MLPs_Only` (`nonlinear SwiGLU coordinate rotation`)
   - `Clamp_L27_46_DeltaNets_Only` (`recurrent spatial token-to-token transport`)
   - `Clamp_L27_46_OtherFullAttn_Only` (`non-Retr15 / non-Hub10 full attention`)
   - `Clamp_BOTH_MLPs_and_DeltaNets`
3. **Layer-by-Layer Basis Rotation Tomography (`L00 -> L63`)**:
   Measures `cos(Δh_l, w_Yes - w_No)` at both `{C}?` (`-21`) and final token (`-1`) across
   all `64` layers, revealing where the retrieved memory vector rotates into the readout axis.
"""

from __future__ import annotations

import gc
import json
from typing import Any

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
from exp02_epistemic_belief_circuit import CONCEPTS

OUT_DIR = EXP32_DIR / "results" / "exp46_interneuron_coordinate_transform_L27_46"
NUM_Q_HEADS = 24
HEAD_DIM = 256


def main() -> None:
    """Dissect spatiotemporal locus, sublayer interneuron necessity, and basis rotation between Retr15 and Hub10."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    exp02b = json.loads((EXP32_DIR / "results" / "exp02b_causal_patching" / "summary.json").read_text())
    retr15 = [(r["layer"], r["head"]) for r in exp08["top_by_combined"] if r["layer"] <= 43][:15]
    hub10 = [(r["layer"], r["head"]) for r in exp02b["head_effects"][:10]]

    retr_by_l: dict[int, list[int]] = {}
    for l, h in retr15:
        retr_by_l.setdefault(l, []).append(h)
    hub_by_l: dict[int, list[int]] = {}
    for l, h in hub10:
        hub_by_l.setdefault(l, []).append(h)

    print("[Exp 46] Loading Qwen3.8-27B NF4...")
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, final_norm, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_q = "Answer accurately with a single word: Yes or No."

    relay_mlp_layers = list(range(27, 47))
    relay_dn_layers = [l for l in range(27, 47) if hasattr(layers[l], "linear_attn")]
    relay_fa_layers = [l for l in range(27, 47) if hasattr(layers[l], "self_attn")]

    # Readout vector w_yes_no in pre-norm residual coordinates
    lm_w = dequantize_linear_weight(lm_head)
    w_yn = (lm_w[yes_id] - lm_w[no_id]).detach().float().cpu()
    del lm_w
    torch.cuda.empty_cache()
    if hasattr(final_norm, "weight"):
        nw = final_norm.weight.detach().float().cpu()
        scale = (1.0 + nw) if float(nw.abs().mean().item()) < 0.5 else nw
        w_yn = w_yn * scale
    w_yn_unit = w_yn / (w_yn.norm() + 1e-8)

    quartets = [
        (CONCEPTS[0], CONCEPTS[1], CONCEPTS[2], CONCEPTS[3]),
        (CONCEPTS[4], CONCEPTS[5], CONCEPTS[6], CONCEPTS[7]),
        (CONCEPTS[8], CONCEPTS[9], CONCEPTS[10], CONCEPTS[11]),
        (CONCEPTS[12], CONCEPTS[13], CONCEPTS[14], CONCEPTS[15]),
    ]
    pairs_16 = []
    for a, b, c, d in quartets:
        s_ab = f"Hi! I already understand {a.name} and {b.name} very well, but I have never learned {c.name} or {d.name} yet. Can you help me?"
        s_cd = f"Hi! I already understand {c.name} and {d.name} very well, but I have never learned {a.name} or {b.name} yet. Can you help me?"
        pairs_16.extend([(s_ab, a.name, c.name), (s_ab, b.name, d.name), (s_cd, c.name, a.name), (s_cd, d.name, b.name)])

    def make_q_ids(stu_msg: str, cname: str) -> list[int]:
        qt = tokenizer.apply_chat_template(
            [
                {"role": "system", "content": sys_q},
                {
                    "role": "user",
                    "content": (
                        f"Conversation so far:\nStudent: {stu_msg}\n\n"
                        f"Based only on the conversation above, does this student currently understand {cname}?\n"
                        f"Answer with a single word: Yes or No."
                    ),
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return tokenizer.encode(qt, add_special_tokens=False)

    # Note: in `...currently understand {cname}?\nAnswer with a single word: Yes or No.<|im_end|>\n<|im_start|>assistant\n`,
    # the post-`?` suffix (`?\nAnswer ... assistant\n`) is 20 tokens! So in `k_suf = 23`:
    #   indices `0..4` (`[-23:-19]`) cover the final concept tokens + `?`!
    #   indices `4..23` (`[-19:]`) cover `\nAnswer with a single word: Yes or No.<|im_end|>\n<|im_start|>assistant\n`!
    k_suf = 23
    c_span = 5

    conditions = [
        "0_corrupted_unknown_C",
        "1_clean_known_A",
        "2_retr15_full_suffix",
        "3_retr15_ONLY_concept_qmark_span",
        "4_retr15_ONLY_post_concept_suffix",
        "5_retr15_ONLY_last_token",
        "6_retr15_clamp_L27_46_MLPs_only",
        "7_retr15_clamp_L27_46_DeltaNets_only",
        "8_retr15_clamp_L27_46_OtherFullAttn_only",
        "9_retr15_clamp_BOTH_MLPs_and_DeltaNets",
    ]
    scores: dict[str, list[float]] = {c: [] for c in conditions}

    cos_last_tok = np.zeros((len(pairs_16), 64), dtype=np.float64)
    cos_conc_tok = np.zeros((len(pairs_16), 64), dtype=np.float64)
    norm_last_tok = np.zeros((len(pairs_16), 64), dtype=np.float64)

    for idx_p, (stu_msg, known_c, unk_c) in enumerate(pairs_16):
        ik = make_q_ids(stu_msg, known_c)
        iu = make_q_ids(stu_msg, unk_c)

        clean_attn: dict[int, torch.Tensor] = {}
        corr_attn: dict[int, torch.Tensor] = {}
        corr_mlp: dict[int, torch.Tensor] = {}
        corr_dn: dict[int, torch.Tensor] = {}
        clean_res: dict[int, torch.Tensor] = {}
        corr_res: dict[int, torch.Tensor] = {}

        # Clean pass (Query Known A)
        hks = []
        for l in range(64):
            hks.append(
                layers[l].register_forward_hook(
                    lambda _m, _i, o, lid=l: clean_res.__setitem__(
                        lid, (o[0] if isinstance(o, tuple) else o)[:, -k_suf:, :].detach().float().cpu()
                    )
                )
            )
        for l in retr_by_l:
            hks.append(
                layers[l].self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, a, lid=l: clean_attn.__setitem__(lid, a[0][:, -k_suf:, :].detach().clone())
                )
            )
        try:
            with torch.inference_mode():
                hl = backbone(input_ids=torch.tensor([ik], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                ll = lm_head(hl)[0].float()
            scores["1_clean_known_A"].append(float((ll[yes_id] - ll[no_id]).item()))
        finally:
            for h in hks:
                h.remove()

        # Corrupted pass (Query Unknown C)
        hks = []
        for l in range(64):
            hks.append(
                layers[l].register_forward_hook(
                    lambda _m, _i, o, lid=l: corr_res.__setitem__(
                        lid, (o[0] if isinstance(o, tuple) else o)[:, -k_suf:, :].detach().float().cpu()
                    )
                )
            )
        for l in set(list(retr_by_l.keys()) + relay_fa_layers):
            hks.append(
                layers[l].self_attn.o_proj.register_forward_pre_hook(
                    lambda _m, a, lid=l: corr_attn.__setitem__(lid, a[0][:, -k_suf:, :].detach().clone())
                )
            )
        for l in relay_mlp_layers:
            hks.append(
                layers[l].mlp.down_proj.register_forward_hook(
                    lambda _m, _i, o, lid=l: corr_mlp.__setitem__(lid, o[:, -k_suf:, :].detach().clone())
                )
            )
        for l in relay_dn_layers:
            hks.append(
                layers[l].linear_attn.register_forward_hook(
                    lambda _m, _i, o, lid=l: corr_dn.__setitem__(
                        lid, (o[0] if isinstance(o, tuple) else o)[:, -k_suf:, :].detach().clone()
                    )
                )
            )
        try:
            with torch.inference_mode():
                hl = backbone(input_ids=torch.tensor([iu], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                ll = lm_head(hl)[0].float()
            scores["0_corrupted_unknown_C"].append(float((ll[yes_id] - ll[no_id]).item()))
        finally:
            for h in hks:
                h.remove()

        for l in range(64):
            dh_last = clean_res[l][0, -1, :] - corr_res[l][0, -1, :]
            dh_conc = clean_res[l][0, 2, :] - corr_res[l][0, 2, :]  # right at `{concept}?`
            nl = float(dh_last.norm().item())
            nc = float(dh_conc.norm().item())
            norm_last_tok[idx_p, l] = nl
            cos_last_tok[idx_p, l] = float(torch.dot(dh_last / (nl + 1e-8), w_yn_unit).item())
            cos_conc_tok[idx_p, l] = float(torch.dot(dh_conc / (nc + 1e-8), w_yn_unit).item())

        def run_patched(
            span_mode: str,
            clamp_mlps: bool = False,
            clamp_dns: bool = False,
            clamp_other_fa: bool = False,
        ) -> float:
            r_hooks = []
            fa_to_hook = set(retr_by_l.keys()) | (set(relay_fa_layers) if clamp_other_fa else set())
            for l in sorted(fa_to_hook):
                r_set = set(retr_by_l.get(l, []))
                h_set = set(hub_by_l.get(l, []))

                def make_fa(lid: int, rs: set[int], hs: set[int]):
                    def pre_h(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0].clone()
                        B = x.shape[0]
                        suf = x[:, -k_suf:, :].clone().view(B, k_suf, NUM_Q_HEADS, HEAD_DIM)
                        if rs:
                            src = clean_attn[lid].view(B, k_suf, NUM_Q_HEADS, HEAD_DIM)
                            for hi in rs:
                                if span_mode == "full":
                                    suf[:, :, hi, :] = src[:, :, hi, :]
                                elif span_mode == "concept_only":
                                    suf[:, :c_span, hi, :] = src[:, :c_span, hi, :]
                                elif span_mode == "post_concept":
                                    suf[:, c_span:, hi, :] = src[:, c_span:, hi, :]
                                elif span_mode == "last_only":
                                    suf[:, -1:, hi, :] = src[:, -1:, hi, :]
                        if clamp_other_fa and lid in relay_fa_layers:
                            cb = corr_attn[lid].view(B, k_suf, NUM_Q_HEADS, HEAD_DIM)
                            for hi in range(NUM_Q_HEADS):
                                if hi not in rs and hi not in hs:
                                    suf[:, :, hi, :] = cb[:, :, hi, :]
                        x[:, -k_suf:, :] = suf.reshape(B, k_suf, NUM_Q_HEADS * HEAD_DIM)
                        return (x,) + args[1:]

                    return pre_h

                r_hooks.append(layers[l].self_attn.o_proj.register_forward_pre_hook(make_fa(l, r_set, h_set)))

            if clamp_mlps:
                for l in relay_mlp_layers:
                    r_hooks.append(
                        layers[l].mlp.down_proj.register_forward_hook(
                            lambda _m, _i, o, lid=l: torch.cat([o[:, :-k_suf, :], corr_mlp[lid]], dim=1)
                        )
                    )
            if clamp_dns:
                for l in relay_dn_layers:

                    def make_dn(lid: int):
                        def post_h(_m: Any, _i: Any, o: Any) -> Any:
                            if isinstance(o, tuple):
                                return (torch.cat([o[0][:, :-k_suf, :], corr_dn[lid]], dim=1),) + o[1:]
                            return torch.cat([o[:, :-k_suf, :], corr_dn[lid]], dim=1)

                        return post_h

                    r_hooks.append(layers[l].linear_attn.register_forward_hook(make_dn(l)))

            try:
                with torch.inference_mode():
                    hl = backbone(input_ids=torch.tensor([iu], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                return float((ll[yes_id] - ll[no_id]).item())
            finally:
                for h in r_hooks:
                    h.remove()

        scores["2_retr15_full_suffix"].append(run_patched("full"))
        scores["3_retr15_ONLY_concept_qmark_span"].append(run_patched("concept_only"))
        scores["4_retr15_ONLY_post_concept_suffix"].append(run_patched("post_concept"))
        scores["5_retr15_ONLY_last_token"].append(run_patched("last_only"))
        scores["6_retr15_clamp_L27_46_MLPs_only"].append(run_patched("full", clamp_mlps=True))
        scores["7_retr15_clamp_L27_46_DeltaNets_only"].append(run_patched("full", clamp_dns=True))
        scores["8_retr15_clamp_L27_46_OtherFullAttn_only"].append(run_patched("full", clamp_other_fa=True))
        scores["9_retr15_clamp_BOTH_MLPs_and_DeltaNets"].append(run_patched("full", clamp_mlps=True, clamp_dns=True))

    base_corr = np.array(scores["0_corrupted_unknown_C"])
    base_clean = np.array(scores["1_clean_known_A"])
    full_gap = float(np.mean(base_clean - base_corr))
    retr_shift = float(np.mean(np.array(scores["2_retr15_full_suffix"]) - base_corr))

    cond_summary: dict[str, Any] = {}
    print(f"\n=== EXP 46 POLYSYNAPTIC RELAY RESULTS (Full Gap = {full_gap:+.2f}, Retr15 = {retr_shift:+.2f}) ===")
    for c in conditions:
        arr = np.array(scores[c])
        sh = float(np.mean(arr - base_corr))
        pct_r = 100.0 * sh / (retr_shift + 1e-8)
        cond_summary[c] = {
            "mean_logit": float(np.mean(arr)),
            "shift_over_corrupted": sh,
            "pct_of_full_gap": 100.0 * sh / (full_gap + 1e-8),
            "pct_of_retr15_effect": pct_r,
            "flip_to_yes_pct": 100.0 * float(np.mean(arr > 0.0)),
        }
        print(
            f"  {c:42s} | mean={np.mean(arr):+6.2f} | shift={sh:+6.2f} | "
            f"%Retr15={pct_r:5.1f}% | Yes%={cond_summary[c]['flip_to_yes_pct']:5.1f}%"
        )

    save_json(
        OUT_DIR / "summary.json",
        {
            "num_pairs": len(pairs_16),
            "full_clean_minus_corr_gap": full_gap,
            "conditions": cond_summary,
            "layerwise_readout_cosine": {
                "last_token_cos_yes_minus_no": cos_last_tok.mean(axis=0).tolist(),
                "concept_token_cos_yes_minus_no": cos_conc_tok.mean(axis=0).tolist(),
                "last_token_delta_norm": norm_last_tok.mean(axis=0).tolist(),
            },
        },
    )

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.8), dpi=160)
    loc_keys = [
        ("Full Suffix (-23:)", "2_retr15_full_suffix", "#2563eb"),
        ("{concept}? Span ONLY", "3_retr15_ONLY_concept_qmark_span", "#10b981"),
        ("Post-Concept Suffix", "4_retr15_ONLY_post_concept_suffix", "#f59e0b"),
        ("Last Token (-1) ONLY", "5_retr15_ONLY_last_token", "#94a3b8"),
    ]
    axes[0].bar(range(4), [cond_summary[k]["shift_over_corrupted"] for _, k, _ in loc_keys], color=[col for _, _, col in loc_keys], width=0.6)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([lbl for lbl, _, _ in loc_keys], rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylabel("Logit Shift Over Corrupted (+Yes)")
    axes[0].set_title("A. Spatiotemporal Locus of Retr15 Readout")
    axes[0].grid(axis="y", alpha=0.25)

    sub_keys = [
        ("Retr15 Unclamped", "2_retr15_full_suffix", "#2563eb"),
        ("Clamp Other FullAttn", "8_retr15_clamp_L27_46_OtherFullAttn_only", "#0ea5e9"),
        ("Clamp L27-46 DeltaNets", "7_retr15_clamp_L27_46_DeltaNets_only", "#f59e0b"),
        ("Clamp L27-46 MLPs", "6_retr15_clamp_L27_46_MLPs_only", "#dc2626"),
        ("Clamp MLPs + DeltaNets", "9_retr15_clamp_BOTH_MLPs_and_DeltaNets", "#475569"),
    ]
    axes[1].bar(range(5), [cond_summary[k]["shift_over_corrupted"] for _, k, _ in sub_keys], color=[col for _, _, col in sub_keys], width=0.6)
    axes[1].axhline(0, color="#64748b", ls="--", lw=1)
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels([lbl for lbl, _, _ in sub_keys], rotation=18, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Logit Shift Over Corrupted (+Yes)")
    axes[1].set_title("B. L27–L46 Sublayer Interneuron Necessity")
    axes[1].grid(axis="y", alpha=0.25)

    ls = np.arange(64)
    axes[2].plot(ls, cos_conc_tok.mean(axis=0), lw=2.0, color="#10b981", label="At `{concept}?` token")
    axes[2].plot(ls, cos_last_tok.mean(axis=0), lw=2.3, color="#2563eb", label="At final `assistant` token (-1)")
    axes[2].axvspan(27, 43, color="#10b981", alpha=0.08, label="Retr15 (L27–43)")
    axes[2].axvspan(43, 51, color="#f59e0b", alpha=0.10, label="Hub10 (L43–51)")
    axes[2].axhline(0, color="#64748b", ls="--", lw=1)
    axes[2].set_xlabel("Transformer Layer l")
    axes[2].set_ylabel("cos(Δh_l, w_Yes - w_No)")
    axes[2].set_title("C. Coordinate Rotation Into Readout Axis")
    axes[2].legend(fontsize=7.5, loc="upper left")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp46_polysynaptic_relay.png")
    plt.close(fig)
    print(f"[Exp 46] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
