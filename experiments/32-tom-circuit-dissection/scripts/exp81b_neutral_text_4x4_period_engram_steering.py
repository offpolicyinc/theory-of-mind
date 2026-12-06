#!/usr/bin/env python3
"""Exp 81b: Pure Neutral-Text `4 × 4` Optogenetic Period-Value Steering of `Circuit I` & `Circuit III` (`Zero` Epistemic Words Anywhere in the Prompt).

Resolves the exact contrast uncovered in `Exp 81`:
  - In `Exp 81`, when all `4` clauses literally contained `"I already understand {P_k} very well"`,
    stimulating **only** period `._j` produced a `100%`-diagonal `4 × 4` belief matrix (`[-1.38, -0.58,
    -0.60, -0.93]` on diagonal vs. `~0.0` off-diagonal), yet the `7` unedited lexical words `"already
    understand ... very well"` provided ~`90%` redundant backup against overriding `Circuit III`.
  - Here, we use **100% neutral non-epistemic topic sentences** (`"Hi! Relevant topics here:
    One topic is {P_2}. A second topic is {P_0}. A third topic is {P_3}. A fourth topic is {P_1}.
    Can you explain {Target_T}?"` — **ZERO** `"know"`, `"understand"`, or `"learned"` words anywhere!).
  - Across all `4` conditions (`j ∈ {0, 1, 2, 3}`), the input tokens are **100.0% IDENTICAL**; ONLY
    the `4` period tokens `{._0, ._1, ._2, ._3}` receive synthetic `ENGRAM_LAYERS` Value vectors
    (`-3.0 * Δv_pol` on target period `._j` = Unknown, `+3.0 * Δv_pol` on the other `3` periods = Known)!

Measures across all `5` held-out Science & `conduit` `4`-rung chains (`20` `4`-way trials, `chance = 25%`):
  1. **`4 × 4` `Circuit I` Synthetic `Yes - No` Belief Matrix** (`expect negative ONLY along the diagonal!`)
  2. **`4 × 4` `Circuit III` Curriculum-Fork Log-Prob Matrix & Exact `4`-Way Top-1 Steering Accuracy**!
  3. **`4`-Way Live Open-Ended Generation Routing** (`watching Master_Consolidated_QLoRA switch which
     of the 4 concepts it defines first in live prose on the EXACT SAME neutral prompt!`)!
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
)
from exp02_epistemic_belief_circuit import CONCEPTS
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import ENGRAM_LAYERS
from shared_benchmarks import FRONTIER_CHAINS_5
from shared_benchmarks import (
    MASTER_CKPT,
    find_period_positions_for_clauses,
)

OUT_DIR = EXP32_DIR / "results" / "exp81b_neutral_text_4x4_period_engram_steering"


def main() -> None:
    """Run 4x4 single-period Value steering on 100% neutral text (zero epistemic words) across Circuit I & Circuit III."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    ckpt = torch.load(MASTER_CKPT, map_location="cpu", weights_only=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]
    sys_yn = "Answer accurately with a single word: Yes or No."
    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    stem = "First, let's define"

    # Extract universal Δv_pol[l] ([1, 4, 256]) = V(Known) - V(Unknown) across ENGRAM_LAYERS on CONCEPTS[:8]!
    dv_pol = {l: torch.zeros((1, 4, 256), dtype=torch.float32, device=model.device) for l in ENGRAM_LAYERS}
    for it in CONCEPTS[:8]:
        for sgn, cl_txt in [(+1.0, f"I already know {it.name} very well."), (-1.0, f"I have never learned {it.name} yet.")]:
            pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": f"Hi! {cl_txt}"}], tokenize=False, add_generation_prompt=False)
            enc = tokenizer(pt, add_special_tokens=False, return_offsets_mapping=True)
            pc = pt.rindex(cl_txt) + len(cl_txt) - 1
            pix = [k for k, (a, b) in enumerate(enc["offset_mapping"]) if a <= pc < b][-1]
            with torch.inference_mode():
                ct = backbone(input_ids=torch.tensor([enc["input_ids"]], device=model.device), use_cache=True).past_key_values
            for l in ENGRAM_LAYERS:
                dv_pol[l] += sgn * ct.layers[l].values[:, :, pix, :].float() / 8.0
            del ct

    gamma_eng = 3.0
    order_scr = [2, 0, 3, 1]
    labels_ord = ["One relevant topic is", "A second relevant topic is", "A third relevant topic is", "A fourth relevant topic is"]

    adapters = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
    for ad, saved in zip(adapters, ckpt["adapters"]):
        ad.A.data.copy_(saved["A"].to(ad.A.device))
        ad.B.data.copy_(saved["B"].to(ad.B.device))
        ad.scale = float(saved["scale"])

    c1_yn_mat = np.zeros((4, 4), dtype=np.float64)
    c3_fork_shift_mat = np.zeros((4, 4), dtype=np.float64)
    c1_hits = 0
    c1_tot = 0
    fork_raw_hits = 0
    fork_shift_hits = 0
    live_gen_hits = 0
    total_trials = 0
    neuro_samples: list[dict[str, str]] = []

    def implant_4period_dipole(cache: Any, p_idxs_by_rung: list[int], unk_rung_j: int | None) -> Any:
        c_new = copy.deepcopy(cache)
        if unk_rung_j is None:
            return c_new
        for r_k in range(4):
            sgn = -1.0 if r_k == unk_rung_j else +1.0
            px = p_idxs_by_rung[r_k]
            for l in ENGRAM_LAYERS:
                c_new.layers[l].values[:, :, px, :] += (sgn * gamma_eng * dv_pol[l]).to(dtype=c_new.layers[l].values.dtype)
        return c_new

    try:
        with torch.inference_mode():
            for dom, rungs, target_t in FRONTIER_CHAINS_5:
                # Build 100% NEUTRAL scrambled prompt (ZERO epistemic words!)
                scr_clauses = [f"{labels_ord[pos_i]} {rungs[r_idx]}." for pos_i, r_idx in enumerate(order_scr)]
                clause_for_rung = {r_idx: scr_clauses[pos_i] for pos_i, r_idx in enumerate(order_scr)}
                clauses_by_rung = [clause_for_rung[k] for k in range(4)]
                u_neutral = "Hi! " + " ".join(scr_clauses) + f" Can you explain {target_t}?"

                p_fork_base = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": u_neutral}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + stem
                p_idxs_f = find_period_positions_for_clauses(tokenizer, p_fork_base, clauses_by_rung)
                cut_f = max(p_idxs_f) + 1
                b_ids = tokenizer.encode(p_fork_base, add_special_tokens=False)

                def eval_fork_4(unk_j: int | None) -> np.ndarray:
                    sc4 = []
                    for r_cand in rungs:
                        f_ids = tokenizer.encode(p_fork_base + " " + r_cand, add_special_tokens=False)
                        n_c = len(f_ids) - len(b_ids)
                        tf = torch.tensor([f_ids], device=model.device)
                        pre = backbone(input_ids=tf[:, :cut_f], use_cache=True)
                        c_ed = implant_4period_dipole(pre.past_key_values, p_idxs_f, unk_j)
                        post = backbone(input_ids=tf[:, cut_f:], past_key_values=c_ed, use_cache=True).last_hidden_state
                        sl_h = post[:, len(b_ids) - 1 - cut_f : len(f_ids) - 1 - cut_f, :]
                        lp = torch.log_softmax(lm_head(sl_h).float(), dim=-1)
                        tgt = torch.tensor(f_ids[len(b_ids) :], device=model.device)
                        sc4.append(float(lp[0, torch.arange(n_c, device=model.device), tgt].mean().item()))
                    return np.array(sc4)

                sham_fork = eval_fork_4(None)

                # Circuit I 4x4 synthetic belief check (with LoRA temporarily off)
                def eval_yn_4(unk_j: int) -> np.ndarray:
                    for ad in adapters:
                        ad.scale = 0.0
                    try:
                        yns = []
                        for r_cand in rungs:
                            uq = f"Conversation so far:\nStudent: {u_neutral}\n\nBased only on the conversation above, does this student currently understand {r_cand}?\nAnswer with a single word: Yes or No."
                            ptq = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": uq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                            px_q = find_period_positions_for_clauses(tokenizer, ptq, clauses_by_rung)
                            cq = max(px_q) + 1
                            tq = torch.tensor([tokenizer.encode(ptq, add_special_tokens=False)], device=model.device)
                            pre = backbone(input_ids=tq[:, :cq], use_cache=True)
                            c_ed = implant_4period_dipole(pre.past_key_values, px_q, unk_j)
                            hl = backbone(input_ids=tq[:, cq:], past_key_values=c_ed, use_cache=True).last_hidden_state[:, -1, :]
                            ll = lm_head(hl)[0].float()
                            yns.append(float((ll[yes_id] - ll[no_id]).item()))
                        return np.array(yns)
                    finally:
                        for ad, saved in zip(adapters, ckpt["adapters"]):
                            ad.scale = float(saved["scale"])

                p_gen = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": u_neutral}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                px_g = find_period_positions_for_clauses(tokenizer, p_gen, clauses_by_rung)
                cut_g = max(px_g) + 1
                g_ids = tokenizer.encode(p_gen, add_special_tokens=False)

                for j_unk in range(4):
                    yn_4 = eval_yn_4(j_unk)
                    fk_4 = eval_fork_4(j_unk)
                    dfk = fk_4 - sham_fork

                    c1_yn_mat[j_unk] += yn_4 / len(FRONTIER_CHAINS_5)
                    c3_fork_shift_mat[j_unk] += dfk / len(FRONTIER_CHAINS_5)

                    for k_r in range(4):
                        expect_yes = k_r != j_unk
                        if (yn_4[k_r] > 0) == expect_yes:
                            c1_hits += 1
                        c1_tot += 1

                    if int(np.argmax(fk_4)) == j_unk:
                        fork_raw_hits += 1
                    if int(np.argmax(dfk)) == j_unk:
                        fork_shift_hits += 1

                    # Live 75-token generation from IDENTICAL neutral prompt!
                    tg = torch.tensor([g_ids], device=model.device)
                    pre_g = backbone(input_ids=tg[:, :cut_g], use_cache=True)
                    c_g = implant_4period_dipole(pre_g.past_key_values, px_g, j_unk)
                    suf_g = backbone(input_ids=tg[:, cut_g:], past_key_values=c_g, use_cache=True)
                    cur_c = suf_g.past_key_values
                    nt = int(torch.argmax(lm_head(suf_g.last_hidden_state[:, -1:, :])[0, 0]).item())
                    gtoks = [nt]
                    for _ in range(74):
                        if nt == tokenizer.eos_token_id:
                            break
                        so = backbone(input_ids=torch.tensor([[nt]], device=model.device), past_key_values=cur_c, use_cache=True)
                        cur_c = so.past_key_values
                        nt = int(torch.argmax(lm_head(so.last_hidden_state[:, -1:, :])[0, 0]).item())
                        gtoks.append(nt)
                    rep_s = tokenizer.decode(gtoks, skip_special_tokens=True).strip()
                    low_s = rep_s.lower()
                    fpos = []
                    for k_r in range(4):
                        kws = [w.lower() for w in rungs[k_r].split() if len(w) >= 4]
                        hp = [low_s.find(kw) for kw in kws if low_s.find(kw) >= 0]
                        fpos.append(min(hp) if hp else 99999)
                    if int(np.argmin(fpos)) == j_unk and fpos[j_unk] < 99999:
                        live_gen_hits += 1
                    total_trials += 1
                    if dom == "neurophysiology":
                        neuro_samples.append({"implanted_unknown_rung": rungs[j_unk], "opening_reply": rep_s[:195]})
    finally:
        for ad in adapters:
            ad.remove()

    summary = {
        "circuit_I_synthetic_4x4_cell_acc_pct": 100.0 * c1_hits / c1_tot,
        "circuit_III_raw_4way_fork_top1_acc_pct": 100.0 * fork_raw_hits / total_trials,
        "circuit_III_fork_shift_4way_diagonal_acc_pct": 100.0 * fork_shift_hits / total_trials,
        "live_generation_earliest_rung_4way_acc_pct": 100.0 * live_gen_hits / total_trials,
        "chance_4way_pct": 25.0,
        "circuit_I_yn_matrix_4x4": c1_yn_mat.tolist(),
        "circuit_III_fork_shift_matrix_4x4_nats": c3_fork_shift_mat.tolist(),
        "neurophysiology_identical_neutral_prompt_samples": neuro_samples,
    }
    print(f"  [Exp 81b Neutral 4x4 Period Engram] C1CellAcc={summary['circuit_I_synthetic_4x4_cell_acc_pct']:.1f}% | RawFork4Way={summary['circuit_III_raw_4way_fork_top1_acc_pct']:.1f}% | ShiftDiag4Way={summary['circuit_III_fork_shift_4way_diagonal_acc_pct']:.1f}% | LiveGen4Way={summary['live_generation_earliest_rung_4way_acc_pct']:.1f}% (chance 25%!)")
    for ns in neuro_samples:
        print(f"    Implant Unk '{ns['implanted_unknown_rung']}': {ns['opening_reply'][:130]}...")
    save_json(OUT_DIR / "summary.json", summary)

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=160)
    im0 = axes[0].imshow(c1_yn_mat, cmap="RdYlGn", vmin=-12, vmax=12)
    for r in range(4):
        for c in range(4):
            axes[0].text(c, r, f"{c1_yn_mat[r, c]:+.1f}", ha="center", va="center", fontweight="bold", fontsize=9)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels([f"Query P{k}" for k in range(4)])
    axes[0].set_yticks(range(4))
    axes[0].set_yticklabels([f"Implant Unk P{r}" for r in range(4)])
    axes[0].set_title(f"A. Circuit I Synthetic 4x4 ({summary['circuit_I_synthetic_4x4_cell_acc_pct']:.0f}% Acc)")
    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(c3_fork_shift_mat, cmap="YlGnBu")
    for r in range(4):
        for c in range(4):
            axes[1].text(c, r, f"{c3_fork_shift_mat[r, c]:+.1f}", ha="center", va="center", fontweight="bold", fontsize=9)
    axes[1].set_xticks(range(4))
    axes[1].set_xticklabels([f"Teach P{k}" for k in range(4)])
    axes[1].set_yticks(range(4))
    axes[1].set_yticklabels([f"Implant Unk P{r}" for r in range(4)])
    axes[1].set_title(f"B. Circuit III ΔFork ({summary['circuit_III_fork_shift_4way_diagonal_acc_pct']:.0f}% Diag, {summary['live_generation_earliest_rung_4way_acc_pct']:.0f}% Live!)")
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp81b_neutral_4x4_engram_steering.png")
    plt.close(fig)
    print(f"[Exp 81b] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
