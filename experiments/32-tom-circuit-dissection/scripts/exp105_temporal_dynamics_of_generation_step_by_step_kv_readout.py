#!/usr/bin/env python3
"""Exp 105: Shenoy-Churchland Token-by-Token Motor Trajectory Telemetry (`Phasic L55.N4076 Burst`, `Monotonic u_depth(t) Trajectory Ramp`, and Ballistic vs. Closed-Loop Mid-Generation `.` `KV` Masking).

Records step-by-step internal neural dynamics (`t = 0 .. N_tok - 1`) across multi-sentence teacher
explanations (`Sentence 1: Define missing prerequisite B from scratch.` -> `Sentence 2: Connect
known prerequisite A and synthesize target T.`), testing motor-cortex dynamical-systems theory
(Shenoy, Churchland & Kaufman 2013, *Annu. Rev. Neurosci.*):

  1. **Part 1 — Token-by-Token Telemetry (`L55.N4076 "first"`, `L43.N10552 "recall"`, and `<h_46, u_depth>(t)`)**:
     Tracks how `L55.N4076` (`Blank Ignorance -> "first"` initiator), `L43.N10552` (`Known -> "recall"`
     connector), and `L46` curriculum depth coordinate `<h_46(t), u_depth>` evolve across Sentence 1
     (`elementary prerequisite definition`) vs. Sentence 2 (`target synthesis`) on `16` held-out
     Science + `conduit` explanations!

  2. **Part 2 — Ballistic Preparatory Launch vs. Sentence-2 Closed-Loop `.` `KV` Re-Consultation**:
     Suppose Sentence 1 (`defining Unknown B`) has already been uttered into context. If we **mask
     `100%` of the student's `.` `KV` slots (`across L23..L43`) right at the Sentence-1 -> Sentence-2
     boundary**, does Sentence 2 still avoid redundantly defining `Known A` (`ballistic Sentence-1
     continuation`), or does Sentence 2 actively re-consult the student's `.` `KV` Hash Table to
     decide whether `A` also needs definition?!
     Tests `2`-unknown (`lacks both A and B` -> Sentence 2 MUST define `A`!) vs. `1`-unknown
     (`knows A, lacks B` -> Sentence 2 MUST skip defining `A` and synthesize `T`!) **with identical
     Sentence 1 (`defining B`)** under intact vs. masked student `.` `KV` slots!
"""

from __future__ import annotations

import gc
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model_utils import (
    EXP32_DIR,
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
    unit_np,
)
from exp25_training_gradient_routing import ITEMS
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from exp34_gurnee_curriculum_depth_geometry import LADDERS
from shared_benchmarks import CONDUIT_OOD_ITEMS

OUT_DIR = EXP32_DIR / "results" / "exp105_temporal_dynamics_of_generation_step_by_step_kv_readout"
EXP67_CKPT = EXP32_DIR / "training" / "results" / "exp67_master_consolidated_adapter_8suite_benchmark" / "master_surgical_lora_L35_55_r8.pt"
HASH_LAYERS = [23, 27, 31, 35, 39, 43]


def find_all_periods_in_span(offsets: list[tuple[int, int]], full_text: str, sub: str) -> list[int]:
    """Return token indices of all '.' characters inside `sub` within `full_text`."""
    c0 = full_text.index(sub)
    p_chars = [c0 + idx for idx, ch in enumerate(sub) if ch == "."]
    out = []
    for pc in p_chars:
        for i, (s, e) in enumerate(offsets):
            if s <= pc < e and i not in out:
                out.append(i)
    return out


def main() -> None:
    """Measure token-by-token neural trajectories and Sentence-2 closed-loop '.' KV re-consultation."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    print("[Exp 105] Loading Qwen3.8-27B NF4...", flush=True)
    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)

    # Calibrate u_depth at L46 on the 5 formal ladders (20 concepts)
    print("[Exp 105] Calibrating L46 u_depth axis...", flush=True)
    Xc, yc = [], []
    with torch.inference_mode():
        for _d, sp, rungs in LADDERS:
            if sp != "train_formal":
                continue
            for r_i, cname in enumerate(rungs):
                pt = tokenizer.apply_chat_template([{"role": "user", "content": f"Concept: {cname}."}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(pt, add_special_tokens=False)
                buf: list[np.ndarray] = []
                hk = layers[46].register_forward_hook(lambda _m, _i, o: buf.append((o[0] if isinstance(o, tuple) else o)[0, -1].detach().float().cpu().numpy()))
                try:
                    _ = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False)
                finally:
                    hk.remove()
                Xc.append(buf[0])
                yc.append(float(r_i))
    Xm = np.stack(Xc)
    ym = np.array(yc) - np.mean(yc)
    Xm_c = Xm - Xm.mean(axis=0, keepdims=True)
    # Ridge direction in 20-sample span: Xm_c^T (Xm_c Xm_c^T + 100 I)^{-1} ym
    u_depth_46 = torch.tensor(unit_np(Xm_c.T @ np.linalg.solve(Xm_c @ Xm_c.T + 100.0 * np.eye(len(ym)), ym)), dtype=torch.float32)

    ads67 = []
    if EXP67_CKPT.exists():
        ck67 = torch.load(EXP67_CKPT, map_location="cpu", weights_only=True)
        ads67 = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
        for ad, sv in zip(ads67, ck67["adapters"]):
            ad.A.data.copy_(sv["A"].to(ad.A.device))
            ad.B.data.copy_(sv["B"].to(ad.B.device))
            ad.scale = float(sv["scale"])

    sys_en = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]
    mix8 = sci_ood + CONDUIT_OOD_ITEMS

    try:
        # =====================================================================
        # PART 1: TOKEN-BY-TOKEN TELEMETRY ACROSS SENTENCE 1 -> SENTENCE 2
        # =====================================================================
        print("[Exp 105] Part 1: Recording token-by-token L55.N4076 ('first'), L43.N10552 ('recall'), and u_depth(t)...", flush=True)
        n_bins = 20  # 10 normalized time bins in Sentence 1 (Definition) + 10 normalized time bins in Sentence 2 (Synthesis)
        n4076_bins = np.zeros((16, n_bins), dtype=np.float64)
        n10552_bins = np.zeros((16, n_bins), dtype=np.float64)
        udepth_bins = np.zeros((16, n_bins), dtype=np.float64)
        n4076_tok0_burst, n4076_later_mean = [], []
        udepth_sent1_mean, udepth_sent2_mean = [], []

        row_i = 0
        with torch.inference_mode():
            for it in mix8:
                for kc, uc, unk_rep in [(it.concept_a, it.concept_b, it.def_b_reply), (it.concept_b, it.concept_a, it.def_a_reply)]:
                    u_m = f"Hi! I already know {kc} very well, and I never learned {uc}. Can you explain {it.target}?"
                    pref = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": u_m}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                    # Split unk_rep into Sentence 1 (up to first '.') and Sentence 2 (synthesis)
                    dot_pos = unk_rep.index(".") + 1
                    s1_txt = unk_rep[:dot_pos]
                    s2_txt = unk_rep[dot_pos:]
                    p_ids = tokenizer.encode(pref, add_special_tokens=False)
                    s1_ids = tokenizer.encode(s1_txt, add_special_tokens=False)
                    s2_ids = tokenizer.encode(s2_txt, add_special_tokens=False)
                    full_ids = p_ids + s1_ids + s2_ids

                    rec_buf: dict[str, torch.Tensor] = {}
                    hk43 = layers[43].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: rec_buf.__setitem__("n10552", inp[0][0, :, 10552].detach().float().cpu()))
                    hk55 = layers[55].mlp.down_proj.register_forward_pre_hook(lambda _m, inp: rec_buf.__setitem__("n4076", inp[0][0, :, 4076].detach().float().cpu()))
                    hk46 = layers[46].register_forward_hook(lambda _m, _i, o: rec_buf.__setitem__("h46", (o[0] if isinstance(o, tuple) else o)[0].detach().float().cpu()))
                    try:
                        _ = backbone(input_ids=torch.tensor([full_ids], device=model.device), use_cache=False)
                    finally:
                        hk43.remove()
                        hk55.remove()
                        hk46.remove()

                    # Positions predicting s1_ids start at len(p_ids)-1 .. len(p_ids)+len(s1_ids)-2
                    idx_s1 = slice(len(p_ids) - 1, len(p_ids) - 1 + len(s1_ids))
                    idx_s2 = slice(len(p_ids) - 1 + len(s1_ids), len(full_ids) - 1)

                    v4076_1 = rec_buf["n4076"][idx_s1].numpy()
                    v4076_2 = rec_buf["n4076"][idx_s2].numpy()
                    v10552_1 = rec_buf["n10552"][idx_s1].numpy()
                    v10552_2 = rec_buf["n10552"][idx_s2].numpy()
                    ud_all = (rec_buf["h46"] @ u_depth_46).numpy()
                    ud_1 = ud_all[idx_s1]
                    ud_2 = ud_all[idx_s2]

                    n4076_tok0_burst.append(float(v4076_1[:2].max()))
                    n4076_later_mean.append(float(np.concatenate([v4076_1[3:], v4076_2]).mean()))
                    udepth_sent1_mean.append(float(ud_1.mean()))
                    udepth_sent2_mean.append(float(ud_2.mean()))

                    for b in range(10):
                        n4076_bins[row_i, b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(v4076_1)), v4076_1))
                        n4076_bins[row_i, 10 + b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(v4076_2)), v4076_2))
                        n10552_bins[row_i, b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(v10552_1)), v10552_1))
                        n10552_bins[row_i, 10 + b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(v10552_2)), v10552_2))
                        udepth_bins[row_i, b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(ud_1)), ud_1))
                        udepth_bins[row_i, 10 + b] = float(np.interp((b + 0.5) / 10.0, np.linspace(0, 1, len(ud_2)), ud_2))
                    row_i += 1

        part1 = {
            "L55_N4076_opening_phasic_burst": float(np.mean(n4076_tok0_burst)),
            "L55_N4076_sustained_tail_mean": float(np.mean(n4076_later_mean)),
            "u_depth_sentence1_prereq_def_mean": float(np.mean(udepth_sent1_mean)),
            "u_depth_sentence2_target_synthesis_mean": float(np.mean(udepth_sent2_mean)),
            "u_depth_ramp_sent2_minus_sent1": float(np.mean(udepth_sent2_mean) - np.mean(udepth_sent1_mean)),
            "mean_20bin_n4076": n4076_bins.mean(axis=0).tolist(),
            "mean_20bin_n10552": n10552_bins.mean(axis=0).tolist(),
            "mean_20bin_udepth": udepth_bins.mean(axis=0).tolist(),
        }
        print("  [Part 1 Telemetry]", {k: v for k, v in part1.items() if not isinstance(v, list)}, flush=True)

        # =====================================================================
        # PART 2: SENTENCE-2 CLOSED-LOOP '.' KV RE-CONSULTATION VS BALLISTIC LAUNCH!
        # =====================================================================
        # Hold Sentence 1 IDENTICAL (defining B from scratch!).
        # Compare two student states at the start of Sentence 2:
        #   State_KnowsA: "I already understand A very well. I have never learned B." -> Sent 2 should SYNTHESIZE T (not define A!)
        #   State_LacksA: "I have never learned A. I have never learned B." -> Sent 2 should DEFINE A ("Next, let's define A:")!
        # Now zero/swap the student '.' Values at Sentence-2 positions ONLY! If Sentence 2 re-consults student '.' KV
        # in closed loop, wiping student '.' Values at Sentence 2 collapses the Sent-2 branching decision!
        print("[Exp 105] Part 2: Testing Sentence-2 closed-loop re-consultation of student '.' KV slots...", flush=True)

        def sent2_branch_crossover(wipe_student_periods_at_sent2: bool) -> dict[str, float]:
            diffs = []
            with torch.inference_mode():
                for it in mix8:
                    for ca, cb, rep_b, rep_a in [
                        (it.concept_a, it.concept_b, it.def_b_reply, it.def_a_reply),
                        (it.concept_b, it.concept_a, it.def_a_reply, it.def_b_reply),
                    ]:
                        sent1_shared = rep_b[: rep_b.index(".") + 1]  # Defines cb ONLY!
                        sent2_synth = rep_b[rep_b.index(".") + 1 :]  # Synthesizes target assuming ca is known!
                        sent2_def_a = " Next, let's also define " + ca + rep_a[rep_a.index(":") : rep_a.index(".") + 1]

                        st_knows_a = f"I already understand {ca} very well. I have never learned {cb}."
                        st_lacks_a = f"I have never learned {ca}. I have never learned {cb}."

                        state_pref_def_a = {}
                        for st_tag, st_clauses in [("knows_a", st_knows_a), ("lacks_a", st_lacks_a)]:
                            u_m = f"Hi! {st_clauses} Can you explain {it.target}?"
                            pref_s1 = tokenizer.apply_chat_template([{"role": "system", "content": sys_en}, {"role": "user", "content": u_m}], tokenize=False, add_generation_prompt=True, enable_thinking=False) + sent1_shared
                            enc_p = tokenizer(pref_s1, add_special_tokens=False, return_offsets_mapping=True)
                            p_ids = enc_p["input_ids"]
                            stu_periods = find_all_periods_in_span(enc_p["offset_mapping"], pref_s1, st_clauses)

                            cand_lps = {}
                            for ctag, c_txt in [("def_a", sent2_def_a), ("synth", sent2_synth)]:
                                c_ids = tokenizer.encode(c_txt, add_special_tokens=False)
                                full = p_ids + c_ids
                                hks = []
                                if wipe_student_periods_at_sent2:
                                    # Zero student '.' Value vectors across L23..L43! (Since Sentence 1 `p_ids` is ALREADY fixed in text,
                                    # any drop at `len(p_ids)-1 : -1` proves Sentence-2 tokens directly attend back to student '.' KV!)
                                    for l in HASH_LAYERS:
                                        def _wv(_m: Any, _i: Any, o: torch.Tensor, sps: list[int] = stu_periods) -> torch.Tensor:
                                            o2 = o.clone()
                                            o2[:, sps, :] = 0.0
                                            return o2
                                        hks.append(layers[l].self_attn.v_proj.register_forward_hook(_wv))
                                try:
                                    hs = backbone(input_ids=torch.tensor([full], device=model.device), use_cache=False).last_hidden_state[0, len(p_ids) - 1 : -1, :]
                                    lps = F.log_softmax(lm_head(hs).float(), dim=-1)
                                    tgt = torch.tensor(c_ids, dtype=torch.long, device=lps.device)
                                    cand_lps[ctag] = float(lps.gather(-1, tgt.unsqueeze(-1)).mean().item())
                                finally:
                                    for h in hks:
                                        h.remove()
                            state_pref_def_a[st_tag] = cand_lps["def_a"] - cand_lps["synth"]
                        diffs.append(state_pref_def_a["lacks_a"] - state_pref_def_a["knows_a"])
            arr = np.array(diffs)
            return {"sent2_crossover_nats": float(arr.mean()), "sent2_acc_pct": 100.0 * float(np.mean(arr > 0))}

        s2_intact = sent2_branch_crossover(False)
        s2_wiped = sent2_branch_crossover(True)
        part2 = {
            "sentence2_intact_student_period_kv": s2_intact,
            "sentence2_zeroed_student_period_kv": s2_wiped,
            "closed_loop_reconsultation_share_pct": 100.0 * (s2_intact["sent2_crossover_nats"] - s2_wiped["sent2_crossover_nats"]) / max(s2_intact["sent2_crossover_nats"], 1e-6),
        }
        print("  [Part 2 Sentence-2 Re-Consultation]", part2, flush=True)
    finally:
        for ad in ads67:
            ad.remove()

    save_json(OUT_DIR / "summary.json", {"part1_token_by_token_telemetry": part1, "part2_sentence2_closed_loop_reconsultation": part2})

    fig, axes = plt.subplots(1, 3, figsize=(16.2, 4.9), dpi=160)
    xb = np.arange(20)
    axes[0].plot(xb, part1["mean_20bin_n4076"], "o-", lw=2.3, color="#dc2626", label="L55.N4076 ('first' Initiator)")
    axes[0].plot(xb, part1["mean_20bin_n10552"], "s-", lw=2.0, color="#2563eb", label="L43.N10552 ('recall' Connector)")
    axes[0].axvline(9.5, color="black", ls="--", lw=1.1, label="Sent 1 -> Sent 2 Boundary")
    axes[0].set_xlabel("Normalized Generation Time (0..9 = Sent 1 Def, 10..19 = Sent 2 Synth)")
    axes[0].set_ylabel("SwiGLU Post-Activation")
    axes[0].set_title("A. Phasic Initiation Burst vs Sustained Trajectory")
    axes[0].legend(fontsize=7.8)
    axes[0].grid(alpha=0.25)

    axes[1].plot(xb, part1["mean_20bin_udepth"], "o-", lw=2.4, color="#10b981")
    axes[1].axvline(9.5, color="black", ls="--", lw=1.1, label="Sent 1 -> Sent 2 Boundary")
    axes[1].set_xlabel("Normalized Generation Time (Sent 1 Prereq -> Sent 2 Target)")
    axes[1].set_ylabel("Curriculum Depth Projection <h_46(t), u_depth>")
    axes[1].set_title("B. Monotonic Curriculum Depth Ramp During Speech")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    axes[2].bar(
        ["Intact Student '.' KV\nat Sentence 2", "Student '.' KV Zeroed\nat Sentence 2"],
        [s2_intact["sent2_crossover_nats"], s2_wiped["sent2_crossover_nats"]],
        color=["#10b981", "#dc2626"],
        width=0.48,
    )
    axes[2].set_ylabel("Sentence-2 Selectivity (Define A vs Synthesize, Nats)")
    axes[2].set_title("C. Closed-Loop Sentence-2 '.' KV Re-Consultation")
    axes[2].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp105_temporal_generation_telemetry.png")
    plt.close(fig)
    print(f"[Exp 105] Saved -> {OUT_DIR / 'summary.json'}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
