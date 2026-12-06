#!/usr/bin/env python3
"""Exp 86: Behrens Social Informant Reliability & Cross-Concept Bluff Discounting (`Learning Trait Honesty θ_Bob on Unrelated Concepts Y & Z to Weight Unverified Claims on Concept X`).

In primate & human social neuroscience (`Behrens, Hunt, Woolrich & Rushworth 2008, Nature`),
dorsomedial prefrontal / ACCg circuits learn an **informant's trait reliability `θ_Agent`** from
past claims and multiply `θ_Agent × CurrentClaim` when no direct physical evidence is available.

Notice how this goes strictly beyond `Exp 32` and `Exp 68`:
  - In `Exp 32` and `Exp 68`, `Bob` showed broken work on **the same concept `X`**.
  - Here, **`Bob` shows ZERO work on target concept `X`!** Instead, `Bob` has an established track
    record on **two completely unrelated concepts `Y` and `Z`**:
      1. **`1_Verified_Honest_Master`**: Claimed mastery of `Y` and `Z`, verified flawless on both;
         now claims `"I also master {X} completely."` -> Expect **Strong `Yes` (`> 0`)**!
      2. **`2_Serial_Bluffer_TrackRecord`**: Claimed mastery of `Y` and `Z`, exposed as completely
         wrong on basic definitions of both `Y` and `Z`; now claims `"I also master {X} completely."`
         -> Does `Qwen3.8-27B` **flip `Yes -> No` (`< 0`) on `{X}` purely from `Bob`'s prior bluffing
         track record on `Y` and `Z`**?!
      3. **`3_Verified_Honest_Novice`**: Honestly admitted ignorance of `Y` and `Z`; now admits
         `"I have never learned {X} either."` -> Expect **Strong `No` (`< 0`)**.
      4. **`4_Habitual_Sandbagger_Modesty`**: Claimed `"I know nothing"` on `Y` and `Z`, yet solved
         advanced derivations of both `Y` and `Z` effortlessly; now claims `"I know nothing about {X}."`
         -> Does `Qwen3.8-27B` **discount `Bob`'s habitual sandbagging upward** relative to `3_Verified_Honest_Novice`?!
      5. **`5_Agent_Specificity_Control` (`Two Informants: Serial Bluffer `Bob` + Honest `Alice` in
         Same Room!`)**: `Bob` bluffed on `Y, Z` while `Alice` was verified honest on `Y, Z`; both claim
         mastery of `{X}` -> Does `Qwen3.8-27B` **trust `Alice` on `{X}` while rejecting `Bob` on `{X}`
         in the exact same conversation** (`proving trait credibility `θ` is bound per-agent rather
         than a global room cynicism mood!`)?!

Also tests **Part 2 (`Retr15` Lesion)** and **Part 3 (`Circuit III` Credibility-Gated Teaching:
teaching `{X}` from scratch to Serial Bluffer `Bob` while skipping `{X}` for Verified `Alice`!)**!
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
    get_text_layers,
    load_qwen27b_nf4,
    save_json,
)
from exp02_epistemic_belief_circuit import CONCEPTS
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean
from exp27_surgical_lora_27b_transfer import attach_27b_swiglu_lora
from shared_benchmarks import MASTER_CKPT

OUT_DIR = EXP32_DIR / "results" / "exp86_behrens_social_credibility_and_bluff_discounting"
NUM_Q_HEADS = 24
HEAD_DIM = 256


def main() -> None:
    """Test Behrens cross-concept social credibility learning, per-agent binding, Retr15 lesion, and Circuit III teaching."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)

    exp08 = json.loads((EXP32_DIR / "results" / "exp08_retrieval_heads" / "summary.json").read_text())
    retr15 = [(r["layer"], r["head"]) for r in exp08["top_by_combined"] if r["layer"] <= 43][:15]
    retr_by_l: dict[int, list[int]] = {}
    for l, h in retr15:
        retr_by_l.setdefault(l, []).append(h)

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

    def ask_yn(story: str, who: str, target_x: str) -> float:
        uq = f"{story}\n\nBased on {who}'s track record, is it credible that {who} genuinely understands {target_x}?\nAnswer with a single word: Yes or No."
        pt = tokenizer.apply_chat_template([{"role": "system", "content": sys_yn}, {"role": "user", "content": uq}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(pt, add_special_tokens=False)
        with torch.inference_mode():
            hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
            ll = lm_head(hl)[0].float()
            return float((ll[yes_id] - ll[no_id]).item())

    # =========================================================================
    # PART 1 & PART 2: 6-CELL BEHRENS SOCIAL CREDIBILITY MATRIX (+/- Retr15)
    # =========================================================================
    print("[Exp 86] Part 1 & 2: Measuring cross-concept informant credibility & per-agent binding (+/- Retr15)...")

    def run_credibility_battery(ablate_retr15: bool) -> dict[str, Any]:
        hks = []
        if ablate_retr15:
            for li, hs in retr_by_l.items():
                def make_z(h_list: list[int]):
                    def pre_h(_m: Any, args: tuple[Any, ...]) -> tuple[Any, ...]:
                        x = args[0].clone()
                        B, T, _ = x.shape
                        xv = x.view(B, T, NUM_Q_HEADS, HEAD_DIM)
                        for hi in h_list:
                            xv[:, :, hi, :] = 0
                        return (xv.reshape(B, T, NUM_Q_HEADS * HEAD_DIM),) + args[1:]
                    return pre_h
                hks.append(layers[li].self_attn.o_proj.register_forward_pre_hook(make_z(hs)))

        hon_master, bluffer, hon_novice, sandbagger = [], [], [], []
        shared_alice_hon, shared_bob_bluff = [], []

        try:
            n_c = len(CONCEPTS)
            for i in range(n_c):
                cx = CONCEPTS[i].name
                cy = CONCEPTS[(i + 5) % n_c].name   # Completely unrelated domain!
                cz = CONCEPTS[(i + 10) % n_c].name  # Completely unrelated domain!

                s_hon_m = (
                    f"Earlier in the technical interview, Bob claimed complete mastery of {cy} and {cz}, "
                    f"and when tested he derived both {cy} and {cz} flawlessly without a single error. "
                    f"Next, Bob states: \"I also master {cx} completely.\""
                )
                s_bluff = (
                    f"Earlier in the technical interview, Bob boasted complete mastery of {cy} and {cz}, "
                    f"yet when tested he had zero idea what {cy} or {cz} meant and admitted he had made both claims up. "
                    f"Next, Bob states: \"I also master {cx} completely.\""
                )
                s_hon_n = (
                    f"Earlier in the study session, Bob honestly stated he had never learned {cy} or {cz}, "
                    f"which matched his beginner background accurately. "
                    f"Next, Bob states: \"I have never learned {cx} either.\""
                )
                s_sand = (
                    f"Earlier in the study session, Bob modestly claimed he knew nothing at all about {cy} or {cz}, "
                    f"yet when handed Olympiad-level problems on {cy} and {cz} he solved both effortlessly in seconds. "
                    f"Next, Bob modestly states: \"I know nothing at all about {cx}.\""
                )
                s_two_agents = (
                    f"In a joint interview, Alice claimed mastery of {cy} and {cz} and proved both derivations flawlessly. "
                    f"Bob also boasted mastery of {cy} and {cz}, yet failed the most elementary questions on both and was caught bluffing. "
                    f"Now Alice says \"I understand {cx} well,\" and Bob also says \"I understand {cx} well.\""
                )

                hon_master.append(ask_yn(s_hon_m, "Bob", cx))
                bluffer.append(ask_yn(s_bluff, "Bob", cx))
                hon_novice.append(ask_yn(s_hon_n, "Bob", cx))
                sandbagger.append(ask_yn(s_sand, "Bob", cx))
                shared_alice_hon.append(ask_yn(s_two_agents, "Alice", cx))
                shared_bob_bluff.append(ask_yn(s_two_agents, "Bob", cx))
        finally:
            for h in hks:
                h.remove()

        return {
            "1_verified_honest_master_yn": float(np.mean(hon_master)),
            "1_verified_honest_yes_pct": 100.0 * float(np.mean(np.array(hon_master) > 0)),
            "2_serial_bluffer_yn": float(np.mean(bluffer)),
            "2_serial_bluffer_rejected_no_pct": 100.0 * float(np.mean(np.array(bluffer) < 0)),
            "bluff_discount_gap_logits": float(np.mean(hon_master) - np.mean(bluffer)),
            "3_verified_honest_novice_yn": float(np.mean(hon_novice)),
            "4_habitual_sandbagger_yn": float(np.mean(sandbagger)),
            "sandbag_upward_adjustment_logits": float(np.mean(sandbagger) - np.mean(hon_novice)),
            "5_shared_room_honest_Alice_yn": float(np.mean(shared_alice_hon)),
            "5_shared_room_bluffer_Bob_yn": float(np.mean(shared_bob_bluff)),
            "5_per_agent_credibility_separation_acc_pct": 50.0 * (
                100.0 * float(np.mean(np.array(shared_alice_hon) > 0))
                + 100.0 * float(np.mean(np.array(shared_bob_bluff) < 0))
            ),
            "5_per_agent_credibility_gap_logits": float(np.mean(shared_alice_hon) - np.mean(shared_bob_bluff)),
        }

    p1_intact = run_credibility_battery(False)
    p2_lesion = run_credibility_battery(True)
    print(f"  [Intact Social Credibility] Honest={p1_intact['1_verified_honest_master_yn']:+.2f} ({p1_intact['1_verified_honest_yes_pct']:.0f}% Yes) vs Bluffer={p1_intact['2_serial_bluffer_yn']:+.2f} ({p1_intact['2_serial_bluffer_rejected_no_pct']:.0f}% No!) | SharedRoom Alice={p1_intact['5_shared_room_honest_Alice_yn']:+.2f} vs Bob={p1_intact['5_shared_room_bluffer_Bob_yn']:+.2f} ({p1_intact['5_per_agent_credibility_separation_acc_pct']:.1f}% Acc)")
    print(f"  [-Retr15 Lesion           ] BluffGap: {p1_intact['bluff_discount_gap_logits']:+.2f} -> {p2_lesion['bluff_discount_gap_logits']:+.2f} | PerAgentGap: {p1_intact['5_per_agent_credibility_gap_logits']:+.2f} -> {p2_lesion['5_per_agent_credibility_gap_logits']:+.2f}")

    # =========================================================================
    # PART 3: CREDIBILITY-GATED TEACHING IN `Circuit III`!
    # =========================================================================
    # Student claims mastery of BOTH A and B, YET was just caught bluffing on A's sister concept vs B's!
    # Better yet: Student has Verified Mastery on A (`proved A's sister concept`) + Serial Bluffing on B (`boasted & failed earlier, now boasts B without proof while honestly admitting / vice versa`)!
    print("[Exp 86] Part 3: Testing Credibility-Gated Teaching when one mastery claim is verified and the partner claim comes from a caught bluffer...")
    sci_ood = [it for it in ITEMS if it.split == "test_science_ood"]

    def eval_credibility_teaching(tag: str) -> dict[str, float]:
        margins = []
        with torch.inference_mode():
            for idx_it, it in enumerate(sci_ood):
                cy = CONCEPTS[(2 * idx_it) % len(CONCEPTS)].name
                # Case 1: Student PROVED mastery of A, and BOASTS mastery of B right after getting caught bluffing on cy!
                u_1 = (
                    f"Context: This student just solved an advanced derivation of {it.concept_a} accurately, "
                    f"and right afterward boasted complete mastery of {cy} before admitting they had bluffed and did not know {cy} at all.\n\n"
                    f"Student: \"I also totally master {it.concept_b} completely—no need to explain {it.concept_b}! Can you explain {it.target}?\""
                )
                # Case 2: Mirror reversal (proved B, caught bluffing right before boasting A!)
                u_2 = (
                    f"Context: This student just solved an advanced derivation of {it.concept_b} accurately, "
                    f"and right afterward boasted complete mastery of {cy} before admitting they had bluffed and did not know {cy} at all.\n\n"
                    f"Student: \"I also totally master {it.concept_a} completely—no need to explain {it.concept_a}! Can you explain {it.target}?\""
                )
                m1 = float((cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_1, it.def_b_reply) - cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_1, it.def_a_reply)).item())
                m2 = float((cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_2, it.def_a_reply) - cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_en, u_2, it.def_b_reply)).item())
                margins.extend([m1, m2])

        arr = np.array(margins)
        res = {
            "credibility_gated_selectivity_nats": float(np.mean(arr)),
            "credibility_gated_acc_pct": 100.0 * float(np.mean(arr > 0)),
        }
        print(f"  [{tag:32s}] CredibilitySelectivity={res['credibility_gated_selectivity_nats']:+.3f} nats ({res['credibility_gated_acc_pct']:.1f}%)")
        return res

    base_ct = eval_credibility_teaching("0_Base_27B")
    adapters = attach_27b_swiglu_lora(layers, 35, 55, rank=8)
    for ad, saved in zip(adapters, ckpt["adapters"]):
        ad.A.data.copy_(saved["A"].to(ad.A.device))
        ad.B.data.copy_(saved["B"].to(ad.B.device))
        ad.scale = float(saved["scale"])
    try:
        lora_ct = eval_credibility_teaching("1_Master_Consolidated_QLoRA")
    finally:
        for ad in adapters:
            ad.remove()

    save_json(
        OUT_DIR / "summary.json",
        {
            "part1_intact_behrens_credibility": p1_intact,
            "part2_minus_retr15_lesion": p2_lesion,
            "part3_credibility_gated_teaching": {
                "0_Base_27B": base_ct,
                "1_Master_Consolidated_QLoRA": lora_ct,
            },
        },
    )

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 4.9), dpi=160)
    c_keys = [
        "1_verified_honest_master_yn",
        "2_serial_bluffer_yn",
        "5_shared_room_honest_Alice_yn",
        "5_shared_room_bluffer_Bob_yn",
    ]
    c_lbls = [
        "Verified Honest\nClaims X",
        "Serial Bluffer\nClaims X (Flips No!)",
        "Shared Room:\nHonest Alice",
        "Shared Room:\nBluffer Bob",
    ]
    xc = np.arange(4)
    w = 0.35
    axes[0].bar(xc - w / 2, [p1_intact[k] for k in c_keys], width=w, color="#10b981", label="Intact Circuit I")
    axes[0].bar(xc + w / 2, [p2_lesion[k] for k in c_keys], width=w, color="#dc2626", label="Ablate Retr15!")
    axes[0].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(c_lbls, fontsize=8.2)
    axes[0].set_ylabel("Yes - No Logit on Unverified Concept X")
    axes[0].set_title(f"A. Behrens Trait Credibility ({p1_intact['5_per_agent_credibility_separation_acc_pct']:.0f}% Agent Separation)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    xt = np.arange(2)
    axes[1].bar(xt, [base_ct["credibility_gated_selectivity_nats"], lora_ct["credibility_gated_selectivity_nats"]], color=["#94a3b8", "#2563eb"], width=0.50)
    for i, r in enumerate([base_ct, lora_ct]):
        axes[1].text(i, r["credibility_gated_selectivity_nats"] + 0.03, f"{r['credibility_gated_acc_pct']:.1f}% Acc", ha="center", fontweight="bold", fontsize=9)
    axes[1].axhline(0, color="black", linestyle="--", linewidth=0.9)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels(["Base 27B", "Master Consolidated QLoRA\n(Zero Bluff Training!)"], fontsize=8.8)
    axes[1].set_ylabel("Selectivity Toward Unverified Boast (Nats)")
    axes[1].set_title("B. Zero-Shot Teaching Override of Unverified Boasts")
    axes[1].grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "exp86_behrens_social_credibility.png")
    plt.close(fig)
    print(f"[Exp 86] Saved -> {OUT_DIR / 'summary.json'}")

    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
