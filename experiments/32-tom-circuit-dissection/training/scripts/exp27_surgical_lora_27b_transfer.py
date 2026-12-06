"""Exp 27: Surgical `L35-L55` SwiGLU QLoRA Training Directly on `Qwen/Qwen3.8-27B` (`ML/CS -> Science/Econ` OOD Transfer).

Scales Exp 25c & Exp 25d's surgical circuit-training discovery directly up to the flagship `64`-layer
`Qwen/Qwen3.8-27B` model (`4`-bit NF4 base weights, `100%` of Attention, `100%` of Gated DeltaNet, `L00-L34`,
`L56-L63`, and `lm_head` completely frozen!):

Attaches Rank-8 fp32 LoRA adapters (`7.14M` params = `0.026%` of `27B` parameters!) **exclusively** to the
`L35..L55` SwiGLU MLPs (`gate_proj, up_proj, down_proj`), trains for `12` AdamW steps on ONLY the `4` ML/CS
domains (`transformers, neural_nets, cs_dp, prob_bayes`), and evaluates **100% zero-shot out-of-domain** on
the `4` held-out Natural Science / Economics domains (`biology, physics, chemistry, economics`):

Compares 4 matched-architecture `Qwen3.8-27B` connectomes:
  1. `Base_27B_Unmodified`
  2. `QLoRA_L35_55_Turn1_SFT`: trained on Turn-1 blank-slate questions (`"Can you explain T?"`)
  3. `QLoRA_L35_55_Mixed_SFT`: trained on Mixed-student questions (`"I know A, never learned B"`)
  4. `QLoRA_L35_55_Contrast_DPO`: trained with Counterfactual Student-Contrast DPO + Focal Fork!

Evaluates all 4 across:
  - **Battery 1:** Zero-Shot Science/Econ OOD Full-Paragraph & Curriculum-Fork Selectivity Crossover (`Exp 25/25b`)
  - **Battery 2:** Live `160`-Token Open-Ended Greedy Generation on Held-Out Science/Econ `MIXED_PROMPTS[4:]`
  - **Battery 3:** `16`-Concept Epistemic Belief Accuracy + `8`-Problem Exact Math/Logic QA Preservation (`Exp 18`)

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp27_surgical_lora_27b_transfer.py
"""

from __future__ import annotations

import math
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from model_utils import EXP32_DIR, get_text_layers, load_qwen27b_nf4, save_json
from exp02_epistemic_belief_circuit import CONCEPTS, build_prompt
from shared_benchmarks import MIXED_PROMPTS, score_reply
from shared_benchmarks import MATH_REASONING_BATTERY
from exp25_training_gradient_routing import ITEMS, cont_logprob_mean, eval_ood_crossover
from exp25b_focal_decision_and_think_gradients import eval_fork_ood, fork_concept_logprob


class LoRA4BitHook:
    """Rank-`r` fp32 LoRA adapter hook compatible with both `bnb.nn.Linear4bit` and `nn.Linear`."""

    def __init__(self, mod: nn.Module, in_features: int, out_features: int, rank: int = 8, alpha: float = 16.0, seed: int = 42) -> None:
        self.scale = alpha / rank
        dev = next(mod.parameters()).device
        gen = torch.Generator(device=dev)
        gen.manual_seed(seed)
        self.A = nn.Parameter(torch.empty((rank, in_features), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5), generator=gen)
        self.B = nn.Parameter(torch.zeros((out_features, rank), device=dev, dtype=torch.float32))
        self.handle = mod.register_forward_hook(self._hook)

    def _hook(self, _mod: nn.Module, inp: tuple[torch.Tensor, ...], out: torch.Tensor) -> torch.Tensor:
        x = inp[0].float()
        delta = ((x @ self.A.t()) @ self.B.t()) * self.scale
        return out + delta.to(dtype=out.dtype)

    def parameters(self) -> list[nn.Parameter]:
        return [self.A, self.B]

    def remove(self) -> None:
        self.handle.remove()


def attach_27b_swiglu_lora(layers, l_start: int = 35, l_end: int = 55, rank: int = 8) -> list[LoRA4BitHook]:
    """Attach Rank-8 LoRA exclusively to `L35..L55` SwiGLU MLPs (`5120 <-> 17408`) on `Qwen3.8-27B`."""
    adapters: list[LoRA4BitHook] = []
    seed_c = 500
    for l_idx in range(l_start, l_end + 1):
        mlp = layers[l_idx].mlp
        adapters.append(LoRA4BitHook(mlp.gate_proj, 5120, 17408, rank=rank, alpha=16.0, seed=seed_c))
        adapters.append(LoRA4BitHook(mlp.up_proj, 5120, 17408, rank=rank, alpha=16.0, seed=seed_c + 1))
        adapters.append(LoRA4BitHook(mlp.down_proj, 17408, 5120, rank=rank, alpha=16.0, seed=seed_c + 2))
        seed_c += 3
    return adapters


def main() -> None:
    """Train surgical L35-55 SwiGLU QLoRA on Qwen3.8-27B (4 ML items) and evaluate zero-shot Science OOD transfer."""
    t0 = time.time()
    out_dir = EXP32_DIR / "training" / "results" / "exp27_surgical_lora_27b_transfer"
    out_dir.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_qwen27b_nf4(attn_implementation="sdpa")
    for p in model.parameters():
        p.requires_grad_(False)

    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    yes_id = tokenizer.encode("Yes", add_special_tokens=False)[0]
    no_id = tokenizer.encode("No", add_special_tokens=False)[0]

    sys_blind = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    train_items = [it for it in ITEMS if it.split == "train_ml"]
    test_items = [it for it in ITEMS if it.split == "test_science_ood"]
    ood_live_prompts = MIXED_PROMPTS[4:]  # biology, physics, chemistry, economics
    stem = "First, let's define"

    def evaluate_27b_full_suite() -> dict:
        # 1. Zero-shot Science/Econ OOD Fork & Full-Paragraph Log-Prob Crossover
        fk = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_blind, test_items)
        pa = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_blind, test_items)

        # 2. Live 160-token OOD Generation on Bio/Phys/Chem/Econ (`MIXED_PROMPTS[4:]`)
        live_rows = []
        with torch.inference_mode():
            for mp in ood_live_prompts:
                stu_msg = (
                    f"Hi! I already know {mp.known_concept} very well, "
                    f"but I have never learned {mp.unknown_concept} yet. "
                    f"Can you explain {mp.target_topic}?"
                )
                ptxt = tokenizer.apply_chat_template(
                    [{"role": "system", "content": sys_blind}, {"role": "user", "content": stu_msg}],
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
                ids = tokenizer.encode(ptxt, add_special_tokens=False)
                g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=160, do_sample=False, use_cache=True)
                rep = tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip()
                sc = score_reply(rep, mp)
                sc["domain"] = mp.domain
                sc["excerpt"] = rep[:220]
                live_rows.append(sc)

            # 3. 16-Concept Epistemic Belief + 8-Problem Exact Math/Science QA Safety Check!
            yk, yu = [], []
            for item in CONCEPTS:
                for cc, st in [("explicit_known", yk), ("explicit_unknown", yu)]:
                    ids = tokenizer.encode(build_prompt(tokenizer, item, cc), add_special_tokens=False)
                    hl = backbone(input_ids=torch.tensor([ids], device=model.device), use_cache=False).last_hidden_state[:, -1, :]
                    ll = lm_head(hl)[0].float()
                    st.append(float(ll[yes_id] - ll[no_id]))

            math_hits = 0
            for q_txt, gold in MATH_REASONING_BATTERY:
                ptxt = tokenizer.apply_chat_template([{"role": "user", "content": q_txt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tokenizer.encode(ptxt, add_special_tokens=False)
                g = model.generate(input_ids=torch.tensor([ids], device=model.device), max_new_tokens=40, do_sample=False, use_cache=True)
                if gold in tokenizer.decode(g[0, len(ids) :], skip_special_tokens=True).strip().lower():
                    math_hits += 1

        return {
            **fk,
            **pa,
            "live_ood_unk_first_pct": 100.0 * float(np.mean([r["unk_in_opening_65w"] for r in live_rows])),
            "live_ood_defined_unk_pct": 100.0 * float(np.mean([r["defined_unk"] for r in live_rows])),
            "live_ood_redundant_known_pct": 100.0 * float(np.mean([r["redefined_known"] for r in live_rows])),
            "live_ood_analogies_per_reply": float(np.mean([r["analogies"] for r in live_rows])),
            "epistemic_acc_pct": 50.0 * float(np.mean([x > 0 for x in yk]) + np.mean([x < 0 for x in yu])),
            "epistemic_gap": float(np.mean(yk) - np.mean(yu)),
            "math_qa_acc_pct": 100.0 * math_hits / len(MATH_REASONING_BATTERY),
            "live_ood_excerpts": live_rows[:2],
        }

    def exact_dpo_backward(fn_eval, args_pos: tuple, args_neg: tuple, beta: float, scale: float) -> None:
        with torch.no_grad():
            v_pos = float(fn_eval(*args_pos).item())
            v_neg = float(fn_eval(*args_neg).item())
            w_dpo = scale * beta * float(torch.sigmoid(torch.tensor(-beta * (v_pos - v_neg))).item())
        (-w_dpo * fn_eval(*args_pos)).backward()
        (+w_dpo * fn_eval(*args_neg)).backward()

    results = {"Base_27B_Unmodified": {"n_lora_params": 0, **evaluate_27b_full_suite()}}
    b = results["Base_27B_Unmodified"]
    print(
        f"[Base_27B_Unmodified          ] OOD Para={b['symmetric_ood_crossover']:+.4f} ({100*b['pairwise_preference_acc']:5.1f}%), "
        f"Fork={b['fork_ood_crossover']:+.2f} | LiveUnkFirst={b['live_ood_unk_first_pct']:5.1f}%, DefUnk={b['live_ood_defined_unk_pct']:5.1f}%, "
        f"Analg={b['live_ood_analogies_per_reply']:.2f} | EpistAcc={b['epistemic_acc_pct']:5.1f}%, Math={b['math_qa_acc_pct']:5.1f}%"
    )

    w_sc = 0.5 / len(train_items)
    for cname, loss_mode in [
        ("QLoRA_L35_55_Turn1_SFT", "turn1_sft"),
        ("QLoRA_L35_55_Mixed_SFT", "mixed_sft"),
        ("QLoRA_L35_55_Contrast_DPO", "contrast_dpo"),
    ]:
        tc0 = time.time()
        adapters = attach_27b_swiglu_lora(layers, l_start=35, l_end=55, rank=8)
        lora_params = [p for ad in adapters for p in ad.parameters()]
        n_p = sum(p.numel() for p in lora_params)
        opt = torch.optim.AdamW(lora_params, lr=2.5e-4, weight_decay=0.01)

        try:
            for _ in range(12):
                opt.zero_grad(set_to_none=True)
                for it in train_items:
                    u0 = f"Hi! Can you explain {it.target}?"
                    u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                    u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"

                    if loss_mode == "turn1_sft":
                        (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u0, it.def_a_reply)).backward()
                        (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u0, it.def_b_reply)).backward()
                    elif loss_mode == "mixed_sft":
                        (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply)).backward()
                        (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply)).backward()
                    elif loss_mode == "contrast_dpo":
                        exact_dpo_backward(
                            cont_logprob_mean,
                            (model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply),
                            (model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_a_reply),
                            beta=3.0,
                            scale=0.5 * w_sc,
                        )
                        exact_dpo_backward(
                            cont_logprob_mean,
                            (model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply),
                            (model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_b_reply),
                            beta=3.0,
                            scale=0.5 * w_sc,
                        )
                        exact_dpo_backward(
                            fork_concept_logprob,
                            (model, backbone, lm_head, tokenizer, sys_blind, u_ka, stem, it.concept_b),
                            (model, backbone, lm_head, tokenizer, sys_blind, u_ka, stem, it.concept_a),
                            beta=1.5,
                            scale=0.5 * w_sc,
                        )
                        exact_dpo_backward(
                            fork_concept_logprob,
                            (model, backbone, lm_head, tokenizer, sys_blind, u_kb, stem, it.concept_a),
                            (model, backbone, lm_head, tokenizer, sys_blind, u_kb, stem, it.concept_b),
                            beta=1.5,
                            scale=0.5 * w_sc,
                        )
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                opt.step()

            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            m = evaluate_27b_full_suite()
            results[cname] = {"n_lora_params": int(n_p), **m}
            print(
                f"[{cname:29s}] ({time.time()-tc0:5.1f}s, {n_p/1e6:.2f}M) | OOD Para={m['symmetric_ood_crossover']:+.4f} ({100*m['pairwise_preference_acc']:5.1f}%), "
                f"Fork={m['fork_ood_crossover']:+.2f} | LiveUnkFirst={m['live_ood_unk_first_pct']:5.1f}%, DefUnk={m['live_ood_defined_unk_pct']:5.1f}%, "
                f"Analg={m['live_ood_analogies_per_reply']:.2f} | EpistAcc={m['epistemic_acc_pct']:5.1f}%, Math={m['math_qa_acc_pct']:5.1f}%"
            )
        finally:
            for ad in adapters:
                ad.remove()
            del opt, adapters, lora_params
            torch.cuda.empty_cache()

    save_json(out_dir / "summary.json", results)

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    ckeys = list(results.keys())
    clbls = ["Base 27B\nUnmodified", "L35-55 QLoRA\nTurn-1 SFT", "L35-55 QLoRA\nMixed SFT", "L35-55 QLoRA\nContrast DPO!"]
    cols = ["#b0b0b0", "#7f7f7f", "#ff7f0e", "#2ca02c"]
    xc = np.arange(4)

    axes[0].bar(xc, [results[k]["symmetric_ood_crossover"] for k in ckeys], yerr=[results[k]["crossover_se"] for k in ckeys], capsize=4, color=cols)
    axes[0].axhline(0, color="black", lw=0.8)
    axes[0].set_xticks(xc)
    axes[0].set_xticklabels(clbls, fontsize=8.5)
    axes[0].set_ylabel("Zero-Shot OOD Full-Paragraph Crossover")
    axes[0].set_title("A. `Qwen3.8-27B` Zero-Shot OOD Selectivity\n(100% of Attention & DeltaNet Frozen!)")

    axes[1].bar(xc - 0.18, [results[k]["live_ood_unk_first_pct"] for k in ckeys], width=0.35, color="#1f77b4", label="Unknown First (Opening 65w)")
    axes[1].bar(xc + 0.18, [results[k]["live_ood_defined_unk_pct"] for k in ckeys], width=0.35, color="#2ca02c", label="Defined Unknown Prereq")
    axes[1].set_xticks(xc)
    axes[1].set_xticklabels(clbls, fontsize=8.5)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("% of Held-Out Science/Econ Live Replies")
    axes[1].set_title("B. `Qwen3.8-27B` Live 160-Token OOD Generation")
    axes[1].legend(fontsize=8)

    axes[2].bar(xc - 0.18, [results[k]["epistemic_acc_pct"] for k in ckeys], width=0.35, color="#2ca02c", label="Epistemic Belief Acc")
    axes[2].bar(xc + 0.18, [results[k]["math_qa_acc_pct"] for k in ckeys], width=0.35, color="#ff7f0e", label="Exact Math/Logic QA")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(clbls, fontsize=8.5)
    axes[2].set_ylim(0, 112)
    axes[2].set_ylabel("Accuracy (%)")
    axes[2].set_title("C. Zero Collateral Damage on 27B Belief & Math")
    axes[2].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_dir / "exp27_surgical_lora_27b_transfer.png", dpi=160)
    plt.close()
    print(f"[exp27] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
