"""Exp 25b: Solving Autoregressive Gradient Dilution — Focal Fork & `<think>` Inventory Training vs Full-Paragraph Loss.

Directly tests WHY Exp 25's sequence-averaged 35-token paragraph losses (`Turn1_SFT`, `Mixed_SFT`, and even
`Paragraph_Contrast_RL`) sent `<0.50x` gradient to the Epistemic Heads and achieved `~0.00` OOD transfer:

  **Autoregressive Exposure Dilution Hypothesis:**
  In a 35-to-800 token explanation (`"First, let's define softmax: softmax exponentiates each score..."`),
  once token #5 (`"softmax"`) is conditioned on, tokens #6..#800 are local factual definitions predicted
  from token #5 — **short-circuiting gradient flow back to the student's KV cache!**

Here on `Qwen/Qwen3.5-4B` (exact `bfloat16`), we train for `6` layerwise RMS-normalized steps on ONLY the `4`
ML/CS domains (`transformers, neural_nets, cs_dp, prob_bayes`) and evaluate **zero-shot OOD student-selectivity
transfer** on the `4` held-out non-ML science domains (`biology, physics, chemistry, economics`):

  1. `Regime1_FullParagraph_SFT`: sequence-averaged cross-entropy over full 35-token explanations
  2. `Regime2_FullParagraph_DPO`: sequence-averaged DPO over full 35-token explanations
  3. `Regime3_Focal_Curriculum_Fork`: token-level contrast ONLY on the 2-4 concept tokens at the curriculum fork!
  4. `Regime4_Think_Inventory_Plus_Fork`: supervises explicit `<think>` epistemic inventory + curriculum fork!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp25b_focal_decision_and_think_gradients.py
"""

from __future__ import annotations

import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from model_utils import EXP32_DIR, get_text_layers, save_json
from exp17_cross_scale_conservation import load_bf16_species
from exp25_training_gradient_routing import ITEMS, ContrastiveTeachingItem, cont_logprob_mean, eval_ood_crossover


def fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_p: str, u_msg: str, stem: str, concept_txt: str) -> torch.Tensor:
    """Differentiable mean log-probability of `concept_txt` tokens right after `stem`."""
    pref = (
        tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        + stem
    )
    p_ids = tokenizer.encode(pref, add_special_tokens=False)
    c_ids = tokenizer.encode(" " + concept_txt, add_special_tokens=False)
    full_ids = p_ids + c_ids
    hs = backbone(input_ids=torch.tensor([full_ids], device=model.device), use_cache=False).last_hidden_state[0, len(p_ids) - 1 : -1, :]
    lps = F.log_softmax(lm_head(hs).float(), dim=-1)
    tgt = torch.tensor(c_ids, dtype=torch.long, device=lps.device)
    return lps.gather(-1, tgt.unsqueeze(-1)).mean()


def eval_fork_ood(model, backbone, lm_head, tokenizer, sys_p: str, test_items: list[ContrastiveTeachingItem]) -> dict:
    """Evaluate zero-shot OOD curriculum-fork selectivity across the 4 held-out Science/Econ domains."""
    stem = "First, let's define"
    ka_list, kb_list = [], []
    with torch.inference_mode():
        for it in test_items:
            u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
            u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
            d_ka = float(
                (
                    fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_p, u_ka, stem, it.concept_b)
                    - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_p, u_ka, stem, it.concept_a)
                ).item()
            )
            d_kb = float(
                (
                    fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_p, u_kb, stem, it.concept_b)
                    - fork_concept_logprob(model, backbone, lm_head, tokenizer, sys_p, u_kb, stem, it.concept_a)
                ).item()
            )
            ka_list.append(d_ka)
            kb_list.append(d_kb)
    cv = np.array(ka_list) - np.array(kb_list)
    acc = 0.5 * float(np.mean([x > 0 for x in ka_list]) + np.mean([x < 0 for x in kb_list]))
    return {
        "fork_ood_crossover": float(cv.mean()),
        "fork_ood_se": float(cv.std(ddof=1) / np.sqrt(len(test_items))),
        "fork_ood_acc": acc,
    }


def main() -> None:
    """Compare Full-Paragraph vs Focal-Fork & Think-Inventory training on Qwen3.5-4B (bf16) with OOD evaluation."""
    t0 = time.time()
    out_dir = EXP32_DIR / "training" / "results" / "exp25b_focal_decision_and_think_gradients"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp17 = json.loads((EXP32_DIR / "results" / "exp17_cross_scale_conservation" / "summary.json").read_text())
    top5_4b = set((r["layer"], r["head"]) for r in exp17["species_bf16"]["Qwen3.5-4B"]["motif5_exact_autograd_4b"]["top5_autograd_heads"])

    model, tokenizer = load_bf16_species("Qwen--Qwen3.5-4B")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    full_layers = [i for i, lyr in enumerate(layers) if getattr(lyr, "block_type", "full_attention") == "full_attention"]
    n_q = int(backbone.config.num_attention_heads)
    h_dim = int(layers[full_layers[0]].self_attn.o_proj.in_features // n_q)

    backbone.embed_tokens.weight.requires_grad_(False)
    lm_head.weight.requires_grad_(False)
    trainable_params = [p for lyr in layers for p in lyr.parameters() if p.requires_grad]
    clean_cpu = [p.data.detach().cpu().clone() for p in trainable_params]

    sys_blind = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )
    train_items = [it for it in ITEMS if it.split == "train_ml"]
    test_items = [it for it in ITEMS if it.split == "test_science_ood"]
    stem = "First, let's define"

    base_fork = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_blind, test_items)
    base_para = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_blind, test_items)
    print(
        f"[exp25b] Base Unmodified Qwen3.5-4B | OOD Fork Crossover = {base_fork['fork_ood_crossover']:+.3f} "
        f"(acc={100*base_fork['fork_ood_acc']:.1f}%) | OOD Paragraph Crossover = {base_para['symmetric_ood_crossover']:+.4f} "
        f"(acc={100*base_para['pairwise_preference_acc']:.1f}%)"
    )

    regimes = [
        "Regime1_FullParagraph_SFT",
        "Regime2_FullParagraph_DPO",
        "Regime3_Focal_Curriculum_Fork",
        "Regime4_Think_Inventory_Plus_Fork",
    ]
    results = {"base_unmodified": {**base_fork, **base_para}}

    def exact_dpo_backward(fn_eval, args_pos: tuple, args_neg: tuple, beta: float, scale: float) -> None:
        """Exact chain-rule backward for `-scale * logsigmoid(beta * (pos - neg))` holding 1 graph at a time."""
        with torch.no_grad():
            v_pos = float(fn_eval(*args_pos).item())
            v_neg = float(fn_eval(*args_neg).item())
            w_dpo = scale * beta * float(torch.sigmoid(torch.tensor(-beta * (v_pos - v_neg))).item())
        (-w_dpo * fn_eval(*args_pos)).backward()
        (+w_dpo * fn_eval(*args_neg)).backward()

    for rname in regimes:
        tr0 = time.time()
        with torch.no_grad():
            for p, c_p in zip(trainable_params, clean_cpu):
                p.data.copy_(c_p.to(device=p.device, dtype=p.dtype))
        model.zero_grad(set_to_none=True)

        step0_epist_enrich = 0.0
        step0_mid_attn_pct = 0.0
        n_steps = 6
        lr_rms_step = 1.5e-4
        w_sc = 0.5 / len(train_items)

        for step in range(n_steps):
            model.zero_grad(set_to_none=True)
            for it in train_items:
                u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"

                if rname == "Regime1_FullParagraph_SFT":
                    (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply)).backward()
                    (-w_sc * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply)).backward()

                elif rname == "Regime2_FullParagraph_DPO":
                    exact_dpo_backward(
                        cont_logprob_mean,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_a_reply),
                        beta=4.0,
                        scale=w_sc,
                    )
                    exact_dpo_backward(
                        cont_logprob_mean,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_b_reply),
                        beta=4.0,
                        scale=w_sc,
                    )

                elif rname == "Regime3_Focal_Curriculum_Fork":
                    exact_dpo_backward(
                        fork_concept_logprob,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, stem, it.concept_b),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, stem, it.concept_a),
                        beta=2.0,
                        scale=w_sc,
                    )
                    exact_dpo_backward(
                        fork_concept_logprob,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, stem, it.concept_a),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, stem, it.concept_b),
                        beta=2.0,
                        scale=w_sc,
                    )

                elif rname == "Regime4_Think_Inventory_Plus_Fork":
                    inv_a_good = f"Student knows {it.concept_a}; missing {it.concept_b}. First, let's define {it.concept_b}"
                    inv_a_bad = f"Student knows {it.concept_b}; missing {it.concept_a}. First, let's define {it.concept_a}"
                    exact_dpo_backward(
                        cont_logprob_mean,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, inv_a_good),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_ka, inv_a_bad),
                        beta=2.5,
                        scale=w_sc,
                    )
                    exact_dpo_backward(
                        cont_logprob_mean,
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, inv_a_bad),
                        (model, backbone, lm_head, tokenizer, sys_blind, u_kb, inv_a_good),
                        beta=2.5,
                        scale=w_sc,
                    )

            if step == 0:
                with torch.no_grad():
                    tot_g2 = sum(float(p.grad.float().pow(2).sum().item()) for p in trainable_params if p.grad is not None)
                    mid_a_g2 = 0.0
                    ep_h, oth_h = [], []
                    for l in full_layers:
                        lyr = layers[l]
                        if 11 <= l <= 27:
                            mid_a_g2 += sum(float(p.grad.float().pow(2).sum().item()) for p in lyr.self_attn.parameters() if p.grad is not None)
                        go = lyr.self_attn.o_proj.weight.grad.float()
                        gq = lyr.self_attn.q_proj.weight.grad.float().view(n_q, h_dim * 2, -1)
                        for h in range(n_q):
                            hg2 = float(go[:, h * h_dim : (h + 1) * h_dim].pow(2).sum().item() + gq[h].pow(2).sum().item())
                            (ep_h if (l, h) in top5_4b else oth_h).append(hg2)
                    step0_epist_enrich = float(np.mean(ep_h) / max(np.mean(oth_h), 1e-12))
                    step0_mid_attn_pct = 100.0 * mid_a_g2 / max(tot_g2, 1e-12)

            with torch.no_grad():
                for p in trainable_params:
                    if p.grad is not None:
                        rms_g = float(torch.linalg.vector_norm(p.grad.detach(), ord=2).item()) / np.sqrt(p.numel())
                        p.data.add_(p.grad, alpha=-lr_rms_step / max(rms_g, 1e-8))

        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        fk = eval_fork_ood(model, backbone, lm_head, tokenizer, sys_blind, test_items)
        pa = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_blind, test_items)
        results[rname] = {
            "step0_top5_epistemic_head_grad_enrichment": step0_epist_enrich,
            "step0_mid_full_attn_grad_pct": step0_mid_attn_pct,
            **fk,
            **pa,
        }
        r = results[rname]
        print(
            f"  [{rname:34s}] ({time.time()-tr0:.1f}s) | EpistHeadEnrich={step0_epist_enrich:.2f}x (MidAttn={step0_mid_attn_pct:4.1f}%) | "
            f"OOD Fork={r['fork_ood_crossover']:+.3f} ({100*r['fork_ood_acc']:5.1f}%) | "
            f"OOD Full-Para={r['symmetric_ood_crossover']:+.4f} ({100*r['pairwise_preference_acc']:5.1f}%)"
        )

    save_json(out_dir / "summary.json", results)

    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    r_all = ["base_unmodified"] + regimes
    rlbls = ["Base\nUnmodified", "Full-Para\nSFT", "Full-Para\nDPO", "Focal Fork\nContrast!", "Think-Check\n+ Fork!"]
    cols = ["#b0b0b0", "#7f7f7f", "#ff7f0e", "#1f77b4", "#2ca02c"]

    axes[0].bar(range(4), [results[k]["step0_top5_epistemic_head_grad_enrichment"] for k in regimes], color=cols[1:])
    axes[0].axhline(1.0, color="black", ls="--", lw=0.8)
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(rlbls[1:], fontsize=8.5)
    axes[0].set_ylabel("Top-5 Epistemic Head Gradient Enrichment")
    axes[0].set_title("A. Focal Fork & Inventory Unblock Circuit Gradients")

    axes[1].bar(
        range(5),
        [results[k]["fork_ood_crossover"] for k in r_all],
        yerr=[results[k]["fork_ood_se"] for k in r_all],
        capsize=4,
        color=cols,
    )
    axes[1].axhline(0, color="black", lw=0.8)
    axes[1].set_xticks(range(5))
    axes[1].set_xticklabels(rlbls, fontsize=8)
    axes[1].set_ylabel("Zero-Shot Science OOD Fork Crossover")
    axes[1].set_title("B. OOD Curriculum-Fork Selectivity (`ML -> Science`)")

    axes[2].bar(range(5), [100 * results[k]["pairwise_preference_acc"] for k in r_all], color=cols)
    axes[2].axhline(50, color="black", ls="--", lw=0.8)
    axes[2].set_xticks(range(5))
    axes[2].set_xticklabels(rlbls, fontsize=8)
    axes[2].set_ylim(0, 108)
    axes[2].set_ylabel("Zero-Shot OOD Full-Paragraph Preference Acc (%)")
    axes[2].set_title("C. Transfer to Full 35-Token Science Explanations!")

    plt.tight_layout()
    plt.savefig(out_dir / "exp25b_focal_decision_and_think_gradients.png", dpi=160)
    plt.close()
    print(f"[exp25b] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
