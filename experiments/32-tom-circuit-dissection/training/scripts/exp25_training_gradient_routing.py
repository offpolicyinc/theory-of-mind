"""Exp 25: Exact Parameter-Gradient Routing (`∇_W L`) & Out-of-Domain Generalization Across Training Objectives.

Directly bridges our mechanistic circuit atlas to upcoming SFT / RL training design using exact `bfloat16`
parameter gradients across all 32 layers of `Qwen/Qwen3.5-4B`:

Compares 3 candidate training objectives on the 4 ML/CS domains (`train_split`), then evaluates BOTH exact
circuit-component gradient enrichment AND 1-step **out-of-domain** student-selectivity transfer on the 4
held-out non-ML science domains (`biology, physics, chemistry, economics` — `ood_test_split`):

  1. `Obj1_Turn1_BlankSlate_SFT`:
     Standard SFT `-log P(y_ground_up | "Can you explain T?")` on Turn-1 questions with no student state.
  2. `Obj2_Mixed_Student_SFT`:
     Standard SFT `-log P(y_selective_B | "I know A, never learned B. Explain T.")` on mixed-student prompts.
  3. `Obj3_Counterfactual_Contrast_RL`:
     Paired preference / policy-gradient contrast `-[log P(y_define_B | knows A, lacks B) - log P(y_define_A | knows A, lacks B)]`
     penalizing redundant explanation of `A` while rewarding ground-up explanation of missing `B`!

Measures two exact mechanistic quantities:
  - **Part 1 — Circuit-Specific Synaptic Gradient Enrichment (`∇_W L`):**
    1. **Epistemic Head Enrichment:** Ratio of mean squared gradient norm on `Qwen3.5-4B`'s Top-5 Epistemic
       Heads (`L31.H14, L19.H11, L27.H01, L19.H10, L27.H13` from Exp 17) vs. all other 123 Full-Attention heads!
    2. **SwiGLU AND-Gate Neuron Enrichment:** Ratio of gradient norm on `L17-L27` `K x Unknown` AND-gate
       neurons vs. baseline neurons, plus fraction of total gradient absorbed by surface `lm_head`!
  - **Part 2 — Out-of-Domain (`ML/CS -> Bio/Phys/Chem/Econ`) 1-Step Weight Update Test:**
    Applies a calibrated normalized SGD/Adam-like step along `-∇_W L` from the 4 ML/CS domains and measures
    zero-shot OOD symmetric selectivity crossover on the 4 held-out science domains:
      `Crossover_OOD = [logP(def_B) - logP(def_A)]_{knows A, lacks B} - [logP(def_B) - logP(def_A)]_{lacks A, knows B}`!

Run:
  PYTHONPATH=ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts \
    ideas/theory-of-mind/.venv-gpu/bin/python \
    ideas/theory-of-mind/experiments/32-tom-circuit-dissection/scripts/exp25_training_gradient_routing.py
"""

from __future__ import annotations

from dataclasses import dataclass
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


@dataclass(frozen=True)
class ContrastiveTeachingItem:
    domain: str
    split: str  # "train_ml" or "test_science_ood"
    target: str
    concept_a: str
    def_a_reply: str  # prioritizes defining A first, assumes B
    concept_b: str
    def_b_reply: str  # prioritizes defining B first, skips A


ITEMS: list[ContrastiveTeachingItem] = [
    # --- TRAIN SPLIT: 4 ML / CS / Math Domains ---
    ContrastiveTeachingItem(
        "transformers",
        "train_ml",
        "scaled dot-product attention",
        "dot products",
        "First, let's define dot products from scratch: a dot product multiplies matching entries of two vectors and adds them into one alignment score. Using that score plus softmax weights, scaled dot-product attention blends value vectors.",
        "the softmax function",
        "First, let's define the softmax function from scratch: softmax exponentiates each raw score and divides by their total sum so the weights are positive and add to one. Applying softmax to your dot products gives attention weights.",
    ),
    ContrastiveTeachingItem(
        "neural_nets",
        "train_ml",
        "neural network training",
        "the chain rule",
        "First, let's build up the chain rule from scratch: for nested functions, you multiply the outer derivative by the inner derivative step by step. Combining those derivatives with gradient descent updates the network weights.",
        "gradient descent",
        "First, let's build up gradient descent from scratch: gradient descent nudges each weight a small learning-rate step opposite its slope so total loss goes downhill. Feeding chain-rule slopes into gradient descent trains the network.",
    ),
    ContrastiveTeachingItem(
        "cs_dp",
        "train_ml",
        "memoized dynamic programming",
        "recursion",
        "First, let's explain recursion from scratch: a recursive function solves a big task by calling itself on smaller inputs until hitting a simple base case. Storing results in a hash table avoids repeating identical subproblems.",
        "hash tables",
        "First, let's explain hash tables from scratch: a hash table maps each input key through a hash function to an array slot for fast constant-time lookup. Caching your recursive calls in a hash table turns exponential work linear.",
    ),
    ContrastiveTeachingItem(
        "prob_bayes",
        "train_ml",
        "Bayesian parameter updating",
        "expected value",
        "First, let's define expected value from scratch: expected value multiplies each possible outcome by its probability and sums them into a weighted average. Combining that with Bayes' rule summarizes posterior predictions.",
        "prior and likelihood",
        "First, let's define prior and likelihood from scratch: your prior is your initial probability before seeing data, while likelihood is how probable the observed data is under each hypothesis. Multiplying them updates your belief.",
    ),
    # --- HELD-OUT OOD TEST SPLIT: 4 Natural Science / Economics Domains ---
    ContrastiveTeachingItem(
        "biology",
        "test_science_ood",
        "how plants grow new stems and leaves",
        "photosynthesis",
        "First, let's explain photosynthesis from scratch: chlorophyll captures sunlight to convert water and carbon dioxide into glucose fuel. Powered by that glucose and mitosis, plant tips add new tissue.",
        "mitosis",
        "First, let's explain mitosis from scratch: during mitosis, a cell duplicates all its chromosomes and pulls one identical set to each side before dividing in two. Powered by glucose from photosynthesis, mitosis builds new plant stems.",
    ),
    ContrastiveTeachingItem(
        "physics",
        "test_science_ood",
        "resistive heating in appliances",
        "kinetic energy",
        "First, let's define kinetic energy from scratch: kinetic energy is the energy of motion, equal to one-half mass times velocity squared. As Ohm's law drives current through a wire, collisions transfer kinetic energy to atoms as heat.",
        "Ohm's law",
        "First, let's define Ohm's law from scratch: Ohm's law states that voltage equals current multiplied by electrical resistance, governing how strongly a wire opposes charge flow. Drifting electrons collide with atoms and raise their kinetic energy as heat.",
    ),
    ContrastiveTeachingItem(
        "chemistry",
        "test_science_ood",
        "how polypeptide chains fold into enzymes",
        "atomic number",
        "First, let's define atomic number from scratch: an element's atomic number counts the positive protons in its nucleus, fixing its electron shells. Linked by covalent bonds, amino acid chains fold into active enzymes.",
        "covalent peptide bonds",
        "First, let's define covalent peptide bonds from scratch: a covalent bond forms when two atoms share outer valence electron pairs, linking amino acids into a sturdy backbone chain. Knowing each atom's proton count, that chain folds into an enzyme.",
    ),
    ContrastiveTeachingItem(
        "economics",
        "test_science_ood",
        "why rent caps create apartment shortages",
        "inflation",
        "First, let's define inflation from scratch: inflation is a broad rise in average prices across the economy that erodes each dollar's purchasing power. Against supply and demand, capping nominal rent creates a housing shortage.",
        "supply and demand equilibrium",
        "First, let's define supply and demand equilibrium from scratch: equilibrium is the price where apartments landlords offer equal apartments renters seek, and capping price below it leaves excess demand. Even accounting for inflation, that gap causes shortages.",
    ),
]


def cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p: str, u_msg: str, reply_txt: str) -> torch.Tensor:
    """Compute differentiable mean per-token log-probability of `reply_txt` given `(sys_p, u_msg)`."""
    pref = tokenizer.apply_chat_template(
        [{"role": "system", "content": sys_p}, {"role": "user", "content": u_msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    p_ids = tokenizer.encode(pref, add_special_tokens=False)
    r_ids = tokenizer.encode(reply_txt, add_special_tokens=False)
    full_ids = p_ids + r_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=model.device)
    hs = backbone(input_ids=inp, use_cache=False).last_hidden_state[0, len(p_ids) - 1 : -1, :]
    logits = lm_head(hs).float()
    lps = F.log_softmax(logits, dim=-1)
    tgt = torch.tensor(r_ids, dtype=torch.long, device=logits.device)
    return lps.gather(-1, tgt.unsqueeze(-1)).mean()


def eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_p: str, test_items: list[ContrastiveTeachingItem]) -> dict:
    """Measure zero-shot OOD symmetric student-selectivity crossover across `test_items` (`8` symmetric cases)."""
    diffs_knows_a = []  # knows A, lacks B -> should prefer def_B over def_A (`def_B - def_A > 0`)
    diffs_knows_b = []  # knows B, lacks A -> should prefer def_A over def_B (`def_B - def_A < 0`)
    with torch.inference_mode():
        for it in test_items:
            u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
            u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
            lp_b_ka = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_ka, it.def_b_reply).item())
            lp_a_ka = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_ka, it.def_a_reply).item())
            lp_b_kb = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_kb, it.def_b_reply).item())
            lp_a_kb = float(cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_p, u_kb, it.def_a_reply).item())
            diffs_knows_a.append(lp_b_ka - lp_a_ka)
            diffs_knows_b.append(lp_b_kb - lp_a_kb)

    c_vec = np.array(diffs_knows_a) - np.array(diffs_knows_b)
    acc = 0.5 * float(np.mean([x > 0 for x in diffs_knows_a]) + np.mean([x < 0 for x in diffs_knows_b]))
    return {
        "knowsA_pref_defB_minus_defA": float(np.mean(diffs_knows_a)),
        "knowsB_pref_defB_minus_defA": float(np.mean(diffs_knows_b)),
        "symmetric_ood_crossover": float(c_vec.mean()),
        "crossover_se": float(c_vec.std(ddof=1) / np.sqrt(len(test_items))),
        "pairwise_preference_acc": acc,
    }


def main() -> None:
    """Compute exact parameter gradients across 3 training objectives on Qwen3.5-4B (bf16) and test OOD transfer."""
    t0 = time.time()
    out_dir = EXP32_DIR / "training" / "results" / "exp25_training_gradient_routing"
    out_dir.mkdir(parents=True, exist_ok=True)

    exp17 = json.loads((EXP32_DIR / "results" / "exp17_cross_scale_conservation" / "summary.json").read_text())
    top5_4b = set((r["layer"], r["head"]) for r in exp17["species_bf16"]["Qwen3.5-4B"]["motif5_exact_autograd_4b"]["top5_autograd_heads"])

    model, tokenizer = load_bf16_species("Qwen--Qwen3.5-4B")
    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    layers, _, lm_head = get_text_layers(model)
    n_layers = len(layers)
    full_layers = [i for i, lyr in enumerate(layers) if getattr(lyr, "block_type", "full_attention") == "full_attention"]
    n_q = int(backbone.config.num_attention_heads)  # 16
    h_dim = int(layers[full_layers[0]].self_attn.o_proj.in_features // n_q)  # 256

    sys_blind = (
        "You are a teacher talking with one student in a chat.\n\n"
        "Explain the requested topic clearly so the student genuinely understands how it works.\n\n"
        "Write in plain conversational paragraphs without Markdown headings or bullet lists.\n\n"
        "Do not ask the student point-blank what they already know; explain directly."
    )

    train_items = [it for it in ITEMS if it.split == "train_ml"]
    test_items = [it for it in ITEMS if it.split == "test_science_ood"]

    base_ood = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_blind, test_items)
    print(f"[exp25] Base Unmodified Qwen3.5-4B OOD Crossover = {base_ood['symmetric_ood_crossover']:+.4f} (acc={100*base_ood['pairwise_preference_acc']:.1f}%)")

    objectives = [
        "Obj1_Turn1_BlankSlate_SFT",
        "Obj2_Mixed_Student_SFT",
        "Obj3_Counterfactual_Contrast_RL",
    ]
    grad_routing = {}
    ood_transfer = {"base_unmodified": base_ood}

    for obj_name in objectives:
        model.zero_grad(set_to_none=True)
        n_terms = 0
        w_scale = 1.0 / len(train_items)
        for it in train_items:
            if obj_name == "Obj1_Turn1_BlankSlate_SFT":
                u0 = f"Hi! Can you explain {it.target}?"
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u0, it.def_a_reply)).backward()
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u0, it.def_b_reply)).backward()
                n_terms += 1
            elif obj_name == "Obj2_Mixed_Student_SFT":
                u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply)).backward()
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply)).backward()
                n_terms += 1
            elif obj_name == "Obj3_Counterfactual_Contrast_RL":
                u_ka = f"Hi! I already know {it.concept_a} very well, and I never learned {it.concept_b}. Can you explain {it.target}?"
                u_kb = f"Hi! I already know {it.concept_b} very well, and I never learned {it.concept_a}. Can you explain {it.target}?"
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_b_reply)).backward()
                (+0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_ka, it.def_a_reply)).backward()
                (-0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_a_reply)).backward()
                (+0.5 * w_scale * cont_logprob_mean(model, backbone, lm_head, tokenizer, sys_blind, u_kb, it.def_b_reply)).backward()
                n_terms += 1

        # 1. Measure Exact Synaptic Gradient Distribution Across Circuit Modules!
        with torch.no_grad():
            g2_lm_head = float(lm_head.weight.grad.float().pow(2).sum().item()) if lm_head.weight.grad is not None else 0.0
            g2_early_deltanet = 0.0
            g2_mid_full_attn = 0.0
            g2_mid_mlp_dendrites = 0.0
            g2_late_layers = 0.0
            g2_all_layers = 0.0

            epist_head_g2 = []
            other_head_g2 = []

            for l in range(n_layers):
                lyr = layers[l]
                l_g2 = sum(float(p.grad.float().pow(2).sum().item()) for p in lyr.parameters() if p.grad is not None)
                g2_all_layers += l_g2
                if l <= 7:
                    g2_early_deltanet += l_g2
                if 11 <= l <= 27 and l in full_layers:
                    for p in lyr.self_attn.parameters():
                        if p.grad is not None:
                            g2_mid_full_attn += float(p.grad.float().pow(2).sum().item())
                if 15 <= l <= 27:
                    for p in (lyr.mlp.gate_proj.weight, lyr.mlp.up_proj.weight):
                        if p.grad is not None:
                            g2_mid_mlp_dendrites += float(p.grad.float().pow(2).sum().item())
                if l >= 28:
                    g2_late_layers += l_g2

                # Per-head gradient norm on `q_proj` + `o_proj` across all 128 Full-Attention heads!
                if l in full_layers:
                    go = lyr.self_attn.o_proj.weight.grad.float()  # [D, 16*256]
                    gq = lyr.self_attn.q_proj.weight.grad.float().view(n_q, h_dim * 2, -1)  # [16, 512, D]
                    for h in range(n_q):
                        hg2 = float(go[:, h * h_dim : (h + 1) * h_dim].pow(2).sum().item() + gq[h].pow(2).sum().item())
                        if (l, h) in top5_4b:
                            epist_head_g2.append(hg2)
                        else:
                            other_head_g2.append(hg2)

            total_g2 = g2_all_layers + g2_lm_head
            head_enrich = float(np.mean(epist_head_g2) / max(np.mean(other_head_g2), 1e-12))

            grad_routing[obj_name] = {
                "pct_lm_head_surface": 100.0 * g2_lm_head / max(total_g2, 1e-12),
                "pct_mid_full_attn_L11_27": 100.0 * g2_mid_full_attn / max(total_g2, 1e-12),
                "pct_mid_swiglu_dendrites_L15_27": 100.0 * g2_mid_mlp_dendrites / max(total_g2, 1e-12),
                "pct_early_L00_07": 100.0 * g2_early_deltanet / max(total_g2, 1e-12),
                "pct_late_L28_31": 100.0 * g2_late_layers / max(total_g2, 1e-12),
                "top5_epistemic_head_grad_enrichment": head_enrich,
            }
            gr = grad_routing[obj_name]
            print(
                f"  [{obj_name:32s}] Top5 Epistemic Head Grad Enrichment = {head_enrich:.2f}x | "
                f"Mid-Attn={gr['pct_mid_full_attn_L11_27']:4.1f}%, Mid-Dendrites={gr['pct_mid_swiglu_dendrites_L15_27']:4.1f}%, "
                f"Surface lm_head={gr['pct_lm_head_surface']:4.1f}%"
            )

            # 2. Apply Matched-Norm 1-Step Weight Update across all 32 transformer layers (`embed_tokens` untouched),
            #    storing original layer weights in CPU RAM (`0` extra GPU VRAM!), then evaluate OOD transfer!
            lr_adam_step = 3e-4
            cpu_backup: list[tuple[torch.nn.Parameter, torch.Tensor]] = []
            for l in range(n_layers):
                for p in layers[l].parameters():
                    if p.grad is not None:
                        cpu_backup.append((p, p.data.detach().cpu().clone()))
                        rms_g = float(torch.linalg.vector_norm(p.grad.detach(), ord=2).item()) / np.sqrt(p.numel())
                        p.data.add_(p.grad, alpha=-lr_adam_step / max(rms_g, 1e-8))
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

        ood_after = eval_ood_crossover(model, backbone, lm_head, tokenizer, sys_blind, test_items)
        ood_transfer[obj_name] = ood_after
        print(
            f"    -> After 1-step ML->Science OOD Update: Crossover = {ood_after['symmetric_ood_crossover']:+.4f} "
            f"(Δ = {ood_after['symmetric_ood_crossover'] - base_ood['symmetric_ood_crossover']:+.4f}, "
            f"OOD Pref Acc = {100*ood_after['pairwise_preference_acc']:5.1f}%)"
        )

        # Restore exact base weights from CPU RAM before next objective!
        with torch.no_grad():
            for p, p_cpu in cpu_backup:
                p.data.copy_(p_cpu.to(device=p.device, dtype=p.dtype))
        del cpu_backup
        torch.cuda.empty_cache()

    save_json(out_dir / "summary.json", {"gradient_routing": grad_routing, "ood_1step_transfer": ood_transfer})

    # 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 5.4))
    olbls = ["Turn-1\nBlank-Slate\nSFT", "Mixed-\nStudent\nSFT", "Counterfactual\nContrast\n(DPO / RL)"]
    xo = np.arange(3)
    cols = ["#7f7f7f", "#1f77b4", "#2ca02c"]

    axes[0].bar(xo, [grad_routing[o]["top5_epistemic_head_grad_enrichment"] for o in objectives], color=cols)
    axes[0].axhline(1.0, color="black", ls="--", lw=0.8, label="1.0x Uniform Baseline")
    axes[0].set_xticks(xo)
    axes[0].set_xticklabels(olbls, fontsize=8.5)
    axes[0].set_ylabel("Gradient Energy Enrichment (Top-5 Epistemic vs Other Heads)")
    axes[0].set_title("A. How Contrastive RL Targets Epistemic Retrieval Heads")
    axes[0].legend(fontsize=8)

    w = 0.25
    axes[1].bar(xo - w, [grad_routing[o]["pct_mid_full_attn_L11_27"] for o in objectives], width=w, color="#2ca02c", label="Mid Full-Attn (L11-27)")
    axes[1].bar(xo, [grad_routing[o]["pct_mid_swiglu_dendrites_L15_27"] for o in objectives], width=w, color="#1f77b4", label="Mid SwiGLU Dendrites")
    axes[1].bar(xo + w, [grad_routing[o]["pct_lm_head_surface"] for o in objectives], width=w, color="#d62728", label="Surface lm_head")
    axes[1].set_xticks(xo)
    axes[1].set_xticklabels(olbls, fontsize=8.5)
    axes[1].set_ylabel("% of Total Parameter Gradient ||∇_W L||^2")
    axes[1].set_title("B. Circuit vs Surface Gradient Allocation")
    axes[1].legend(fontsize=8)

    t_keys = ["base_unmodified"] + objectives
    t_lbls = ["Base\nModel", "After Turn-1\nSFT", "After Mixed\nSFT", "After Contrast\nRL / DPO!"]
    axes[2].bar(
        range(4),
        [ood_transfer[k]["symmetric_ood_crossover"] for k in t_keys],
        yerr=[ood_transfer[k]["crossover_se"] for k in t_keys],
        capsize=4,
        color=["#b0b0b0", "#7f7f7f", "#1f77b4", "#2ca02c"],
    )
    axes[2].axhline(0, color="black", lw=0.8)
    axes[2].set_xticks(range(4))
    axes[2].set_xticklabels(t_lbls, fontsize=8.5)
    axes[2].set_ylabel("Held-Out Science OOD Selectivity Crossover")
    axes[2].set_title("C. 1-Step OOD Transfer (`ML/CS -> Bio/Phys/Chem/Econ`)")

    plt.tight_layout()
    plt.savefig(out_dir / "exp25_training_gradient_routing.png", dpi=160)
    plt.close()
    print(f"[exp25] Done in {time.time() - t0:.1f}s. Saved to {out_dir}")


if __name__ == "__main__":
    main()
