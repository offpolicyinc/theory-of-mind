# Surgical Circuit Training & Design Rules for `main`

For the base-model Theory-of-Mind circuit and visual schematic, see [../README.md](../README.md) and [../tom_circuit_overview.html](../tom_circuit_overview.html). Condensed experiment notes live in [../LAB_LOG.md](../LAB_LOG.md).

## What Training Physically Changes in Plain English

Unmodified `Qwen/Qwen3.8-27B` already builds the period `.` mastery scorecard (`L00–L31`), reads that scorecard at `100%` accuracy (`L27–L47`), and ranks concepts from elementary to advanced (`u_depth`). Unmodified `Qwen` fails at single-pass teaching because seeing the word `"A"` inside `"I already know A"` primes `Qwen` (`+4.11` Nats) to define `A` anyway, and static vector steering (`+K_vec`) cannot suppress `Known A` without `<think>`.

Updating just `0.044%` of `Qwen3.8-27B` (`11.89M` parameters in `L35–L55`: `Full-Attention` `o_proj` output matrices plus `SwiGLU` `MLP`s) wires a **concept-specific inhibitory brake** that pushes `Known A` below zero (`-0.46` Nats) while keeping missing prerequisite `B` high (`+7.92` Nats). Because the upstream `.` scorecard and difficulty ruler already exist in `Base 27B`, **one single contrasting sentence pair (`N = 1`: linear algebra only, zero Science or coding words)** unlocks `100%` accuracy on held-out Science topics, and `N = 4` pairs unlock `100%` on held-out `conduit` codebase onboarding.

---

## Surgical Training Pipeline Schematic

```
+------------------------------------------------------------------+
| 1. COUNTERFACTUAL STUDENT PAIRS (Generic ML Text Only)           |
| Pairs two opposite students on the same target T ("knows A,      |
| lacks B" vs "lacks A, knows B"), mixing "I" and "Alice / Bob".   |
| Outputs: Contrastive DPO + Fork credit + Misconception pairs.    |
+------------------------------------------------------------------+
                                 |
                                 v
+------------------------------------------------------------------+
| 2. SURGICAL L35-L55 PLASTICITY (0.044% of Qwen3.8-27B)           |
| Freezes L00-L34, all 48 DeltaNet layers, and Q/K/V; updates      |
| only L35-L55 Full-Attention o_proj (W_O) + SwiGLU MLPs.          |
| Outputs: -4.6-Nat brake on Known A; +10.9-Nat classroom routing. |
+------------------------------------------------------------------+
                                 |
                                 v
+------------------------------------------------------------------+
| 3. UNMERGED SIDECAR SERVING & ACTIVE-SENSING GATE                |
| Serves adapter in bf16/fp32 (never folded into 4-bit NF4) and    |
| asks 1 check question first when u_Observed^pure shows Turn 1.   |
| Outputs: 84.5%-84.8% 10-suite score, 100% Python exec(), 0 bleed.|
+------------------------------------------------------------------+
```

![Ten-Suite Zero-Shot Benchmark](results/exp106_complete_4ml_additive_classroom_pareto_record/exp106_pareto_record_10suite.png)

---

## Frozen Single-Checkpoint `10`-Suite Zero-Shot Benchmark

Every checkpoint below trained for `12` steps **only on generic English ML examples** (`zero` Science, Economics, `conduit`, Mandarin, Spanish, or Python coding tokens) and was evaluated frozen across all `10` suites:

| Zero-Shot Suite (`Qwen3.8-27B`) | `Base 27B` (`0M`) | [Exp 67 SwiGLU](results/exp67_master_consolidated_adapter_8suite_benchmark/master_surgical_lora_L35_55_r8.pt) (`11.35M`) | [Exp 90b W_O+SwiGLU](results/exp90b_qkv_frozen_wo_plus_swiglu_10suite_synthesis/ultimate_wo_swiglu_L35_55_r8.pt) (`"I"` `<think>`) | [Exp 90 Joint](results/exp90_grand_final_10suite_champion_checkpoint/champion_joint_L35_55_r8.pt) (`"I"` `<think>`) | [Exp 104 Split](results/exp104_pronoun_balanced_think_restores_100pct_classroom_and_10suite_record/grand_champion_pronoun_balanced_L35_55_r8.pt) (`2 "I" + 2 Class`) | [Exp 106 Additive](results/exp106_complete_4ml_additive_classroom_pareto_record/pareto_record_wo_swiglu_L35_55_r8.pt) (`4 "I" + Class`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Science & Economics OOD (`Acc` / `Nats`)** | `62.5%` / `+0.25` | `100%` / `+1.85` | `100%` / **`+3.21`** | `100%` / `+2.24` | `100%` / `+2.41` | **`100%`** / `+2.23` |
| **2. `conduit` Codebase OOD (`Acc` / `Nats`)** | `62.5%` / `+0.18` | `100%` / `+1.57` | `100%` / **`+2.34`** | `100%` / `+1.82` | `87.5%` / `+1.89` | **`100%`** / `+1.70` |
| **3. Mandarin + Spanish Science OOD** | `75.0%` | **`91.7%`** | **`91.7%`** | **`91.7%`** | **`91.7%`** | **`91.7%`** |
| **4. Intra-Concept Facets (`Acc` / `Nats`)** | `75.0%` / `+0.19` | `75.0%` / `+0.41` | `75.0%` / **`+0.45`** | `75.0%` / `+0.34` | `75.0%` / `+0.38` | `75.0%` / `+0.39` |
| **5. `10` Active Misconceptions (`Refute / Joint`)** | `90%` / `70%` | `90%` / `70%` | **`100%`** / `80%` | **`100% / 100%`** | `90%` / `80%` | **`100%`** / `80%` |
| **6. `20` Scrambled `4`-Rung Frontier (`Acc`)** | `70.0%` | `80.0%` | `80.0%` | `80.0%` | **`85.0%`** | `80.0%` |
| **7. `2`-Student `Alice/Bob` Classroom (`Acc / Nats`)** | `100%` / `+0.98` | `100%` / `+7.71` | `75%` / `+6.17` | `75%` / `+5.43` | `100%` / `+10.52` | **`100%` / `+10.90`** |
| **8. Unseeded `<think>` Unnamed Prereqs (`Def%`)** | `12.5%` | **`37.5%`** | `25.0%` | `12.5%` | `12.5%` | `25.0%` |
| **9. Live Python `exec()` Tests (`Pass / Bleed`)** | `100% / 0%` | `100% / 0%` | `100% / 0%` | `100% / 0%` | `100% / 0%` | **`100% / 0%`** |
| **10. Epistemic (`16`) + Math QA (`8`) (`Mean`)** | `93.8%` | `93.8%` | `93.8%` | `93.8%` | `93.8%` | `93.8%` |
| **`10`-Suite Unweighted Mean (`%`)** | `72.13%` | **`84.79%`** | `82.04%` | `82.79%` | `82.54%` | **`84.54%`** |

---

## Nine Training Rules for `main`

1. **Freeze `L00–L34`, all `48` `DeltaNet` layers, and `Q/K/V`; train `L35–L55` `Full-Attention` `o_proj` (`W_O`) plus `SwiGLU` `MLP`s:** Preserves the upstream `.` scorecard and captures `99.5%` of attention Fork gain in `0.54M` `o_proj` parameters alongside `11.35M` `SwiGLU` parameters (`down_proj` carrying `-3.82` Nats of the brake).
2. **Never fold surgical `LoRA` deltas back into `4`-bit `NF4` weights:** Because `||ΔW||_F / ||W_base||_F = 0.61%`, rounding into `4`-bit `NF4` erases `97.4%` of gain (`+1.85 → +0.29` Nats); keep `bf16/fp32` sidecars (`~50 MB`) or merge into `16`-bit weights.
3. **Train on contrasting student pairs on the same target `T`, never blank-slate Turn-1 `SFT`:** Contrasting `knows A, lacks B` against `lacks A, knows B` wires the brake against `Known A` (`whereas blank-slate SFT drops Science to 50% chance`).
4. **Include literal-prose regularization, Turn-2 synthesis, and misconception refutation pairs:** Suppresses hand-wavy analogies, stops endless `"First, let's define"` loops once prerequisites are met, and yields `100%` explicit misconception refutation.
5. **Mix `"I"` and `"Alice / Bob"` additively without dropping below `N = 4` single-student pairs:** Keeps `100%` `conduit` accuracy alongside `100%` two-student classroom routing (`+10.90` Nats).
6. **Ask one check question first on blind Turn-1 prompts (`u_Observed^pure < τ`):** Stamps a `.` slot into memory before lecturing, raising `5`-way hidden-frontier targeting from `20%` to `68%`.
7. **Avoid rigid `<think>` template `RPO`:** Letting native `<think>` run freely doubles spontaneous unnamed-prerequisite grounding (`12.5% → 25.0%–37.5%`).
8. **Truncate unread assistant tails after student interruptions:** Removes `80%` of false self-assumed mastery when a student stops reading mid-reply.
9. **Grade off-policy `GRPO` rollouts in `1` token via `Base 27B`'s own `Yes/No` belief reader (`Circuit-PRM`):** Ranks candidate rollouts at `100%` (`16/16`) `4`-way accuracy with zero generated judge tokens.

---

## Core Training Scripts (`training/scripts/` — `9` Files)

- **Gradient Routing & `W_O + SwiGLU` Plasticity:** [exp25_training_gradient_routing.py](scripts/exp25_training_gradient_routing.py), [exp25b_focal_decision_and_think_gradients.py](scripts/exp25b_focal_decision_and_think_gradients.py), [exp27_surgical_lora_27b_transfer.py](scripts/exp27_surgical_lora_27b_transfer.py), [exp87_presynaptic_attention_submatrix_and_head_tomography.py](scripts/exp87_presynaptic_attention_submatrix_and_head_tomography.py), [exp103_one_pair_sample_complexity_and_gabaergic_matrix_locus.py](scripts/exp103_one_pair_sample_complexity_and_gabaergic_matrix_locus.py) — [exp87 figure](results/exp87_presynaptic_attention_submatrix_and_head_tomography/exp87_presynaptic_submatrix_and_head_tomography.png), [exp103 figure](results/exp103_one_pair_sample_complexity_and_gabaergic_matrix_locus/exp103_one_pair_and_gabaergic_locus.png)
- **`NF4` Folding, `1`-Token `Circuit-PRM` `GRPO` & `10`-Suite Checkpoints:** [exp67_master_consolidated_adapter_8suite_benchmark.py](scripts/exp67_master_consolidated_adapter_8suite_benchmark.py), [exp69_pronoun_deconfounded_uobserved_and_nf4_weight_folding.py](scripts/exp69_pronoun_deconfounded_uobserved_and_nf4_weight_folding.py), [exp80_circuit_prm_self_supervised_grpo.py](scripts/exp80_circuit_prm_self_supervised_grpo.py), [exp106_complete_4ml_additive_classroom_pareto_record.py](scripts/exp106_complete_4ml_additive_classroom_pareto_record.py) — [exp69 figure](results/exp69_pronoun_deconfounded_uobserved_and_nf4_weight_folding/exp69_deconfounded_router_and_nf4_folding.png), [exp80 figure](results/exp80_circuit_prm_self_supervised_grpo/exp80_circuit_prm_self_grpo.png), [exp106 figure](results/exp106_complete_4ml_additive_classroom_pareto_record/exp106_pareto_record_10suite.png)
