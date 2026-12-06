# Experiment 32 — Theory of Mind Circuit in Qwen

For the visual SVG schematic, open [tom_circuit_overview.html](tom_circuit_overview.html). For surgical weight compilation, `10`-suite benchmarks, saved `.pt` checkpoints, and the `9` training rules for `main`, see [training/README.md](training/README.md). Condensed experiment notes live in [LAB_LOG.md](LAB_LOG.md).

## How the Circuit Works in Plain English

`Qwen/Qwen3.8-27B` (`64` layers: `48` linear-attention `Gated DeltaNet` layers plus `16` grouped-query `Full-Attention` layers) tracks what each person knows on the period `.` at the end of every sentence (`"one belief, two consumers"`). Unmodified `Qwen` answers `Yes/No` belief questions at `100%` accuracy yet stumbles when explaining for two separate reasons: on unmentioned prerequisites (`zero` `.` slots in history), `Qwen` leaves student mastery uncomputed unless `<think>` checks prerequisites; on mentioned prerequisites (`"I already know A"`), seeing the word `A` in the prompt primes `Qwen` (`+4.1` Nats) to define `A` anyway unless `L35–L55` weights inhibit known concepts.

### 1. Sentence Packer (`L00–L31` → Period `.` `KV` Slot)

Early `Gated DeltaNet` layers (`L00–L08`) accumulate the words of each clause in a running state `S_t`, write that summary onto the sentence-ending period `.` (or Mandarin `。`), and reset `S_t` (`41%` of `L01` heads drop retention `α_{.} < 0.25`) so the next sentence starts clean.

- **Stated words (`L01`) and silent code/math bugs (`L23–L31`):** Explicit words (`"already knows"` vs. `"never learned"`) land on `.` by `L01` (`1.000` `AUROC`), while raw Python or algebra bugs with zero competence words are graded across `L23–L31` and write into the identical `.` `KV` direction (`100.4%` `.` swap recovery).
- **Address (`Key`) vs. Payload (`Value`) (`7.96 / 8.00` bits per `.`):** A single `.` slot holds `7.96` bits split between `192` position-free Key dimensions (`summing Person + Topic, tracking up to 96 separate sentences at 100% accuracy`) and `256` Value dimensions (`storing a 6-level mastery score along ±Δv_mastery`). Editing *only* the `.` Value vector inside neutral prose (`"We noted myelin sheath."`) switches `Qwen`'s opening explanation without changing a word of text.

### 2. Period Lookup & Conveyor (`L25–L47` → One Belief, Two Consumers)

When `Qwen` reads a concept inside the user's question (`"...explain integrals?"`), `15` `Full-Attention` heads (`L27–L43`) match `Speaker + Concept` against earlier `.` Keys right on the question words (`100%` on the question span; landing on `<|im_start|>` when unmentioned). Unlike early resetting `DeltaNet` layers, middle `DeltaNet` layers (`L25–L46`, alongside middle `MLP`s) keep retention open (`α_t > 0.90` in `75%–83%` of heads) to slide that retrieved score rightward to Layer `47` (`hub head L47.H17`), co-opting general state tracking (`"Server Alpha runs Docker"`) while keeping an orthogonal `Human vs. Machine` tag (`u_SocialMind`), inferring simpler skills down a prerequisite tree, and discounting claims from caught bluffers (`Sally-Anne` object-location stories instead use a separate `L55–L63` noun-pointer circuit, `69x` dissociated).

### 3. Layer-47 Fork, Word-Mention Priming, and `K_vec` Context Gating (`L35–L63`)

- **`Yes/No` consumer (`L47 → L63`):** Maps the mastery direction linearly onto `"Yes"` vs. `"No"` at `100%` accuracy across all six tested `Qwen` models.
- **Teaching consumer & word-mention priming (`L35–L55`):** Combines mastery with `Qwen`'s built-in difficulty ruler (`u_depth`, ordering Science prerequisites at `100%` accuracy). In unmodified `Qwen`, seeing `"A"` inside `"I already know A, and I never learned B"` excites defining `Known A` (`+4.1` Nats) almost as strongly as `Unknown B` (`+5.2` Nats), requiring an inhibitory brake in `L35–L55` `Attention W_O + SwiGLU` to push `Known A` below zero (`-0.5` Nats), define `B` in Sentence 1, and step `u_depth` upward at Sentence 1's `.` for Sentence 2.
- **How `K_vec` context gating works (and where `K_vec` stops):**
  - **Task-level `SwiGLU` `AND`-gate (`real`):** At `steer_server.py` scale (`α = 0.35`), `+K_vec` flips `L55.N4076 ("first")` from `-0.47` (off) to `+0.96` (on) on teaching prompts (`+2.12`-Nat opener boost), yet leaves `L55.N4076` shut below zero (`-0.45`) on Python coding and math prompts (`100%` `exec()` pass rate, `0%` teacher chatter bleed).
  - **Concept-level `Known vs. Unknown` selectivity (`requires <think> or weight updates, not single-pass K_vec`):** With `<think>` turned off, static `+K_vec` cuts analogies `4x` (`0.75 → 0.19`) yet gives `0.00` net `Known-vs.-Unknown` selectivity (`boosting Known and Unknown definitions equally`). Turning `<think>` on raises selectivity `4x` (`+0.06 → +0.25`) because step-by-step `<think>` reasoning reads the student's `.` slots (`a plain "from scratch" vector with <think> on also reaches +0.38`).

---

## Simplified Circuit Schematic

```
+------------------------------------------------------------------+
| 1. SENTENCE PACKER (L00-L31)                                     |
| Sweeps each sentence onto the ending period "." (by L01 for      |
| stated words; across L23-L31 after grading silent code bugs).    |
| Outputs: One "." KV slot (Key = Person+Topic; Value = Mastery).  |
+------------------------------------------------------------------+
                                 |
                                 v
+------------------------------------------------------------------+
| 2. PERIOD LOOKUP & CONVEYOR (L25-L47)                            |
| 15 Full-Attention heads match the concept against "." Keys on    |
| the question, and L25-L46 DeltaNet+MLPs carry the score to L47.  |
| Outputs: Mastery, Evidence, False-Belief Conflict & Human Tag.   |
+------------------------------------------------------------------+
                 |                                |
                 v                                v
+-------------------------------+  +-------------------------------+
| 3A. YES/NO READOUT (L47-L63)  |  | 3B. TEACHING GATE (L35-L55)   |
| L47.H17 and late heads map    |  | Combines Mastery with u_depth |
| Mastery straight to Yes/No.   |  | inside W_O + SwiGLU gates.    |
| Outputs: 100% Yes/No answer.  |  | Outputs: Calibrated reply     |
+-------------------------------+  | (needs brake on Known words). |
                                   +-------------------------------+
```

![Six-Panel Theory-of-Mind Circuit Atlas](results/exp107_master_connectome_atlas_figure/exp107_master_6panel_connectome_atlas.png)

---

## Conservation Across Six `Qwen` Models

| Measured Property | `Qwen2.5-7B` (`Base`) | `Qwen2.5-7B-Inst` | `Qwen3-8B` (`Pure-Attn`) | `Qwen3.5-4B` (`Hybrid`) | `Qwen3.5-9B` (`Hybrid`) | `Qwen3.8-27B` (`Hybrid`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Period `.` Packing by `L02` (`AUROC`)** | `1.000` | `1.000` | `0.984` | `1.000` | `1.000` | `1.000` |
| **`.` Key+Value Swap Recovery** | `99.9%` | `100.1%` | `100.1%` | `99.9%` | `100.1%` | `99.7%` |
| **`Yes/No` Belief Accuracy (`Unsteered / ±K`)** | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` | `100% / 100%` |

---

## Core Circuit Scripts (`scripts/` — `23` Files)

- **Period `.` Packing, `8`-Bit Capacity & Neutral Engrams:** [exp11_kv_address_vs_payload.py](scripts/exp11_kv_address_vs_payload.py), [exp57_von_der_malsburg_xor_binding_geometry.py](scripts/exp57_von_der_malsburg_xor_binding_geometry.py), [exp73_implicit_code_math_bug_emergence_curve.py](scripts/exp73_implicit_code_math_bug_emergence_curve.py), [exp81b_neutral_text_4x4_period_engram_steering.py](scripts/exp81b_neutral_text_4x4_period_engram_steering.py), [exp92_deltanet_decay_gate_and_write_beta_dynamics.py](scripts/exp92_deltanet_decay_gate_and_write_beta_dynamics.py), [exp99_information_theoretic_channel_capacity_bits_per_period.py](scripts/exp99_information_theoretic_channel_capacity_bits_per_period.py)
- **Lookup, Conveyor, Multi-Turn Teacher-vs.-Student `KV` & `Sally-Anne` Dissociation:** [exp02_epistemic_belief_circuit.py](scripts/exp02_epistemic_belief_circuit.py), [exp08_retrieval_heads_and_end_to_end.py](scripts/exp08_retrieval_heads_and_end_to_end.py), [exp17_cross_scale_conservation.py](scripts/exp17_cross_scale_conservation.py), [exp46_interneuron_coordinate_transform_L27_46.py](scripts/exp46_interneuron_coordinate_transform_L27_46.py), [exp83_britten_newsome_neurometric_vs_psychometric_jnd.py](scripts/exp83_britten_newsome_neurometric_vs_psychometric_jnd.py), [exp86_behrens_social_credibility_and_bluff_discounting.py](scripts/exp86_behrens_social_credibility_and_bluff_discounting.py), [exp93_kanwisher_domain_specificity_social_vs_physical_state.py](scripts/exp93_kanwisher_domain_specificity_social_vs_physical_state.py), [exp100_complete_end_to_end_causal_circuit_sufficiency_and_necessity_table.py](scripts/exp100_complete_end_to_end_causal_circuit_sufficiency_and_necessity_table.py), [exp109_teacher_vs_student_kv_phenotype.py](scripts/exp109_teacher_vs_student_kv_phenotype.py) — [multi-turn teacher vs. student KV figure](results/exp109_teacher_vs_student_kv_phenotype/exp109_teacher_vs_student_kv_phenotype.png)
- **Difficulty Ruler, Word-Mention Priming Brake & `K_vec` Context Gating:** [exp34_gurnee_curriculum_depth_geometry.py](scripts/exp34_gurnee_curriculum_depth_geometry.py), [exp91_gabaergic_inhibitory_suppression_of_known_jargon.py](scripts/exp91_gabaergic_inhibitory_suppression_of_known_jargon.py), [exp105_temporal_dynamics_of_generation_step_by_step_kv_readout.py](scripts/exp105_temporal_dynamics_of_generation_step_by_step_kv_readout.py), [exp107_master_connectome_atlas_figure.py](scripts/exp107_master_connectome_atlas_figure.py), [exp108_kvec_and_gate_killer_controls.py](scripts/exp108_kvec_and_gate_killer_controls.py), [exp_kvec_context_gating.py](scripts/exp_kvec_context_gating.py), [model_utils.py](scripts/model_utils.py), [shared_benchmarks.py](scripts/shared_benchmarks.py) — [K_vec gating figure](results/exp_kvec_context_gating/exp_kvec_context_gating.png)
