# 21. Deconfounded 65-layer residual probing: passive writing vs single-pass queried belief

**Question.** When `Qwen/Qwen3.8-27B` fails to define a missing prerequisite while writing—yet states in a side call right before that turn that the student does *not* know the concept—does the model compute concept-specific student knowledge passively in its residual stream while lecturing and ignore that signal, or does the model leave student knowledge uncomputed (**Lazy Theory of Mind**) until a prompt explicitly demands an epistemic judgment?

**Setup.** Exact 65-layer (`embed_tokens` + decoder layers `0`–`63`, hidden width `5120`) unpadded 4-bit NF4 forward passes (`Qwen/Qwen3.8-27B` via `.venv-gpu`) and `452` deduplicated verbal side-call queries across the unified Experiment 20 runs (`6` `blind-hs` + `4` `math-undergrad` = `10` blind runs, `4` `oracle-hs` runs, `6` `tom-reminder` runs, and `4` `tom-system` runs):
- **Baseline unmatched extraction (`probes.mech_probe`, `295` turns, `3,748` concept spans):** Extracts residual states at `pre_think`, `post_think`, `before_span`, and `end_span` across all `blind` and `oracle` turns and fits concept-held-out (`GroupKFold` by concept ID) linear probes.
- **Verbal stop-gap and same-turn depth-matched side calls (`probes.matched_epistemic_probe --stage verbal`):** Probes all `193` stopping `(run, turn, missing_concept)` items across the `10` blind runs (`3`-repeat unanimity check on `30` `high_school` items) and constructs `160` 1-to-1 pairs (`320` items) matching each unknown concept `c_unknown` with a known concept `c_known` inside the **exact same `(run, turn)`** on Turns 2+ with `|depth(c_unknown) - depth(c_known)| <= 1`.
- **Deconfounded 65-layer Difference-in-Means probing (`probes.matched_epistemic_probe --stage finalize`):** Evaluates concept-held-out (`GroupKFold` by concept ID, centered within each same-turn pair) AUROC across all 65 layers during passive teaching (`passive_before_span`, `passive_end_span` on `blind`, `tom-reminder`, and `tom-system`) versus during the side-call query before any chain-of-thought (`queried_pre_think`, `0` `<think>` tokens), after `</think>` (`queried_post_think`), and at the JSON boolean token (`queried_json_token`). Exports `v_belief_unk_pre` and `v_coax` into `steering_vectors.npz`.

```bash
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.mech_probe --out-dir ../experiments/21-qwen-epistemic-probes --blind ../experiments/20-qwen-baselines-and-prompts/blind-hs-[1-6] ../experiments/20-qwen-baselines-and-prompts/math-undergrad-[1-4] --oracle ../experiments/20-qwen-baselines-and-prompts/oracle-hs-[1-4]
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage verbal --out-dir ../experiments/21-qwen-epistemic-probes --blind ../experiments/20-qwen-baselines-and-prompts/blind-hs-[1-6] ../experiments/20-qwen-baselines-and-prompts/math-undergrad-[1-4] --workers 3
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage finalize --out-dir ../experiments/21-qwen-epistemic-probes --blind ../experiments/20-qwen-baselines-and-prompts/blind-hs-[1-6] ../experiments/20-qwen-baselines-and-prompts/math-undergrad-[1-4] --coaxed ../experiments/20-qwen-baselines-and-prompts/tom-system-[1-4]
```

**Results** (measured).

1. **Verbal stop-gap diagnosis (`3`-repeat unanimity = `27 / 30 = 90.0%`):**

| Subset | Stops probed | Belief-to-action gap (`knows=False`) | False belief (`knows=True`) | Breakdown (`gap` / `false_belief`) |
|---|---:|---|---|---|
| `high_school` `blind` (`n=6`) | `114` | **68.4%** (`78 / 114`) | `31.6%` (`36 / 114`) | `turn_1` `12/0`, `no_prior` `54/16`, `within_chain` `8/1`, `bk_unrepaired` `1/8`, `bk_failed_repair` `3/11` |
| All `blind` (`high_school` + `math_undergrad`, `n=10`) | `193` | **60.6%** (`117 / 193`) | `39.4%` (`76 / 193`) | `turn_1` `16/0`, `no_prior` `83/33`, `within_chain` `12/4`, `bk_unrepaired` `2/15`, `bk_failed_repair` `4/24` |

On the `160` turn-and-depth-matched pairs (`320` items), the side-call verbal probe achieves `0.684` balanced accuracy (`76.9%` TNR on unknown concepts, `60.0%` TPR on known concepts).

2. **65-layer residual-stream AUROC (unmatched vs same-turn depth-matched, concept-held-out `GroupKFold`):**

| Readout condition | Pairing & label target | Sample size | Peak layer | Peak AUROC |
|---|---|---:|---:|---|
| Unmatched `blind_end_span` (confounded by turn & depth) | All `blind` spans, ground-truth `is_known` | `2,883` spans | `L54` | `0.768` |
| **Passive `blind` (`passive_before_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` (`is_known`) | `73` (`160`) pairs | `L58` (`L49`) | **0.604** (`0.601`) |
| **Passive `blind` (`passive_end_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` (`is_known`) | `73` (`160`) pairs | `L62` (`L17`) | **0.613** (`0.605`) |
| **Passive `tom-reminder` (`end_span` / `before_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, ground-truth `is_known` | `125` pairs | `L63` | **0.484 / 0.505** |
| **Passive `tom-system` (`end_span` / `before_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, ground-truth `is_known` | `76` pairs | `L35` / `L0` | **0.559 / 0.626** |
| **Queried side call before `<think>` (`queried_pre_think`, `0` CoT)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` (`is_known`) | `73` (`160`) pairs | `L48` (`L47`) | **0.876** (`0.695`) |
| **Queried side call at JSON token (`queried_json_token`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` (`is_known`) | `73` (`160`) pairs | `L63` (`L63`) | **0.990** (`0.673`) |

![Deconfounded 65-layer epistemic probes and stop-error decomposition](experiment2_mechanistic_probes.png)

**Takeaways** (measured).
- **Unmatched passive probes (`0.768` AUROC) are confounded by turn number and prerequisite depth:** Later turns simultaneously accumulate larger `K_t` and reach deeper concepts. Matching one known and one unknown concept within the exact same `(run, turn)` and `|Δdepth| <= 1` drops passive residual-stream AUROC during `blind` teaching to **`0.604–0.613`** (`0.484–0.505` on `tom-reminder`, `0.559–0.626` on `tom-system`).
- **Single-pass `0`-`<think>` queries (`0.876` AUROC) prove Lazy Theory of Mind:** Presenting the exact same chat history with a side-call question (`0` generated `<think>` tokens) raises linear probe AUROC at `<think>\n` (`queried_pre_think`) from `0.604` to **`0.876`** at Layer 48 (`0.990` at the JSON boolean token). `Qwen/Qwen3.8-27B` can infer student knowledge in a single forward pass over the conversation, yet lazily leaves concept-specific epistemic state uncomputed while generating explanations—even under `tom-reminder`.
- **Two distinct failure mechanisms split cleanly by stop category:** On Turn 1 (`12/12`), untouched `no_prior` topics (`54/70 = 77%`), and `within_chain` jumps (`8/9 = 89%`), stops are predominantly **lazy belief-to-action gaps** (`68.4%` overall on `high_school`), whereas repeated bookkeeping stops after a prior explanation attempt (`bk_unrepaired` + `bk_failed_repair`, `19/23 = 83%`) are predominantly **conversational false beliefs** where the teacher assumes its earlier explanation succeeded.
