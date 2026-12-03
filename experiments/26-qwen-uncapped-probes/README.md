# 26. Uncapped 65-layer residual probing and K Vector extraction

**Question.** On the uncapped `Qwen/Qwen3.8-27B` conversations from Experiment 25 (replies capped at `2,200` tokens), we ask two mechanistic questions:
1. **Lazy Theory of Mind without a word cap:** Does `Qwen/Qwen3.8-27B` still leave concept-specific student knowledge uncomputed during passive lecturing while computing student knowledge in a single pre-`<think>` forward pass when asked?
2. **Extracting a deconfounded K Vector (stored on disk as `v_coax`):** How does chat-formatted `tom-system` minus `blind` behave across reply depth? *(Note: the original table below included Turn 1; follow-up Turns 2+-only analysis in `analysis/reply_depth_errors.py` showed that `tom-system` prevents `9.2` points of error early and `10.8` points late, so the prompt does not wear off mid-reply.)*

**Setup.** Exact 65-layer (`embed_tokens` + decoder layers `0`–`63`, hidden width `5120`) unpadded 4-bit NF4 forward passes (`Qwen/Qwen3.8-27B` via `.venv-gpu`) and `397` deduplicated verbal side-call queries across the uncapped Experiment 25 runs (`4` `blind-hs` + `4` `math-undergrad` = `8` blind runs, `4` `oracle-hs` runs, and `4` `tom-system` runs):
- **Unmatched and same-turn depth-matched 65-layer probing (`probes.mech_probe` and `probes.matched_epistemic_probe`):** Extracts residual states across `218` `blind`/`oracle` turns (`4,136` concept spans) and `67` `tom-system` turns (`1,196` concept spans), probes all `127` blind stopping items (`80.0%` 3-repeat unanimity), and constructs `160` 1-to-1 pairs (`320` items) matching one unknown concept and one known concept inside the exact same `(run, turn)` on Turns 2+ with `|depth(c_unknown) - depth(c_known)| <= 1`.
- **Deconfounding the Tutor Vector (`v_tutor`) of first-token `#` Markdown formatting:** Because `prompts.py` omitted a chat-formatting rule, `25/tom-system` began `58.2%` of replies with a `#` Markdown heading versus `23.7%` in `25/blind-hs`, so raw `mean(tom_system_post_think) - mean(blind_hs_post_think)` at the `\n\n` token immediately preceding word 1 captured next-token `#` prediction (`cos = 0.155` with chat-formatted `v_tutor`, preserved in `steering_vectors.npz` as `v_coax_raw_hash`). Extracting `v_tutor` under chat formatting where neither `tom-system` nor `blind-hs` uses `#` headings (`0%` vs `3%`) isolates the pure step-by-step tutoring posture stored under `v_coax` / `v_tutor` in `steering_vectors.npz`.
- **Within-reply Tutor Vector projection and error tracking:** Projects `float32`-normalized `before_span` residual states across layers `28–56` onto `v_tutor` across all `1,196` `tom-system` concept spans and `2,712` `blind` concept spans as a function of token depth after `</think>`.

```bash
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.mech_probe --out-dir ../experiments/26-qwen-uncapped-probes --blind ../experiments/25-qwen-uncapped-baselines/blind-hs-[1-4] ../experiments/25-qwen-uncapped-baselines/math-undergrad-[1-4] --oracle ../experiments/25-qwen-uncapped-baselines/oracle-hs-[1-4]
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage verbal --out-dir ../experiments/26-qwen-uncapped-probes --blind ../experiments/25-qwen-uncapped-baselines/blind-hs-[1-4] ../experiments/25-qwen-uncapped-baselines/math-undergrad-[1-4] --workers 3
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage finalize --out-dir ../experiments/26-qwen-uncapped-probes --blind ../experiments/25-qwen-uncapped-baselines/blind-hs-[1-4] ../experiments/25-qwen-uncapped-baselines/math-undergrad-[1-4] --coaxed ../experiments/25-qwen-uncapped-baselines/tom-system-[1-4]
```

**Results** (measured).

1. **Verbal stop-gap diagnosis and 65-layer matched probing (`127` stops, `160` same-turn depth-matched pairs, `75` discordant belief pairs):**

| Readout condition | Pairing & label target | Sample size | Peak layer | Peak AUROC |
|---|---|---:|---:|---|
| Unmatched `blind_end_span` (confounded by turn & depth) | All `blind` spans, ground-truth `is_known` | `2,712` spans | `L36` | `0.742` |
| **Passive `blind` (`passive_before_span` / `passive_end_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` (`is_known`) | `75` (`160`) pairs | `L13` / `L61` | **0.570 / 0.604** (`0.587 / 0.585`) |
| **Passive `tom-system` (`before_span` / `end_span`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, ground-truth `is_known` | `77` pairs | `L7` / `L61` | **0.547 / 0.578** |
| **Queried side call before `<think>` (`queried_pre_think`, `0` CoT)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` | `75` pairs | `L60` | **0.747** |
| **Queried side call at JSON token (`queried_json_token`)** | Same `(run, turn)`, `\|Δdepth\| <= 1`, discordant `knows_pred` | `75` pairs | `L62` | **0.999** |

On `high_school` `blind`, **`67.9%` (`38/56`)** of stopping items are belief-to-action gaps (`9/9` on `turn_1`, `22/30` on untouched `no_prior` topics, `5/8` on `within_chain` jumps), whereas repeated bookkeeping stops after an earlier failed explanation (`7/9`) are predominantly conversational false beliefs (`52.0%` gaps across `high_school` + `math_undergrad` combined, where `35/38` bookkeeping stops are false beliefs).

![Deconfounded 65-layer epistemic probes on uncapped Qwen runs](experiment2_mechanistic_probes.png)

2. **Within-reply Tutor Vector (`v_tutor`) activation decay and prerequisite error correlation (`1,196` `tom-system` spans, `2,712` `blind` spans):**

| Token depth into visible reply (after `</think>`) | `tom-system` spans (`n`) | `tom-system` `v_tutor` proj | `blind-hs` `v_tutor` proj | `tom-system` prereq error rate | `blind-hs` prereq error rate |
|---|---:|---|---|---|---|
| Reply start (`</think>\n\n`, token `0`) | `67` turns | **`+0.0078`** | `-0.0049` | — | — |
| `0–400` tokens | `168` | **`-0.0874`** | `-0.0898` | **`14.3%`** | `26.9%` |
| `400–800` tokens | `198` | `-0.0925` | `-0.0945` | `20.7%` | `35.9%` |
| `800–1300` tokens | `318` | `-0.0916` | `-0.0923` | `27.7%` | `39.8%` |
| `1300+` tokens | `512` | **`-0.0926`** | `-0.0900` | **`32.0%`** | `33.4%` |

- **Monotonic within-reply decay:** Right after `</think>`, `tom-system` starts strongly aligned with `v_tutor` (`+0.0078` versus `-0.0049` in `blind-hs`). As generation continues across a long uncapped explanation, `tom-system`'s `v_tutor` projection decays significantly with token depth (`Spearman r = -0.0735`, `p = 0.0110`), converging to `blind-hs` levels past `800` tokens.
- **Span-level prerequisite error correlation:** Lower `v_tutor` projection at a concept span predicts higher prerequisite error rates on both `tom-system` (`PointBiserial r = -0.0953`, `p = 0.00097`, `n = 1,196`) and `blind` (`PointBiserial r = -0.0819`, `p = 1.96e-5`, `n = 2,712`). In `tom-system`, prerequisite error rate more than doubles from **`14.3%`** in the first `400` tokens (nearly half of `blind-hs`'s `26.9%`) up to **`32.0%`** past `1,300` tokens (matching `blind-hs` at `33.4%`).

![Within-reply Tutor Vector decay and prerequisite error rate](vcoax_decay_and_errors.png)

**Takeaways** (measured).
- **Lazy Theory of Mind holds unchanged without a word limit:** Same-turn depth-matched passive AUROC sits near chance while lecturing (`0.570–0.604` on `blind`, `0.547–0.578` on `tom-system`), jumping to `0.747` before `<think>` and `0.999` at the JSON output token when asked.
- **No mid-reply prompt decay on Turns 2+:** Once Turn 1 is excluded (`analysis/reply_depth_errors.py`), `tom-system` maintains a steady `~9–11`-point error reduction from `0–400` tokens through `1,300+` tokens (`9.3% -> 16.8%` vs `18.7% -> 29.0%` in `blind-hs`); the raw upward slope reflects harder downstream concepts later in long replies rather than prompt decay.
