# 23. Dissecting `v_coax` vs `tom-reminder` on `math_undergrad`: surface signposting vs prerequisite unpacking

**Question.** On `high_school` (`K₀ = 11`), almost every concept in the 62-concept graph is unknown at Turn 1, so `explained_already_known` stays near zero (`<3%`) regardless of whether an intervention blindly defines basics from scratch. Running on `math_undergrad` (`K₀ = 26`, which silently starts with `15` linear-algebra and calculus concepts and `0` ML concepts) separates two mechanisms:
1. **Cautious prerequisite unpacking:** Treating unconfirmed concepts as unknown and defining building blocks from scratch should **increase `explained_already_known`** on silently known linear algebra and calculus while **cutting both `used_unknown` and `explained_missing_prereq`** on ML concepts.
2. **Surface signposting (`uses` -> `mentions`):** Reframing forward references as preview outlines without unpacking prerequisites in `<think>` should **cut `used_unknown` and raise `mentions`** while leaving **`explained_already_known` flat** and **`explained_missing_prereq` high**.

**Setup.** Sixteen 25-turn `math_undergrad` conversations on `Qwen/Qwen3.8-27B` (`4` runs per condition, `--learner llm --turns 25`, commit `0356d307`, `claude-opus-5-5` tagger and student), compared against `20/math-undergrad` (`blind-mu`, `n = 4`), plus `185` `<think>` stopping-item audits:
- **`oracle-mu` (`--teacher-sees-known`, `n = 4`):** Appends exact `Already known` and `Still needed` lists each turn.
- **`tom-reminder-mu` (`--teacher-tom-reminder`, `n = 4`):** Appends the private per-turn Theory-of-Mind reminder to every student message.
- **`blind-vcoax-pos` (`vcoax-mu`, `+0.55 * v_coax`, `L28–56`, `n = 4`):** Injects `v_coax` continuously at every token on a plain `blind` prompt.
- **`blind-vbel-pos` (`vbel-mu`, `+0.40 * v_belief_unk_pre`, `L36–60`, `n = 4`):** Injects `v_belief_unk_pre` continuously at every token on a plain `blind` prompt.

```bash
uv run python run_suite.py exp23_manifest.json --workers 3
uv run python -m steering.run_steering_sweep --phase full --persona math_undergrad --conditions blind-vcoax-pos blind-vbel-pos --vbel-pos 0.40 --vcoax-pos 0.55 --runs 4 --probes-dir ../experiments/21-qwen-epistemic-probes --exp-dir ../experiments/23-qwen-math-undergrad-steering
```

**Results** (measured, equal-weighted per-run means).

| Condition (`math_undergrad`, `n = 4`) | Mean turns | Mean final `K` / 62 (goal) | Avg words | Mean stop rate (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|
| `23/oracle-mu` (`--teacher-sees-known`) | `20.2` | **52.2** (`0 / 4`) | `335w` | `0.71` (`0.69`) | `0.44` / **0.18** | `0.40` -> `0.17` (**0.19**) |
| **`23/tom-reminder-mu` (`--teacher-tom-reminder`)** | **`14.8`** | **`50.0` (`1 / 4`)** | `348w` | **`0.65` (`0.60`)** | **`0.26`** / `0.41` | `0.56` -> **`0.12`** (**0.21**) |
| `20/math-undergrad` (`blind-mu`) | `22.8` | `48.0` (`0 / 4`) | `352w` | `0.81` (`0.80`) | `0.49` / `0.39` | `0.49` -> `0.25` (**0.28**) |
| `23/blind-vbel-pos` (`+0.40 v_bel`) | `20.2` | `44.0` (`0 / 4`) | `450w` | `0.75` (`0.74`) | `0.46` / `0.38` | `0.52` -> `0.24` (**0.27**) |
| `23/blind-vcoax-pos` (`+0.55 v_coax`) | `19.0` | `38.0` (`0 / 4`) | `295w` | `0.72` (`0.72`) | `0.50` / `0.47` | **0.31** -> `0.32` (**0.35**) |

Diagnostic breakdown of redundant math explanations (`explained_already_known`), tag mix, ML errors, and `<think>` audits:

| Condition (`n = 4`) | `already_known` / run (`%` of `explains`) | `explains` / turn | `uses` / turn | `mentions` / turn | ML `used_unknown` / run | ML `missing_prereq` / run | `<think>` `unconsidered` (`false_belief`) |
|---|---|---|---|---|---|---|---|
| `23/oracle-mu` | `2.5` (`3.3%`) | `3.73` | `4.16` | `2.27` | `9.2` | `31.2` | — |
| **`23/tom-reminder-mu`** | **`6.0` (`10.9%`)** | **`3.73`** | `2.78` | `2.05` | **`11.0`** | **`14.5`** | **`51.1%`** (`33.3%`) |
| `20/math-undergrad` (`blind`) | `3.2` (`4.9%`) | `2.90` | `3.76` | `1.75` | `26.2` | `28.5` | `91.2%` (`6.7%`) |
| `23/blind-vbel-pos` (`+v_bel`) | `2.2` (`3.6%`) | `3.10` | `4.00` | `1.31` | `23.8` | `28.5` | `79.1%` (`16.4%`) |
| **`23/blind-vcoax-pos` (`+v_coax`)** | **`2.8` (`5.0%`)** | **`2.87`** | **`2.12`** | **`3.21`** | **`11.0`** | **`25.2`** | **`90.4%`** (`6.8%`) |

**Takeaways** (measured).
- **`math_undergrad` cleanly separates `tom-reminder` (prerequisite unpacking in `<think>`) from `+v_coax` (surface signposting in prose):**
  - **`tom-reminder` is genuine cautious unpacking:** In `<think>`, `unconsidered_in_think` drops from `91%` to `51%`, and `explains` per turn rise from `2.90` to `3.73`. Because the teacher does not know the student already knows college math, `explained_already_known` **doubles** (`3.2 -> 6.0` per run, `10.9%` of all `explains`, re-defining `weighted_average`, `gradient`, `normalising`, `chain_rule`), while **both** downstream ML `used_unknown` (`26.2 -> 11.0` per run) and ML `explained_missing_prereq` (`28.5 -> 14.5` per run) drop by half—cutting Turns 2+ pooled error from `0.25` down to `0.12` and lowering stops from `81%` to `65%`.
  - **`+v_coax` is NOT an over-explaining caution vector—`+v_coax` is a surface signposting (`uses` -> `mentions`) vector:** Extracted after `</think>`, `+v_coax` leaves `<think>` completely blind (`90.4%` `unconsidered_in_think`, identical to `blind`), adds **zero** extra definitions (`2.87` vs `2.90` `explains`/turn), and **does not** over-explain known math (`2.8` vs `3.2` `already_known` per run). Instead, `+v_coax` converts casual `uses` (`3.76 -> 2.12`/turn) into preview `mentions` (`1.75 -> 3.21`/turn), which cuts ML `used_unknown` by `58%` (`26.2 -> 11.0` per run, lowering Turn-1 error from `0.49` to `0.31` and stops from `81%` to `72%`) while leaving ML `explained_missing_prereq` nearly unchanged (`25.2` vs `28.5` per run) and slowing total concepts taught (`K = 38.0` vs `50.0` in `tom-reminder-mu`).
