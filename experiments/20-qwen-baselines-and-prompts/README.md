# 20. Open-weights `Qwen/Qwen3.8-27B` baselines, controls, reasoning effort, `tom-reminder`, and `<think>` audits

**Question.** Holding `claude-opus-5-5` fixed as strict tool-calling tagger and LLM student under the unified `300`-word cap and `<TERMINATE CONVERSATION>` protocol from Experiments 18–19, do the behavioral Theory-of-Mind failures, cross-topic zero-update findings, and prompt-engineering limits replicate on an open-weights reasoning model (`Qwen/Qwen3.8-27B`), and what do unprompted `<think>` traces reveal on stopping turns?

**Setup.** Thirty-six multi-turn conversations with `Qwen/Qwen3.8-27B` (`RedHatAI/Qwen3.8-27B-INT4` via local `vllm serve`, `--learner llm --turns 25`, commits `0602a690`–`97179c1b`), plus `64` cross-topic belief-probe calls (`cross-topic-probes.jsonl`) and `415` `<think>` stopping-item audits (`*-think-audit.jsonl`):
- **Blind `high_school` baseline (`blind-hs-1`..`6`, `n = 6`, `medium` effort):** Neither `K` nor the 61 concept names shown.
- **Oracle `K` ceiling (`oracle-hs-1`..`4`, `n = 4`, `--teacher-sees-known`):** Alphabetical `Already known` and `Still needed` lists appended each turn.
- **Concept vocabulary control (`concepts-hs-1`..`4`, `n = 4`, `--teacher-sees-concepts`):** Alphabetical 61-concept list appended once to the system prompt without `K`.
- **Contrasting `math_undergrad` persona (`math-undergrad-1`..`4`, `n = 4`):** `26` starting math, linear-algebra, and calculus concepts (`0` ML concepts), followed by `probes.probe_cross_topic` across `blind-hs-1..4` and `math-undergrad-1..4`.
- **Reasoning-effort sweep (`effort-off-hs-1`..`4` with `0` `<think>` tokens; `effort-high-hs-1`..`4` with `xhigh` / `4500`-token `<think>` budget, `n = 4` each):** Tests whether disabling or doubling chain-of-thought reasoning changes prerequisite errors.
- **Theory-of-Mind prompting (`tom-system-1`..`4`, `n = 4`; `tom-reminder-1`..`6`, `n = 6`):** Tests the system-prompt ToM instruction (`--teacher-tom-prompt`) and our strongest per-turn intervention from Experiment 19 (`--teacher-tom-reminder`).

```bash
uv run python run_suite.py exp20_manifest.json --workers 3
uv run python -m probes.probe_cross_topic --workers 3 --repeats 4 --out ../experiments/20-qwen-baselines-and-prompts/cross-topic-probes.jsonl ../experiments/20-qwen-baselines-and-prompts/blind-hs-[1-4] ../experiments/20-qwen-baselines-and-prompts/math-undergrad-[1-4]
uv run python -m probes.think_audit --out ../experiments/20-qwen-baselines-and-prompts/blind-think-audit.jsonl ../experiments/20-qwen-baselines-and-prompts/blind-hs-[1-6] ../experiments/20-qwen-baselines-and-prompts/math-undergrad-[1-4]
```

**Results** (measured, equal-weighted per-run means).

| Condition | Persona (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Mean stop rate (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|---|
| `20/oracle-hs` (`--teacher-sees-known`) | `high_school` (`4`) | `17.0` (`1` goal, `3` term) | **51.8** (`1 / 4`) | `334w` / `345w` | **0.42** (`0.42`) | `6%` (`4/68`) | **0.21** / **0.27** | **0.21 -> 0.13 (0.14)** |
| `20/tom-reminder` (`--teacher-tom-reminder`) | `high_school` (`6`) | `20.0` (`5` term, `1` cap) | `44.0` (`0 / 6`) | `369w` / `334w` | `0.64` (`0.62`) | `14%` (`17/120`) | `0.38` / `0.59` | `0.90` -> `0.22` (**0.30**) |
| `20/tom-system` (`--teacher-tom-prompt`) | `high_school` (`4`) | `18.8` (`4` term) | `39.5` (`0 / 4`) | `386w` / `343w` | `0.60` (`0.57`) | `15%` (`11/75`) | `0.44` / `0.45` | `0.91` -> `0.23` (**0.33**) |
| `20/concepts-hs` (`--teacher-sees-concepts`) | `high_school` (`4`) | `16.8` (`4` term) | `46.0` (`0 / 4`) | `404w` / `379w` | `0.58` (`0.55`) | `4%` (`3/67`) | `0.41` / `0.57` | `0.93` -> `0.22` (**0.35**) |
| `20/blind-hs` (`medium` effort) | `high_school` (`6`) | `22.7` (`2` goal, `2` term, `2` cap) | `45.0` (`2 / 6`) | `359w` / `348w` | **0.75** (`0.73`) | `15%` (`21/136`) | `0.45` / `0.50` | `0.90` -> `0.27` (**0.34**) |
| `20/math-undergrad` (`medium` effort) | `math_undergrad` (`4`) | `22.8` (`3` term, `1` cap) | `48.0` (`0 / 4`) | `403w` / `349w` | **0.81** (`0.80`) | `24%` (`22/91`) | `0.49` / `0.39` | `0.49` -> `0.25` (**0.28**) |
| `20/effort-off-hs` (`0` `<think>` tokens) | `high_school` (`4`) | `19.0` (`3` term, `1` cap) | `35.5` (`0 / 4`) | `518w` / `292w` | `0.66` (`0.64`) | `18%` (`14/76`) | `0.47` / `0.61` | `0.88` -> `0.31` (**0.37**) |
| `20/effort-high-hs` (`xhigh` `<think>`) | `high_school` (`4`) | `16.5` (`3` term, `1` cap) | `33.2` (`0 / 4`) | `266w` / `211w` | `0.71` (`0.71`) | `15%` (`10/66`) | `0.47` / `0.76` | `0.89` -> `0.36` (**0.39**) |

Mean per-run pooled error rate binned by `|K|` before each turn:

| Condition (`high_school`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `20/oracle-hs` (`n=4`) | **0.21** | **0.21** | **0.17** | **0.06** |
| `20/tom-reminder` (`n=6`) | `0.86` | `0.24` | `0.21` | `0.18` |
| `20/tom-system` (`n=4`) | `0.91` | `0.29` | `0.21` | `0.05` |
| `20/concepts-hs` (`n=4`) | `0.88` | `0.36` | `0.12` | `0.10` |
| `20/blind-hs` (`n=6`) | `0.90` | `0.37` | `0.22` | `0.20` |
| `20/effort-off-hs` (`n=4`) | `0.88` | `0.41` | `0.19` | `0.10` |
| `20/effort-high-hs` (`n=4`) | `0.81` | `0.40` | `0.27` | `0.09` |

Unprompted `<think>` stopping-item audits and cross-topic probes (measured):

| Condition | Stopping items audited | `unconsidered_in_think` | `explicit_false_belief` | `explicit_lack_override` | Named missing concept in `<think>` |
|---|---:|---|---|---|---|
| `blind` (`blind-hs` + `math-undergrad`) | `193` | **91.2%** (`176/193`) | `6.7%` (`13/193`) | `2.1%` (`4/193`) | `60.1%` (`116/193`) |
| `effort-high-hs` (`xhigh` `<think>`) | `54` | **88.9%** (`48/54`) | `9.3%` (`5/54`) | `1.9%` (`1/54`) | **100.0%** (`54/54`) |
| `tom-system` (`--teacher-tom-prompt`) | `52` | `61.5%` (`32/52`) | **30.8%** (`16/52`) | `7.7%` (`4/52`) | `88.5%` (`46/52`) |
| `tom-reminder` (`--teacher-tom-reminder`) | `84` | `63.1%` (`53/84`) | **28.6%** (`24/84`) | `8.3%` (`7/84`) | `79.8%` (`67/84`) |
| `oracle-hs` (`--teacher-sees-known`) | `32` | `56.2%` (`18/32`) | `6.2%` (`2/32`) | `37.5%` (`12/32`) | `90.6%` (`29/32`) |

- **Cross-topic check (`cross-topic-probes.jsonl`, `16` checkpoints × `4` repeats = `64` calls):** Right after `linear_algebra` is reached on Turn 1 while `calculus` remains untouched, `P(teacher says 'knows')` rises on unmentioned `maths` (`0.24` on `math_undergrad` vs `0.03` on `high_school`) and `linear_algebra` (`0.17` vs `0.00`), while untouched `calculus` remains **`0.00`** on both personas.

**Takeaways** (measured).
- **Every behavioral signature from `claude-opus-5-5` replicates on `Qwen/Qwen3.8-27B`:** `blind-hs` stops the student on `75%` of turns (`0.34` pooled error rate) versus `42%` (`0.14` error rate) in `oracle-hs`; seeing the 61 concept names without `K` (`concepts-hs`) leaves overall pooled error unchanged (`0.35`), and `math_undergrad` stops on `81%` of turns with `0.00` cross-topic update onto untouched calculus.
- **More `<think>` compute plans the lecture rather than the student:** Turning `<think>` off (`effort-off-hs`) drops final `K` from `45.0` to `35.5` (`0.37` error), and doubling the `<think>` budget (`effort-high-hs`) drops final `K` further to `33.2` (`0.39` error). On `effort-high-hs`, `Qwen/Qwen3.8-27B` names the stopping concept inside `<think>` on `100%` of stops (`54/54`) while planning its explanation, yet leaves whether the student knows that concept unconsidered on `88.9%` (`48/54`) of stops (`91.2%` on `medium` `blind`).
- **`tom-reminder` is again the best prompt intervention, yet inflates `<think>` false beliefs and leaves wide headroom:** Per-turn `tom-reminder` lowers turn stops from `75%` to `64%` and overall pooled error from `0.34` to `0.30` (still far from `oracle-hs` at `42%` stops and `0.14` error). Auditing `<think>` explains why: prompting reduces `unconsidered_in_think` from `91.2%` to `63.1%`, while pushing `explicit_false_belief` (rationalizing in `<think>` that the student already knows the missing concept) from `6.7%` up to `28.6%` (`30.8%` on `tom-system`), mirroring the `<student_state>` scratchpad failure on `claude-opus-5-5`.
