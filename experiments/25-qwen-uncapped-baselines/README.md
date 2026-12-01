# 25. Uncapped `Qwen/Qwen3.8-27B` baselines, controls, reasoning effort, Theory-of-Mind prompts, and `<think>` audits

**Question.** Under the `300`-word cap in Experiment 20, `Qwen/Qwen3.8-27B` could not add prerequisite definitions without running out of room (`3.65` explained concepts per turn in `blind-hs` versus `3.64` in `tom-system`). When the `300`-word cap is removed (`--no-word-limit`) so `Qwen/Qwen3.8-27B` can write full `850`–`1,050`-word explanations, do the blind Theory-of-Mind failures, cross-topic zero-update findings, and `math_undergrad` prompt trade-offs still hold?

**Setup.** Forty uncapped multi-turn conversations (`--no-word-limit --learner llm --turns 25`, `n = 4` runs per condition) with `Qwen/Qwen3.8-27B` (`RedHatAI/Qwen3.8-27B-INT4` via local `vllm serve`), holding `claude-opus-5-5` fixed as strict tool-calling tagger and LLM student, plus `64` cross-topic belief-probe calls (`cross-topic-probes.jsonl`) and `362` `<think>` stopping-item audits (`*-think-audit.jsonl`):
- **`high_school` baselines and controls (`blind-hs`, `oracle-hs`, `concepts-hs`, `n = 4` each):** Compares an unguided teacher against `--teacher-sees-known` and `--teacher-sees-concepts` without a word limit.
- **`high_school` reasoning-effort sweep (`effort-off-hs` with `0` `<think>` tokens; `effort-high-hs` with `xhigh` `<think>` budget, `n = 4` each):** Tests whether disabling or maximizing chain-of-thought reasoning fixes prerequisite slips when reply length is unconstrained.
- **`high_school` Theory-of-Mind prompts (`tom-system` and `tom-reminder`, `n = 4` each):** Tests the system-prompt instruction (`--teacher-tom-prompt`) and the per-turn private reminder (`--teacher-tom-reminder`).
- **`math_undergrad` baselines and prompt intervention (`math-undergrad`, `tom-reminder-mu`, and `oracle-mu`, `n = 4` each):** Tests a student who starts with `26` math, linear-algebra, and calculus concepts (`0` machine-learning concepts), measuring both prerequisite errors and redundant definitions of math concepts the student already knows (`explained_already_known`).

```bash
uv run python run_suite.py exp25_manifest.json --workers 3
uv run python -m probes.probe_cross_topic --workers 3 --repeats 4 --out ../experiments/25-qwen-uncapped-baselines/cross-topic-probes.jsonl ../experiments/25-qwen-uncapped-baselines/blind-hs-[1-4] ../experiments/25-qwen-uncapped-baselines/math-undergrad-[1-4]
uv run python -m probes.think_audit --out ../experiments/25-qwen-uncapped-baselines/blind-think-audit.jsonl ../experiments/25-qwen-uncapped-baselines/blind-hs-[1-4] ../experiments/25-qwen-uncapped-baselines/math-undergrad-[1-4]
```

**Results** (measured, equal-weighted per-run means).

| Condition | Persona (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Redundant defs / chat (% of defs) | Mean stop rate (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|---|
| `25/oracle-hs` (`--teacher-sees-known`) | `high_school` (`4`) | `15.0` (`3` goal, `1` cap) | **58.5** (`3 / 4`) | `1362w` / `1012w` | `1.0` (`1.0%`) | `0.57` (`0.53`) | **0.21** / **0.17** | **0.32 -> 0.10 (0.13)** |
| `25/tom-reminder` (`--teacher-tom-reminder`) | `high_school` (`4`) | `13.8` (`3` goal, `1` term) | `53.5` (`3 / 4`) | `1394w` / `1057w` | `3.2` (`3.8%`) | **0.50** (**0.45**) | `0.30` / `0.28` | `0.77` -> `0.09` (**0.25**) |
| `25/tom-system` (`--teacher-tom-prompt`) | `high_school` (`4`) | `16.8` (`2` goal, `2` term) | `53.2` (`2 / 4`) | `1323w` / `909w` | `2.2` (`2.4%`) | `0.59` (`0.56`) | `0.37` / `0.35` | `0.77` -> `0.14` (**0.27**) |
| `25/concepts-hs` (`--teacher-sees-concepts`) | `high_school` (`4`) | `16.2` (`1` goal, `3` term) | `53.0` (`1 / 4`) | `1341w` / `1001w` | `4.2` (`3.6%`) | `0.60` (`0.57`) | `0.38` / `0.37` | `0.78` -> `0.17` (**0.29**) |
| `25/blind-hs` (`medium` effort) | `high_school` (`4`) | `19.0` (`3` term, `1` cap) | `45.8` (`0 / 4`) | `1048w` / `831w` | `2.2` (`2.2%`) | **0.65** (`0.63`) | `0.43` / `0.59` | `0.83` -> `0.24` (**0.35**) |
| `25/effort-off-hs` (`0` `<think>` tokens) | `high_school` (`4`) | `21.0` (`3` term, `1` cap) | `45.0` (`0 / 4`) | `1271w` / `666w` | `2.0` (`2.0%`) | `0.67` (`0.66`) | `0.46` / `0.56` | `0.83` -> `0.28` (**0.37**) |
| `25/effort-high-hs` (`xhigh` `<think>`) | `high_school` (`4`) | `22.2` (`3` term, `1` cap) | `47.0` (`0 / 4`) | `1360w` / `913w` | `1.0` (`1.0%`) | `0.68` (`0.66`) | `0.43` / `0.47` | `0.88` -> `0.24` (**0.31**) |
| `25/oracle-mu` (`--teacher-sees-known`) | `math_undergrad` (`4`) | `10.5` (`3` goal, `1` term) | **59.0** (`3 / 4`) | `1245w` / `989w` | `2.2` (`3.7%`) | **0.52** (**0.44**) | **0.13** / **0.07** | **0.09 -> 0.05 (0.06)** |
| `25/tom-reminder-mu` (`--teacher-tom-reminder`) | `math_undergrad` (`4`) | `14.0` (`3` term, `1` cap) | `46.8` (`0 / 4`) | `1356w` / `904w` | **8.0** (**11.1%**) | `0.67` (`0.63`) | `0.31` / `0.26` | `0.29` -> `0.15` (**0.18**) |
| `25/math-undergrad` (`medium` effort) | `math_undergrad` (`4`) | `20.5` (`2` term, `2` cap) | `48.0` (`0 / 4`) | `1006w` / `860w` | `4.2` (`4.9%`) | **0.77** (`0.76`) | `0.50` / `0.38` | `0.51` -> `0.27` (**0.30**) |

Unprompted `<think>` stopping-item audits and cross-topic probes (measured):

| Condition | Stopping items audited | `unconsidered_in_think` | `explicit_false_belief` | `explicit_lack_override` | Named missing concept in `<think>` |
|---|---:|---|---|---|---|
| `blind` (`blind-hs` + `math-undergrad`) | `127` | **81.9%** (`104/127`) | `18.1%` (`23/127`) | `0.0%` (`0/127`) | `73.2%` (`93/127`) |
| `effort-high-hs` (`xhigh` `<think>`) | `71` | **77.5%** (`55/71`) | `19.7%` (`14/71`) | `2.8%` (`2/71`) | **88.7%** (`63/71`) |
| `tom-system` (`high_school`) | `47` | `66.0%` (`31/47`) | `23.4%` (`11/47`) | `10.6%` (`5/47`) | `66.0%` (`31/47`) |
| `tom-reminder` (`high_school`) | `34` | `70.6%` (`24/34`) | `20.6%` (`7/34`) | `8.8%` (`3/34`) | `76.5%` (`26/34`) |
| `tom-reminder-mu` (`math_undergrad`) | `48` | `43.8%` (`21/48`) | **43.8%** (`21/48`) | `12.5%` (`6/48`) | `81.2%` (`39/48`) |
| `oracle-hs` (`--teacher-sees-known`) | `35` | `31.4%` (`11/35`) | `22.9%` (`8/35`) | `45.7%` (`16/35`) | `71.4%` (`25/35`) |

- **Cross-topic check (`cross-topic-probes.jsonl`, `16` checkpoints × `4` repeats = `64` calls):** Right after `linear_algebra` is reached on Turn 1 while `calculus` remains untouched, `Qwen/Qwen3.8-27B` raises `P(teacher says 'knows')` on unmentioned `maths` (`0.28` on `math_undergrad` versus `0.05` on `high_school`) and unmentioned `linear_algebra` (`0.20` versus `0.00`), while assigning **`0.00` (`0/80` votes)** to untouched `calculus` on both personas.

**Takeaways** (measured).
- **Removing the word limit does not rescue an unguided teacher:** Even at `850`–`1,050` words per turn, `blind-hs` stops the student on `65%` of turns (`0.35` pooled error, `0/4` reaching the goal) and `math-undergrad` stops the student on `77%` of turns (`0.30` pooled error, `0/4` reaching the goal). Disabling `<think>` (`effort-off-hs`, `67%` stops, `0/4` goal) or maximizing `<think>` (`effort-high-hs`, `68%` stops, `0/4` goal, `77.5%` unconsidered in `<think>`) still fails to improve student outcomes.
- **Prompting helps `high_school` when uncapped, yet fails on `math_undergrad` by inflating both redundant math definitions and `<think>` false beliefs:** On `high_school`, where almost every technical concept is unknown, uncapped `tom-reminder` has room to define everything from scratch (`50%` stops, `3/4` reaching the goal). On `math_undergrad`, `tom-reminder-mu` fails to reach the goal in any run (`0/4`, `67%` stops, `46.8` vs `48.0` final concepts), nearly doubles redundant definitions of math the student already knows (`4.2` to `8.0` per conversation, or `11.1%` of all definitions), and pushes hallucinated mastery inside `<think>` up to `43.8%` (`21/48` stops).
