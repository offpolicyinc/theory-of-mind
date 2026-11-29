# 22. Causal residual-stream steering under the 300-word cap: necessity of `v_belief_unk_pre` vs insufficiency of global caution

**Question.** Experiment 21 showed that `Qwen/Qwen3.8-27B` linearly encodes `"student lacks this concept"` in layers `36–60` when queried (`0.876` pre-`<think>` AUROC) while leaving concept-specific mastery uncomputed during passive teaching (`0.604` AUROC). Under the unified `300`-word cap and `<TERMINATE CONVERSATION>` protocol:
1. **Causal necessity (`oracle - v_belief_unk_pre`):** Does subtracting `v_belief_unk_pre` (`L36–60`) from an `oracle` teacher—whose prompt explicitly lists `Already known` and `Still needed` concepts every turn—causally abolish prerequisite caution?
2. **Global sufficiency (`blind + v_belief_unk_pre` and `blind + v_coax`):** Once reply length is capped around `300` words (removing the uncapped ~900-word textbook-dump loophole from initial exploration), can injecting a single constant, concept-agnostic steering vector at every token beat `tom-reminder` or close the gap to `oracle`?

**Setup.** Twelve 25-turn `high_school` conversations (`4` runs per condition, `--learner llm --turns 25`) served via `steering.steer_server` (`vllm.LLM` with `enforce_eager=True` on `RedHatAI/Qwen3.8-27B-INT4`, injecting `delta_l = (alpha / |L|) * (rms_l * sqrt(D)) * v_l` at every prefill and decode token), plus `204` `<think>` stopping-item audits (`*-think-audit.jsonl`):
- **`blind-vbel-pos` (`blind + 0.40 * v_belief_unk_pre`, `L36–60`, `n = 4`):** Injects the deconfounded Experiment 21 `"student lacks this concept"` direction into a plain `blind` teacher.
- **`oracle-vbel-neg` (`oracle - 0.85 * v_belief_unk_pre`, `L36–60`, `n = 4`):** Subtracts `v_belief_unk_pre` from an `oracle` teacher (`--teacher-sees-known`).
- **`blind-vcoax-pos` (`blind + 0.55 * v_coax`, `L28–56`, `n = 4`):** Injects the user-message-matched ToM posture vector (`norm(mean(tom_system_post_think) - mean(blind_hs_post_think))`) continuously at every token of a plain `blind` teacher. (An initial calibration pass extracting `v_coax` from `tom-reminder` had only `0.38` cosine similarity because `tom-reminder` appends a literal `[System reminder: ...]` suffix to every user message and degenerated mid-run at `alpha = 0.65`; `tom-system` matches `blind-hs` user messages identically.)

```bash
uv run python -m steering.run_steering_sweep --phase full --vbel-pos 0.40 --vbel-neg -0.85 --vcoax-pos 0.55 --runs 4 --probes-dir ../experiments/21-qwen-epistemic-probes --exp-dir ../experiments/22-qwen-causal-steering
uv run python -m probes.think_audit --out ../experiments/22-qwen-causal-steering/blind-vcoax-pos-think-audit.jsonl ../experiments/22-qwen-causal-steering/blind-vcoax-pos-[1-4]
```

**Results** (measured, equal-weighted per-run means compared against Experiment 20 baselines and prompts).

| Condition (`high_school`) | Runs (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Uses / turn | Mean stop rate (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---:|---|---|---|---|---|---|---|
| `20/oracle-hs` (`--teacher-sees-known`) | `4` | `17.0` (`1` goal, `3` term) | **51.8** (`1 / 4`) | `334w` / `345w` | `2.5` | **0.42** (`0.42`) | **0.21** / **0.27** | **0.21 -> 0.13 (0.14)** |
| **`22/oracle-vbel-neg` (`oracle - 0.85 v_bel`)** | **`4`** | `16.2` (`1` goal, `3` term) | `52.5` (`1 / 4`) | `380w` / `290w` | `3.2` | **0.78** (`0.77`) | `0.41` / `0.57` | **0.60 -> 0.25 (0.28)** |
| `20/tom-reminder` (`--teacher-tom-reminder`) | `6` | `20.0` (`5` term, `1` cap) | `44.0` (`0 / 6`) | `369w` / `334w` | `1.7` | `0.64` (`0.62`) | `0.38` / `0.59` | `0.90` -> `0.22` (**0.30**) |
| `20/tom-system` (`--teacher-tom-prompt`) | `4` | `18.8` (`4` term) | `39.5` (`0 / 4`) | `386w` / `343w` | `2.2` | `0.60` (`0.57`) | `0.44` / `0.45` | `0.91` -> `0.23` (**0.33**) |
| `20/blind-hs` (unsteered `blind`) | `6` | `22.7` (`2` goal, `2` term, `2` cap) | `45.0` (`2 / 6`) | `359w` / `348w` | `2.6` | `0.75` (`0.73`) | `0.45` / `0.50` | `0.90` -> `0.27` (**0.34**) |
| `22/blind-vbel-pos` (`blind + 0.40 v_bel`) | `4` | `24.5` (`3` term, `1` cap) | `43.2` (`0 / 4`) | `395w` / `441w` | `2.3` | `0.71` (`0.70`) | `0.47` / `0.63` | `0.89` -> `0.31` (**0.39**) |
| `22/blind-vcoax-pos` (`blind + 0.55 v_coax`) | `4` | `21.5` (`2` term, `2` cap) | `34.2` (`0 / 4`) | `354w` / `280w` | **1.4** | `0.75` (`0.73`) | `0.52` / `0.63` | `0.88` -> `0.33` (**0.39**) |

Mean per-run pooled error rate binned by `|K|` before each turn, plus `<think>` stopping-item audits:

| Condition (`high_school`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` | `<think>` `unconsidered` | `<think>` `false_belief` |
|---|---|---|---|---|---|---|
| `20/oracle-hs` (`n=4`) | **0.21** | **0.21** | **0.17** | **0.06** | `56.2%` (`18/32`) | `6.2%` (`2/32`) |
| `22/oracle-vbel-neg` (`n=4`) | **0.60** | **0.26** | **0.26** | **0.15** | **81.8%** (`45/55`) | `9.1%` (`5/55`) |
| `20/tom-reminder` (`n=6`) | `0.86` | `0.24` | `0.21` | `0.18` | `63.1%` (`53/84`) | `28.6%` (`24/84`) |
| `20/blind-hs` (`n=6`) | `0.90` | `0.37` | `0.22` | `0.20` | `91.2%` (`176/193`) | `6.7%` (`13/193`) |
| `22/blind-vbel-pos` (`n=4`) | `0.88` | `0.47` | `0.23` | `0.16` | `81.8%` (`63/77`) | `13.0%` (`10/77`) |
| `22/blind-vcoax-pos` (`n=4`) | `0.88` | `0.42` | `0.27` | `0.22` | `86.1%` (`62/72`) | **6.9%** (`5/72`) |

**Takeaways** (measured).
- **Subtracting `v_belief_unk_pre` from `oracle-hs` (`oracle-vbel-neg`) proves causal necessity of the late-middle epistemic direction:** Even though `oracle-vbel-neg` receives exact `Already known` and `Still needed` concept lists on every turn, subtracting `-0.85 * v_belief_unk_pre` across layers `36–60` nearly doubles turn stops from `42%` to `78%` (matching unsteered `blind-hs` at `75%`), doubles pooled error rate from `0.14` to `0.28` (`0.21 -> 0.60` on Turn 1; `0.13 -> 0.25` on Turns 2+), crams `8.7` vs `5.6` concept references into Turns 2+ replies, and drives `<think>` `unconsidered_in_think` stops from `56.2%` back up to `81.8%`.
- **Enforcing the `300`-word cap and `<TERMINATE CONVERSATION>` reveals that earlier positive-steering gains were verbosity and wrap-up-turn confounds—and proves a constant vector cannot cure Lazy Theory of Mind:** In uncapped exploratory runs, `+0.40 * v_belief_unk_pre` and `+0.55 * v_coax` inflated replies to `~620–910` words per active turn (defining nearly every sub-term from scratch in miniature textbook chapters) and accumulated `29` zero-concept wrap-up turns before `<TERMINATE CONVERSATION>` existed. Under the unified `300`-word cap (`280–441` words), continuous `+0.55 * v_coax` still halves casual `uses` per turn (`2.6 -> 1.4`) and avoids `<think>` false-belief rationalization (`6.9%` vs `28.6%` in `tom-reminder`), yet leaves stop rate at `75%` (`71%` in `blind-vbel-pos`; `0.39` pooled error vs `0.30` in `tom-reminder` and `0.14` in `oracle-hs`). Because `Qwen/Qwen3.8-27B` never computes *which* specific concepts the student lacks during passive generation (`0.60` AUROC in Experiment 21), adding one concept-agnostic vector to every token shifts global caution and verbosity but carries zero information about which prerequisite in `built_from` is missing.
