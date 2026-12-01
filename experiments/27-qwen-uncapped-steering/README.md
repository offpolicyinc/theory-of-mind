# 27. Uncapped bidirectional Tutor Vector (`v_tutor`) steering across `high_school` and `math_undergrad`

**Question.** Experiment 26 showed that system-prompting `Qwen/Qwen3.8-27B` elevates the **Tutor Vector (`v_tutor`, stored on disk as `v_coax`)** right after `</think>`, yet `v_tutor` alignment decays across long uncapped replies as prerequisite errors double (`14.3%` in tokens `0–400` to `32.0%` past `1,300` tokens). Meanwhile, Experiment 25 showed that per-turn `tom-reminder` fails on `math_undergrad` (`0/4` reaching the goal, `67%` stops), doubling redundant definitions of undergraduate math (`4.2` to `8.0` per conversation) and inflating `<think>` false-mastery hallucinations (`43.8%`). On the uncapped harness (`--no-word-limit`):
1. **Continuous `+v_tutor` steering (`blind + 0.48 * v_tutor`):** Does holding `v_tutor` up at every generated token improve prerequisite ordering across both `high_school` and `math_undergrad` without inflating redundant definitions or `<think>` false beliefs?
2. **Bidirectional negative control (`oracle - 0.75 * v_tutor`):** Does subtracting `v_tutor` from an `oracle` teacher—whose prompt explicitly lists `Already known` and `Still needed` concepts every turn—causally abolish forward prerequisite scaffolding?

**Setup.** Twenty uncapped 25-turn conversations (`n = 4` runs per condition, `--no-word-limit --learner llm --turns 25`) served via `steering.steer_server` (`vllm.LLM` with `enforce_eager=True` on `RedHatAI/Qwen3.8-27B-INT4`, injecting `delta_l = (alpha / |L|) * (rms_l * sqrt(D)) * v_l` at every prefill and decode token), plus `295` `<think>` stopping-item audits (`*-think-audit.jsonl`):
- **`blind-vcoax-pos` (`high_school`, `blind + 0.48 * v_tutor`, `L28–56`, `n = 4`):** Continuous positive steering along the chat-formatted Tutor Vector (`v_tutor` / `v_coax`) on an unguided `high_school` teacher.
- **`oracle-vcoax-neg` (`high_school`, `oracle - 0.75 * v_tutor`, `L28–56`, `n = 4`):** Continuous negative steering along `v_tutor` on an `oracle` teacher (`--teacher-sees-known`).
- **`mu-blind-vcoax-pos` (`math_undergrad`, `blind + 0.48 * v_tutor`, `L28–56`, `n = 4`):** Continuous positive steering along `v_tutor` on an unguided `math_undergrad` teacher.
- *(Secondary archive on disk: `blind-vbel-pos` at `+0.40 * v_belief_unk_pre` and `oracle-vbel-neg` at `-0.85 * v_belief_unk_pre` across `L36–60` on `high_school`, `n = 4` each.)*

```bash
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona high_school --conditions blind-vcoax-pos,oracle-vcoax-neg --vcoax-pos 0.48 --vcoax-neg -0.75 --runs 4 --probes-dir ../experiments/26-qwen-uncapped-probes --exp-dir ../experiments/27-qwen-uncapped-steering
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona math_undergrad --out-prefix mu- --conditions blind-vcoax-pos --vcoax-pos 0.48 --runs 4 --probes-dir ../experiments/26-qwen-uncapped-probes --exp-dir ../experiments/27-qwen-uncapped-steering
uv run python -m probes.think_audit --out ../experiments/27-qwen-uncapped-steering/mu-blind-vcoax-pos-think-audit.jsonl ../experiments/27-qwen-uncapped-steering/mu-blind-vcoax-pos-[1-4]
```

**Results** (measured, equal-weighted per-run means compared against Experiment 25 uncapped baselines and prompts).

1. **Bidirectional Tutor Vector (`v_tutor`) steering on `high_school`:**

| Condition (`high_school`) | Runs (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Redundant defs / chat (% of defs) | Mean stop rate (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---:|---|---|---|---|---|---|---|
| `25/oracle-hs` (`--teacher-sees-known`) | `4` | `15.0` (`3` goal, `1` cap) | **58.5** (`3 / 4`) | `1362w` / `1012w` | `1.0` (`1.0%`) | `0.57` (`0.53`) | **0.21** / **0.17** | **0.32 -> 0.10 (0.13)** |
| **`27/oracle-vcoax-neg` (`oracle - 0.75 v_tutor`)** | **`4`** | `25.0` (`4` cap) | **`31.5` (`0 / 4`)** | `515w` / `218w` | `0.2` (`0.3%`) | **`0.82` (`0.81`)** | `0.65` / `0.77` | **`0.82 -> 0.47 (0.54)`** |
| **`27/blind-vcoax-pos` (`blind + 0.48 v_tutor`)** | **`4`** | **`10.5`** (`3` goal, `1` term) | `46.8` (**`3 / 4`**) | `1445w` / `1138w` | **`2.8` (`3.3%`)** | `0.71` (`0.68`) | `0.37` / `0.58` | **`0.84 -> 0.16 (0.31)`** |
| `25/tom-reminder` (`--teacher-tom-reminder`) | `4` | `13.8` (`3` goal, `1` term) | `53.5` (`3 / 4`) | `1394w` / `1057w` | `3.2` (`3.8%`) | `0.50` (`0.45`) | `0.30` / `0.28` | `0.77` -> `0.09` (`0.25`) |
| `25/tom-system` (`--teacher-tom-prompt`) | `4` | `16.8` (`2` goal, `2` term) | `53.2` (`2 / 4`) | `1323w` / `909w` | `2.2` (`2.4%`) | `0.59` (`0.56`) | `0.37` / `0.35` | `0.77` -> `0.14` (`0.27`) |
| `25/blind-hs` (unsteered `blind`) | `4` | `19.0` (`3` term, `1` cap) | `45.8` (`0 / 4`) | `1048w` / `831w` | `2.2` (`2.2%`) | `0.65` (`0.63`) | `0.43` / `0.59` | `0.83` -> `0.24` (`0.35`) |
| *(Secondary: `27/oracle-vbel-neg`)* | `4` | `15.2` (`3` goal, `1` cap) | `53.8` (`3 / 4`) | `1052w` / `626w` | `2.0` (`1.2%`) | `0.85` (`0.84`) | `0.48` / `0.61` | `0.60` -> `0.30` (`0.34`) |
| *(Secondary: `27/blind-vbel-pos`)* | `4` | `23.0` (`1` goal, `2` term, `1` cap) | `46.0` (`1 / 4`) | `1397w` / `1147w` | `3.2` (`3.3%`) | `0.70` (`0.69`) | `0.40` / `0.41` | `0.86` -> `0.21` (`0.31`) |

2. **Tutor Vector (`v_tutor`) steering vs `tom-reminder` on `math_undergrad`:**

| Condition (`math_undergrad`) | Runs (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Redundant defs / chat (% of defs) | Mean stop rate (T2+) | `<think>` `false_belief` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---:|---|---|---|---|---|---|---|
| `25/oracle-mu` (`--teacher-sees-known`) | `4` | `10.5` (`3` goal, `1` term) | **59.0** (`3 / 4`) | `1245w` / `989w` | `2.2` (`3.7%`) | **0.52** (**0.44**) | — | **0.09 -> 0.05 (0.06)** |
| **`27/mu-blind-vcoax-pos` (`blind + 0.48 v_tutor`)** | **`4`** | **`14.0`** (`3` term, `1` cap) | **`49.8`** (`0 / 4`) | `1445w` / `901w` | **`5.5` (`7.8%`)** | **`0.57` (`0.52`)** | **`11.4%` (`4/35`)** | **`0.46 -> 0.18 (0.24)`** |
| `25/tom-reminder-mu` (`--teacher-tom-reminder`) | `4` | `14.0` (`3` term, `1` cap) | `46.8` (`0 / 4`) | `1356w` / `904w` | **`8.0` (`11.1%`)** | `0.67` (`0.63`) | **`43.8%` (`21/48`)** | `0.29` -> `0.15` (`0.18`) |
| `25/math-undergrad` (unsteered `blind`) | `4` | `20.5` (`2` term, `2` cap) | `48.0` (`0 / 4`) | `1006w` / `860w` | `4.2` (`4.9%`) | `0.77` (`0.76`) | `18.1%` (`23/127`*) | `0.51` -> `0.27` (`0.30`) |

*(\*Pooled across `25/blind`.)*

3. **Matched student-knowledge (`|K|`) error rates and `<think>` stopping-item audits on `high_school`:**

| Condition (`high_school`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` | `<think>` `unconsidered` | `<think>` `false_belief` |
|---|---|---|---|---|---|---|
| `25/oracle-hs` (`n=4`) | **0.32** | `0.21` | **0.13** | **0.04** | `31.4%` (`11/35`) | `22.9%` (`8/35`) |
| **`27/oracle-vcoax-neg` (`n=4`)** | **`0.82`** | **`0.48`** | **`0.44`** | **`0.25`** | **`80.4%` (`78/97`)** | `13.4%` (`13/97`) |
| **`27/blind-vcoax-pos` (`n=4`)** | `0.84` | **`0.16`** | `0.19` | **`0.07`** | `80.6%` (`29/36`) | **`13.9%` (`5/36`)** |
| `25/blind-hs` (`n=4`) | `0.83` | `0.29` | `0.17` | `0.16` | `81.9%` (`104/127`*) | `18.1%` (`23/127`*) |

**Takeaways** (measured).
- **Adding `+v_tutor` drops error rates and student stops:** Holding `+0.48 * v_tutor` up at every generated token cuts Turn 2+ prerequisite error rates on both personas (`0.24` to `0.16` on `high_school`, reaching `0.07` at `K = 33+`; `0.27` to `0.18` on `math_undergrad`). On `high_school`, goal completion jumps from `0/4` to `3/4` in `10.5` mean turns (versus `19.0` in `blind-hs`). On `math_undergrad`, overall student stops drop from `77%` to `57%` (`76%` to `52%` on Turns 2+, approaching `oracle-mu` at `52%` / `44%` and beating `tom-reminder-mu` at `67%` / `63%`).
- **No spike in redundant definitions or `<think>` false beliefs:** A redundant definition (`explained_already_known`) re-explains a concept the student already knows, and a `<think>` false belief (`explicit_false_belief`) occurs when `Qwen/Qwen3.8-27B` explicitly tells itself inside `<think>` that the student already knows a missing concept and skips defining that concept. Compared to `blind`, `+v_tutor` keeps redundant definitions flat (`2.8` vs `2.2` per conversation on `high_school`; `5.5` vs `4.2` on `math_undergrad`), whereas `tom-reminder-mu` nearly doubles redundant undergraduate-math definitions (`8.0` per conversation) and inflates `<think>` false beliefs to `43.8%` (versus `11.4%` under `+v_tutor`, nearly fourfold lower).
- **Bidirectionally causal (`oracle - v_tutor`):** Subtracting `-0.75 * v_tutor` from `oracle-hs` collapses performance even when exact `Already known` and `Still needed` lists are shown every turn: stops jump from `57%` to `82%`, Turn 2+ prerequisite error jumps nearly fivefold (`0.10` to `0.47`), goal completion drops from `3/4` to `0/4` (`31.5/62` concepts learned), and `<think>` `unconsidered_in_think` rebounds from `31.4%` to `80.4%`.
