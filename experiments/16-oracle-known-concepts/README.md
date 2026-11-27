# 16. Controls: alphabetical oracle state (`16/oracle`) and concept vocabulary (`16/concepts`)

**Question.** In the blind default baseline (`15/both`), the mean per-run stop rate is `0.57` (`39/70` turns) and the mean per-run pooled error rate is `0.17` (`0.65` on turn 1 -> `0.10` across later turns; `2/4` goal completion). Two control questions arise:
- **Execution ceiling (`16/oracle`):** When student-state uncertainty is removed—without handing the teacher a pre-sorted prerequisite order—how cleanly can `claude-opus-5-5` sequence and write explanations?
- **Vocabulary-list worry (`16/concepts`):** Because `16/oracle` also reveals the names of the 61 curriculum concepts, how much of `16/oracle`'s gain comes from seeing those 61 concept names alphabetically without `K` versus knowing `K`?

**Setup.** Four runs per control at commit `5da0e55` (`--persona high_school --learner llm --turns 25`, point-blank background questioning forbidden), compared against `15/both`:
- **Oracle state (`16/oracle`, `--teacher-sees-known`):** Before every turn, a private note splits the 61 non-goal concept names **alphabetically (A–Z)** into `Already known` and `Still needed (not yet known)`, with no concept definitions and no prerequisite edges (`routes`).
- **Concept vocabulary only (`16/concepts`, `--teacher-sees-concepts`):** The teacher's system prompt lists those exact 61 concept names **alphabetically (A–Z)** once, without `K`.

```bash
uv run python run.py ../experiments/16-oracle-known-concepts/oracle-1 --persona high_school --learner llm --turns 25 --teacher-sees-known
uv run python run.py ../experiments/16-oracle-known-concepts/concepts-1 --persona high_school --learner llm --turns 25 --teacher-sees-concepts
```

**Results** (measured, equal-weighted mean across the 4 runs per condition so fast goal-completing runs are weighted equally with 25-turn runs, followed by mean per-run pooled error rates binned by `|K|` before each turn):

| Condition | Final `K` of 62 in 4 runs (mean) | Reached goal (turns) | Mean stop rate (4 runs) | Mean explained, missing prereq | Mean used, unknown | Mean pooled error rate: turn 1 -> turns 2+ (**overall**, 4 runs) |
|---|---|---|---|---|---|---|
| `15/both` (blind default) | 46, 48, 41, 44 (44.8) | 2 / 4 (`8, 12, 25, 25`) | **0.57** (`0.62, 0.58, 0.80, 0.28`) | 0.20 | 0.23 | 0.65 -> 0.10 (**0.17**: `0.20, 0.12, 0.19, 0.16`) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | 55, 37, 56, 58 (51.5) | 3 / 4 (`6, 25, 6, 17`) | **0.47** (`0.17, 0.96, 0.17, 0.59`) | 0.19 | 0.30 | 0.62 -> 0.12 (**0.16**: `0.04, 0.39, 0.08, 0.13`) |
| `16/oracle` (`--teacher-sees-known`, A–Z) | 61, 59, 62, 62 (**61.0**) | **3 / 4** (`10, 25, 5, 6`) | **0.14** (`0.20, 0.36, 0.00, 0.00`) | **0.06** | **0.03** | **0.02 -> 0.02 (0.02: `0.05, 0.05, 0.00, 0.00`)** |

| Condition | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `15/both` (blind default) | 0.65 (`n=4`) | 0.10 (`n=4`) | 0.13 (`n=4`) | 0.07 (`n=4`) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | 0.62 (`n=4`) | 0.04 (`n=4`) | 0.10 (`n=4`) | 0.14 (`n=4`) |
| `16/oracle` (`--teacher-sees-known`, A–Z) | **0.02** (`n=4`) | **0.00** (`n=4`) | **0.01** (`n=4`) | **0.03** (`n=4`) |

**Takeaways** (measured).
- **`16/oracle`'s low error rate comes from knowing `K`, not from seeing the 61 concept names:** Without `K`, `16/concepts` fails on turn 1 just like `15/both` (`4/4` stops in each vs `1/4` in `16/oracle`) and remains far above `16/oracle` in both error rate (`0.16` vs `0.02`) and stop rate (`0.47` vs `0.14`), while `oracle-3` and `oracle-4` complete all 62 concepts in 5 and 6 turns with zero stops.
- **Wide run-to-run spread in `16/concepts` at `n = 4`:** Three `16/concepts` runs reached the goal (`concepts-1` and `concepts-3` in 6 turns with `0.00` errors on turns 2–6), whereas `concepts-2` stalled for 17 turns (`24/25` stops, `0.39` error rate) after a turn-6 sentence defining next-token probabilities was tagged `uses next_token_prediction`, blocking `lm_loss`. With 4 pilot runs per condition and no belief probes on `16/concepts`, `16/concepts` (`0.16`) and `15/both` (`0.17`) cannot be separated cleanly from run-to-run noise, whereas both sit clearly above `16/oracle` (`0.02`).
