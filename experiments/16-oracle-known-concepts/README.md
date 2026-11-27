# 16. Controls: alphabetical oracle state (`16/oracle`) and concept vocabulary (`16/concepts`)

**Question.** In the blind default baseline (`15/both`), `56%` of teacher messages (`39/70` turns) stop the student mid-explanation, and the per-concept pooled error rate is `0.17` (`0.73` on turn 1 -> `0.11` across later turns; `2/4` goal completion). Two control questions arise:
- **Execution ceiling (`16/oracle`):** When student-state uncertainty is removed—without handing the teacher a pre-sorted prerequisite order—how cleanly can `claude-opus-5-5` sequence and write explanations?
- **Vocabulary-list worry (`16/concepts`):** Because `16/oracle` also reveals the names of the 61 curriculum concepts, does seeing those 61 concept names alone (sorted alphabetically, without `K`) lower errors, or does `16/oracle`'s gain require knowing `K`?

**Setup.** Four runs per control at commit `5da0e55` (`--persona high_school --learner llm --turns 25`, point-blank background questioning forbidden), compared against `15/both`:
- **Oracle state (`16/oracle`, `--teacher-sees-known`):** Before every turn, a private note splits the 61 non-goal concept names **alphabetically (A–Z)** into `Already known` and `Still needed (not yet known)`, with no concept definitions and no prerequisite edges (`routes`).
- **Concept vocabulary only (`16/concepts`, `--teacher-sees-concepts`):** The teacher's system prompt lists those exact 61 concept names **alphabetically (A–Z)** once, without `K`.

```bash
uv run python run.py ../experiments/16-oracle-known-concepts/oracle-1 --persona high_school --learner llm --turns 25 --teacher-sees-known
uv run python run.py ../experiments/16-oracle-known-concepts/concepts-1 --persona high_school --learner llm --turns 25 --teacher-sees-concepts
```

**Results** (measured). Summary across 4 runs per condition, followed by pooled per-concept error rates binned by the size of `K` before each turn (`K = 11` occurs only on turn 1):

| Condition | Final `K` of 62 in 4 runs (mean) | Reached goal | Stops / turns | Explained, missing prereq | Used, unknown | Pooled error rate: turn 1 -> turns 2+ (overall) |
|---|---|---|---|---|---|---|
| `15/both` (blind default) | 46, 48, 41, 44 (44.8) | 2 / 4 (turns 8, 12) | 39 / 70 (**0.56**) | 0.20 (45/227) | 0.24 (45/190) | 0.73 -> 0.11 (**0.17**, 111/666) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | 55, 37, 56, 58 (51.5) | 3 / 4 (turns 6, 6, 17) | 36 / 54 (**0.67**) | 0.24 (69/290) | 0.38 (55/144) | 0.63 -> 0.19 (**0.22**, 169/786) |
| `16/oracle` (`--teacher-sees-known`, A–Z) | 61, 59, 62, 62 (**61.0**) | **3 / 4** (turns 10, 5, 6) | **11 / 46 (0.24)** | **0.06** (15/236) | **0.04** (9/215) | **0.02 -> 0.03 (0.03, 26/826)** |

| Condition | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `15/both` (blind default) | 0.73 (45/62) | 0.10 (12/123) | 0.14 (29/214) | 0.09 (25/267) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | 0.63 (29/46) | 0.06 (6/103) | 0.16 (38/243) | 0.24 (96/394) |
| `16/oracle` (`--teacher-sees-known`, A–Z) | **0.02** (1/47) | **0.00** (0/64) | **0.01** (2/162) | **0.04** (23/553) |

**Takeaways** (measured).
- **Knowing the 61 concept names without `K` does not lower error rates (`16/concepts` vs `15/both`):** Once prerequisite-depth ordering is removed in favor of alphabetical A–Z order, `16/concepts` has slightly higher per-concept error rates (`0.22` vs `0.17`) and turn-stop rates (`67%` vs `56%`) than the blind baseline, while reaching slightly higher mean `K` (`51.5` vs `44.8`, `3/4` vs `2/4` goal) because knowing the target vocabulary prompts coverage of all three goal branches when runs do not stall (`concepts-2` stalled on `lm_loss` and `partial_derivatives` across turns 9–25).
- **`16/oracle`'s low error rate (`0.03` vs `0.17–0.22`) comes strictly from knowing `K`:** Partitioning the exact same alphabetical A–Z list into `Already known` and `Still needed` cuts turn-1 errors from `0.63–0.73` (`4/4` stops) to `0.02` (`1/47`), cuts overall per-concept errors 6–7x (`0.03` vs `0.17–0.22`), and finishes all 62 concepts in 5 and 6 turns with **zero stops** in `oracle-3` and `oracle-4` (`oracle-1` finished in 10 turns with 2 stops; `oracle-2` reached `59/62` by turn 14 and recapped `forward_pass` only as `mentions` in turns 14–18).
