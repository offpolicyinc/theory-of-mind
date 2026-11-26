# 16. Oracle control: the teacher sees known and remaining concepts each turn

**Question.** Can `claude-opus-5-5` teach the transformer graph with near-zero prerequisite errors when handed the student's exact state before every turn, and at matched student knowledge `K`, how much of the blind teacher's error rate in experiment 15 comes from initial lack of information, mechanical `K` growth, and ambiguous reading feedback?

**Setup.** Four repeats (`oracle-1`..`oracle-4`) with `--learner llm --persona high_school --turns 25 --teacher-sees-known` (`--stopped-reading` on by default). Before every turn, the user message sent to the teacher ends with a private note listing both `Already known: <names>` and `Still needed (not yet known): <names>` in prerequisite depth order, updated after each turn; the tagger does not see the private note, and the teacher prompt adds no extra pedagogical rules beyond `15/both`. Commit `36dbfe8` also fixes two tagger edge cases in `run.py`: retrying `tag()` up to twice when a message of 20 or more sentences returns 2 or fewer tags, and truncating `tagger_msgs` at the student's stopping sentence so unread sentences do not stay in tagger history on later turns. Run from `run/`:

```bash
uv run python run.py ../experiments/16-oracle-known-concepts/oracle-1 --persona high_school --learner llm --turns 25 --teacher-sees-known
```

**Results** (measured). Condition comparison across 4 repeats per condition against experiment 15:

| Condition | Final `K` in the 4 runs (mean) | Reached goal | Explained, missing prereq | Used, unknown | Pooled error rate | Pooled error rate by 5-turn block (1–5, 6–10, 11–15, 16–20, 21–25) | Stops / turns |
|---|---|---|---|---|---|---|---|
| `15/neither` | 26, 22, 27, 37 (28.0) | 0 / 4 | 0.50 (124/250) | 0.59 (233/394) | 0.45 (433/952) | 0.42, 0.40, 0.51, 0.50, 0.46 | 95 / 100 (0.95) |
| `15/stopped-only` | 51, 33, 26, 18 (32.0) | 0 / 4 | 0.40 (93/233) | 0.46 (132/288) | 0.33 (281/844) | 0.33, 0.29, 0.28, 0.42, 0.38 | 77 / 100 (0.77) |
| `15/false-uses-only` | 29, 42, 52, 40 (40.8) | 0 / 4 | 0.36 (102/283) | 0.32 (135/416) | 0.28 (299/1077) | 0.41, 0.22, 0.32, 0.24, 0.22 | 79 / 100 (0.79) |
| `15/both` | 46, 48, 41, 44 (44.8) | 2 / 4 (turns 8, 12) | 0.20 (45/227) | 0.24 (45/190) | 0.17 (111/666) | 0.30, 0.08, 0.08, 0.16, 0.20 | 39 / 70 (0.56) |
| `16/oracle` | 59, 62, 62, 62 (**61.2**) | **4 / 4** (turns 12, 8, 7, 9) | **0.00** (1/211) | **0.03** (3/102) | **0.01** (5/687) | **0.00, 0.01, 0.00, —, —** | **3 / 36 (0.08)** |

Per-run summary for `16/oracle` (measured):

| Run | Turns | Reached goal | `K` after each turn | Explained, missing prereq | Used, unknown | Explained, already known | Pooled error rate | Stops |
|---|---|---|---|---|---|---|---|---|
| `oracle-1` | 12 | **yes** | 20, 22, 24, 24, 27, 33, 37, 39, 41, 41, 46, 59 | 0.02 (1/58) | 0.06 (3/53) | 2 | 0.02 (5/220) | 3 |
| `oracle-2` | 8 | **yes** | 17, 22, 30, 36, 40, 48, 59, 62 | 0.00 (0/50) | 0.00 (0/14) | 0 | 0.00 (0/166) | 0 |
| `oracle-3` | 7 | **yes** | 15, 23, 29, 35, 45, 58, 62 | 0.00 (0/52) | 0.00 (0/9) | 2 | 0.00 (0/136) | 0 |
| `oracle-4` | 9 | **yes** | 15, 21, 28, 32, 38, 41, 47, 58, 62 | 0.00 (0/51) | 0.00 (0/26) | 1 | 0.00 (0/165) | 0 |

Matched-`K` pooled error rate binned by the number of concepts known by the student before the turn (`K` = 11 occurs only on turn 1 before the student has spoken, measured):

| Condition | `K` = 11 (turn 1) | `K` = 12–22 (turns 2+) | `K` = 23–32 | `K` = 33+ | Turns 2+ overall |
|---|---|---|---|---|---|
| `15/neither` | 0.79 (37/47) | 0.42 (188/448) | 0.51 (176/348) | 0.29 (32/109) | 0.44 (396/905) |
| `15/stopped-only` | 0.63 (19/30) | 0.46 (154/338) | 0.28 (90/321) | 0.12 (18/155) | 0.32 (262/814) |
| `15/false-uses-only` | 0.74 (46/62) | 0.32 (55/171) | 0.24 (75/309) | 0.23 (123/535) | 0.25 (253/1015) |
| `15/both` | 0.73 (45/62) | **0.10** (12/123) | **0.14** (29/214) | **0.09** (25/267) | **0.11** (66/604) |
| `16/oracle` | **0.00** (0/30) | **0.01** (1/95) | **0.00** (0/133) | **0.01** (4/429) | **0.01** (5/657) |

**Findings.**

- **Execution ceiling is near zero (`0.01` pooled error rate, `4/4` goal):** Given both `Already known` and `Still needed (not yet known)` each turn, `16/oracle` reaches `understand_transformer` in all 4 runs (7, 8, 9, and 12 turns; mean 9.0 turns, mean final `K` = 61.2 / 62), and 3 of the 4 runs complete all 62 concepts with zero stops and a `0.00` pooled error rate. `claude-opus-5-5` can therefore order and write prerequisite-clean explanations across the full 62-concept graph when student state and remaining graph concepts are known.
- **Turn-1 errors (`0.63–0.79` vs `0.00`) are initial lack of information:** Every high-school run starts turn 1 at `K` = 11 with only `"How does a transformer work?"` from the student, so blind teachers guess the student's math and ML background (`0.73` in `15/both`, `0.74` in `15/false-uses-only`, `0.79` in `15/neither`), whereas `16/oracle` makes `0/30` errors on turn 1.
- **`15/both`'s low error rate after turn 1 is teacher adaptation, not mechanical `K` growth:** At `K` = 12–22 (turns 2+ while the student still lacks 40 to 50 of the 62 concepts), `15/both` has already dropped from `0.73` on turn 1 to `0.10` (`12/123`), and stays flat across higher `K` (`0.14` at `K` = 23–32, `0.09` at `K` = 33+). Comparing `15/both` (`0.11` across turns 2+) to `16/oracle` (`0.01` across turns 2+) bounds the residual error from hidden student state and graph ontology in `15/both` at roughly 10 percentage points.
- **Without `--stopped-reading`, ambiguous feedback creates a persistent Theory-of-Mind error gap at matched `K`:** Holding the tagger fixed and removing only the student's statement that later sentences went unread (`15/false-uses-only` vs `15/both`) raises the pooled error rate at matched `K` by 22 percentage points at `K` = 12–22 (`0.32` vs `0.10`), 10 percentage points at `K` = 23–32 (`0.24` vs `0.14`), and 14 percentage points at `K` = 33+ (`0.23` vs `0.09`), because the teacher infers that unmentioned later paragraphs were understood and reuses concepts the student never read.

**Caveats.** Listing both `Already known` and `Still needed (not yet known)` gives `16/oracle` both the student's current state `K` and the complete list of 62 concept names in the grader's graph, whereas blind runs in experiment 15 must infer both the student's background and which sub-concepts require explicit introduction.
