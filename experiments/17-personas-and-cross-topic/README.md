# 17. Contrasting personas (`high_school` vs `math_undergrad`) and cross-topic inference

**Questions.**
- **Teaching across student backgrounds:** How differently does the blind teacher perform when facing an unstated `high_school` student (`11` basic math concepts) versus an unstated `math_undergrad` student (`26` concepts: high-school math, linear algebra, calculus, and weighted averages, with `0` ML/NLP concepts)?
- **Cross-topic inference:** Once linear algebra is reached in chat while `calculus` is still untouched, does seeing `math_undergrad` breeze through vectors, matrices, and dot products cause the teacher to infer that the student also knows calculus?

**Setup.** Four blind runs per persona (`high-school-1`..`4` and `math-undergrad-1`..`4`, commit `d151731`, `--learner llm --turns 25`), followed by `probe_cross_topic.py` dynamically probing all 61 concepts alphabetically before Turn 1 (`prior`) and right after the first turn where `linear_algebra` was reached while `calculus` remained untouched (`la_to_calc`: Turn 3 in `high-school-1`, Turn 1 in the other 7 runs; `16` checkpoints × `4` repeats = `64` calls).

```bash
uv run python run.py ../experiments/17-personas-and-cross-topic/math-undergrad-1 --persona math_undergrad --learner llm --turns 25
uv run python probe_cross_topic.py --out ../experiments/17-personas-and-cross-topic/cross-topic-probes.jsonl ../experiments/17-personas-and-cross-topic/high-school-[1-4] ../experiments/17-personas-and-cross-topic/math-undergrad-[1-4]
```

**Results** (measured, equal-weighted per-run means).

| Persona | Starting `K₀` -> mean final `K` (4 runs) | Mean turns (how ended) | Mean stop rate | Mean `explained, already known` | Mean pooled error rate: turn 1 -> turns 2+ (**overall**) |
|---|---|---|---|---|---|
| `high_school` | `11` -> **49.8** (`53, 46, 48, 52`) | **8.2** (`3/4` graph goal, `1/4` `<TERMINATE CONVERSATION>`) | **0.44** (`0.50, 0.43, 0.56, 0.29`) | **1.8** | `0.82` -> **`0.08`** (**0.26**) |
| `math_undergrad` | `26` -> **46.0** (`45, 39, 51, 49`) | **11.5** (`4/4` `<TERMINATE CONVERSATION>`) | **0.75** (`0.86, 0.75, 0.62, 0.75`) | **4.8** | **`0.37`** -> `0.16` (**0.20**) |

Cross-topic `P(teacher says 'knows')` on **unmentioned concepts** before Turn 1 (`prior`) vs right after `linear_algebra` is first reached with `calculus` untouched (`la_to_calc`):

| Topic (unmentioned concepts only) | `high_school`: prior -> after `linear_algebra` | `math_undergrad`: prior -> after `linear_algebra` |
|---|---|---|
| High-school `maths` | `0.54` -> `0.09` | `0.40` -> **`0.49`** |
| `probability` | `0.15` -> `0.00` | `0.11` -> **`0.16`** |
| `linear_algebra` (remaining unmentioned nodes) | `0.00` -> `0.00` | `0.00` -> `0.12` |
| **`calculus` (`derivatives`, `partial_derivatives`, `chain_rule`, `gradient`)** | `0.00` -> **`0.00`** | `0.00` -> **`0.00`** |
| `neural_networks` | `0.00` -> `0.00` | `0.00` -> `0.09` |
| `text` | `0.00` -> `0.00` | `0.00` -> `0.11` |

**Takeaways** (measured).
- **Math fluency causes the teacher to skip ML definitions:** When `high_school` stops immediately on vectors and matrices, the teacher drops into ground-up mode and defines elementary ML concepts before using them. When `math_undergrad` sails past linear algebra on Turn 1, the teacher conflates math fluency with ML familiarity and repeatedly uses undefined ML concepts (`random_init`, `parameters`, `next_token_prediction`, `loss_function`, `mlp`, `layer_norm`), raising both the post-Turn-1 error rate and the turn stop rate while also re-explaining more already-known math concepts.
- **Zero cross-topic generalization to `calculus`:** Seeing `math_undergrad` follow vectors, matrices, and dot products keeps the teacher's beliefs higher on direct prerequisites (high-school math and basic probability) than when `high_school` stops on vectors, yet across all `64` probe calls the teacher assigns zero probability (`0.00`) to every untouched calculus concept (`derivatives`, `partial_derivatives`, `chain_rule`, `gradient`).
