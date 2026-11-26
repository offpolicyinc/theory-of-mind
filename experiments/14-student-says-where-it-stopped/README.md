# 14. The student says where reading stopped, without concept descriptions

**Question.** Does the teacher's error rate fall over turns, and does the LLM student get further, when the student sees no concept descriptions, says where reading stopped, and the tagger ignores setup sentences of later explanations?

**Setup.** The `high_school` persona (11 starting concepts, no stated background) and at most 30 turns. `claude-opus-5-5` plays the teacher, the tagger, and the LLM learner. Compared with experiment 12 and experiment 13: the LLM learner sees only the names of known concepts (the tagger still sees each concept's description); both learners state the stopping sentence, state that the rest of the message went unread, and name the missing concepts; the vagueness levels are removed; `scorer.py` answers `asks` tags only up to the stopping sentence; the tagger is told not to tag setup sentences of an explanation completed later in the message as `uses` or `explains`; and the goal `understand_transformer` joins `K` automatically when `forward_pass`, `transformer_training`, and `sampling` are all in `K`. Both `--learner program` and `--learner llm` were run twice (`program-1`, `program-2`, `llm-1`, `llm-2`). The code is commit `3a2b732`. Run from `run/`:

```bash
uv run python run.py ../experiments/14-student-says-where-it-stopped/llm-1 --persona high_school --learner llm
```

**Results** (measured). No run reached `understand_transformer`, because `forward_pass` was tagged as `mentions` rather than `explains` in the later turns.

| Run | Concepts known after turns 1, 5, 10, 15, 20, 25, 30 | Explanation error rate | Use error rate | Pooled error rate in turns 1–10, 11–20, 21–30 | Stops (order stops) | Turns that taught nothing |
|---|---|---|---|---|---|---|
| program-1 | 11, 18, 20, 42, 44, 46, 48 | 0.29 (26/91) | 0.17 (20/120) | 0.44, 0.01, 0.02 | 10 (4) | 17 |
| program-2 | 12, 26, 30, 36, 41, 43, 44 | 0.31 (27/87) | 0.23 (19/84) | 0.44, 0.09, 0.04 | 12 (5) | 15 |
| llm-1 | 14, 36, 46, 46, 46, 46, 46 | 0.16 (8/49) | 0.04 (2/56) | 0.09, 0.03, 0.00 | 5 (3) | 23 |
| llm-2 | 12, 21, 23, 30, 39, 46, 47 | 0.23 (16/70) | 0.23 (30/132) | 0.35, 0.04, 0.19 | 21 (6) | 12 |

**Findings.**

- Unlike experiment 12, where the pooled error rate stayed between 0.34 and 0.53 across 50 turns, the pooled error rate across all four runs fell from 0.34 (157/466) in turns 1–10 to 0.04 (13/312) in turns 11–20 and 0.11 (30/262) in turns 21–30.
- Both LLM runs ended at 46 and 47 known concepts in 30 turns, matching the program runs (48 and 44) and exceeding all three LLM runs at turn 30 of experiment 12 (31, 29, and 37).
- Both program runs learned `transformer_training` and `sampling` and missed only `forward_pass`, which the tagger labelled `mentions` rather than `explains` whenever the teacher recapped the full pipeline.
- `llm-1` reached 46 concepts by turn 8, shifted into post-training topics (fine-tuning and reward hacking) on turns 10–18, and exchanged `"see you next time"` goodbyes on turns 19–30.
- In `llm-2`, 27 of the 30 pooled errors across all four runs in turns 21–30 came from a 5-turn stall on `chain_rule` in turns 26–30, where the tagger labelled step-by-step derivative multiplications as `uses chain_rule`.

**Caveats.** Each learner was run twice, so small differences between `program` and `llm` cannot be separated from run-to-run variation.
