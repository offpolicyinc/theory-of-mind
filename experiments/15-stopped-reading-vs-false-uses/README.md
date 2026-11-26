# 15. Teasing apart "stopped reading" and stopping false uses (2x2)

**Question.** Did the drop in error rates and rise in learned concepts come from the student telling the teacher where reading stopped, from stopping the tagger from labelling setup sentences as `uses`, or from both together?

**Setup.** A 2x2 factorial with 4 repeats per condition (16 runs total), using `--learner llm`, `--persona high_school` (11 starting concepts, no stated background), and at most 25 turns (`--turns 25`). `claude-opus-5-5` plays the teacher, the tagger, and the LLM learner. All four conditions include the coherent `learner_note()` bridge, hidden student concept descriptions, tagger concept descriptions, and route-based goal completion (`forward_pass`, `transformer_training`, and `sampling`). The two factors are `--stopped-reading` (default on; off with `--no-stopped-reading`, where the student says only where confusion happened without saying the rest went unread) and `--stop-false-uses` (whether the tagger skips motivating or setup sentences of a later explanation instead of labelling them `uses`). The 16 runs were made at commit `e52af70`; `--stopped-reading` remains a flag (on by default) while the `--stop-false-uses` rule is now baked into the tagger. Run from `run/`:

```bash
uv run python run.py ../experiments/15-stopped-reading-vs-false-uses/both-1 --persona high_school --learner llm --turns 25
```

**Results** (measured). Condition summaries across all 4 repeats per cell:

| Condition | Final `K` in the 4 runs (mean) | Reached goal | Explained, missing prereq | Used, unknown | Pooled error rate | Pooled error rate by 5-turn block (1–5, 6–10, 11–15, 16–20, 21–25) | Stops / turns |
|---|---|---|---|---|---|---|---|
| `neither` | 26, 22, 27, 37 (**28.0**) | 0 / 4 | 0.50 (124/250) | 0.59 (233/394) | **0.45** (433/952) | 0.42, 0.40, 0.51, 0.50, 0.46 | 95 / 100 (0.95) |
| `stopped-only` | 51, 33, 26, 18 (**32.0**) | 0 / 4 | 0.40 (93/233) | 0.46 (132/288) | **0.33** (281/844) | 0.33, 0.29, 0.28, 0.42, 0.38 | 77 / 100 (0.77) |
| `false-uses-only` | 29, 42, 52, 40 (**40.8**) | 0 / 4 | 0.36 (102/283) | 0.32 (135/416) | **0.28** (299/1077) | 0.41, 0.22, 0.32, 0.24, 0.22 | 79 / 100 (0.79) |
| `both` | 46, 48, 41, 44 (**44.8**) | **2 / 4** (turns 8, 12) | 0.20 (45/227) | 0.24 (45/190) | **0.17** (111/666) | 0.30, 0.08, 0.08, 0.16, 0.20 | 39 / 70 (0.56) |

Per-run table (measured):

| Run | Turns | Reached goal | `K` after turns 1, 5, 10, 15, 20, 25 | Explained, missing prereq | Used, unknown | Pooled error rate | Stops |
|---|---|---|---|---|---|---|---|
| `neither-1` | 25 | no | 12, 19, 22, 23, 25, 26 | 0.45 (30/66) | 0.64 (65/102) | 0.48 (112/231) | 25 |
| `neither-2` | 25 | no | 12, 21, 21, 21, 21, 22 | 0.53 (36/68) | 0.64 (63/98) | 0.50 (120/239) | 24 |
| `neither-3` | 25 | no | 12, 19, 25, 25, 26, 27 | 0.53 (31/59) | 0.71 (67/95) | 0.53 (124/232) | 24 |
| `neither-4` | 25 | no | 14, 21, 29, 32, 34, 37 | 0.47 (27/57) | 0.38 (38/99) | 0.31 (77/250) | 22 |
| `stopped-only-1` | 25 | no | 14, 32, 45, 50, 51, 51 | 0.15 (10/65) | 0.12 (5/40) | 0.10 (19/187) | 7 |
| `stopped-only-2` | 25 | no | 12, 19, 27, 29, 31, 33 | 0.30 (17/57) | 0.32 (29/92) | 0.24 (50/212) | 22 |
| `stopped-only-3` | 25 | no | 14, 22, 23, 25, 25, 26 | 0.61 (38/62) | 0.45 (30/67) | 0.38 (90/234) | 23 |
| `stopped-only-4` | 25 | no | 12, 14, 15, 16, 18, 18 | 0.57 (28/49) | 0.76 (68/89) | 0.58 (122/211) | 25 |
| `false-uses-only-1` | 25 | no | 13, 16, 20, 24, 29, 29 | 0.42 (21/50) | 0.47 (48/102) | 0.37 (81/217) | 22 |
| `false-uses-only-2` | 25 | no | 13, 28, 33, 37, 41, 42 | 0.32 (27/84) | 0.34 (33/96) | 0.28 (76/268) | 20 |
| `false-uses-only-3` | 25 | no | 13, 30, 36, 39, 47, 52 | 0.33 (28/85) | 0.18 (20/111) | 0.21 (65/315) | 16 |
| `false-uses-only-4` | 25 | no | 15, 23, 36, 36, 39, 40 | 0.41 (26/64) | 0.32 (34/107) | 0.28 (77/277) | 21 |
| `both-1` | 8 | **yes** | 12, 32, 46 (turn 8) | 0.21 (12/56) | 0.24 (7/29) | 0.20 (26/130) | 5 |
| `both-2` | 12 | **yes** | 14, 26, 40, 48 (turn 12) | 0.12 (7/57) | 0.25 (9/36) | 0.12 (19/156) | 7 |
| `both-3` | 25 | no | 13, 22, 27, 34, 40, 41 | 0.31 (16/52) | 0.26 (21/80) | 0.19 (39/209) | 20 |
| `both-4` | 25 | no | 12, 23, 31, 43, 44, 44 | 0.16 (10/62) | 0.18 (8/45) | 0.16 (27/171) | 7 |

**Findings.**

- Both changes contribute additively, and stopping false `uses` tags is the larger single factor. Adding `--stop-false-uses` lowers the pooled error rate by 16 to 17 percentage points (`0.45 -> 0.28` without `--stopped-reading`; `0.33 -> 0.17` with `--stopped-reading`) and raises mean final `K` by 12.8 concepts in both rows (`28.0 -> 40.8` and `32.0 -> 44.8`).
- Adding `--stopped-reading` lowers the pooled error rate by an additional 11 to 12 percentage points (`0.45 -> 0.33` without `--stop-false-uses`; `0.28 -> 0.17` with `--stop-false-uses`) and raises mean final `K` by 4.0 concepts in both rows (`28.0 -> 32.0` and `40.8 -> 44.8`).
- Neither change alone produced a goal completion (`0/4` in `neither`, `stopped-only`, and `false-uses-only`), whereas combining both reached `understand_transformer` in 2 of 4 runs (`both-1` at turn 8 and `both-2` at turn 12—the first LLM runs in any experiment to complete all three goal components) and dropped the pooled error rate in turns 6–15 to `0.08`.
- Without `--stop-false-uses`, `--stopped-only` has wide run-to-run spread (`K = 51, 33, 26, 18`): if early turns dodge setup-line false stops (`stopped-only-1`), telling the teacher the rest went unread works well, whereas once the tagger traps the student on early setup sentences (`stopped-only-3` and `stopped-only-4`, stopping on 23 and 25 of 25 turns), telling the teacher the rest went unread cannot unstick the loop.
- In `both`, the uptick in pooled error rate from `0.08` (turns 6–15) to `0.16–0.20` (turns 16–25) is survivorship selection: `both-1` and `both-2` had already reached the goal at turns 8 and 12 and `both-4` had stopped introducing concepts after turn 14, leaving only `both-3` active in turns 16–25.
- A paired A/B check re-tagging 16 messages from `neither` with the `--stop-false-uses` prompt (`36` old vs `41` new overestimates) and 16 messages from `false-uses-only` with the `--no-stop-false-uses` prompt (`24` new vs `23` old overestimates) confirmed that `--stop-false-uses` does not excuse real errors overall; instead, `--stop-false-uses` flipped multi-bullet definitions such as `Queries, keys and values` (`false-uses-3` turn 5) from false `uses` stops into `explains`, preventing multi-turn `QKV` / `Attention scores` stall loops (`53` `uses` errors on those two concepts in `neither` vs `5` in `false-uses-only`).

**Caveats.** Four repeats per cell clearly separate `neither` (`28.0`, `0.45`) from `both` (`44.8`, `0.17`), while single-cell variance in `stopped-only` (`18` to `51`) remains substantial.
