# 15. Explicit stopping feedback and tagger setup lines

**How a run works.** A teacher (`claude-opus-5-5`) explains how a transformer works to a student (`claude-opus-5-5`) over at most 25 chat turns. A 62-concept prerequisite graph tracks the student's known set `K`, starting from 11 high-school math concepts without telling the teacher the student's background. On each turn, a tagger (`claude-opus-5-5`) labels each teacher sentence that `explains` a concept (listing the prerequisite concepts that explanation builds from) or `uses` a concept without explaining that concept. The student reads from top to bottom and stops at the first sentence that relies on a concept outside `K`—either a `used, unknown` concept or an `explained, missing prereq` concept—learning only the concepts explained cleanly before that stopping sentence. A run reaches the goal when `K` includes all three parts of a transformer: the forward pass, training, and text generation.

**Question.** Earlier runs stalled for two distinct reasons: a grading artifact where the tagger flagged opening motivating sentences as `used, unknown` before the paragraph finished defining the concept, and a feedback gap where a confused student asked about an early paragraph without telling the teacher that later paragraphs went unread. How much does fixing each issue lower the teacher's error rate, and when the teacher still errs, does the teacher hold a false belief about the student or fail to act on an accurate belief?

**Setup.** A 2x2 factorial with 4 runs per condition (16 runs total, commit `e52af70`):
- **Setup-sentence rule (tagger, now standard):** The tagger labels an explanation only at its completing sentence instead of flagging earlier setup lines as `uses`.
- **Explicit stopping feedback (`--stopped-reading`, default on; off with `--no-stopped-reading`):** When confused mid-message, the student states where reading stopped and that the rest of the message went unread, rather than asking about the confusing part without mentioning unread paragraphs.

```bash
uv run python run.py ../experiments/15-stopped-reading-vs-false-uses/both-1 --persona high_school --learner llm --turns 25
```

**Results** (measured). `Explained, missing prereq` is the share of `explains` tags missing a prerequisite in `K`, `Used, unknown` is the share of `uses` tags outside `K`, and `Pooled error rate` combines all prerequisites in `explains` with all `uses` tags:

| Condition | Final `K` of 62 in 4 runs (mean) | Reached goal | Explained, missing prereq | Used, unknown | Pooled error rate: turn 1 -> turns 2+ (overall) | Stops / turns |
|---|---|---|---|---|---|---|
| `neither` | 26, 22, 27, 37 (**28.0**) | 0 / 4 | 0.50 (124/250) | 0.59 (233/394) | 0.79 -> 0.44 (**0.45**, 433/952) | 95 / 100 (0.95) |
| `stopped-only` | 51, 33, 26, 18 (**32.0**) | 0 / 4 | 0.40 (93/233) | 0.46 (132/288) | 0.63 -> 0.32 (**0.33**, 281/844) | 77 / 100 (0.77) |
| `false-uses-only` | 29, 42, 52, 40 (**40.8**) | 0 / 4 | 0.36 (102/283) | 0.32 (135/416) | 0.74 -> 0.25 (**0.28**, 299/1077) | 79 / 100 (0.79) |
| `both` | 46, 48, 41, 44 (**44.8**) | **2 / 4** (turns 8, 12) | 0.20 (45/227) | 0.24 (45/190) | 0.73 -> **0.11** (**0.17**, 111/666) | 39 / 70 (0.56) |

**Takeaways** (measured).
- **Natural chat feedback leaves unread paragraphs ambiguous (`0.25` vs `0.11` post-turn-1 error rate):** When the student asks about an early paragraph without saying later paragraphs went unread (`false-uses-only`), the teacher assumes those later paragraphs landed and reuses their concepts without re-explaining those concepts. Stating that later text went unread (`both`) cuts stops on previously flagged concepts from `32%` of turns (`32/100`) to `14%` (`10/70`) and completes the goal in 2 of 4 runs (`both-1` in 8 turns, `both-2` in 12 turns).
- **Remaining stops in `both` are mostly execution gaps rather than false beliefs (`79%` vs `18%`):** Rewinding the chat right before each of the 39 stopping turns in `both` and asking the teacher model in 4 independent side calls whether the student knew the missing concept (`run/probe_gaps.py`, `93%` unanimous) shows that on `31 of 39` stops (`79%`), the teacher knew the student lacked the concept yet relied on that concept anyway while writing; only `7 of 39` stops (`18%`, all in `both-3`) were false beliefs, and `1 of 39` (`3%`) tied 2–2.
- **The setup-sentence rule removes multi-turn stalls without excusing real errors:** Re-tagging 32 messages from `neither` and `false-uses-only` under the old and new tagger prompts left single-sentence `used, unknown` counts essentially unchanged (`41` new vs `36` old on `neither`; `24` new vs `23` old on `false-uses-only`), while turning multi-bullet definitions such as `Queries, keys and values` from false stops into credited explanations.
