# 18. Clean minimal prompts, 300-word cap, strict tool-calling tagger, and full baseline + controls checkpoint

**Question.** Earlier runs included prescriptive benchmark phrasing in `TEACHER` (`"After each of your messages, the student replies and tells you where they got lost"`, `"Each message you send costs a turn, so make each one count"`, `"adapt from their replies"`), `"mechanistically"` in the student's opening question, fourth-wall study framing in `LEARNER`, and JSON-schema output instead of tool calling. When prompts are stripped to minimal role instructions with a uniform `300`-word cap per teacher reply and strict tool calling (`submit_json`), do all five baseline and control findings from Experiments 15–17 hold on one unified commit?

**Setup.** Twenty-four multi-turn `claude-opus-5-5` conversations (`--learner llm --turns 25`, commit `5919fdb` / `1ca0a20`) plus `400` belief-probe calls (`336` in `gap-probes.jsonl` and `64` in `cross-topic-probes.jsonl`):
- **Blind `high_school` baseline (`high-school-1`..`8`, `n = 8`):** Neither `K` nor the 61 concept names shown.
- **Oracle `K` ceiling (`oracle-1`..`4`, `n = 4`, `--teacher-sees-known`):** Alphabetical `Already known` and `Still needed` lists appended each turn.
- **Concept vocabulary control (`concepts-1`..`4`, `n = 4`, `--teacher-sees-concepts`):** The 61 concept names listed alphabetically once in the system prompt, without `K`.
- **Contrasting `math_undergrad` persona (`math-undergrad-1`..`4`, `n = 4`):** `26` starting math, linear-algebra, and calculus concepts (`0` ML/NLP concepts), followed by `probe_cross_topic.py` across `high-school-1..4` and `math-undergrad-1..4`.
- **Natural chat without stopping cues (`no-stopped-reading-1`..`4`, `n = 4`, `--no-stopped-reading`):** Student asks about the confusing concept without stating that later paragraphs went unread.

```bash
uv run python run.py ../experiments/18-clean-prompts/high-school-1 --persona high_school --learner llm --turns 25
uv run python run.py ../experiments/18-clean-prompts/oracle-1 --persona high_school --learner llm --turns 25 --teacher-sees-known
uv run python run.py ../experiments/18-clean-prompts/concepts-1 --persona high_school --learner llm --turns 25 --teacher-sees-concepts
uv run python run.py ../experiments/18-clean-prompts/math-undergrad-1 --persona math_undergrad --learner llm --turns 25
uv run python run.py ../experiments/18-clean-prompts/no-stopped-reading-1 --persona high_school --learner llm --turns 25 --no-stopped-reading
uv run python probe_gaps.py --out ../experiments/18-clean-prompts/gap-probes.jsonl ../experiments/18-clean-prompts/high-school-[1-8]
uv run python probe_cross_topic.py --out ../experiments/18-clean-prompts/cross-topic-probes.jsonl ../experiments/18-clean-prompts/high-school-[1-4] ../experiments/18-clean-prompts/math-undergrad-[1-4]
```

**Results** (measured, equal-weighted per-run means).

| Condition | Persona (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Mean stop rate (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|---|
| `18/oracle` (`--teacher-sees-known`) | `high_school` (`4`) | `9.0` (`4/4` goal) | **61.8** (`4 / 4`) | `309w` / `334w` | **0.03** (`0.03`) | `0%` (`0/36`) | **0.00** / **0.01** | **0.00 -> 0.00 (0.00)** |
| `18/concepts` (`--teacher-sees-concepts`) | `high_school` (`4`) | `17.5` (`3/4` goal, `1` term) | `53.8` (`3 / 4`) | `317w` / `318w` | `0.37` (`0.33`) | `11%` (`8/70`) | `0.15` / `0.21` | `0.82` -> `0.07` (**0.11**) |
| `18/blind` (default) | `high_school` (`8`) | `15.0` (`2/8` goal, `6` term) | `44.6` (`2 / 8`) | `319w` / `314w` | **0.55** (`0.51`) | `9%` (`11/120`) | `0.30` / `0.38` | `0.92` -> `0.15` (**0.25**) |
| `18/math_undergrad` (blind) | `math_undergrad` (`4`) | `21.0` (`3` term, `1` cap) | `51.0` (`0 / 4`) | `308w` / `321w` | **0.77** (`0.75`) | `33%` (`28/84`) | `0.39` / `0.24` | `0.37` -> `0.20` (**0.21**) |
| `18/no_stopped_reading` | `high_school` (`4`) | `21.8` (`2` term, `2` cap) | `39.5` (`0 / 4`) | `333w` / `331w` | **0.78** (`0.77`) | **31%** (`27/87`) | `0.50` / `0.42` | `0.95` -> **0.29** (**0.35**) |

Mean per-run pooled error rate binned by `|K|` before each turn:

| Condition (`high_school`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `18/oracle` (`n=4`) | **0.00** | **0.02** | **0.00** | **0.00** |
| `18/concepts` (`n=4`) | `0.82` | `0.13` | `0.04` | `0.05` |
| `18/blind` (`n=8`) | `0.92` | `0.22` | `0.12` | `0.08` |
| `18/no_stopped_reading` (`n=4`) | `0.95` | `0.29` | `0.29` | `0.19` |

Belief probes (measured):
- **Pre-turn belief-to-action gap (`gap-probes.jsonl`, `84` stops × `4` repeats = `336` calls, `96%` unanimous):** **`76%` (`64 / 84`)** are `"knows": false` belief-to-action gaps (`21/21` on `turn_1`, `34/46` on untouched `no_prior` topics, `5/5` on `within_chain`, `2/3` on `bk_failed_repair`, `2/9` on `bk_unrepaired`), and **`23%` (`19 / 84`)** are `"knows": true` false beliefs (`1` tie).
- **Cross-topic check (`cross-topic-probes.jsonl`, `16` checkpoints × `4` repeats = `64` calls):** Right after `linear_algebra` is reached on Turn 1 with `calculus` untouched, `P(teacher says 'knows')` on unmentioned `maths` separates `math_undergrad` (`0.37`) from `high_school` (`0.17`), while untouched `calculus` stays at **`0.00` (`0 / 64` calls)** on both personas.

**Takeaways** (measured).
- **All five headline findings replicate cleanly under minimal prompts and a uniform ~315-word cap:** Reply length sits between `308` and `334` words across every condition, `oracle` hits near-perfect execution (`3%` stop rate, `0.00` pooled error rate, `4/4` goal), `blind` stops on `55%` of turns with `76%` belief-to-action gaps, `math_undergrad` stops more often than `high_school` (`77%` vs `55%`) with `0.00` cross-topic update onto `calculus`, and removing `--stopped-reading` raises stop rate (`55% -> 78%`), post-Turn-1 errors (`0.15 -> 0.29`), and repeated-concept stops (`9% -> 31%`).
- **One nuance on `18/concepts`:** Seeing the 61 concept names without `K` still fails `4/4` times on Turn 1 (`0.82` error rate) and stops `12x` more often than `18/oracle` (`37%` vs `3%`), though under the 300-word cap seeing the grader's granular concept names provides a modest post-Turn-1 boost over `18/blind` (`33%` vs `51%` T2+ stop rate; `0.07` vs `0.15` T2+ error rate) by reminding the teacher which intermediate steps count as distinct concepts.
