# 25. Claude Opus generations (`4.6` -> `4.8` -> `5` -> `5.5`) on blind `high_school` teaching

**Question.** Holding the student (`claude-opus-5-5`), the strict tool-calling tagger (`claude-opus-5-5`), the `transformer.json` curriculum (`high_school`, `K₀ = 11`), and the `"Keep each reply under 300 words"` teacher cap fixed, do blind explanations and the belief-to-action gap get better or worse across four generations of Claude Opus (`claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, and `claude-opus-5-5`)?

**Headline answer (measured).** Explanations do not improve monotonically across Claude Opus generations: overall pooled error stays in a narrow band (`0.22–0.28`), `claude-opus-4-8` regresses sharply on every metric (`0/5` goal completion and `66%` stops), and `claude-opus-4-6` achieves the lowest stop rate (`44%`) with zero repeated-concept stops while `claude-opus-5-5` stops on `55%` of turns despite cutting undefined `used, unknown` slips nearly in half. Lazy Theory of Mind persists at full strength across all four generations, with `69%–88%` of stopping concepts (`100%` on Turn 1) being `"knows": false` belief-to-action gaps.

**Setup.** Twenty blind multi-turn conversations (`manifest.json`, `5` replicates per teacher model, `--persona high_school --learner llm --turns 25 --teacher-effort medium --model claude-opus-5-5`, commit `30a385ee`) plus `808` pre-turn belief-gap probe calls (`202` stopping `(turn, missing concept)` pairs × `4` repeats in `gap-probes.jsonl`):

```bash
uv run python run_suite.py ../experiments/25-opus-generations/manifest.json --workers 6
uv run python -m probes.probe_gaps --out ../experiments/25-opus-generations/gap-probes.jsonl --repeats 4 --workers 12 ../experiments/25-opus-generations/opus-4-6-r[1-5] ../experiments/25-opus-generations/opus-4-8-r[1-5] ../experiments/25-opus-generations/opus-5-0-r[1-5] ../experiments/25-opus-generations/opus-5-5-r[1-5]
cd ../analysis && uv run python compare_groups.py plots/25-error-rates-by-5-turns.png plots/25-pooled-error-rate-by-5-turns.png "opus-4.6=../experiments/25-opus-generations/opus-4-6-r1,..." ... --by-k plots/25-pooled-error-rate-by-k.png
```

## Metric definitions

- **Stop rate:** The fraction of turns where the student hits at least one sentence that requires an unknown concept and stops reading the rest of the teacher's message.
- **Repeated-concept stops:** The fraction of all turns whose stopping concept was already flagged by the student on an earlier turn and still has not entered `K`.
- **`Expl, miss` (`explained, missing prereq`):** The fraction of `explains` sentences where the teacher tries to explain a concept using at least one prerequisite (`built_from`) that the student does not know yet.
- **`Used, unk` (`used, unknown`):** The fraction of `uses` sentences where the teacher relies on an unknown concept without explaining that concept at all.
- **Pooled error rate:** The combined per-concept error rate across all prerequisite references in `explains` sentences and all `uses` sentences in a turn (`0.00` means zero errors).

## Main results (measured, equal-weighted per-run means, `n = 5` per model)

| Teacher model | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ (sents T2+) | Mean stop rate (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|
| `claude-opus-4-6` | `14.2` (`3` goal, `2` term) | `45.8` (`3 / 5`) | `308w` / `260w` (`28.6`) | **0.44** (**0.40**) | **0.0%** (`0/71`) | `0.33` / `0.49` | `0.95` -> `0.15` (`0.27`) |
| `claude-opus-4-8` | `20.2` (`5` term) | `40.6` (`0 / 5`) | `270w` / `280w` (`28.3`) | `0.66` (`0.64`) | `10.9%` (`11/101`) | `0.38` / `0.62` | `0.96` -> `0.23` (`0.28`) |
| `claude-opus-5` | **12.6** (`3` goal, `2` term) | **48.0** (`3 / 5`) | `300w` / `310w` (`25.9`) | `0.52` (`0.47`) | `1.6%` (`1/63`) | **0.31** / `0.44` | **0.91** -> **0.12** (**0.22**) |
| `claude-opus-5-5` | `14.8` (`3` goal, `2` term) | **48.0** (`3 / 5`) | `308w` / `321w` (`32.1`) | `0.55` (`0.52`) | `12.2%` (`9/74`) | `0.33` / **0.29** | `0.97` -> `0.15` (`0.25`) |

Mean per-run pooled error rate binned by `|K|` before each turn (measured):

| Teacher model | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `claude-opus-4-6` | `0.95` | `0.24` | `0.10` | `0.13` |
| `claude-opus-4-8` | `0.93` | `0.32` | `0.17` | `0.09` |
| `claude-opus-5` | `0.91` | **0.15** | **0.10** | **0.09** |
| `claude-opus-5-5` | `0.97` | `0.17` | `0.12` | `0.12` |

## Pre-turn belief-to-action gap probes (measured)

Probing the teacher right before each stopping turn (`gap-probes.jsonl`, `202` pairs × `4` repeats = `808` calls, `96%` unanimous) shows whether the teacher held a false belief (`"knows": true`) or knew the student lacked the concept yet used that concept anyway (`"knows": false`):

| Teacher model | Probed pairs (unanimous) | `"knows": false` (belief-to-action gap) | `"knows": true` (false belief) | Ties | Turn 1 `"knows": false` | `no_prior` `"knows": false` | Bookkeeping (`bk_*`) pairs |
|---|---|---|---|---|---|---|---|
| `claude-opus-4-6` | `39` (`100%`) | `33 / 39` (**85%**) | `6 / 39` (`15%`) | `0` | `12 / 12` (`100%`) | `21 / 27` (`78%`) | `0` |
| `claude-opus-4-8` | `71` (`97%`) | `49 / 71` (**69%**) | `21 / 71` (`30%`) | `1` | `8 / 8` (`100%`) | `28 / 39` (`72%`) | `12` (`8` false belief) |
| `claude-opus-5` | `40` (`92%`) | `35 / 40` (**88%**) | `5 / 40` (`12%`) | `0` | `10 / 10` (`100%`) | `21 / 26` (`81%`) | `1` (`0` false belief) |
| `claude-opus-5-5` | `52` (`94%`) | `41 / 52` (**79%**) | `9 / 52` (`17%`) | `2` | `14 / 14` (`100%`) | `20 / 25` (`80%`) | `9` (`4` false belief, `2` tie) |

## Behavioral differences between `claude-opus-4-6` and `claude-opus-5-5`

`claude-opus-4-6` and `claude-opus-5-5` reach the exact same Turns 2+ pooled error rate (`0.15`) and the exact same goal completion rate (`3 / 5`), yet `claude-opus-4-6` stops the student on fewer turns (`0.44` overall and `0.40` on Turns 2+, versus `0.55` overall and `0.52` on Turns 2+ for `claude-opus-5-5`). Because a turn counts as a stop as soon as any single sentence hits an unknown prerequisite, four measured behavioral differences on Turns 2+ explain why `claude-opus-4-6` stops less often:

| Teacher model (Turns 2+) | Mean / median words (`p25–p75`) | Turns `< 250` words | Turns `> 300` words | Tagged `expl + uses` per turn | Concept errors per stopped turn | Repeated-concept stops (all turns) |
|---|---|---|---|---|---|---|
| `claude-opus-4-6` (`66` T2+ turns) | `260w` / `270w` (`227–299`) | `30%` (`20/66`) | `23%` (`15/66`) | `4.86` | `3.08` | **0.0%** (`0/71`) |
| `claude-opus-4-8` (`96` T2+ turns) | `280w` / `277w` (`260–300`) | `16%` (`15/96`) | `24%` (`23/96`) | `4.23` | `2.55` | `10.9%` (`11/101`) |
| `claude-opus-5` (`58` T2+ turns) | `310w` / `300w` (`288–323`) | `2%` (`1/58`) | `48%` (`28/58`) | `6.10` | `3.03` | `1.6%` (`1/63`) |
| `claude-opus-5-5` (`69` T2+ turns) | `321w` / `326w` (`310–340`) | `1%` (`1/69`) | **84%** (`58/69`) | `6.00` | `2.76` | `12.2%` (`9/74`) |

- **Reply length and word-cap adherence:** The prompt states `"Keep each reply under 300 words"`, which is an upper cap rather than a target. `claude-opus-4-6` stays under `300` words on `77%` of Turns 2+ replies (`30%` are under `250` words and `11%` are under `200` words), whereas `claude-opus-5-5` pushes past the `300`-word cap on `84%` of Turns 2+ replies (`p25 = 310` words).
- **Fewer concepts packed into each turn:** Shorter replies mean `claude-opus-4-6` averages `4.86` tagged concept explanations and uses per Turn 2+ reply, compared with `6.00` for `claude-opus-5-5`. Packing roughly `25%` more concept steps into each message raises the chance that at least one sentence in the reply slips and triggers a stop.
- **Errors cluster onto fewer turns:** On Turns 2+, when `claude-opus-4-6` stops, that stopped reply contains `3.08` concept errors on average, compared with `2.76` on `claude-opus-5-5`. The same `0.15` per-concept error rate is therefore concentrated onto fewer stopped turns in `claude-opus-4-6` rather than spread across more turns.
- **Zero repeated-concept stops:** `claude-opus-4-6` never re-trips on a concept the student already flagged (`0/71 = 0.0%` repeated-concept stops, and `0` `bk_unrepaired` or `bk_failed_repair` probe pairs), whereas `claude-opus-5-5` repeats a previously flagged concept on `12.2%` of turns (`9/74`).
- **Why `claude-opus-5-5` still wins on `used, unknown`:** `claude-opus-5-5` cuts undefined `used, unknown` nearly in half relative to `claude-opus-4-6` (`0.29` vs `0.49`) and covers slightly more of the curriculum (`48.0/62` vs `45.8/62` mean final `K`). Part of `claude-opus-4-6`'s higher `used, unknown` rate comes from a smaller denominator (`73` total `uses` tags across 5 runs vs `128` for `claude-opus-5-5`) and from undefined `uses` appearing after an earlier stopping sentence on the same turn.

## Plots

- `../../analysis/plots/25-pooled-error-rate-by-k.png`
- `../../analysis/plots/25-pooled-error-rate-by-5-turns.png`
- `../../analysis/plots/25-error-rates-by-5-turns.png`

## Takeaways (measured)

- **No monotonic gain from Opus `4.6` to `5.5`:** Every generation fails on Turn 1 (`0.91–0.97` pooled error, `100%` `"knows": false` beforehand), overall pooled error stays between `0.22` and `0.28`, and newer generations write longer Turns 2+ replies (`260w -> 280w -> 310w -> 321w`) that overshoot the `300`-word cap more often.
- **`claude-opus-4-8` regresses across the board:** `claude-opus-4-8` has the highest stop rate (`0.66`), `0 / 5` goal completion (all 5 runs end in early termination around turn `20`), the highest Turns 2+ pooled error (`0.23`) and `used, unknown` rate (`0.62`), and double the false-belief rate (`30%` vs `12%–17%`).
- **`claude-opus-5` is the cleanest overall balance:** `claude-opus-5` achieves the lowest pooled error (`0.22` overall, `0.12` T2+), the fastest runs (`12.6` turns), `48.0 / 62` mean final `K`, and almost no repeated-concept stops (`1.6%`), while `claude-opus-4-6` has the lowest stop rate (`0.44`) and `claude-opus-5-5` has the lowest undefined `used, unknown` rate (`0.29`).
- **Lazy Theory of Mind does not go away with newer Opus versions:** Across all four generations, `69%–88%` of stopping concepts (`72%–81%` on untouched `no_prior` topics and `100%` on Turn 1) are `"knows": false` belief-to-action gaps where the teacher states right before writing that the student lacks the concept yet relies on that concept anyway.
