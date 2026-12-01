# 28. Older OpenAI models (`GPT-5.6 Sol`, `GPT-6 Astra`) on blind `high_school` teaching

**Question.** Experiment 26 found that `gpt-6.2-sol` and `gpt-6.2-astra` lose the student as often as every other frontier model and reach the goal in `0 / 5` runs. Did OpenAI's teaching get better or worse across releases? This experiment runs an older Sol (`gpt-5.6-sol`) and an older Astra (`gpt-6-astra`) in exactly the Experiment 26 setup and compares them with Experiment 26's `gpt-6.2-sol` and `gpt-6.2-astra`.

**Headline answer (measured).** Newer is not better. All four models make prerequisite errors at the same rate (`0.20–0.23` pooled error on Turns 2+) and none reaches the goal (`0 / 20` runs). The older model of each line ends with the student knowing more: Sol falls from `39.8` (`5.6`) to `33.8` (`6.2`) concepts, and Astra from `45.8` (`6`) to `37.8` (`6.2`). With `n = 5` per model, each drop is about `2.5–3` standard errors, so it is suggestive rather than settled. Lazy Theory of Mind holds in every release: `81%–89%` of fresh stops are `"knows": false` belief-to-action gaps.

**Setup.** Ten blind multi-turn conversations (`manifest.json`, `5` replicates per teacher, `--persona high_school --learner llm --turns 25 --teacher-effort medium --model claude-opus-5-5`, commit `d978db0`, unchanged), with the student and the strict tool-calling tagger both `claude-opus-5-5`, plus `432` pre-turn belief-gap probe calls (`108` stopping `(turn, missing concept)` pairs × `4` repeats in `gap-probes.jsonl`). Both teachers were called on OpenAI's `/v1/chat/completions`, as in Experiment 26; the OpenAI account differs from Experiment 26's.

```bash
uv run python run_suite.py ../experiments/28-gpt-generations/manifest.json --workers 5
uv run python -m probes.probe_gaps --out ../experiments/28-gpt-generations/gap-probes.jsonl --repeats 4 --workers 6 ../experiments/28-gpt-generations/gpt-*-r[1-5]
uv run python run_suite.py --summarize "gpt-5.6-sol=..." "gpt-6-astra=..." "gpt-6.2-sol=..." "gpt-6.2-astra=..."
```

## Main results (measured, equal-weighted per-run means, `n = 5` per model)

| Teacher model | Mean turns | Final `K` / 62 per run | Mean final `K` (goal) | Mean stop rate (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|
| `gpt-5.6-sol` | `13.8` | `48, 38, 40, 35, 38` | `39.8 ± 4.9` (`0 / 5`) | **0.50** (**0.46**) | **0.36** / `0.42` | `0.82` -> `0.23` (`0.30`) |
| `gpt-6-astra` | `19.6` | `47, 44, 43, 47, 48` | **45.8 ± 2.2** (`0 / 5`) | `0.58` (`0.55`) | `0.40` / **0.38** | `0.86` -> `0.22` (**0.29**) |
| *Ref: `gpt-6.2-sol` (`Exp 26`)* | *`14.0`* | *`34, 36, 33, 32, 34`* | *`33.8 ± 1.5` (`0 / 5`)* | *`0.56` (`0.52`)* | *`0.38` / `0.40`* | *`0.85` -> `0.23` (`0.31`)* |
| *Ref: `gpt-6.2-astra` (`Exp 26`)* | *`13.2`* | *`39, 29, 43, 43, 35`* | *`37.8 ± 5.9` (`0 / 5`)* | *`0.56` (`0.51`)* | *`0.38` / `0.54`* | *`0.84` -> **0.20** (`0.31`)* |

`± ` is the standard deviation across the `5` runs. The summary script reproduces Experiment 26's `gpt-6.2` rows exactly.

## Pre-turn belief-to-action gap probes (measured)

Counted as in Experiment 26 (majority of `4` repeats; this counting reproduces Experiment 26's `gpt-6.2` rows exactly):

| Teacher model | Fresh stops (`T1 + no_prior`) `"knows": false` | Turn 1 `"knows": false` | `no_prior` `"knows": false` | All stops `"knows": false` (`n`, unanimous) | All stops `"knows": true` (ties) | Bookkeeping (`bk_*`) `"knows": true` |
|---|---|---|---|---|---|---|
| `gpt-5.6-sol` | `29 / 36` (`81%`) | `6 / 6` (`100%`) | `23 / 30` (`77%`) | `32 / 39` (`82%`, `85%` unam) | `3 / 39` (`8%`, `4` tie) | `0 / 0` |
| `gpt-6-astra` | `40 / 46` (`87%`) | `9 / 9` (`100%`) | `31 / 37` (`84%`) | `44 / 69` (`64%`, `94%` unam) | `22 / 69` (`32%`, `3` tie) | `15 / 17` |
| *Ref: `gpt-6.2-astra`* | *`32 / 36` (`89%`)* | *`8 / 8` (`100%`)* | *`24 / 28` (`86%`)* | *`35 / 43` (`81%`, `100%` unam)* | *`8 / 43` (`19%`, `0` tie)* | *`4 / 6`* |
| *Ref: `gpt-6.2-sol`* | *`28 / 34` (`82%`)* | *`9 / 9` (`100%`)* | *`19 / 25` (`76%`)* | *`34 / 56` (`61%`, `89%` unam)* | *`20 / 56` (`36%`, `2` tie)* | *`14 / 19`* |

## Takeaways (measured)

- **No release of either line teaches better than the others on errors:** Turns 2+ pooled error sits at `0.20–0.23` for all four models, and no model reaches the goal in any of `20` runs.
- **The older model of each line gets the student further:** `gpt-5.6-sol` ends `6.0` concepts ahead of `gpt-6.2-sol`, and `gpt-6-astra` ends `8.0` ahead of `gpt-6.2-astra`. `gpt-6-astra` partly does this by keeping conversations going (`19.6` mean turns; `3 / 5` runs ran `23–26` turns), but its two shortest runs (`14` and `15` turns) still reached `47–48` concepts.
- **`gpt-5.6-sol` never trips the student on the same concept twice:** it has `0` bookkeeping stops, versus `17` for `gpt-6-astra` and `19` for `gpt-6.2-sol`, and the lowest Turns 2+ stop rate of the four (`0.46`).
- **Lazy Theory of Mind holds in every release:** every model answers `"knows": false` on `100%` of Turn 1 stopping concepts and on `77%–86%` of untouched `no_prior` stopping concepts right before relying on them.
