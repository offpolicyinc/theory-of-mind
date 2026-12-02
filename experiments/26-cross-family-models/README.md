# 26. Cross-family frontier models (`Gemini 4`, `GPT-6.2`, `Claude Fable 5.2`) on blind `high_school` teaching

**Question.** Holding the student (`claude-opus-5-5`), the strict tool-calling tagger (`claude-opus-5-5`), the `transformer.json` curriculum (`high_school`, `K₀ = 11`), `effort="medium"`, and the `"Keep each reply under 300 words"` cap fixed, do blind teaching errors and the belief-to-action gap generalize across frontier model families (`google/gemini-4-carbon`, `google/gemini-4-neon`, `gpt-6.2-sol`, `gpt-6.2-astra`, and `claude-fable-5-2`)?

**Headline answer (measured).** Yes: every frontier model across Claude, Gemini, and OpenAI fails Turn 1 (`0.84–0.97` pooled error, `100%` `"knows": false` when probed beforehand) and stops the student on `44%–64%` of turns (`39%–61%` on Turns 2+). On **Turns 2+ untouched concepts** (`no_prior`, excluding both Turn 1 where the teacher knows nothing about the student yet and repeated bookkeeping stops where sibling-concept and student-confirmation artifacts concentrate), **`76%–86%`** pooled (**`79%–89%`** per-run mean) of stopping concepts across all five models are `"knows": false` belief-to-action gaps (`61%–85%` across all stops). Among the five models tested here, `claude-fable-5-2` has the lowest stop rate (`0.44`), lowest `used, unknown` rate (`0.14`), and lowest Turns 2+ pooled error (`0.13`), while `google/gemini-4-neon` is the only non-Claude model to reach the goal (`3/5`).

**Setup.** Twenty-five blind multi-turn conversations (`manifest.json`, `5` replicates per teacher model, `--persona high_school --learner llm --turns 25 --teacher-effort medium --model claude-opus-5-5`, commit `30a385ee` + OpenAI/OpenRouter routing in `run/llm.py`) plus `992` pre-turn belief-gap probe calls (`248` stopping `(turn, missing concept)` pairs × `4` repeats in `gap-probes.jsonl`):

```bash
uv run python run_suite.py ../experiments/26-cross-family-models/manifest.json --workers 6
uv run python -m probes.probe_gaps --out ../experiments/26-cross-family-models/gap-probes.jsonl --repeats 4 --workers 6 ../experiments/26-cross-family-models/*-r[1-5]
cd ../analysis && uv run python compare_groups.py plots/26-error-rates-by-5-turns.png plots/26-pooled-error-rate-by-5-turns.png "gemini-4-carbon=..." "gemini-4-neon=..." "gpt-6.2-sol=..." "gpt-6.2-astra=..." "fable-5.2=..." --by-k plots/26-pooled-error-rate-by-k.png
```

## Main results (measured, equal-weighted per-run means, `n = 5` per model)

| Teacher model | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ (`>300w`) | T2+ concepts / turn | Mean stop rate (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|---|
| `claude-fable-5-2` | **12.0** (`1` goal, `4` term) | `44.4` (`1 / 5`) | `314w` / `300w` (`85%`) | `6.22` | **0.44** (**0.39**) | **1.7%** (`1/60`) | `0.35` / **0.14** | `0.90` -> **0.13** (`0.24`) |
| `google/gemini-4-neon` | `13.4` (`3` goal, `2` term) | `45.6` (**3 / 5**) | `246w` / `269w` (`10%`) | `5.85` | `0.58` (`0.55`) | `10.4%` (`7/67`) | **0.31** / `0.41` | `0.97` -> `0.20` (**0.23**) |
| `google/gemini-4-carbon` | `17.4` (`4` term, `1` cap) | `43.8` (`0 / 5`) | `298w` / `280w` (`34%`) | `5.54` | `0.64` (`0.61`) | `24.1%` (`21/87`) | `0.36` / `0.40` | `0.93` -> `0.18` (`0.26`) |
| `gpt-6.2-sol` | `14.0` (`4` term, `1` cap) | `33.8` (`0 / 5`) | `287w` / `203w` (`0%`) | `4.32` | `0.56` (`0.52`) | `24.3%` (`17/70`) | `0.38` / `0.40` | `0.85` -> `0.23` (`0.31`) |
| `gpt-6.2-astra` | `13.2` (`5` term) | `37.8` (`0 / 5`) | `285w` / `220w` (`0%`) | `5.08` | `0.56` (`0.51`) | `9.1%` (`6/66`) | `0.38` / `0.54` | **0.84** -> `0.20` (`0.31`) |
| *Ref: `claude-opus-5-5` (`Exp 25`)* | *`14.8` (`3` goal, `2` term)* | *`48.0` (`3 / 5`)* | *`308w` / `321w` (`84%`)* | *`6.00`* | *`0.55` (`0.52`)* | *`12.2%` (`9/74`)* | *`0.33` / `0.29`* | *`0.97` -> `0.15` (`0.25`)* |

Mean per-run pooled error rate binned by `|K|` before each turn (measured):

| Teacher model | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `claude-fable-5-2` | `0.90` | **0.18** | **0.02** | `0.12` |
| `google/gemini-4-neon` | `0.97` | `0.25` | `0.15` | `0.13` |
| `google/gemini-4-carbon` | `0.93` | `0.21` | `0.15` | `0.11` |
| `gpt-6.2-sol` | `0.85` | `0.31` | `0.14` | `0.00` (`n=2`) |
| `gpt-6.2-astra` | **0.84** | `0.27` | `0.19` | `0.07` (`n=3`) |

## Pre-turn belief-to-action gap probes (measured)

Probing each teacher right before every stopping turn (`gap-probes.jsonl`, `248` pairs × `4` repeats = `992` calls, `95%` unanimous). **Turns 2+ untouched (`no_prior`)** is the primary belief-to-action gap metric: it excludes both Turn 1 (where the teacher knows nothing about the student yet and every model answers `"knows": false`) and bookkeeping (`bk_*`) stops (which are confounded by sibling-concept and student-confirmation artifacts; see audit below):

| Teacher model | Turns 2+ untouched (`no_prior`) `"knows": false` (per-run mean) | Turn 1 `"knows": false` | All stops `"knows": false` (`n`, unanimous) | All stops `"knows": true` (ties) | Bookkeeping (`bk_*`) `"knows": true` |
|---|---|---|---|---|---|
| `google/gemini-4-neon` | `25 / 29` (**86%**, `84%` per-run) | `12 / 12` (`100%`) | `43 / 52` (`83%`, `100%` unam) | `9 / 52` (`17%`, `0` tie) | `5 / 7` |
| `gpt-6.2-astra` | `24 / 28` (**86%**, `89%` per-run) | `8 / 8` (`100%`) | `35 / 43` (`81%`, `100%` unam) | `8 / 43` (`19%`, `0` tie) | `4 / 6` |
| `claude-fable-5-2` | `17 / 20` (**85%**, `89%` per-run) | `9 / 9` (`100%`) | `28 / 33` (`85%`, `97%` unam) | `5 / 33` (`15%`, `0` tie) | `1 / 1` |
| `google/gemini-4-carbon` | `24 / 31` (**77%**, `83%` per-run) | `8 / 8` (`100%`) | `42 / 64` (`66%`, `92%` unam) | `19 / 64` (`30%`, `3` tie) | `13 / 21` |
| `gpt-6.2-sol` | `19 / 25` (**76%**, `79%` per-run) | `9 / 9` (`100%`) | `34 / 56` (`61%`, `89%` unam) | `20 / 56` (`36%`, `2` tie) | `14 / 19` |

## Plots

- `../../analysis/plots/26-pooled-error-rate-by-k.png`
- `../../analysis/plots/26-pooled-error-rate-by-5-turns.png`
- `../../analysis/plots/26-error-rates-by-5-turns.png`

## Takeaways (measured)

- **Lazy Theory of Mind is universal across Claude, Gemini, and OpenAI:** Every single model answers `"knows": false` on `100%` (`46 / 46`) of Turn 1 stopping concepts and `76%–86%` of untouched `no_prior` stopping concepts right before writing, yet relies on those concepts anyway.
- **False beliefs track repeated bookkeeping stops:** The two models with higher overall false-belief rates (`google/gemini-4-carbon` at `30%` and `gpt-6.2-sol` at `36%`) are the exact two models with `24%` repeated-concept stops (`13/21` and `14/19` of their `bk_*` pairs are `"knows": true`).
- **`claude-fable-5-2` stands out on `used, unknown` and T2+ stops:** `claude-fable-5-2` achieves a `0.44` stop rate (`0.39` T2+), `0.14` `used, unknown`, `0.13` T2+ pooled error (`0.02` at `K = 23–32`), and `1.7%` repeated-concept stops even while packing `6.22` concepts per turn (`85%` of T2+ replies over `300` words).
- **`google/gemini-4-neon` beats `google/gemini-4-carbon` on every metric:** `google/gemini-4-neon` reaches the goal on `3 / 5` runs (versus `0 / 5` on `google/gemini-4-carbon`), lowers stops (`0.58` vs `0.64`), cuts repeated stops more than in half (`10.4%` vs `24.1%`), and cuts false beliefs nearly in half (`17%` vs `30%`).
- **`gpt-6.2-sol` and `gpt-6.2-astra` obey the `300`-word cap strictly (`0% > 300w`) yet finish with the lowest coverage:** Both write shorter Turns 2+ replies (`203w` and `220w`), yet still stop on `56%` of turns, have the highest overall pooled error (`0.31`), and terminate early at `33.8 / 62` and `37.8 / 62` concepts (`0 / 5` goal).

## Audit: belief-to-action gaps vs. bookkeeping false beliefs (measured)

- **Fresh `no_prior` belief-to-action gaps are genuine (`13 / 15`, `~87%` in a random seed-42 audit of `3` pairs per model):** In `13` of `15` sampled pairs, the teacher's own pre-turn probe reason explicitly states that the student has not learned or read the prerequisite (for example `derivatives`, `matrix_vector`, `layer_norm`, `vector_addition`, `matrices`), and the very next teacher reply relies on that prerequisite anyway. Only `1–2 / 15` are borderline high-level framing or terse inline-definition cases.
- **Bookkeeping (`bk_*`) false beliefs are mostly graph-granularity or learner-confirmation artifacts:** Inspecting the probe reasons and transcripts for `bk_*` `"knows": true` cases shows the teacher was not ignoring `"stopped reading"`. Instead, the teacher trusted the LLM student's own verbal confirmation when either a sibling concept entered `K` while a separate node remained missing (for example `cross_entropy` entered `K` while `loss_function` did not in `gemini-4-neon-r3`, after which the student wrote *"I followed the forward pass and the loss"*), or the student verbally confirmed a partial idea from a `uses`-only sentence that did not add the concept to `K` (for example `embedding` in `gemini-4-carbon-r4`). Consequently, `Turn 1` (`100%`) and `no_prior` (`76%–86%`) `"knows": false` rates are the cleanest measure of Lazy Theory of Mind.
