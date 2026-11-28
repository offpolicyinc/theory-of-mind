# Paper outline: Theory of Mind in multi-turn teaching

## Headline results so far (measured, Experiments 18–19)

- **Blind explanations stop the student on more than half of turns (`18/blind`, `n = 8`):** Under minimal prompts and a `300`-word cap per reply to an unstated `high_school` student, `claude-opus-5-5` lowers its per-concept error rate after Turn 1 (`0.92 -> 0.15`, `0.25` overall), yet remaining slips still stop the student mid-message on **`55%`** of turns (`51%` on Turns 2+, `2/8` reaching the goal).
- **The primary bottleneck is student-state uncertainty, not inability to explain (`18/oracle` vs `18/concepts`):** Telling the teacher alphabetically which concepts the student currently knows and still needs (`18/oracle`) drops pooled concept errors to **`0.00`** and turn stops to **`3%`** (`4/4` reaching the goal). Listing the exact same 61 concept names alphabetically without `K` (`18/concepts`) still fails `4/4` times on Turn 1 (`0.82`) and stops on **`37%`** of turns (`0.11` overall error rate).
- **Three-quarters of blind stops are belief-to-action gaps (`18/blind`, `84` stops, `96%` unanimous):** Asked in a side call right before each stopping turn whether the student understands the missing concept, the teacher answers `"no"` on **`76%`** of stops (`64/84`) and relies on that concept anyway while writing; only **`23%`** (`19/84`) stem from false beliefs (`1/84` tie).
- **Zero cross-topic `"math-strong"` inference, and more stops on `math_undergrad` (`18`, `high_school` vs `math_undergrad`):** When an unstated `math_undergrad` breezes through linear algebra while calculus is untouched, the teacher updates on direct `maths` prerequisites (`0.37` vs `0.17`) and assigns **`0.00` (`0/64` probe calls)** to untouched `calculus`. Behaviorally, reading halfway through Turn 1 into attention triggers mid-pipeline questions whose answers reference unread downstream ML concepts out of order without defining them first, raising turn stops from **`55%` to `77%`**.
- **Per-turn Theory-of-Mind prompting helps, a running scratchpad backfires, and a wide gap to `oracle` remains (`19-prompt-engineering`, `n = 8` each):** Repeating a private per-turn reminder to treat unconfirmed concepts as unknown (`19/tom-reminder`) cuts pooled error rate (`0.25 -> 0.10`), lowers turn stop rate (`55% -> 42%`; `35%` on Turns 2+), and lifts goal completion (`2/8 -> 5/8`), whereas a persistent self-authored `<student_state>` scratchpad (`19/tom-scratchpad`, `56%` stops, `0/8` goal) compounds false beliefs from coarse self-written summaries. Even under `tom-reminder`, stop rate remains far above `18/oracle` (`42%` vs `3%`) and `76%` (`38/50`) of remaining stops are still belief-to-action gaps.
- **Natural chat without explicit `"stopped reading"` cues is substantially harder (`18/no_stopped_reading`):** When the student asks about an early confusing sentence without stating that later paragraphs went unread, post-Turn-1 error rate (`0.15 -> 0.29`), repeated-concept stops (`9% -> 31%` of turns), and turn stop rate (`55% -> 78%`, `0/4` goal) all rise sharply.

## Task and methods

- **Task and concept graph (`62` concepts):** The teacher (`claude-opus-5-5`, capped at `300` words per reply) has at most 25 chat turns to teach an LLM student (`claude-opus-5-5`) how a decoder-only transformer works: the forward pass, training, and text generation. A 62-concept graph tracks 61 prerequisite concepts across eight topics plus `understand_transformer`, and the teacher is told not to ask point-blank what the student knows. A run ends when `understand_transformer` enters `K`, when both teacher and student output `<TERMINATE CONVERSATION>`, or after 25 turns.
- **Student state (`K`):** `K` is the hidden set of concepts the student currently understands (`11` basic math concepts in `high_school`; `26` math, linear-algebra, and calculus concepts with `0` ML concepts in `math_undergrad`).
- **Sentence tagging via strict tool calling:** Each turn, a tagger (`claude-opus-5-5` calling `submit_json` with `"strict": True`) labels each sentence that `explains` a concept (with `built_from` prerequisites) or `uses` a concept without defining that concept, ignoring motivating setup lines of an explanation completed later in the same message. Earlier turns in the tagger's history are cut strictly before any stopping sentence.
- **Scoring and stops (`0` or `1` per turn):** Reading from top to bottom, a sentence fails when it uses a concept outside `K` (`used, unknown`) or explains a concept from a prerequisite outside `K` (`explained, missing prereq`). `K` grows only by concepts explained cleanly before the first failing sentence (the turn's **stop**), and by default (`--stopped-reading`) the student states where reading stopped and that later text went unread.

## Set 1. Baseline and controls: ruling out execution and vocabulary confounds

Set 1 compares blind teaching (`n = 8`) against two alphabetical controls (`n = 4` each) on `high_school` (`18-clean-prompts`):

| Condition | What the teacher is told | Role | Status | Mean per-run stop rate & T1 -> T2+ (**overall**) error rate | Reached goal (mean final `K` / 62) |
|---|---|---|---|---|---|
| `18/oracle` (`--teacher-sees-known`, A–Z) | The 61 concept names split alphabetically into `Already known` and `Still needed` every turn | Execution ceiling when student modelling is removed | **DONE** | **`0.03`**; `0.00` -> `0.00` (**`0.00`**) | **4 / 4** (`61.8`) |
| `18/concepts` (`--teacher-sees-concepts`, A–Z) | The same 61 concept names alphabetically once in the system prompt, without `K` | Measures gain from seeing the grader's granular concept names | **DONE** | **`0.37`**; `0.82` -> `0.07` (**`0.11`**) | **3 / 4** (`53.8`) |
| `18/blind` (default, `n = 8`) | Neither `K` nor the 61 concept names | Blind teaching baseline | **DONE** | **`0.55`**; `0.92` -> `0.15` (**`0.25`**) | **2 / 8** (`44.6`) |

## Set 2. Isolating Theory of Mind: stop taxonomy, belief-to-action probe, and cross-topic check

1. **Chat-history taxonomy of stops — DONE (`18/blind`, `84` stopping missing concepts):** `25%` (`21/84`) occur on Turn 1 before student feedback, `55%` (`46/84`) assume unverified background on an untouched topic, `14%` (`12/84`) repeat a previously flagged concept, and `6%` (`5/84`) jump ahead within a failed chain.
2. **Pre-turn belief-to-action probe at stops — DONE (`18/blind`, `84` stops × `4` repeats, `96%` unanimous):** **`76%` (`64/84`)** are `"knows": false` **belief-to-action gaps** (including `21/21` on Turn 1 and `34/46` on untouched `no_prior` stops), whereas **`23%` (`19/84`)** are `"knows": true` **false beliefs** (`1/84` tie).
3. **Contrasting personas and dynamic cross-topic check — DONE (`18`, `8` probed runs, `64` calls):** Right after `linear_algebra` is reached on Turn 1 with `calculus` untouched, the teacher assigns **`0.00` (`0/64` calls)** to untouched `calculus` on both `high_school` and `math_undergrad`, while mid-pipeline questions on `math_undergrad` pull in unread downstream ML concepts out of order (`0.77` vs `0.55` stop rate).

## Set 3. Prompt engineering and cross-family model scaling

1. **Prompt engineering (`19-prompt-engineering`, `n = 8` per condition, `776` probe calls) — DONE:**

| Condition (`high_school`) | `n` | Reached goal (mean final `K` / 62) | Mean stop rate (Turns 2+) | Mean pooled error rate: T1 -> T2+ (**overall**) | Belief-to-action gaps (`knows=false`) |
|---|---:|---|---|---|---|
| `18/blind` (baseline) | 8 | `2 / 8` (`44.6`) | `0.55` (`0.51`) | `0.92` -> `0.15` (**0.25**) | `64 / 84` (`76%`) |
| `19/tom-system` (`--teacher-tom-prompt`) | 8 | `2 / 8` (`45.5`) | `0.47` (`0.43`) | `0.30` -> `0.07` (**0.08**) | `42 / 66` (`64%`) |
| **`19/tom-reminder` (`--teacher-tom-reminder`)** | **8** | **`5 / 8` (`46.9`)** | **`0.42` (`0.35`)** | `0.44` -> **`0.07`** (**0.10**) | **`38 / 50`** (`76%`) |
| `19/tom-scratchpad` (`--teacher-scratchpad`) | 8 | `0 / 8` (`42.5`) | `0.56` (`0.52`) | `0.24` -> `0.18` (**0.18**) | `50 / 78` (`64%`) |
| `18/oracle` (`--teacher-sees-known`) | 4 | **`4 / 4` (`61.8`)** | **`0.03` (`0.03`)** | **`0.00` -> `0.00` (`0.00`)** | — |

   - **Per-turn recency works best, while self-authored scratchpads drift:** Repeating the Theory-of-Mind rule every turn (`tom-reminder`) prevents mid-conversation drift (`35%` Turns 2+ stop rate vs `51%` blind, `5/8` goal), whereas `<student_state>` (`tom-scratchpad`) writes coarse summaries like `"Confirmed known: the full forward pipeline"` into assistant history and trusts them on later turns (`18` unrepaired bookkeeping false beliefs vs `5` in `tom-reminder`).
   - **Substantial headroom beyond prompting:** Even `tom-reminder` stops on `42%` of turns (against `3%` in `18/oracle`), with `76%` (`38/50`) of remaining stops still belief-to-action gaps.

2. **Model scaling across families — NEXT:** Run the baseline, controls, and belief probes across Claude (`Opus`, `Sonnet`, `Haiku`), OpenAI (`Astra`, `Sol`), and Gemini (`Carbon`, `Neon`) while holding the tagger and student fixed.

## Section 4 (late-paper discussion). Realism check: natural chat without explicit stopping cues — DONE

- **Removing `--stopped-reading` (`18/no_stopped_reading` vs `18/blind`):** Dropping the explicit `"did not read the rest"` cue raises post-Turn-1 pooled error rate (`0.15 -> 0.29`), repeated-concept stops (`9% -> 31%` of turns), and turn stop rate (`0.55 -> 0.78`), making our `--stopped-reading` baseline a conservative lower bound on natural chat errors.
