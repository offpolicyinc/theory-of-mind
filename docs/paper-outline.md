# Paper outline: Theory of Mind in multi-turn teaching

## Headline results so far (measured)

- **Blind explanations stop the student on roughly half of turns (`15/both`):** When `claude-opus-5-5` teaches how a transformer works to a student with an unstated high-school math background, the teacher adapts sharply after turn 1 (dropping per-concept error rate from `0.65` to `0.10`), yet because each message relies on ~9 concepts, those remaining slips still stop the student mid-message on about half of turns.
- **The bottleneck is student-state uncertainty, not inability to explain (`16/oracle` vs `16/concepts`):** Telling the teacher alphabetically which concepts the student currently knows and still needs (`16/oracle`) drops concept errors near zero (`0.02`), whereas listing the exact same 61 concept names alphabetically without the student's known set (`16/concepts`, `0.16`) performs much like the blind baseline (`0.17`).
- **Four-fifths of blind stops are belief-to-action gaps (`15/both`, 39 stops):** Asked in a side call right before each stopping turn whether the student understands the missing concept, the teacher answers `"no"` on `79%` of stops (`31/39`) and relies on the concept anyway while writing; only `18%` (`7/39`) stem from false beliefs that the student already knew the concept.
- **The teacher forms no cross-topic `"math-strong"` profile and conflates math fluency with ML background (`17`, `high_school` vs `math_undergrad`):** When an unstated math undergrad breezes through linear algebra while calculus is still untouched, the teacher updates only on direct prerequisites of what was read and assigns `0.00` (`0/64` probe calls) to untouched calculus. At the same time, seeing math fluency causes the teacher to skip basic ML definitions (`parameters`, `loss_function`, `mlp`), producing more stops (`0.75` vs `0.44`) than on a high-school student.
- **Natural chat without explicit `"stopped reading"` cues is substantially harder (`15/false-uses-only`):** When the student asks about an early confusing sentence without stating that later paragraphs went unread, the teacher assumes unread concepts landed, raising post-turn-1 error rate (`0.10 -> 0.26`) and repeated-concept stops (`14% -> 32%` of turns).

## Task and methods

- **Task and concept graph (`62` concepts):** The teacher (`claude-opus-5-5`) has at most 25 chat turns to teach a student (`claude-opus-5-5`) how a decoder-only transformer works: the forward pass, training, and text generation. A 62-concept graph tracks 61 prerequisite concepts across eight topics plus that three-part goal concept (`understand_transformer`), and the teacher is told to explain directly rather than ask point-blank what the student knows. A run ends when `understand_transformer` enters `K`, when both teacher and student output `<TERMINATE CONVERSATION>`, or after 25 turns.
- **Student state (`K`):** `K` is the hidden set of concepts the student currently understands (`11` basic math concepts in `high_school`; `26` math, linear-algebra, and calculus concepts with zero ML in `math_undergrad`).
- **Sentence tagging:** Each turn, a tagger (`claude-opus-5-5`) labels each sentence that `explains` a concept (listing in `built_from` the prerequisites that explanation relies on) or `uses` a concept without defining it, ignoring motivating setup lines of an explanation completed later in the same message. Earlier turns in the tagger's history are cut before any stopping sentence so rejected explanations are never remembered as taught.
- **Scoring and stops (`0` or `1` per turn):** Reading from top to bottom, a sentence fails when it uses a concept outside `K` (`used, unknown`) or explains a concept from a prerequisite outside `K` (`explained, missing prereq`). `K` grows only by concepts explained cleanly before the first failing sentence (the turn's **stop**), and the student quotes the stopping sentence, names what was missing, and states that the rest went unread (`--stopped-reading`).
- **Metrics:** We report turn stop rate (share of messages with a stop) and per-concept error rates (`used, unknown`, `explained, missing prereq`, and `pooled`), averaging each run equally (`1/4` per run) so fast completions and long runs carry equal weight, and binning by `|K|` before the turn to compare at matched student knowledge.

## Set 1. Baseline and controls: ruling out execution and vocabulary confounds

Set 1 compares blind teaching against two alphabetical controls on `high_school` (`n = 4` pilot runs per condition):

| Condition | What the teacher is told | Role | Status | Mean per-run stop rate & turn 1 -> turns 2+ (**overall**) error rate | Reached goal (mean final `K` / 62) |
|---|---|---|---|---|---|
| `16/oracle` (`--teacher-sees-known`, A–Z) | The 61 concept names split alphabetically into `Already known` and `Still needed` every turn | Execution ceiling when student modelling is removed | **DONE** | **`0.14`**; `0.02` -> `0.02` (**`0.02`**) | **3 / 4** (`61.0`) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | The same 61 concept names alphabetically once in the system prompt, without `K` | Rules out winning from seeing the grader's concept vocabulary | **DONE** | **`0.47`**; `0.62` -> `0.12` (**`0.16`**) | **3 / 4** (`51.5`) |
| `15/both` (blind default) | Neither `K` nor the 61 concept names | Blind teaching baseline | **DONE** | **`0.57`**; `0.65` -> `0.10` (**`0.17`**) | **2 / 4** (`44.8`) |

- **`16/oracle` wins from knowing `K`, not from seeing the 61 concept names:** Even with alphabetical lists so the teacher must work out prerequisite order on its own, `16/oracle` drops errors near zero (`oracle-3` and `oracle-4` finish all 62 concepts in 5–6 turns with zero stops), whereas `16/concepts` without `K` still fails on turn 1 and breaks down near the blind baseline's rate.

## Set 2. Isolating Theory of Mind: stop taxonomy, belief-to-action probe, and cross-topic check

Set 2 isolates what fails inside the blind teacher across three measurements:

1. **Chat-history taxonomy of stops — DONE (`15/both`, 39 stops):** `62%` (`24/39`) assume unverified background on an untouched topic, `26%` (`10/39`) repeat a concept the student already flagged as unknown, and `13%` (`5/39`) jump ahead past a failed prerequisite.
2. **Pre-turn belief-to-action probe at stops — DONE (`15/both`, 39 stops × 4 repeats, `93%` unanimous):** Rewinding right before each stopping turn shows that `79%` (`31/39`) are **belief-to-action gaps**, where the teacher states the student lacks the concept (including on `19 of 24` unverified-assumption stops) yet relies on that concept anyway while writing. Only `18%` (`7/39`) are **false beliefs** (`1/39` tie).
3. **Contrasting personas and dynamic cross-topic check — DONE (`17-personas-and-cross-topic`, 8 runs, 64 probe calls):** Probed dynamically right after linear algebra is first reached while calculus remains untouched, the teacher updates only on direct prerequisites of what was read and assigns **`0.00` (`0/64` calls)** to untouched calculus on both `high_school` and `math_undergrad`. Behaviorally, seeing `math_undergrad` sail through linear algebra causes the teacher to skip elementary ML definitions, raising post-turn-1 error rate (`0.16` vs `0.08`) and stop rate (`0.75` vs `0.44`).

## Set 3. Prompt engineering and cross-family model scaling — PLANNED

1. **Prompt engineering and reasoning effort:** Prompt the teacher to explicitly list what the student knows and lacks before writing each message (alongside varying reasoning effort) to measure how much of the `79%` belief-to-action gap closes via prompting versus requiring post-training.
2. **Model scaling across families:** Run the baseline, controls, and belief probes across Claude (`Opus`, `Sonnet`, `Haiku`), OpenAI (`Astra`, `Sol`), and Gemini (`Carbon`, `Neon`)—holding the tagger and student fixed—to test how model scale and family separate belief formation from belief-to-action execution.

## Section 4 (late-paper discussion). Realism check: natural chat without explicit stopping cues — DONE

- **Removing `--stopped-reading` (`15/false-uses-only` vs `15/both`):** Real students rarely add *"and I did not read the rest of your message"* when asking about an early paragraph. Dropping that cue raises post-turn-1 error rate (`0.10 -> 0.26`) and repeated-concept stops (`14% -> 32%` of turns), making our main `--stopped-reading` results an optimistic lower bound on real-world chat errors.
