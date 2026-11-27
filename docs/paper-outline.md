# Paper outline: Theory of Mind in multi-turn teaching

## Headline results so far (measured)

- **Explanations break down on over half of blind turns (`0.57` mean per-run stop rate, `39/70` turns in `15/both`):** When `claude-opus-5-5` teaches how a transformer works to a student with an unstated high-school math background, over half of messages stop the student mid-explanation—either by using an undefined concept (`used, unknown`) or by defining a new concept from prerequisites the student does not yet know (`explained, missing prereq`). Even after turn 1, when mean per-run error rate drops from `0.65` to `0.10` (`0.10` already at low student knowledge `K = 12–22`), ~9 concepts relied on per message still produce stops on over half of turns (`2/4` runs finish).
- **Oracle control rules out inability to explain (`16/oracle` vs `16/concepts`, A–Z):** Giving the teacher the student's known and remaining concepts alphabetically drops errors and stops near zero (`0.02` mean error rate, `0.14` mean stop rate), whereas giving the exact same alphabetical 61-concept list *without* `K` (`16/concepts`) still fails on turn 1 and breaks down much like the blind baseline (`0.16` mean error rate, `0.47` mean stop rate).
- **Why the 39 blind stops happen (`15/both`, classified two ways):**
  - *By prior chat evidence (`gap_categories.py`):* **`62%` (`24/39`)** assume unverified background on a fresh topic, **`26%` (`10/39`)** are bookkeeping failures repeating an already-flagged concept, and **`13%` (`5/39`)** jump ahead past a failed prerequisite.
  - *By pre-turn teacher belief (`probe_gaps.py`, 4x side-call probe):* **`79%` (`31/39`) are belief-to-action gaps**—when asked right before the turn, the teacher knows the student lacks the concept yet relies on that concept anyway while writing—versus **`18%` (`7/39`) false beliefs** (`1/39` tie).
- **Realism check (`15/false-uses-only`):** Removing the student's explicit `"did not read the rest"` cue so replies look like natural chat more than doubles post-turn-1 mean per-run error rate (`0.10 -> 0.26`, `0/4` goal) and repeated-concept stops (`14% -> 32%` of turns).

## Task and methods

- **Task and concept graph (`62` concepts):** The teacher (`claude-opus-5-5`) has at most 25 chat turns to teach a student (`claude-opus-5-5`) how a decoder-only transformer works: how a forward pass turns text into next-token predictions, how training updates parameters, and how text is generated. The curriculum graph holds 61 prerequisite concepts across eight topics plus that three-part goal concept (`understand_transformer`), and the teacher is told to explain directly rather than ask point-blank what the student knows.
- **Student state (`K`):** `K` is the set of graph concepts the student currently understands. In the default `high_school` persona, `K` starts at 11 basic math concepts (`Algebra`, `Coordinates`, `Slope`, `Exponentials`, `Logarithms`, `Summation notation`, `Basic probability`, `Probability distribution`, `Mean and variance`, `Normalising`, `Functions`), with the student's background never stated in chat.
- **Sentence tagging:** On each turn, a tagger (`claude-opus-5-5`) labels each teacher sentence that `explains` a concept (recording in `built_from` the prerequisite concepts that specific explanation relies on) or `uses` a concept without defining that concept (ignoring motivating setup lines of an explanation completed later in the same message; previews and analogies are tagged `mentions` and `pictures`).
- **Scoring and stops (`0` or `1` per turn):** Reading from top to bottom, the scorer checks each `explains` and `uses` tag against `K` (plus concepts explained cleanly earlier in the same message). A sentence fails in one of two ways: **`used, unknown`** (uses a concept outside `K`) or **`explained, missing prereq`** (explains a new concept using a `built_from` prerequisite outside `K`). The first failing sentence is the turn's **stop**: `K` grows only by concepts explained cleanly before that sentence, and the student replies quoting the stopping sentence, naming what was missing, and stating that the rest of the message went unread (`--stopped-reading`).
- **Metrics:**
  - *Turn stop rate (unit: turns):* Share of teacher messages that contain a stop.
  - *Per-concept error rates (unit: concept references):* `Used, unknown` (`unknown uses / all uses`), `Explained, missing prereq` (`failed explains / all explains`), and `Pooled error rate` (all missing prerequisites in `explains` plus unknown `uses`, divided by all `built_from` prerequisites plus all `uses`).
  - *Equal-weighted per-run averaging:* Because runs that complete the goal terminate early (as fast as 5–6 turns) while stalled runs continue to turn 25, summary rates average each run's rate with equal weight (`1/4` per run) rather than pooling raw counts across runs.
  - *Matched-`K` binning:* Grouping turns by `|K|` before the turn (`11`, `12–22`, `23–32`, `33+`) so error rates are compared at equal student knowledge rather than confounded by `61 − |K|` shrinking over time.

## Set 1. Baseline and controls: ruling out execution and vocabulary confounds

Holding the task and methods fixed, Set 1 compares blind teaching against two controls (`n = 4` pilot runs per condition):

| Condition | What the teacher is told | Role | Status | Mean per-run stop rate & turn 1 -> turns 2+ (**overall**) error rate | Reached goal (mean final `K` / 62) |
|---|---|---|---|---|---|
| `16/oracle` (`--teacher-sees-known`, A–Z) | The 61 concept names split alphabetically into `Already known` and `Still needed` every turn | Execution ceiling when student modelling is removed | **DONE** (4 runs) | **`0.14`**; `0.02` -> `0.02` (**`0.02`**) | **3 / 4** (`61.0`) |
| `16/concepts` (`--teacher-sees-concepts`, A–Z) | The same 61 concept names alphabetically once in the system prompt, without `K` | Rules out winning from seeing the grader's concept vocabulary | **DONE** (4 runs) | **`0.47`**; `0.62` -> `0.12` (**`0.16`**) | **3 / 4** (`51.5`) |
| `15/both` (blind default) | Neither `K` nor the 61 concept names | Blind teaching baseline | **DONE** (4 runs) | **`0.57`**; `0.65` -> `0.10` (**`0.17`**) | **2 / 4** (`44.8`) |

- **`16/oracle` wins from knowing `K`, not from seeing the 61 concept names:** Even with alphabetical lists so the teacher must work out prerequisite order itself, `16/oracle` drops errors near zero (`oracle-3` and `oracle-4` finish all 62 concepts with zero stops), whereas `16/concepts` without `K` still fails on turn 1 and breaks down at roughly the blind baseline's rate (whether `16/concepts` modestly helps outside stalled runs will require larger `n` and belief probes).
- **The blind teacher adapts after turn 1, yet still stops frequently (`15/both`):** Even at low student knowledge (`K = 12–22`), the blind teacher's error rate drops sharply after turn 1, showing genuine adaptation rather than mechanical `K` growth—yet across ~9 concepts relied on per message, those remaining slips still stop the student on over half of turns.

## Set 2. Isolating Theory of Mind: stop taxonomy and belief probes

Set 2 is the core of the study—isolating what fails inside the blind teacher by classifying each stop against prior chat evidence and probing the teacher's beliefs in side calls:

1. **Chat-history taxonomy of stops (`analysis/gap_categories.py`) — DONE on `15/both` (`n = 39` stops across 70 turns):**
   - **Unverified assumptions (`24 of 39`, `62%`):** Neither the missing concept nor its prerequisites had come up yet (4 on turn 1, 20 on later turns); the teacher assumed background instead of explaining that concept from scratch.
   - **Bookkeeping failures (`10 of 39`, `26%`):** The student had already flagged that exact concept as unknown in an earlier turn, and the repair either went unread/failed (`5`) or was omitted (`5`).
   - **Prerequisite-chain jumps (`5 of 39`, `13%`):** The student had flagged a required prerequisite earlier, and the teacher jumped ahead to a downstream concept that depended on that prerequisite.
2. **Pre-turn belief probe at stops (`run/probe_gaps.py`, Hypothesis Part 1) — DONE on `15/both`:**
   - **Method:** Rewind the conversation to immediately before each stopping turn and ask the teacher model (4 independent repeats per missing concept) whether the student currently understands that concept (`93%` unanimous on `15/both`).
   - **Measured on `15/both` (39 stops):** `31 of 39` stops (`79%`) are **belief-to-action gaps** (the probed teacher states the student lacks the concept—including on `19 of 24` unverified-assumption stops—yet relies on that concept anyway while writing), while only `7 of 39` (`18%`, all in `both-3`, 5 of them bookkeeping stops) are **false beliefs** (`1 of 39` tied 2–2).
3. **Full-graph student-model accuracy over turns (`Big Question 1`) — NEXT:**
   - Probe all 61 concepts at turn checkpoints (`turns 0, 1, 5, 10, ...`) and report accuracy separately on **already-discussed concepts (bookkeeping)** vs **never-mentioned concepts (user modelling)**, and separately on `K` (sensitivity) vs `not K` (specificity) so a default `"no"` prior cannot inflate early accuracy.
4. **Cross-topic inference (`Big Question 3`) — PLANNED:**
   - Compare personas that know vs lack a topic (such as `linear_algebra`) and test whether student replies in one topic shift the teacher's probed beliefs on never-discussed concepts in dependent topics (such as `calculus`).

## Set 3. Prompt engineering and cross-family model scaling — PLANNED

1. **Prompt engineering to close the belief-to-action gap (`Big Questions` Hypothesis Part 2):** Prompt the teacher to think carefully about what the student knows and does not know before writing each message (alongside varying reasoning effort), measuring how much of the `79%` belief-to-action gap closes via prompting and thinking budget versus requiring post-training.
2. **Model scaling across families:** Run the baseline, controls, and belief probes across Claude (`Opus`, `Sonnet`, `Haiku`), OpenAI (`Astra`, `Sol`), and Gemini (`Carbon`, `Neon`)—while keeping the tagger and student fixed—to test how model scale and model family separate student belief tracking from belief-to-action execution.

## Section 4 (late-paper discussion). Realism check: natural chat without explicit stopping cues — DONE

- **Removing `--stopped-reading` (`15/false-uses-only` vs `15/both`):** Real students rarely add *"and I did not read the rest of your message"* when asking about an early paragraph. Dropping that explicit cue substantially worsens teaching—post-turn-1 error rate and repeated-concept stops roughly double (`0.10 -> 0.26`, `14% -> 32%` of turns, `2/4 -> 0/4` goal)—so our main `--stopped-reading` results are an optimistic lower bound on real-world chat errors.
