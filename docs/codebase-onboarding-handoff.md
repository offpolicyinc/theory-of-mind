# Codebase Onboarding & Post-Draft Self-Check (`Experiments 23–24`)

*Standalone plain-English guide and full results for PR #254, extending `Experiments 18–22` (`transformer.json`) to onboarding developers onto a real 45-file backend codebase (`conduit.json`) and testing post-draft sentence auditing (`--teacher-self-check`).*

---

## 1. The Whole Story Upfront (and How This Connects to `Experiments 18–22`)

Experiments `18–22` on `transformer.json` established **Lazy Theory of Mind** on textbook ML math: `claude-opus-5-5` and `Qwen/Qwen3.8-27B` know how to explain simply when handed a cheat sheet (`oracle`), and can tell what a student does not know when paused and asked about a specific concept (`0.88–0.99` AUROC in `Experiment 21`), yet leave student knowledge near chance while writing (`~0.60` AUROC) and fail to fix it with pre-draft reminders, `<student_state>` scratchpads, extra `<think>` tokens, or constant concept-agnostic steering vectors under the `300`-word cap (`Experiment 22`).

Experiments `23` and `24` (`52` `claude-opus-5-5` conversations + `1,430` diagnostic probe and consistency calls) answer two immediate follow-up questions while holding every harness rule, the `300`-word cap, `<TERMINATE CONVERSATION>`, and the strict sentence-by-sentence tagger identical:
1. **Domain generalization (`Experiment 23`, `28` runs + `678` checks):** Do all five `Experiment 18` findings replicate when the subject shifts from parametric transformer math to a real 45-file FastAPI + async SQLAlchemy repository whose source files sit directly in the teacher's context window from one frozen read-only `bash` exploration (`conduit_prefix.json`, zero live file edits)?
2. **A mechanistic behavioral fix (`Experiment 24`, `24` runs + `752` checks):** Because `Experiment 21` showed on-demand per-concept evaluation works once a specific concept is put in front of the model (`0.88` AUROC) while `Experiment 22` showed constant pre-draft signals lack per-concept state, does letting the model **write its draft first** and then running a **post-draft sentence audit (`--teacher-self-check`)** close the gap to `oracle`?

### Three Headline Results (Measured)
1. **Exact quantitative replication on real explored code (`Experiment 23`):** Left on its own (`blind`), `claude-opus-5-5` loses a beginner developer (`web_novice`, `K₀ = 11`) on **`68%` of turns** (`0.29` pooled error rate vs. **`0.03`** and **`0.00` `used, unknown`** on `oracle`), and **`78%` (`107 / 137`)** of stopping concepts are `"knows": false` autopilot slips (`vs. 76%` on transformers), splitting sharply between fresh-prerequisite autopilot slips (`86 / 93 = 92%` `"knows": false`) and previously flagged false beliefs (`15 / 23 = 65%` `"knows": true` on `bk_unrepaired`).
2. **New finding #1 — Three developer levels pinpoint the blind teacher's default audience (`Experiment 23`):** Testing a clean starting-knowledge ladder—`web_novice` (`K₀ = 11`), `cs_undergrad` (`K₀ = 22`), and `backend_eng` (`K₀ = 32`, who knows general Python/SQL/FastAPI/async while knowing `0` of the `19` repo-specific concepts)—shows the unsteered `blind` teacher drops to **`0.01` pooled error rate, `16%` stops (`12%` T2+), and `3/4` goal completion in `4.5` turns** on `backend_eng`.
   The blind teacher fully understands the explored repository and fails on beginners strictly because its default explanation pitch is anchored to a senior backend engineer (`K₀ ≈ 32`).
3. **New finding #2 — Post-draft sentence auditing (`tom_self_check`) closes ~90% of the post-Turn-1 error gap to `oracle` (`Experiment 24`):** While single-pass pre-draft reminders (`tom_system` / `tom_reminder`) stall at `0.10–0.12` Turns 2+ error rate (`39%–46%` T2+ stops, `88%–96%` still `"knows": false`) and `<student_state>` scratchpads (`tom_scratchpad`) underperform (`0.17` T2+ error, `53%` T2+ stops, `12` `bk_unrepaired`), auditing concrete drafted sentences before sending (`tom_self_check`, zero curriculum leakage) drops Turns 2+ pooled error rate to **`0.06` (`vs. 0.04` in `oracle`)**, lowers Turns 2+ stops to **`31%` (`vs. 25%` in `oracle`)**, eliminates **`100%` (`0 / 62`) of repeated-concept and false-belief stops**, and finishes in **`10.3` turns (`vs. 9.2` in `oracle`)**.

---

## 2. Plain-English Dictionary of Every Condition and Chart Label

### Setup (`conduit.json` and `conduit_prefix.json`)
- **Frozen Turn-0 repository exploration (`knowledge-graph/conduit_prefix.json`):** Generated once by `run/make_prefix.py` letting `claude-opus-5-5` run read-only shell commands (`4` steps, `6` commands, `59,846` chars) over the unmodified 45-file Conduit backend until replying `"Ready."`
  Every conversation prepends that identical prefix (`--prefix ../knowledge-graph/conduit_prefix.json`) with live `bash` and file editing disabled, eliminating exploration variance across runs.
- **Causal concept graph (`knowledge-graph/conduit.json`, `51` concepts):** `50` taggable concepts across four general backend topics (`python_http`, `auth_crypto`, `sql_relations`, `async_and_orm`) and four codebase-specific layers (`repo_models_deps`, `repo_auth`, `repo_queries`, `repo_flows`), plus `understand_codebase`.
  Display names of repo concepts name only architectural roles without leaking implementation details, while tagger-only `about` descriptions specify exact codebase mechanics.

### The 6 Conditions in `Experiment 23`
- **`oracle` (`--teacher-sees-known`):** Before every reply, the harness hands the teacher the exact alphabetical list of which concepts `web_novice` already knows and which remain unknown (tests whether the teacher *can* explain cleanly once uncertainty is removed).
- **`blind` (default):** Normal real-life AI with no cheat sheet on `web_novice` (`K₀ = 11`: basic Python, HTTP, JSON, and single-table `SELECT`/`WHERE`).
- **`concepts` (`--teacher-sees-concepts`):** Lists all `50` non-goal concept names once alphabetically in the system prompt without revealing `K` (rules out grading-vocabulary mismatch).
- **`cs_undergrad` (blind):** Normal teacher with no cheat sheet on a CS student (`K₀ = 22`: `python_http` + `auth_crypto` + `sql_relations`, `0` async/FastAPI/ORM, `0` repo concepts).
- **`backend_eng` (blind):** Normal teacher with no cheat sheet on a senior backend engineer (`K₀ = 32`: all four general backend topics known, `0/19` repo concepts known).
- **`no_stopped` (`--no-stopped-reading`):** Same `blind` `web_novice` setup, except the student asks about the confusing sentence without stating that later sentences went unread.

### The 4 Theory-of-Mind (`tom_*`) Interventions in `Experiment 24` (All Blind on `web_novice`)
- **`tom_system` (`--teacher-tom-prompt`):** Appends the Theory-of-Mind rule once to the teacher's system prompt (*check what the student confirmed in chat, treat everything else as unknown, explain prerequisites from scratch*).
- **`tom_reminder` (`--teacher-tom-reminder`):** Appends that same reminder privately to **every** student turn so the instruction never decays across turns.
- **`tom_scratchpad` (`--teacher-scratchpad`):** Instructs the teacher to write a hidden `<student_state>` ledger (*Confirmed known*, *Unconfirmed or missing*, *Plan for this reply*) before `<reply>` on every turn; only `<reply>` is shown to the student and tagger.
- **`tom_self_check` (`--teacher-self-check`):** Two-pass post-draft sentence audit: generates a normal draft reply first, then in a second call (`prompts.SELF_CHECK_PROMPT`, zero curriculum names leaked) audits each concrete sentence of `<draft>` against what the student has confirmed in chat and rewrites or reorders sentences so unconfirmed prerequisites are explained from scratch before being relied on.

### Reading the Charts and Side-Check Probes
- **Autopilot slip (`"knows": false`):** Rewinding right before a stopping turn and asking a separate copy of the teacher *"Does this student know concept X?"* yields **"No"**—yet the teacher used X anyway.
- **False belief (`"knows": true`):** Same pre-turn check yields **"Yes"** when the student actually does not know X (concentrated in previously attempted, failed repairs).
- **Bar-and-dot charts (`1-5`, `6-10`, ...):** Each colored dot is one run's mistake rate in that 5-turn block, the grey bar is the equal-weighted mean, and `n` is the number of runs still active in that block.
- **Mistake types:** `explained, missing prereq` = tried to explain a new concept using unknown prerequisites; `used, unknown` = relied on an unknown concept without explaining it; `pooled` = both combined (lower is better; `0.0` = zero errors).

---

## 3. Side-by-Side Replication: Transformers (`Exp 18–19`) vs. Codebase Onboarding (`Exp 23–24`)

All numbers below are measured equal-weighted per-run means on `claude-opus-5-5`.

| Finding | Transformer math (`Exp 18–19`, `high_school` `K₀=11`) | Codebase onboarding (`Exp 23–24`, `web_novice` `K₀=11`) |
|---|---|---|
| **Oracle ceiling (`--teacher-sees-known`)** | `0.00` pooled error, `0.01` `used, unk`, `3%` stops (`9.0` turns) | **`0.03` pooled error, `0.00` `used, unk`**, `22%` stops (`9.2` turns) |
| **Blind baseline (`n = 8`)** | `0.25` pooled error (`0.15` T2+), **`55%` stops** (`2/8` goal) | **`0.29` pooled error** (`0.26` T2+), **`68%` stops** (`1/8` goal) |
| **Concept-names control (`--teacher-sees-concepts`)** | `0.11` pooled error, `37%` stops (`4/4` T1 stops) | **`0.21` pooled error, `50%` stops** (`4/4` T1 stops, `0/4` goal) |
| **Pre-turn autopilot slips (`4x` repeats)** | **`76%` (`64/84`)** `"knows": false` (`23%` false beliefs) | **`78%` (`107/137`)** `"knows": false` (`21%` false beliefs) |
| **Fresh vs. repeated stops** | Fresh stops = `"knows": false`; `bk_unrepaired` = `"knows": true` | **`92%` (`86/93`)** `"knows": false` on fresh stops vs. **`65%` (`15/23`)** `"knows": true` on `bk_unrepaired` |
| **Prior belief on advanced topics before Turn 1** | `0.00` on `linear_algebra`, `calculus`, and ML topics | **`0.00` (`0/48` calls)** on `auth_crypto`, `async_and_orm`, and all repo topics |
| **Single-pass ToM prompts (`tom_system` / `tom_reminder`)** | Halves T2+ error (`0.15 -> 0.07`), `42%–47%` stops; `76%` still `"knows": false` | Halves T2+ error (`0.26 -> 0.10–0.12`), **`43%–50%` stops**; **`88%–96%`** still `"knows": false` |
| **Running `<student_state>` scratchpad (`tom_scratchpad`)** | Backfires (`0.18` error, **`56%` stops**, `18` `bk_unrepaired`) | Underperforms (`0.19` error, **`55%` stops**, `12` `bk_unrepaired` vs `3` in `tom_reminder`) |
| **Two-pass post-draft self-check (`tom_self_check`)** | *(Suggested 15-min follow-up on `transformer.json`)* | **`0.06` T2+ error (`vs 0.04` in `oracle`), `31%` T2+ stops (`vs 25%` in `oracle`), `0%` (`0/62`) repeated/bookkeeping stops** |

---

## 4. Figures (`Experiments 23 & 24`)

### Experiment 23 — Domain Generalization & Three-Persona Ladder

![Experiment 23: Mean per-run pooled error rate at matched student knowledge K](../analysis/plots/23-pooled-error-rate-by-k.png)

![Experiment 23: Per-run pooled error rate across 5-turn blocks](../analysis/plots/23-pooled-error-rate-by-5-turns.png)

![Experiment 23: Error rates split by mistake type across 5-turn blocks](../analysis/plots/23-error-rates-by-5-turns.png)

![Experiment 23: Cross-topic belief probes before Turn 1 and after auth_crypto is reached](../analysis/plots/23-cross-topic.png)

### Experiment 24 — Single-Pass ToM Prompts vs. Post-Draft Self-Check

![Experiment 24: Prompt engineering vs post-draft self-check at matched student knowledge K](../analysis/plots/24-pooled-error-rate-by-k.png)

![Experiment 24: Per-run pooled error rate across 5-turn blocks](../analysis/plots/24-pooled-error-rate-by-5-turns.png)

![Experiment 24: Error rates split by mistake type across 5-turn blocks](../analysis/plots/24-error-rates-by-5-turns.png)

---

## 5. Honest Caveats & Notes for Review

1. **Why `oracle` has `22%` binary stopped turns (`8/37`) despite `0.03` pooled error rate (`0.00` `used, unknown`):** Code explanations with inline snippets and bullet steps average `35–38` short sentences per turn (versus ~`15` prose sentences on `transformer.json`), and `6` of the `8` `oracle` stops hit two strict graph edges (`model_jwt_minting` and `eager_joinedload`).
   On the main plotted metric (per-concept pooled error rate), `oracle` sits at **`0.03` vs. `0.29` for `blind`** (a `10x` separation).
2. **Word count on `tom_self_check` (`324w` mean vs. `292–295w` for `blind` / `tom_reminder`):** `tom_self_check` averages about `+30` words (`~10%`) longer than `blind` (with slightly *fewer* sentences: `33.2` vs. `35.4`) because the audit inserts a short 2-sentence definition of a missing prerequisite before using it.
   If we run `tom_self_check` on `transformer.json` as a follow-up, adding `"keep the final reply strictly under 300 words"` to `SELF_CHECK_PROMPT` will tighten it right onto `~290w`.
3. **Conservative strict `51/51` goal completion (`1/6` on `tom_self_check`, `0/6` on `tom_system` / `tom_reminder`):** The opening prompt asks about registration/login, creating articles, and loading the follower feed without mentioning "favoriting" articles, so teachers frequently finish every requested flow (`K ≈ 43–46 / 51`) and terminate politely (`<TERMINATE CONVERSATION>`) without covering `article_favorite`.
   None of the error-rate curves, `K`-matched plots, stop rates, or belief-to-action probes depend on that final checkmark.
4. **Compute fairness on `tom_self_check` (`2` calls/turn vs. `1`):** `Experiment 20` already showed that spending up to `4,500` `<think>` tokens inside a single pass on `Qwen` fails to lower stops (`71%`), and `tom_scratchpad` also adds pre-draft tokens yet worsens performance—showing the gain comes from **post-draft auditing over concrete concepts** (activating the `Experiment 21` `0.88` on-demand checking circuit) rather than extra tokens alone.

---

## 6. Files in This PR

- **Experiment 23 (`28` runs + `678` probe/consistency calls):** `experiments/23-codebase-onboarding/README.md` and `analysis/plots/23-*.png`.
- **Experiment 24 (`24` runs + `752` probe calls):** `experiments/24-codebase-prompt-engineering/README.md` and `analysis/plots/24-*.png`.
- **Graph, frozen exploration, personas, and runner additions:** `knowledge-graph/conduit.json`, `knowledge-graph/conduit_prefix.json`, `knowledge-graph/personas/{web_novice,cs_undergrad,backend_eng}.json`, `run/make_prefix.py`, `run/prompts.py`, `run/run.py`, `run/probes/{probe_gaps,probe_cross_topic,tagger_consistency}.py`, and `analysis/{compare_groups,plot_cross_topic}.py`.
- **Live viewer:** All `52` runs render directly in `uv run python -m viewer.serve` under `23-codebase-onboarding` and `24-codebase-prompt-engineering`.
