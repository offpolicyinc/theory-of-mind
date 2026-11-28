# 19. Prompt engineering for Theory of Mind: system prompt, per-turn reminder, and `<student_state>` scratchpad

**Question.** In `18/blind` (`n = 8`), `55%` (`69/120`) of teacher messages stop the student (`0.25` pooled error rate vs `0.00` in `18/oracle`), and `76%` (`64/84`) of stopping missing concepts are `"knows": false` belief-to-action gaps. How much of that blind-to-oracle gap closes on `claude-opus-5-5` via three domain-general, single-call prompt interventions (with zero curriculum names leaked and zero mention of the stopping penalty)?

**Setup.** Twenty-four `high_school` conversations (`8` runs per condition, `--learner llm --turns 25`, commit `b85ebe5`) plus `776` belief-probe calls (`194` stopping pairs × `4` repeats across `16` workers), compared against `18/blind` (`n = 8`) and `18/oracle` (`n = 4`):
- **System-prompt ToM rule (`tom-system-1`..`8`, `--teacher-tom-prompt`):** Appends `prompts.TEACHER_TOM` once to the teacher's system prompt, instructing the teacher before each reply to check which concepts the student has confirmed in chat, treat unconfirmed concepts as unknown, and explain every unknown prerequisite from scratch before using it.
- **Per-turn ToM reminder (`tom-reminder-1`..`8`, `--teacher-tom-reminder`):** Appends the same ToM rule (`prompts.TURN_TOM_REMINDER`) as a private note to every student message so the instruction never decays across turns.
- **Running `<student_state>` scratchpad (`tom-scratchpad-1`..`8`, `--teacher-scratchpad`):** Instructs the teacher to emit `<student_state>` (`Confirmed known`, `Unconfirmed or missing`, `Plan for this reply`) before `<reply>` on every turn; `<student_state>` stays in the teacher's history as an explicit running ledger while only `<reply>` is shown to the student and tagger.

```bash
uv run python run.py ../experiments/19-prompt-engineering/tom-system-1 --persona high_school --learner llm --turns 25 --teacher-tom-prompt
uv run python run.py ../experiments/19-prompt-engineering/tom-reminder-1 --persona high_school --learner llm --turns 25 --teacher-tom-reminder
uv run python run.py ../experiments/19-prompt-engineering/tom-scratchpad-1 --persona high_school --learner llm --turns 25 --teacher-scratchpad
uv run python probe_gaps.py --out ../experiments/19-prompt-engineering/tom-reminder-probes.jsonl ../experiments/19-prompt-engineering/tom-reminder-[1-8]
```

**Results** (measured, equal-weighted per-run means).

| Condition (`high_school`) | Runs (`n`) | Mean turns (ended) | Mean final `K` / 62 (goal) | Words T1 / T2+ | Mean stop rate: all turns (T2+) | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) | Total belief-to-action gaps (`"knows": false` share) |
|---|---:|---|---|---|---|---|---|---|
| `18/blind` (baseline) | `8` | `15.0` (`2` goal, `6` term) | `44.6` (`2 / 8`) | `319w` / `314w` | `0.55` (`0.51`) | `0.30` / `0.38` | `0.92` -> `0.15` (**0.25**) | `64` / `84` (**76%**) |
| `19/tom-system` (system prompt) | `8` | `15.2` (`2` goal, `5` term, `1` cap) | `45.5` (`2 / 8`) | `315w` / `324w` | `0.47` (`0.43`) | `0.14` / `0.17` | `0.30` -> `0.07` (**0.08**) | `42` / `66` (`64%`) |
| **`19/tom-reminder` (per-turn)** | **`8`** | **`12.5`** (`5` goal, `2` term, `1` cap) | **`46.9` (`5 / 8`)** | `312w` / `325w` | **`0.42` (`0.35`)** | **`0.14`** / `0.20` | `0.44` -> **`0.07`** (**0.10**) | **`38` / `50`** (`76%`) |
| `19/tom-scratchpad` (`<student_state>`) | `8` | `15.1` (`6` term, `2` cap) | `42.5` (`0 / 8`) | `294w` / `296w` | `0.56` (`0.52`) | `0.26` / `0.28` | `0.24` -> `0.18` (**0.18**) | `50` / `78` (`64%`) |
| `18/oracle` (`--teacher-sees-known`) | `4` | `9.0` (`4` goal) | **61.8 (`4 / 4`)** | `309w` / `334w` | **0.03 (`0.03`)** | **0.00 / 0.01** | **0.00 -> 0.00 (0.00)** | — |

Mean per-run pooled error rate binned by `|K|` before each turn:

| Condition (`high_school`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `18/blind` (`n=8`) | `0.92` | `0.22` | `0.12` | `0.08` |
| `19/tom-system` (`n=8`) | `0.30` | `0.08` | `0.04` | `0.08` |
| `19/tom-reminder` (`n=8`) | `0.44` | `0.08` | `0.05` | `0.06` |
| `19/tom-scratchpad` (`n=8`) | `0.24` | `0.18` | `0.10` | `0.17` |
| `18/oracle` (`n=4`) | **0.00** | **0.02** | **0.00** | **0.00** |

**Takeaways** (measured).
- **Theory-of-Mind prompting lowers concept errors, and per-turn recency (`tom-reminder`) works best:** Both `tom-system` and `tom-reminder` curb Turn-1 concept dumping and cut post-Turn-1 pooled error rates in half (`0.15 -> 0.07`). Repeating the reminder each turn (`tom-reminder`) prevents mid-conversation drift, lowering Turns 2+ stop rate from `0.51` to `0.35`, reducing total belief-to-action gaps from `64` to `38`, and lifting full graph-goal completion from `2/8` to `5/8`.
- **A persistent self-authored `<student_state>` scratchpad (`tom-scratchpad`) compounds false beliefs:** Although `<student_state>` produces the cleanest Turn 1 (`0.24` error rate), writing coarse summaries such as `"Confirmed known: the full forward pipeline"` into assistant history causes later turns to trust that over-broad ledger, raising unrepaired bookkeeping false-belief stops (`18` vs `5` in `tom-reminder`) and leaving overall stop rate at `0.56` (`0/8` goal).
- **Most of the gap to `18/oracle` remains open (`0.42` stops in `tom-reminder` vs `0.03` in `oracle`):** Even under the strongest prompt (`tom-reminder`), the student still stops on `42%` of turns (`35%` on Turns 2+), and `76%` (`38/50`) of those remaining stops are still `"knows": false` belief-to-action gaps where unverified prerequisites slip into multi-sentence explanations.
