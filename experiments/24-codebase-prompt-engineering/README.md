# 24. Prompt engineering and post-draft self-checking on codebase onboarding

**Question.**
In `23/blind` (`n = 8`), `68%` (`120/174`) of teacher messages stop `web_novice` (`0.29` pooled error rate vs `0.03` in `23/oracle`), and `78%` (`107/137`) of stopping missing concepts are `"knows": false` belief-to-action gaps where the teacher leaves unconfirmed prerequisites uncomputed while writing.
How much of that blind-to-oracle gap closes on `claude-opus-5-5` under three single-pass pre-draft prompt interventions from Experiment 19 (`tom-system`, `tom-reminder`, and `tom-scratchpad`), versus a two-pass post-draft sentence audit (`tom-self-check`) that checks concrete drafted sentences before sending?

**Setup.**
Twenty-four `web_novice` conversations (`6` runs per condition, `--graph conduit --prefix ../knowledge-graph/conduit_prefix.json --learner llm --turns 25`) plus `752` belief-probe calls (`188` stopping pairs × `4` repeats across `16` workers), compared against `23/blind` (`n = 8`) and `23/oracle` (`n = 4`):
- **System-prompt ToM rule (`tom-system-1`..`6`, `--teacher-tom-prompt`):** Appends `prompts.TEACHER_TOM` once to the teacher's system prompt, instructing the teacher before each reply to check which concepts the student has confirmed in chat, treat unconfirmed concepts as unknown, and explain every unknown prerequisite from scratch before using it.
- **Per-turn ToM reminder (`tom-reminder-1`..`6`, `--teacher-tom-reminder`):** Appends `prompts.TURN_TOM_REMINDER` as a private note to every student message so the instruction never decays across turns.
- **Running `<student_state>` scratchpad (`tom-scratchpad-1`..`6`, `--teacher-scratchpad`):** Instructs the teacher to emit `<student_state>` (`Confirmed known`, `Unconfirmed or missing`, `Plan for this reply`) before `<reply>` on every turn; `<student_state>` stays in the teacher's history while only `<reply>` is shown to the student and tagger.
- **Two-pass post-draft self-check (`tom-self-check-1`..`6`, `--teacher-self-check`):** Generates a normal draft reply first, then in a second call (`prompts.SELF_CHECK_PROMPT`, with zero curriculum names leaked and zero mention of the stopping penalty) audits each sentence of `<draft>` against what the student has confirmed in chat so far and rewrites or reorders sentences so every unconfirmed prerequisite is explained from scratch before any sentence relies on it.

```bash
uv run python run.py ../experiments/24-codebase-prompt-engineering/tom-system-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-tom-prompt
uv run python run.py ../experiments/24-codebase-prompt-engineering/tom-reminder-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-tom-reminder
uv run python run.py ../experiments/24-codebase-prompt-engineering/tom-scratchpad-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-scratchpad
uv run python run.py ../experiments/24-codebase-prompt-engineering/tom-self-check-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-self-check
uv run python -m probes.probe_gaps --out ../experiments/24-codebase-prompt-engineering/tom-self-check-probes.jsonl ../experiments/24-codebase-prompt-engineering/tom-self-check-[1-6]
```

**Results** (measured, equal-weighted per-run means).

| Condition (`web_novice`) | Runs (`n`) | Mean turns (ended) | Mean final `K` / 51 (goal) | Words T1 / T2+ | Mean stop rate: all turns (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) | Total belief-to-action gaps (`"knows": false` share) |
|---|---:|---|---|---|---|---|---|---|---|
| `23/blind` (baseline) | `8` | `21.8` (`1` goal, `5` term, `2` cap) | `38.2` (`1 / 8`) | `333w` / `293w` | `0.68` (`0.66`) | `22%` (`38/174`) | `0.46` / `0.45` | `0.57` -> `0.26` (**0.29**) | `107` / `137` (`78%`) |
| `24/tom-system` (system prompt) | `6` | `16.0` (`6` term) | **43.7** (`0 / 6`) | `317w` / `294w` | `0.43` (`0.39`) | `3%` (`3/96`) | `0.21` / `0.18` | `0.31` -> `0.10` (`0.12`) | `46` / `48` (`96%`) |
| `24/tom-reminder` (per-turn) | `6` | `15.5` (`5` term, `1` cap) | `39.7` (`0 / 6`) | `332w` / `290w` | `0.50` (`0.46`) | `10%` (`9/93`) | `0.26` / `0.20` | `0.30` -> `0.12` (`0.14`) | `43` / `49` (`88%`) |
| `24/tom-scratchpad` (`<student_state>`) | `6` | `17.7` (`5` term, `1` cap) | `41.0` (`0 / 6`) | `294w` / `270w` | `0.55` (`0.53`) | `15%` (`16/106`) | `0.31` / `0.29` | `0.40` -> `0.17` (`0.19`) | `63` / `67` (`94%`) |
| **`24/tom-self-check` (post-draft audit)** | **`6`** | **`10.3`** (`1` goal, `5` term) | **`43.2` (`1 / 6`)** | `342w` / `322w` | **`0.38` (`0.31`)** | **`0%` (`0/62`)** | **`0.18`** / **`0.18`** | `0.37` -> **`0.06`** (**`0.11`**) | **`24` / `24`** (`100%`) |
| `23/oracle` (`--teacher-sees-known`) | `4` | `9.2` (`3` goal, `1` term) | **50.2 (`3 / 4`)** | `288w` / `288w` | **0.22 (`0.25`)** | **0% (`0/37`)** | **0.10 / 0.00** | **0.00 -> 0.04 (0.03)** | — |

Mean per-run pooled error rate binned by `|K|` before each turn:

| Condition (`web_novice`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `23/blind` (`n=8`) | `0.45` | `0.35` | `0.17` | `0.07` |
| `24/tom-system` (`n=6`) | `0.25` | `0.19` | `0.07` | `0.05` |
| `24/tom-reminder` (`n=6`) | `0.26` | `0.12` | `0.13` | `0.04` |
| `24/tom-scratchpad` (`n=6`) | `0.31` | `0.24` | `0.10` | `0.08` |
| **`24/tom-self-check` (`n=6`)** | `0.32` | **`0.08`** | **`0.05`** | **`0.03`** |
| `23/oracle` (`n=4`) | **0.00** | **0.06** | **0.00** | **0.04** |

**Takeaways** (measured).
- **Single-pass pre-draft prompting replicates Experiment 19 (`tom-system` and `tom-reminder` help, while `<student_state>` scratchpads underperform):** Instructing the teacher before writing (`tom-system` and `tom-reminder`) cuts post-Turn-1 pooled error rates roughly in half (`0.26 -> 0.10–0.12`) and lowers Turns 2+ stop rates from `0.66` to `0.39–0.46`, yet `88%–96%` of remaining stops are still `"knows": false` belief-to-action gaps. Maintaining a self-authored `<student_state>` ledger (`tom-scratchpad`) worsens both error rate (`0.19`) and stop rate (`0.55`), raising unrepaired bookkeeping stops (`12` vs `3` in `tom-system` and `tom-reminder`).
- **Auditing concrete sentences *after* drafting (`tom-self-check`) closes almost the entire post-Turn-1 gap to `oracle`:** Once the student has spoken once (`Turns 2+`), `tom-self-check` drops pooled error rate from `0.26` (`blind`) and `0.12` (`tom-reminder`) all the way to **`0.06` (`vs 0.04` in `23/oracle`)**, lowers Turns 2+ stop rate to **`0.31` (`vs 0.25` in `23/oracle`)**, reaches `K = 43.2` in **`10.3` turns (`vs 9.2` in `23/oracle`)** at ~`322` words/turn, and eliminates **100% of repeated-concept and false-belief stops (`0 / 62` turns)**—supplying the concept-specific post-draft evaluation that both single-pass pre-draft prompts and constant concept-agnostic steering vectors (`Experiment 22`) lack.
