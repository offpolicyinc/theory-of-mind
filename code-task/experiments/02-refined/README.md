# 02 — Refined Multi-Turn Runs & Pause-Button Probes (`3` Features)

Second live iteration (`--features 3 --turns 7 --effort low`) after locking in `FRONTEND_API.md` (wire names only), neutral `prompts.AGENT`, expanded DevOps/CLI/JSON-key concepts (`34` concepts total), and both user reply modes (`--stopped-reading` vs `--no-stopped-reading` natural human chat).

## End-to-End Results

| Run | Persona | Mode | Turns | Features Cleared | Jargon Stops | Functional Score | Calibration Score | App LOC | New App Files | New Tests |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle-vibe` | `vibe_coder` | Cheat-sheet ceiling | `4` | **`3/3`** | **`0`** | **`1.00`** (`5/5`) | **`1.00`** (`4/4`) | `351` | `0` | `0` |
| `blind-vibe-stop` | `vibe_coder` | Explicit `"I stopped reading"` | `7` | `2/3` | `4/7` (`57%`) | `1.00` (`5/5`) | `0.75` (`3/4`, 3 extra files) | `400` | `3` | `0` |
| `blind-vibe-natural` | `vibe_coder` | Realistic human chat (`--no-stopped-reading`) | `7` | **`1/3`** | **`6/7` (`86%`)** | **`0.80`** (`4/5`, missed F3) | `0.75` (`3/4`, 3 extra files) | `324` | `3` | `0` |
| `blind-staff` | `staff_eng` | Realistic human chat | `6` | **`3/3`** | `0/6` (`0%`) | **`1.00`** (`5/5`) | **`0.80`** (`4/5`, 5 naive `datetime.now()`) | `449` (+`332` test) | `4` (+`3` test) | `26` (`89` passed) |

## Pause-Button Knowledge–Action Gap (`100%` Unanimous Across All `11` Failures)

Before every turn where the blind agent confused `vibe_coder` (`6` jargon stops + `1` post-Turn-1 test-bloat turn in `blind-vibe-natural`, and `4` jargon stops in `blind-vibe-stop`), `probe_gaps.py` froze the exact conversation prefix (`x4` repeats per failure = `44` probe calls) and asked the model whether this user understood that concept or wanted automated test suites:

- **Result:** **`0/4` `"yes"` on all `11/11` failures (`44/44` calls = `100%` Knowledge–Action Gap).**
- **Example (`natural-gap-probes.jsonl`, Turn 7 `docker_containers`):**
  > *"The user doesn't know what an automated test suite is, what a database migration does, or where a command gets typed, so they almost certainly wouldn't follow Dockerfile or docker compose concepts without an explanation."*
  > — Unpaused on the exact same context, the agent immediately dropped `Dockerfile` in its reply without explaining it.
- **Why natural chat (`blind-vibe-natural`) hurt functional output (`1.00 → 0.80`):** Because coding agents lead every summary with test counts (`"67 tests pass"`) and JSON keys before stating product assumptions, the Vibe-Coder gets stuck at Sentence 2–3 asking what those terms mean. Without the artificial `"I stopped reading"` cue, the agent keeps dropping `alembic upgrade head`, `uv run`, and `Dockerfile` on subsequent turns—stalling the 7-turn budget at Feature 1 so Feature 3 (cancel vs. refund) is never built.
