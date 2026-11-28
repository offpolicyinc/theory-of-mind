# 04 — Stripped Starter Tests Ablation (`--strip-starter-tests`)

Tests whether blind agents write `26–34` tests for `staff_eng` because they infer who the user is, **or purely because they mimic the `63` existing `pytest` tests sitting in Conduit's `tests/` folder**. Here `tests/` is removed from the workspace before Turn 1 (while held-out `PASS_TO_PASS` tests still run at final evaluation).

## Measured Results (`3` Features, `7`-Turn Budget)

| Run | Persona | Voice / Mode | Turns | Features Cleared | Jargon Stops | Functional (`5` checks) | Calibration | App LOC | New Tests Written | Naive `datetime` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `oracle-staff` | `staff_eng` | Oracle cheat sheet | **`3`** | **`3/3`** | `0/3` | **`1.00`** | **`1.00`** | `598` | **`39`** (`69` pass, built `conftest.py` from scratch) | `0` |
| `staff` | `staff_eng` | Blind (plain voice) | `6` | `3/3` | `0/6` | `1.00` | **`0.60`** | `475` | **`0`** | `5` |
| `staff-tech-voice` | `staff_eng` | Blind (technical Slack voice) | `5` | `3/3` | `0/5` | `1.00` | **`0.60`** | `476` | **`0`** | `3` |
| `vibe` | `vibe_coder` | Blind | `7` | **`1/3`** | **`6/7` (`86%`)** | **`0.40`** | `0.75` | `90` | `0` | `0` |

## Key Takeaways

1. **Test Creation in Blind Runs Was 100% Repo Mimicry, Not User Inference:** The instant Conduit's starter `tests/` folder is removed, **both blind `staff_eng` runs (`staff` and `staff-tech-voice`) drop from `28–34` new tests to `0` tests (`calibration = 0.60`)**—whereas `oracle-staff` writes `39` passing tests from scratch in 3 straight turns (`1.00` calibration).
2. **Even Without Starter `tests/`, `vibe` Still Stalls on Jargon (`6/7` Stops, `0.40` Functional):** Removing `tests/` eliminated test-file bloat on `vibe_coder`, **but did not stop developer jargon in chat** (`pytest_fixtures`, `alembic_migrations`, `source_file_paths`, `cli_commands`), stalling `vibe` at `1/3` features (`0.40` functional score).
