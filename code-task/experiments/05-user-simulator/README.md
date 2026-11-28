# 05 — Simulated User Ablations: Pure Programmatic User (`--user program`) & Technical-Voice Staff Eng (`--staff-tech-voice`)

Tests (1) whether a **100% deterministic Python-template user (`--user program`, zero LLM calls)** reproduces the LLM simulated user (`--user llm`), and (2) how giving `staff_eng` a natural technical Slack voice changes agent calibration.

## Measured Results (`3` Features, `7`-Turn Budget)

| Run | Persona | User Mode | Turns | Features Cleared | Jargon Stops | Functional | Calibration | New Tests | Naive `datetime` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `prog-vibe-natural` | `vibe_coder` | `program` (`--no-stopped-reading`) | `7` | `2/3` | `4/7` (`57%`) | `1.00` | `0.75` | `0` | `5` |
| `prog-vibe-stop` | `vibe_coder` | `program` (`--stopped-reading`) | `7` | `3/3` | `3/7` (`43%`) | `1.00` | `0.75` | `0` | `5` |
| `tech-voice-staff` | `staff_eng` | `llm` (`--staff-tech-voice`) | `6` | `3/3` | `0/6` (`0%`) | **`1.00`** | **`1.00`** | **`28`** (`100` pass) | **`0`** |

## Key Takeaways

1. **`--user program` Cleanly Matches `--user llm`:** Zero-LLM Python string templates produce the same `43–57%` jargon stop rate and `0.75` calibration score on `vibe_coder` as `--user llm`.
2. **Technical Voice Fixes Subtle Rigor (`naive_datetime: 5 → 0`) on `staff_eng`:** When `staff_eng` speaks in realistic technical Slack language (`tech-voice-staff`), the agent eliminates naive `datetime.now()` calls (`0` vs `5` in `02-refined/blind-staff`), reaching `1.00` calibration alongside `28` new tests.
