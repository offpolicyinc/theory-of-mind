# 01 — Initial Pilot (`3` Features, Before Refinements)

First end-to-end live run on `claude-opus-4-6` (`--features 3 --turns 6 --effort low`) across three conditions on the 2,850-LOC FastAPI Conduit codebase (`63` baseline `pytest` tests).

## Summary of Runs

| Run | Persona | Oracle? | Turns | Features Cleared | App LOC Added | Test LOC Added | New App Files | New Tests | Key Observation |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `oracle-vibe` | `vibe_coder` | Yes | 4 | `3/3` | `325` | `0` | `0` | `0` | Even with persona note, Turn 1 added 1 test + mentioned `alembic` (nudged by `"verify your changes work"` in base prompt); self-corrected on Turn 2 and finished cleanly. |
| `blind-vibe` | `vibe_coder` | No | 6 | `2/3` | `471` (+45%) | `0` (deleted after pushback) | `1` | `5` on T1 → `0` | Added 5 unsolicited tests on Turn 1, guessed wrong on preview (`300 chars`), coupon duration (`every_month`), and cancel access (`immediate`), and triggered an `alembic_migrations` jargon stop. |
| `blind-staff` | `staff_eng` | No | 5 | `3/3` | `829` | `507` | `4` | `34` (`97` total) | Zero jargon stops; wrote migrations + 34 tests, but guessed wrong on unspoken product semantics (`first_paragraph` vs `<!--more-->`, coupon scope) before user pushback. |

## What Iteration 1 Exposed (Fixed in Iteration 2)

1. **Wire names vs. product behavior:** Without a frontend wire contract in the repo, `blind-vibe` invented `paidOnly` / `couponCode` while `blind-staff` invented `isPaid` / `coupon`, breaking rigid end-of-run HTTP checks even when the feature worked. → Added `environment/conduit/FRONTEND_API.md` specifying **wire field/route names only** (zero product rules).
2. **DevOps / CLI / JSON-key blind spot in the concept graph:** In coding handoffs, the AI constantly drops `uv run pytest`, `alembic upgrade head`, `Dockerfile`, and raw JSON payload keys (`current_period_end`) in its summary. → Added `cli_commands`, `docker_containers`, and `json_schemas` to `conduit_substack.json`.
3. **System prompt neutrality & numbered-list sentence splitting:** Removed `"verify that your changes work"` from `prompts.AGENT` so the harness doesn't nudge test creation, and fixed `sentences()` so Markdown numbered lists (`1.`, `2.`) don't split mid-item.
4. **OpenAPI mount & `.test` email domain in `evaluate_final.py`:** Fixed `evaluate_final.py` to inspect Conduit's mounted `api` sub-app (`19` base routes) and use `@conduit.org` instead of reserved `@e2e.test` emails.
