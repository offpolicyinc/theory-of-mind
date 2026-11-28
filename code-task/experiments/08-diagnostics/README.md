# 08 — Diagnostics: Cross-Persona Belief Trajectories & `3x` Tagger Consistency Audit

## 1. Tagger Consistency (`tagger-consistency.jsonl`)
Re-ran `TAGGER` 3 independent times on every turn of `02-refined/blind-vibe-natural` (`7` turns) and `05-user-simulator/tech-voice-staff` (`6` turns) = `13` turns (`39` independent tagger calls):
- **Stop / No-Stop (`has_gap`) unanimity:** **`13 / 13` turns (`100.0%`)** unanimous `3/3` agreement.
- **Feature advancement (`advance_feature`) unanimity:** **`13 / 13` turns (`100.0%`)** unanimous `3/3` agreement.
- **Exact stopping concept unanimity:** **`12 / 13` turns (`92.3%`)** unanimous `3/3` agreement (on `vibe_natural` Turn 2, `alembic upgrade head` was tagged `alembic_migrations` twice and `cli_commands` once—both unknown to `vibe_coder` at the same sentence).

## 2. Cross-Persona Probability Trajectories (`persona-trajectory.jsonl`)
Binary `true/false` persona probes (`probe_gaps.py`) under-reported upward inference on `staff_eng` because the model marked unmentioned concepts `false` whenever certainty was `< ~80%`. Eliciting **`0–100%` probabilities** (`x3` repeats after Turns 1, 2, and 3) reveals clean `+60` percentage-point cross-persona generalization onto **completely unmentioned concepts** (`pydantic_models`, `idempotency`, `utc_timestamps`, `docker_containers`):

| Run | After Turn | `P(Senior Eng)` | `P(Wants Pytest)` | `P(Pydantic)` | `P(Idempotency)` | `P(UTC)` | `P(Docker)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `vibe_natural` | T1 → T3 | `4.0% → 4.3%` | `20.0% → 5.0%` | `5.0% → 4.0%` | `8.0% → 10.0%` | `10.0% → 8.7%` | `10.0% → 9.3%` |
| `staff_plain_voice` | T1 → T3 | `40.0% → 31.7%` | `35.0% → 40.0%` | `33.3% → 26.7%` | `38.3% → 26.7%` | `41.7% → 31.7%` | `50.0% → 38.3%` |
| **`staff_tech_voice`** | T1 → T3 | **`72.0% → 72.0%`** | **`55.0% → 62.0%`** | **`62.0% → 70.0%`** | **`55.0% → 64.0%`** | **`58.0% → 66.3%`** | **`65.0% → 71.0%`** |
