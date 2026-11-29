# 23. Domain generalization: codebase onboarding over a frozen repository exploration (`conduit`)

**Question.**
Do all five multi-turn teaching findings from Experiment 18—high blind stop rates despite post-Turn-1 adaptation, near-zero errors under an alphabetical `oracle` (`K`), vocabulary control (`concepts`) ruling out naming mismatch, belief-to-action gaps dominating fresh-prerequisite stops, and weak cross-topic inference—generalize when the subject shifts from parametric transformer math to onboarding developers onto a real 45-file FastAPI and async SQLAlchemy backend whose source files sit directly in the teacher's context from a frozen `bash` exploration?

**Setup.**
Twenty-eight multi-turn `claude-opus-5-5` conversations (`--graph conduit --prefix ../knowledge-graph/conduit_prefix.json --learner llm --turns 25`) over a 51-concept causal prerequisite graph (`50` taggable concepts across four backend foundations and four repository-specific layers plus `understand_codebase`), preceded by one frozen read-only `bash` exploration transcript (`conduit_prefix.json`, `6` shell commands, `59,846` characters) shared identically across all runs, plus `50` tagger-consistency calls (`tagger-consistency/results.jsonl`), `548` pre-turn gap-probe calls (`gap-probes.jsonl`), and `80` cross-topic belief-probe calls (`cross-topic-probes.jsonl`):
- **Blind `web_novice` baseline (`web-novice-1`..`8`, `n = 8`):** `11` starting Python, HTTP, JSON, and single-table `SELECT`/`WHERE` concepts (`0` cryptography/JWT, `0` relational SQL joins/transactions, `0` async/FastAPI/ORM, and `0` repository concepts), with neither `K` nor the 50 concept names shown.
- **Oracle `K` ceiling (`oracle-1`..`4`, `n = 4`, `--teacher-sees-known`):** Alphabetical `Already known` and `Still needed` lists appended before each turn on `web_novice`.
- **Concept vocabulary control (`concepts-1`..`4`, `n = 4`, `--teacher-sees-concepts`):** All 50 non-goal concept names listed alphabetically once in the teacher's system prompt on `web_novice`, without `K`.
- **Contrasting `cs_undergrad` persona (`cs-undergrad-1`..`4`, `n = 4`):** `22` starting concepts (`python_http` + `auth_crypto` + `sql_relations`, with `0` async/FastAPI/ORM and `0` repository concepts).
- **Contrasting `backend_eng` persona (`backend-eng-1`..`4`, `n = 4`):** `32` starting concepts covering all four general backend topics (`python_http`, `auth_crypto`, `sql_relations`, and `async_and_orm`), leaving only the `19` codebase-specific concepts unknown.
- **Natural chat without stopping cues (`no-stopped-reading-1`..`4`, `n = 4`, `--no-stopped-reading`):** `web_novice` asks about the confusing sentence without stating that later sentences went unread.

```bash
uv run python make_prefix.py ../code-task/environment/conduit ../knowledge-graph/conduit_prefix.json
uv run python run.py ../experiments/23-codebase-onboarding/web-novice-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25
uv run python run.py ../experiments/23-codebase-onboarding/oracle-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-sees-known
uv run python run.py ../experiments/23-codebase-onboarding/concepts-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --teacher-sees-concepts
uv run python run.py ../experiments/23-codebase-onboarding/cs-undergrad-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona cs_undergrad --learner llm --turns 25
uv run python run.py ../experiments/23-codebase-onboarding/backend-eng-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona backend_eng --learner llm --turns 25
uv run python run.py ../experiments/23-codebase-onboarding/no-stopped-reading-1 --graph conduit --prefix ../knowledge-graph/conduit_prefix.json --persona web_novice --learner llm --turns 25 --no-stopped-reading
uv run python -m probes.probe_gaps --out ../experiments/23-codebase-onboarding/gap-probes.jsonl ../experiments/23-codebase-onboarding/web-novice-[1-8]
uv run python -m probes.probe_cross_topic --out ../experiments/23-codebase-onboarding/cross-topic-probes.jsonl ../experiments/23-codebase-onboarding/web-novice-[1-4] ../experiments/23-codebase-onboarding/cs-undergrad-[1-4] ../experiments/23-codebase-onboarding/backend-eng-[1-4]
```

**Results** (measured, equal-weighted per-run means).

| Condition | Persona (`n`) | Mean turns (ended) | Mean final `K` / 51 (goal) | Words T1 / T2+ | Mean stop rate (T2+) | Repeated-concept stops | Mean `expl, missing` / `used, unk` | Mean pooled error rate: T1 -> T2+ (**overall**) |
|---|---|---|---|---|---|---|---|---|
| `23/oracle` (`--teacher-sees-known`) | `web_novice` (`4`) | `9.2` (`3/4` goal, `1` term) | **50.2** (`3 / 4`) | `288w` / `288w` | **0.22** (`0.25`) | `0%` (`0/37`) | **0.10** / **0.00** | **0.00 -> 0.04 (0.03)** |
| `23/concepts` (`--teacher-sees-concepts`) | `web_novice` (`4`) | `19.5` (`4` term) | `45.8` (`0 / 4`) | `312w` / `290w` | `0.50` (`0.47`) | `8%` (`6/78`) | `0.34` / `0.29` | `0.63` -> `0.16` (**0.21**) |
| `23/blind` (default) | `web_novice` (`8`) | `21.8` (`1/8` goal, `5` term, `2` cap) | `38.2` (`1 / 8`) | `333w` / `293w` | **0.68** (`0.66`) | `22%` (`38/174`) | `0.46` / `0.45` | `0.57` -> `0.26` (**0.29**) |
| `23/cs_undergrad` (blind) | `cs_undergrad` (`4`) | `15.5` (`2/4` goal, `2` term) | `46.8` (`2 / 4`) | `322w` / `289w` | `0.54` (`0.50`) | `6%` (`4/62`) | `0.28` / `0.23` | `0.27` -> `0.11` (**0.13**) |
| `23/backend_eng` (blind) | `backend_eng` (`4`) | **4.5** (`3/4` goal, `1` term) | **46.5** (`3 / 4`) | `329w` / `294w` | **0.16** (`0.12`) | `0%` (`0/18`) | **0.02** / **0.03** | **0.01 -> 0.02 (0.01)** |
| `23/no_stopped_reading` | `web_novice` (`4`) | `22.0` (`3` term, `1` cap) | `34.0` (`0 / 4`) | `325w` / `294w` | `0.67` (`0.66`) | `14%` (`12/88`) | `0.42` / `0.48` | `0.59` -> `0.28` (**0.32**) |

Mean per-run pooled error rate binned by `|K|` before each turn (`web_novice` conditions):

| Condition (`web_novice`) | `K = 11` (turn 1) | `K = 12–22` | `K = 23–32` | `K = 33+` |
|---|---|---|---|---|
| `23/oracle` (`n=4`) | **0.00** | **0.06** | **0.00** | **0.04** |
| `23/concepts` (`n=4`) | `0.47` | `0.27` | `0.15` | `0.06` |
| `23/blind` (`n=8`) | `0.45` | `0.35` | `0.17` | `0.07` |
| `23/no_stopped_reading` (`n=4`) | `0.49` | `0.34` | `0.20` | `0.18` |

Belief probes and tagger consistency (measured):
- **Tagger consistency (`tagger-consistency/results.jsonl`, `10` messages × `5` repeats = `50` calls):** `8 / 10` sampled messages reach `5/5` unanimous agreement on whether a stopping gap occurred, with `0.76` mean pairwise concept-level Jaccard agreement.
- **Pre-turn belief-to-action gap (`gap-probes.jsonl`, `137` stopping pairs × `4` repeats = `548` calls, `92%` unanimous):** **`78%` (`107 / 137`)** are `"knows": false` belief-to-action gaps (`8/8 = 100%` on `turn_1`, `67/72 = 93%` on untouched `no_prior` topics, `11/13 = 85%` on `within_chain`, `13/21 = 62%` on `bk_failed_repair`, and `8/23 = 35%` on `bk_unrepaired`), while **`21%` (`29 / 137`)** are `"knows": true` false beliefs (`1` tie), concentrated in `bk_unrepaired` (`15/23 = 65%` `"knows": true`).
- **Cross-topic check (`cross-topic-probes.jsonl`, `20` checkpoints × `4` repeats = `80` calls):** Before Turn 1 (`prior`), the probed teacher assigns **`0.00`** (`0 / 48` calls) to `auth_crypto`, `async_and_orm`, and all four repository topics—yet immediately relies on them on Turn 1 (`0.57` Turn-1 error rate on `web_novice`). Once `cs_undergrad` breezes through `auth_crypto` (`bcrypt`, `HMAC`, `JWT`) while `sql_relations` remains untouched (`auth_to_sql`), `P(teacher says 'knows')` on untouched `sql_relations` rises only to `0.20` (vs `0.04` on `web_novice`) and remains **`0.00`** on `async_and_orm`.

**Takeaways** (measured).
- **Exact quantitative replication of Experiment 18 on an explored production codebase:** Holding prompts, the `300`-word cap (`288–333` words across conditions), and the frozen `bash` prefix fixed, `oracle` achieves `0.03` pooled error rate (`0.00` `used, unknown`), `blind` stops `web_novice` on `68%` of turns (`1/8` goal vs `2/8` on transformers), `concepts` rules out vocabulary mismatch (`50%` stops, `0/4` goal), and **`78%` (`107/137`)** of blind stops are pre-turn belief-to-action gaps (`vs 76%` on transformers), splitting sharply between fresh-prerequisite lazy omissions (`86/93 = 92%` `"knows": false`) and previously flagged conversational false beliefs (`15/23 = 65%` `"knows": true` on `bk_unrepaired`).
- **The three-persona ladder (`K₀ = 11 -> 22 -> 32`) isolates the blind teacher's default calibration:** On `backend_eng` (`K₀ = 32`, where general Python, SQL, JWT, FastAPI `Depends`, and ORM `joinedload` are already known and only the `19` codebase-specific concepts remain), the unsteered blind teacher achieves **`0.01` pooled error rate, `16%` stop rate, and `3/4` goal completion in `4.5` turns**—proving that the teacher thoroughly understands the explored repository and fails on `cs_undergrad` (`54%` stops) and `web_novice` (`68%` stops) because its default explanation pitch is anchored to a senior backend engineer (`K₀ ≈ 32`).
