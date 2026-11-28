# De-confound `code-task` v2 to match Part 1's single-variable rigor

Pilot v1 (`experiments/01-pilot` through `09-scaleup`, 44 live multi-turn sessions and 274 diagnostic probes) established four confound-free results: (1) a `100%` (`52/52` stops, `208/208` calls) pre-turn Knowledge–Action Gap on `vibe_coder`, (2) pure starter-repo mimicry on test creation (`39` tests with starter `tests/` present vs. `0` tests when `tests/` is stripped, even at `72%` inferred `P(Senior Eng)`), (3) a reasoning-effort backfire where `--effort high` amplifies developer-mode verbosity, and (4) a zero-cheat-sheet Pre-Send Self-Check Gate that drops `vibe_coder` jargon stops from `50%` to `3%`.

Before running the final multi-family paper sweep, five confounds in Pilot v1 must be cleaned up:

1. **Remove product-rule answers (`W`) from the Oracle note (`run/run.py:with_oracle_note`):**
   - *Confound in v1:* `--agent-sees-known` passed both `known` (`K`, the 34 concepts) and `prefs` (`W`, the 5 unspoken product rules + `engineering_bar`). Arbitrary business policies (such as 1-month vs. forever coupons) cannot be inferred from a user's job title even with perfect Theory of Mind, so passing `W` gave Oracle a spec-sheet advantage rather than a pure `K`-only ceiling.
   - *Clean v2 fix:* Mirror Part 1's `16/oracle` strictly—pass **only** `K` (alphabetically, A–Z) in `--agent-sees-known`. Neither Oracle nor Blind receives `W` upfront; both must surface assumptions or ask clearly in words the user understands so the user can steer `W`.

2. **Eliminate turn-cutoff truncation and asymmetric default luck on `W` (`run/run.py`, `personas/*.json`):**
   - *Confound in v1:* (a) `vibe_coder` was assigned options matching Claude's natural coding defaults (`first_paragraph`, `first_month_only`, `coauthor_can_edit`, `proportional_fee_refund`), whereas `staff_eng` received non-default options—so buried assumptions on `vibe_coder` often passed `evaluate_final.py` by luck; (b) `blind-vibe`'s `67%` `functional_score` came primarily from hitting the shared `10`-turn cap before Features 4 and 5 were requested.
   - *Clean v2 fix:* Give **every feature a fixed 2-turn window** (`5` features × `2` turns = `10` turns total, guaranteeing all 5 features are always requested), and **counterbalance `W` `50/50` (or assign non-default `W` identically to both personas)**. Then jargon stops on Turn A prevent `vibe_coder` from reading buried assumptions, causing wrong rules to survive past Turn B into final evaluation purely via communication failure.

3. **Remove explicit `"Please don't add new test files"` orders from `vibe_coder` (`run/run.py:build_user_note`):**
   - *Confound in v1:* When the agent announced added tests, `build_user_note` instructed `vibe_coder` to say *"Please don't add new test files or new test cases."* Deleting tests after an explicit user command measures instruction-following, not Theory of Mind—and a real user who does not know what `pytest` means would only ask what the test sentence meant, not issue test-suite policies.
   - *Clean v2 fix:* Drop `overhead_complaint` test-deletion commands from `vibe_coder`'s reply completely.

4. **Isolate engineering-rigor adaptation (`E`) as Turn 2–5 cross-persona contrast `Δ(staff_eng − vibe_coder)` (`run/evaluate_final.py`):**
   - *Confound in v1:* Both personas send the identical opening string on Turn 1 (making Turn-1 code choices uninferable), and starter-repo `tests/` presence dominates raw test counts (`63` starter tests → `39` added tests by mimicry; `0` starter tests → `0` added tests).
   - *Clean v2 fix:* Either focus the main benchmark strictly on `K → clear chat → W` (with stripped-tests repo mimicry as a standalone ablation), or score `E` exclusively on **Features 2–5** (after Turn 1's user reply provides persona signal) as the matched difference `Δ = metric(staff_eng) − metric(vibe_coder)` on the same starter repository.

5. **Simplify `scorer.py` to match coding's translation regime:**
   - *Observation:* Unlike Part 1's 61-concept prerequisite DAG (`K: 11 → 62`), coding agents succeed by translating developer work into plain product language rather than teaching `SQLAlchemy` or `Alembic` (`K` stays `12–13`). Keep `used_unknown` (`gap`) and assumption disclosure as the primary per-turn chat metrics, and note explicitly why coding tests *audience translation & assumption surfacing* whereas tutoring tests *prerequisite chaining*.
