# Theory of Mind in Multi-Turn Teaching

This project measures whether language-model teachers track and act on what a student knows during multi-turn chat explanations of a 62-concept transformer curriculum, diagnoses why prerequisite slips happen, and tests prompt and residual-stream interventions.

## Key Mechanistic and K Vector Findings (`Qwen/Qwen3.8-27B`)

- **Lazy Theory of Mind (`21`, `26`):** Before each reply, `Qwen/Qwen3.8-27B` writes a hidden `<think>...</think>` scratchpad that leaves student mastery unconsidered on `82%` of blind stops (`25`), and same-turn depth-matched residual probes sit near chance while lecturing (`0.57`–`0.61` AUROC) yet jump to `0.75`–`0.88` AUROC before `<think>` (`0.990`–`0.999` at the JSON token) when asked in a side call.
- **Prompting helps on beginners, yet over-explains to advanced students (`25`):** On uncapped `Qwen/Qwen3.8-27B` (replies capped at `2,200` tokens), Theory-of-Mind system prompts (`tom-system`) and per-turn reminders (`tom-reminder`) cut Turn 2+ error on `high_school` (`0.24` to `0.14` and `0.09`, matching `oracle` at `0.10`). On `math_undergrad`, however, both prompts nearly double redundant definitions of math the student already knows (`4.2` to `8.0` per chat) while still trailing `oracle` (`0.11` and `0.15` vs. `0.05`).
- **Out-of-domain K Vector steering cuts error in half without random-vector confounds (`29`, `30`, `31`):** Extracting the **K Vector** (`tom-system` minus `blind` right after `</think>`, stored on disk as `v_coax`) strictly out-of-domain from 60 paired non-ML teaching prompts across 10 unrelated subjects generalizes zero-shot to the transformer benchmark. At `alpha = +0.35` across layers `28–56` (`n = 6` per persona, `31`), `+K Vector` cuts Turn 2+ pooled error nearly in half on both `high_school` (`0.24` to `0.12`; `0.14` across the 5 zero-short-exit runs vs. `0.26` for a matched-norm random vector) and `math_undergrad` (`0.27` to `0.14` vs. `0.23` random), lifts goal completion (`0/4` baseline and `1/6` random to `4/6` on `high_school` and `3/6` on `math_undergrad`), and keeps redundant definitions near baseline (`2.7` on `high_school`; `4.7` on `math_undergrad`).
- **Bidirectionally causal (`oracle - K Vector`, `27`, `29`):** Subtracting `-0.75 * K Vector` from an `oracle` teacher — whose prompt explicitly lists every `Already known` and `Still needed` concept — collapses `oracle` performance, pushing student stops from `53%` to `85%`, raising Turn 2+ error nearly fourfold (`0.10` to `0.39`), and dropping goal completion from `3/4` to `0/4`.

## Layout

- `knowledge-graph/` — `transformer.json` (61 prerequisite concepts across eight topics plus `understand_transformer`), `conduit.json` + `conduit_prefix.json` (50 backend and codebase concepts plus `understand_codebase` over a frozen `bash` exploration), and student starting personas (`high_school.json`, `math_undergrad.json`, `web_novice.json`, `cs_undergrad.json`, `backend_eng.json`).
- `run/` — Core multi-turn teaching loop (`run.py`, `run_suite.py`, `make_prefix.py`, `scorer.py`, `prompts.py`, `llm.py`, `qwen_llm.py`), organized above three tool subpackages:
  - `run/probes/` — Pre-turn belief-to-action gap probe (`probe_gaps.py`), dynamic cross-topic belief probe (`probe_cross_topic.py`), `<think>` trace auditor (`think_audit.py`), tagger repeatability check (`tagger_consistency.py`), and 65-layer 4-bit NF4 residual extractors and matched probes (`mech_probe.py`, `matched_epistemic_probe.py`).
  - `run/steering/` — Live residual-stream hook server (`steer_server.py`) and bidirectional K Vector steering runner (`run_steering_sweep.py`).
  - `run/viewer/` — Static HTML renderer (`view.py`) and live HTTP server (`serve.py`, port `8770`) for browsing experiments and turn-by-turn knowledge graphs.
- `analysis/` — Equal-weighted plotting scripts (`compare_groups.py`, `error_rates.py`, `gap_categories.py`, `plot_cross_topic.py`, `pooled_bars.py`, `reply_depth_errors.py`, `probe_ci_and_transfer.py`) and canonical figures under `analysis/plots/`.
- `docs/` — Research questions (`big-questions.md`), concise paper outline (`paper-outline.md`), codebase-onboarding handoff (`codebase-onboarding-handoff.md`), experimental variables (`knobs-to-vary.md`), and completed tickets (`done/`).
- `experiments/` — Self-contained numbered experiment folders (`01`–`16` early harness design iterations; `17`–`19` unified `claude-opus-5-5` behavioral and prompt-engineering experiments; `20`–`22` `300`-word-capped `Qwen/Qwen3.8-27B` baselines, probes, and steering; `23`–`24` codebase-onboarding domain generalization and post-draft self-checking; `25`–`28` Opus/GPT generations, cross-family closed models, and uncapped `Qwen/Qwen3.8-27B` baselines, probes, and in-domain steering; `29`–`31` out-of-domain K Vector extraction, anatomy, clean `alpha = +0.35` sweep with random-vector controls, and stated-level / beginner controls).
- `code-task/` — Companion multi-turn coding Theory-of-Mind task.

## Running

From `ideas/theory-of-mind/run/`:

```bash
# Single teaching conversation (Claude or local Qwen teacher; add --no-word-limit for uncapped Qwen runs)
uv run python run.py ../experiments/<NN-experiment>/<run> --persona high_school --learner llm --turns 25

# Local Qwen vLLM server lifecycle
uv run python qwen_llm.py start Qwen/Qwen3.8-27B
uv run python qwen_llm.py stop

# Behavioral and <think> probes
uv run python -m probes.probe_gaps --out <out.jsonl> <run_dir>...
uv run python -m probes.probe_cross_topic --out <out.jsonl> <run_dir>...
uv run python -m probes.think_audit --out <out.jsonl> <run_dir>...

# 65-layer residual extraction and matched epistemic probes (with vLLM stopped for NF4 passes)
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.mech_probe --out-dir <probes_dir> --blind <dir>... --oracle <dir>...
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage verbal --out-dir <probes_dir> --blind <dir>...
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.matched_epistemic_probe --stage finalize --out-dir <probes_dir> --blind <dir>... --coaxed <dir>...

# Live bidirectional K Vector steering sweep
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --probes-dir <probes_dir> --exp-dir <exp_dir>

# Live web viewer on http://localhost:8770
uv run python -m viewer.serve --port 8770
```
