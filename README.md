# Theory of Mind in Multi-Turn Teaching

This project measures whether language-model teachers track and act on what a student knows during multi-turn chat explanations of a 62-concept transformer curriculum, diagnoses why prerequisite slips happen, and tests prompt and residual-stream interventions.

## Layout

- `knowledge-graph/` — `transformer.json` (61 prerequisite concepts across eight topics plus `understand_transformer`), `conduit.json` + `conduit_prefix.json` (50 backend and codebase concepts plus `understand_codebase` over a frozen `bash` exploration), and student starting personas (`high_school.json`, `math_undergrad.json`, `web_novice.json`, `cs_undergrad.json`, `backend_eng.json`).
- `run/` — Core multi-turn teaching loop (`run.py`, `run_suite.py`, `make_prefix.py`, `scorer.py`, `prompts.py`, `llm.py`, `qwen_llm.py`), organized above three tool subpackages:
  - `run/probes/` — Pre-turn belief-to-action gap probe (`probe_gaps.py`), dynamic cross-topic belief probe (`probe_cross_topic.py`), `<think>` trace auditor (`think_audit.py`), tagger repeatability check (`tagger_consistency.py`), and 65-layer 4-bit NF4 residual extractors and matched probes (`mech_probe.py`, `matched_epistemic_probe.py`).
  - `run/steering/` — Live residual-stream hook server (`steer_server.py`) and bidirectional crossover / `v_coax` sweep runner (`run_steering_sweep.py`).
  - `run/viewer/` — Static HTML renderer (`view.py`) and live HTTP server (`serve.py`, port `8770`) for browsing experiments and turn-by-turn knowledge graphs.
- `analysis/` — Equal-weighted plotting scripts (`compare_groups.py`, `error_rates.py`, `gap_categories.py`, `plot_cross_topic.py`, `pooled_bars.py`) and canonical figures under `analysis/plots/`.
- `docs/` — Research questions (`big-questions.md`), concise paper outline (`paper-outline.md`), codebase-onboarding handoff (`codebase-onboarding-handoff.md`), experimental variables (`knobs-to-vary.md`), and completed tickets (`done/`).
- `experiments/` — Self-contained numbered experiment folders (`01`–`16` early harness design iterations; `17`–`19` unified `claude-opus-5-5` behavioral and prompt-engineering experiments; `20`–`22` unified `Qwen/Qwen3.8-27B` baselines, 65-layer epistemic probes, and causal activation steering; `23`–`24` codebase-onboarding domain generalization and post-draft self-checking).
- `code-task/` — Companion multi-turn coding Theory-of-Mind task.

## Running

From `ideas/theory-of-mind/run/`:

```bash
# Single teaching conversation (Claude or local Qwen teacher)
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

# Live residual-stream steering sweep
uv run python -m steering.run_steering_sweep --phase full --probes-dir <probes_dir> --exp-dir <exp_dir>

# Live web viewer on http://localhost:8770
uv run python -m viewer.serve --port 8770
```
