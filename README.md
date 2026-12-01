# Theory of Mind in Multi-Turn Teaching

This project measures whether language-model teachers track and act on what a student knows during multi-turn chat explanations of a 62-concept transformer curriculum, diagnoses why prerequisite slips happen, and tests prompt and residual-stream interventions.

## Key Mechanistic and Tutor Vector (`v_tutor`) Findings (`Qwen/Qwen3.8-27B`)

- **Lazy Theory of Mind (`21`, `26`):** Before each reply, `Qwen/Qwen3.8-27B` writes a hidden `<think>...</think>` scratchpad that leaves student mastery unconsidered on `82%` of blind stops (`25`), and same-turn depth-matched residual probes sit near chance while lecturing (`0.57`–`0.61` AUROC) yet jump to `0.75`–`0.88` AUROC before `<think>` (`0.999` at the JSON token) when asked in a side call.
- **Prompted Tutor Vector (`v_tutor`) decays across long replies as errors double (`26`):** System prompting (`tom-system`) activates the **Tutor Vector** (`v_tutor`, the normalized residual difference `tom-system` minus `blind` right after `</think>`, stored on disk as `v_coax`) and halves prerequisite errors in the opening `400` tokens (`14.3%` versus `26.9%` in `blind`). Across longer uncapped explanations, `v_tutor` alignment decays back to `blind` (`Spearman r = -0.073`, `p = 0.011`) and prerequisite errors double right back to `blind` (`32.0%` past `1,300` tokens; span-level correlation `p = 0.001`).
- **Continuous `+v_tutor` steering drops error rates and student stops (`27`):** Holding `+0.48 * v_tutor` up across layers `28–56` at every generated token cuts Turn 2+ prerequisite error rates on both personas (`0.24` to `0.16` on `high_school`; `0.27` to `0.18` on `math_undergrad`), lifts `high_school` goal completion from `0/4` to `3/4` in `10.5` mean turns (versus `19.0` in `blind`), and drops `math_undergrad` stops from `77%` to `57%` (`52%` on Turns 2+, approaching `oracle` at `52%` / `44%`).
- **No spike in redundant definitions or `<think>` false beliefs (`25`, `27`):** A redundant definition (`explained_already_known`) re-explains a concept the student already knows, and a `<think>` false belief (`explicit_false_belief`) occurs when `Qwen/Qwen3.8-27B` explicitly tells itself inside `<think>` that the student already understands a missing concept and skips defining that concept. On `math_undergrad`, per-turn `tom-reminder` fails (`0/4` goal, `67%` stops) while nearly doubling redundant basic-math definitions (`4.2` to `8.0` per chat) and pushing `<think>` false beliefs up to `43.8%`; `+v_tutor` keeps redundant definitions flat (`2.8` vs `2.2` on `high_school`; `5.5` vs `4.2` on `math_undergrad`) and cuts `<think>` false beliefs nearly fourfold (`11.4%`).
- **Bidirectionally causal (`oracle - v_tutor`, `27`):** Subtracting `-0.75 * v_tutor` from an `oracle` teacher—whose prompt explicitly lists every `Already known` and `Still needed` concept—collapses `oracle` performance, pushing student stops from `57%` to `82%`, raising Turn 2+ error nearly fivefold (`0.10` to `0.47`), and dropping goal completion from `3/4` to `0/4`.

## Layout

- `knowledge-graph/` — `transformer.json` (61 prerequisite concepts across eight topics plus `understand_transformer`), `conduit.json` + `conduit_prefix.json` (50 backend and codebase concepts plus `understand_codebase` over a frozen `bash` exploration), and student starting personas (`high_school.json`, `math_undergrad.json`, `web_novice.json`, `cs_undergrad.json`, `backend_eng.json`).
- `run/` — Core multi-turn teaching loop (`run.py`, `run_suite.py`, `make_prefix.py`, `scorer.py`, `prompts.py`, `llm.py`, `qwen_llm.py`), organized above three tool subpackages:
  - `run/probes/` — Pre-turn belief-to-action gap probe (`probe_gaps.py`), dynamic cross-topic belief probe (`probe_cross_topic.py`), `<think>` trace auditor (`think_audit.py`), tagger repeatability check (`tagger_consistency.py`), and 65-layer 4-bit NF4 residual extractors and matched probes (`mech_probe.py`, `matched_epistemic_probe.py`).
  - `run/steering/` — Live residual-stream hook server (`steer_server.py`) and bidirectional Tutor Vector steering runner (`run_steering_sweep.py`).
  - `run/viewer/` — Static HTML renderer (`view.py`) and live HTTP server (`serve.py`, port `8770`) for browsing experiments and turn-by-turn knowledge graphs.
- `analysis/` — Equal-weighted plotting scripts (`compare_groups.py`, `error_rates.py`, `gap_categories.py`, `plot_cross_topic.py`, `pooled_bars.py`) and canonical figures under `analysis/plots/`.
- `docs/` — Research questions (`big-questions.md`), concise paper outline (`paper-outline.md`), codebase-onboarding handoff (`codebase-onboarding-handoff.md`), experimental variables (`knobs-to-vary.md`), and completed tickets (`done/`).
- `experiments/` — Self-contained numbered experiment folders (`01`–`16` early harness design iterations; `17`–`19` unified `claude-opus-5-5` behavioral and prompt-engineering experiments; `20`–`22` `300`-word-capped `Qwen/Qwen3.8-27B` baselines, probes, and steering; `23`–`24` codebase-onboarding domain generalization and post-draft self-checking; `25`–`27` Opus generations, cross-family closed models, and uncapped `Qwen/Qwen3.8-27B` baselines, 65-layer matched probes, within-reply Tutor Vector decay, and bidirectional Tutor Vector steering).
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

# Live bidirectional Tutor Vector steering sweep
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --probes-dir <probes_dir> --exp-dir <exp_dir>

# Live web viewer on http://localhost:8770
uv run python -m viewer.serve --port 8770
```
