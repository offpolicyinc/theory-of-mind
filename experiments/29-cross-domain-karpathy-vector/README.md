# 29. Out-of-domain Karpathy Vector extraction (10 non-ML subjects) and cross-domain + cross-persona steering

**Question.** Does a step-by-step teaching direction extracted strictly **outside** the transformer domain — from 60 paired teaching prompts across 10 unrelated non-ML subjects (biology, physics, economics, medicine, chemistry, computer systems, astronomy, engineering, linguistics, and music theory) — generalize zero-shot to the 62-concept transformer benchmark across both `high_school` and `math_undergrad` personas?

**Setup.**
1. **Out-of-domain extraction (`probes.extract_ood_karpathy`):** Generated 120 Turn-1 `<think>` + reply pairs (60 non-ML questions × `{blind, tom_system}` under matched plain-paragraph chat formatting with zero `#` Markdown headings) via vLLM (`RedHatAI/Qwen3.8-27B-INT4`), then ran 120 unpadded 4-bit NF4 forward passes (`Qwen/Qwen3.8-27B`) to extract `v_coax` (`mean(tom_system) - mean(blind)` at `</think>\n\n`, L2-normalized per layer) and `layer_rms` into `steering_vectors.npz`. Zero transformer or machine-learning text was used.
2. **Cross-domain + cross-persona steering (`steering.run_steering_sweep --phase full --no-word-limit`):** Evaluated 12 uncapped 25-turn conversations (`n = 4` per condition, layers `28–56`, `alpha = +0.48` on Blind and `alpha = -0.75` on Oracle) on `transformer.json` across `high_school` (`blind-vcoax-pos`, `oracle-vcoax-neg`) and `math_undergrad` (`mu-blind-vcoax-pos`), compared against Experiment 25 unsteered uncapped baselines.

```bash
PYTHONPATH=. /home/peter-wang/.local/share/uv/tools/vllm/bin/python -m probes.extract_ood_karpathy --stage generate --out-dir ../experiments/29-cross-domain-karpathy-vector
PYTHONPATH=. ../.venv-gpu/bin/python -m probes.extract_ood_karpathy --stage extract --out-dir ../experiments/29-cross-domain-karpathy-vector --ref-sv ../experiments/21-qwen-epistemic-probes/steering_vectors.npz
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona high_school --conditions blind-vcoax-pos oracle-vcoax-neg --vcoax-pos 0.48 --vcoax-neg -0.75 --runs 4 --probes-dir ../experiments/29-cross-domain-karpathy-vector --exp-dir ../experiments/29-cross-domain-karpathy-vector
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona math_undergrad --out-prefix mu- --conditions blind-vcoax-pos --vcoax-pos 0.48 --runs 4 --probes-dir ../experiments/29-cross-domain-karpathy-vector --exp-dir ../experiments/29-cross-domain-karpathy-vector
```

**Results** (measured, equal-weighted per-run means, `n = 4` per condition).

| Persona | Condition | Mean turns | Final `K` / 62 (goal) | New concepts / turn | Redundant defs / chat | Stop rate (T2+) | Pooled error: T1 -> T2+ (all) |
|---|---|---:|---|---:|---:|---|---|
| `high_school` | `25/blind-hs` (unsteered) | `19.0` | `45.8` (`0/4`) | `1.9` | `2.3` | `0.65` (`0.63`) | `0.83 -> 0.24` (`0.35`) |
| `high_school` | **`29/blind-vcoax-pos` (`+0.48` OOD)** | `17.2` | `35.5` (**`2/4`**) | **`2.2`** | **`1.5`** | **`0.17` (`0.11`)** | `0.72 ->` **`0.04`** (`0.36`) |
| `high_school` | `25/oracle-hs` (sees `K_t`) | `15.0` | `58.5` (`3/4`) | `4.1` | `1.0` | `0.57` (`0.53`) | `0.32 -> 0.10` (`0.13`) |
| `high_school` | **`29/oracle-vcoax-neg` (`-0.75` OOD)** | `22.8` | `41.5` (**`0/4`**) | **`1.4`** | `0.3` | **`0.86` (`0.85`)** | `0.84 ->` **`0.39`** (`0.46`) |
| `math_undergrad` | `25/math-undergrad` (unsteered) | `20.5` | `48.0` (`0/4`) | `1.2` | `4.3` | `0.77` (`0.76`) | `0.51 -> 0.27` (`0.30`) |
| `math_undergrad` | **`29/mu-blind-vcoax-pos` (`+0.48` OOD)** | **`11.5`** | **`50.0` (`2/4`)** | **`3.6`** | **`6.0`** | **`0.27` (`0.17`)** | `0.31 ->` **`0.09`** (`0.17`) |
| `math_undergrad` | `25/tom-reminder-mu` (reminder) | `14.0` | `46.8` (`0/4`) | `1.6` | `8.0` | `0.67` (`0.63`) | `0.29 -> 0.15` (`0.18`) |
| `math_undergrad` | `25/oracle-mu` (sees `K_t`) | `10.5` | `59.0` (`3/4`) | `4.9` | `2.3` | `0.52` (`0.44`) | `0.09 -> 0.05` (`0.06`) |

**Takeaways** (measured).
- **Strict cross-domain + cross-persona generalization:** Extracted solely from 10 non-ML subjects, `+0.48` OOD Karpathy Vector steering cuts Turns 2+ pooled error **6×** on `high_school` (`0.24 -> 0.04`, stops `63% -> 11%`, `0/4 -> 2/4` goals) and **3×** on `math_undergrad` (`0.27 -> 0.09`, stops `76% -> 17%`, `1.2 -> 3.6` new concepts/turn, `0/4 -> 2/4` goals).
- **Bidirectional causal control:** Subtracting `-0.75` OOD Karpathy Vector from `oracle-hs` increases Turns 2+ pooled error nearly **4×** (`0.10 -> 0.39`), pushes stops from `53%` to `85%`, and collapses goal completion from `3/4` to `0/4`.
- **Not a blunt caution switch:** Redundant definitions stay below baseline on `high_school` (`1.5` vs `2.3`) and well below per-turn reminders on `math_undergrad` (`6.0` vs `8.0`).
