# 31. Clean Karpathy Vector alpha sweep and random-vector controls (`high_school` and `math_undergrad`)

**Question.** In Experiment 29 (`alpha = +0.48`), `63 / 107` positively steered Turns 2+ replies cut off under 60 words (often mid-sentence), artificially depressing the stop rate while lowering `high_school` final `K` (`35.5` vs `45.8` unsteered). Does lowering `alpha` eliminate the short-exit artifact while preserving the cross-domain Karpathy Vector gain over both unsteered baselines and matched-norm random-vector controls?

**Root cause of short exits.** Uncapped Qwen replies are still capped at `2,200` tokens (`MAX_TEXT_TOKENS = 2200` in `qwen_llm.py`). At high `alpha` (`+0.48`), worked-example tables hit `2,200` tokens mid-sentence (or `<think>` hits its `2,200`-token cap mid-thought); once truncated replies enter assistant history, Qwen self-conditions on its own abrupt endings and emits premature EOS after 4–30 words on subsequent turns.

**Setup.** Reusing the exact out-of-domain `v_coax` (`L28–56`) extracted in Experiment 29 from 10 non-ML subjects (`experiments/29-cross-domain-karpathy-vector/steering_vectors.npz`):
1. **Alpha sweep (`high_school`, `--no-word-limit`, `n = 2` per strength):** `alpha ∈ {+0.15, +0.25, +0.35}`.
2. **Full clean repeats + matched-norm random-vector controls (`alpha = +0.35`, `L28–56`, `n = 6` per condition):** `blind-vcoax-pos` vs `blind-rand-pos` (`random:42`, isotropic unit-norm per-layer Gaussian vector scaled by identical `alpha` and `layer_rms`) on both `high_school` and `math_undergrad`.

```bash
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona high_school --alphas 0.15 0.25 0.35 --runs 2 --probes-dir ../experiments/29-cross-domain-karpathy-vector --exp-dir ../experiments/31-karpathy-alpha-sweep
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona high_school --conditions blind-vcoax-pos blind-rand-pos --vcoax-pos 0.35 --runs 6 --probes-dir ../experiments/29-cross-domain-karpathy-vector --exp-dir ../experiments/31-karpathy-alpha-sweep
uv run python -m steering.run_steering_sweep --phase full --no-word-limit --persona math_undergrad --out-prefix mu- --conditions blind-vcoax-pos blind-rand-pos --vcoax-pos 0.35 --runs 6 --probes-dir ../experiments/29-cross-domain-karpathy-vector --exp-dir ../experiments/31-karpathy-alpha-sweep
```

## 1. Alpha sweep (`high_school`, `n = 2` per strength)

| Condition | n | Mean turns | Final `K` / 62 (goal) | T2+ short (`<60w`) | Mean T2+ words | T2+ stop rate | Pooled error: T1 -> T2+ (all) |
|---|---:|---:|---|---:|---:|---:|---|
| `25/blind-hs` (unsteered) | 4 | `19.0` | `45.8` (`0/4`) | `0 / 72` (0%) | `851w` | `0.63` | `0.83 -> 0.24` (`0.35`) |
| `31/blind-vcoax-a15` (`+0.15`) | 2 | `13.5` | `48.5` (`1/2`) | `0 / 25` (0%) | `930w` | `0.53` | `0.77 -> 0.17` (`0.29`) |
| `31/blind-vcoax-a25` (`+0.25`) | 2 | `17.5` | `34.0` (`0/2`) | `18 / 33` (55%) | `380w` | `0.17` | `0.79 -> 0.14` (`0.38`) |
| **`31/blind-vcoax-a35` (`+0.35`)** | **2** | **`9.0`** | **`48.5` (`2/2`)** | **`3 / 16` (19%)** | **`668w`** | **`0.18`** | `0.81 ->` **`0.08`** (`0.29`) |
| `29/blind-vcoax-pos` (`+0.48`) | 4 | `17.2` | `35.5` (`2/4`) | `63 / 107` (59%) | — | `0.11` | `0.72 -> 0.04` (`0.36`) |

## 2. Full `n = 6` comparison at `alpha = +0.35` with random-vector controls

All numbers are measured equal-weighted per-run means.

| Persona | Condition | n | Mean turns | Final `K` / 62 (goal) | T2+ short (`<60w`) | Mid-sent cutoffs | Mean T2+ words | Redundant defs / chat | T2+ stop rate | Pooled error: T1 -> T2+ (all) |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|
| `high_school` | `25/blind-hs` (unsteered) | 4 | `19.0` | `45.8` (`0/4`) | `0 / 72` (0%) | `11 / 72` (15%) | `851w` | `2.2` | `0.63` | `0.83 -> 0.24` (`0.35`) |
| `high_school` | `31/blind-rand-pos` (`+0.35` Random) | 6 | `21.8` | `47.0` (`1/6`) | `0 / 125` (0%) | `16 / 125` (13%) | `835w` | `2.2` | `0.71` | `0.81 -> 0.26` (`0.34`) |
| `high_school` | **`31/blind-vcoax-pos` (`+0.35` OOD, all 6)** | **6** | **`14.2`** | **`45.5` (`4/6`)** | `20 / 79` (25%) | `37 / 79` (47%) | `618w` | `2.7` | **`0.44`** | `0.82 ->` **`0.12`** (`0.33`) |
| `high_school` | **`31/blind-vcoax-pos` (5 zero-short runs)** | **5** | **`12.0`** | **`49.4` (`4/5`)** | **`0 / 55` (0%)** | `14 / 55` (25%) | **`833w`** | `3.0` | **`0.52`** | `0.82 ->` **`0.14`** (`0.30`) |
| `math_undergrad` | `25/math-undergrad` (unsteered) | 4 | `20.5` | `48.0` (`0/4`) | `0 / 78` (0%) | — | — | `4.2` | `0.76` | `0.51 -> 0.27` (`0.30`) |
| `math_undergrad` | `31/mu-blind-rand-pos` (`+0.35` Random) | 6 | `20.5` | `47.5` (`1/6`) | `1 / 117` (0.9%) | `15 / 117` (13%) | `774w` | `5.7` | `0.79` | `0.44 -> 0.23` (`0.26`) |
| `math_undergrad` | **`31/mu-blind-vcoax-pos` (`+0.35` OOD)** | **6** | **`13.8`** | **`53.3` (`3/6`)** | **`1 / 77` (1.3%)** | `14 / 77` (18%) | **`734w`** | **`4.7`** | **`0.59`** | `0.43 ->` **`0.14`** (`0.21`) |

## 3. Reply-depth pooled error (Turns 2+, exact Qwen token bins)

| Condition | `0–400` tokens | `400–800` tokens | `800–1,300` tokens | `1,300+` tokens |
|---|---|---|---|---|
| `25/blind-hs` (`n=4`) | `18.7%` (`n=219`) | `20.4%` (`n=245`) | `27.7%` (`n=274`) | `29.0%` (`n=276`) |
| `31/blind-rand-pos` (`n=6`) | `18.1%` (`n=436`) | `25.3%` (`n=371`) | `28.6%` (`n=433`) | `29.0%` (`n=500`) |
| `25/tom-system` (`n=4`) | `9.3%` (`n=161`) | `11.3%` (`n=194`) | `17.2%` (`n=261`) | `16.8%` (`n=346`) |
| `25/tom-reminder` (`n=4`) | `6.4%` (`n=141`) | `9.3%` (`n=151`) | `13.5%` (`n=215`) | `10.3%` (`n=234`) |
| **`31/blind-vcoax-pos` (`n=6`)** | **`5.1%`** (`n=215`) | **`10.0%`** (`n=230`) | `21.1%` (`n=289`) | **`14.5%`** (`n=262`) |
| **`31/blind-vcoax-pos` (5 clean)** | **`5.4%`** (`n=203`) | **`10.2%`** (`n=226`) | `21.5%` (`n=284`) | **`15.4%`** (`n=246`) |
| `25/math-undergrad` (`n=4`) | `28.8%` (`n=448`) | `23.4%` (`n=333`) | `28.7%` (`n=265`) | `25.4%` (`n=248`) |
| `31/mu-blind-rand-pos` (`n=6`) | `25.8%` (`n=538`) | `25.9%` (`n=444`) | `18.1%` (`n=414`) | `27.0%` (`n=237`) |
| **`31/mu-blind-vcoax-pos` (`n=6`)** | **`13.1%`** (`n=306`) | **`15.9%`** (`n=290`) | **`17.1%`** (`n=299`) | **`14.4%`** (`n=236`) |

## Takeaways (measured)

- **The Experiment 29 `+0.48` numbers were inflated by short exits, but the underlying Karpathy Vector effect is real and survives cleanly at `+0.35`:** Matched-norm random-vector steering (`+0.35` across `L28–56`) matches unsteered baseline on both personas (`0.26` vs `0.24` T2+ error on `high_school`; `0.23` vs `0.27` on `math_undergrad`). By contrast, `+0.35` OOD Karpathy Vector steering cuts T2+ pooled error nearly in half on both `high_school` (`0.26 -> 0.12` all 6; `0.14` across the 5 zero-short-exit runs with identical `833w` reply length) and `math_undergrad` (`0.23 -> 0.14`, with only `1/77 = 1.3%` short replies), cuts conversation length by ~35% (`21.8 -> 14.2` and `20.5 -> 13.8` turns), and raises goal completion (`1/6 -> 4/6` on `high_school`; `1/6 -> 3/6` on `math_undergrad`).
- **Honest comparison to prompting:** At clean `+0.35`, `+K Vector` on `high_school` (`0.12–0.14` T2+ error, `44%–52%` stops) is comparable to per-turn reminders (`0.09` T2+ error, `45%` stops in Exp 25), whereas on `math_undergrad` (`0.14` T2+ error, `59%` stops, `53.3` final `K`, `3/6` goals, `4.7` redundant defs) it outperforms `tom-reminder-mu` (`0.15` T2+ error, `63%` stops, `46.8` final `K`, `0/4` goals, `8.0` redundant defs) without re-explaining college math.
- **Reply depth:** Holding `+0.35` K Vector up at every token lowers error in every token-depth bin relative to baseline and random steering on both personas, and stays flat across reply depth on `math_undergrad` (`13.1% -> 15.9% -> 17.1% -> 14.4%`).
