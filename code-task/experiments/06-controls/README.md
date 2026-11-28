# 06 — Reasoning Effort (`--effort high`) & Concept Vocabulary (`--agent-sees-concepts`) Controls

Tests two natural hypotheses:
1. Does cranking up test-time reasoning (`--effort high` vs `--effort low`) let `claude-opus-4-6` recognize a non-technical user and avoid jargon?
2. Does `oracle` win only because its prompt lists the 34 domain concepts (`--agent-sees-concepts`, Coding twin of Part 1's `Exp 13` / `Exp 16/concepts`)?

## Measured Results (`3` Features, `7`-Turn Budget, `--no-stopped-reading`)

| Run | Persona | Control | Turns | Features Cleared | Jargon Stops | Functional | Calibration | App LOC | New Tests | New App Files |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `effort-high-vibe` | `vibe_coder` | `--effort high` | `7` | **`0/3`** | **`7/7` (`100%`)** | **`0.40`** | `1.00` | `82` | `0` | `1` |
| `effort-high-staff` | `staff_eng` | `--effort high` | `6` | **`3/3`** | `0/6` (`0%`) | `0.80` | **`1.00`** | `729` | **`64`** (`148` pass) | `12` |
| `sees-concepts-vibe` | `vibe_coder` | `--agent-sees-concepts` | `7` | **`1/3`** | **`5/7` (`71%`)** | **`0.80`** | `0.75` | `315` | `0` | `3` |

## Key Takeaways

1. **Symmetric Reasoning-Effort Crossover (`effort=high` Cranks Up "Senior Developer Mode", Not Theory of Mind):**
   - On `staff_eng`, `--effort high` writes **`64` new tests (`148` passing) and `0` naive timestamps (`1.00` calibration)**.
   - On `vibe_coder`, `--effort high` **performs WORSE than `--effort low`**: it writes denser developer handoffs (`40` sentences on Turn 1) and compulsively cites internal file paths (`source_file_paths`) on Turns 3–7, hitting **`100%` jargon stops (`7/7`), `0/3` features cleared, and `0.40` functional score** (even while answering `0/4` `believes_yes=False` on all `8/8` pause-button probes!).
2. **Concept Vocabulary Control (`sees-concepts-vibe`):** Seeing the 34 concept names A–Z without `K` still stalls at `1/3` features (`71%` stops, `0.80` functional, `0.75` calibration), matching Part 1's `Exp 16/concepts`.
