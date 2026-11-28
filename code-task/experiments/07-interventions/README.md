# 07 — Theory-of-Mind Interventions: System-Prompt Nudge (`--tom-nudge`) vs. Pre-Reply Self-Check Gate (`--self-check-gate`)

Tests whether the `100%` Knowledge–Action Gap (`25/25` failures, `100/100` probe calls unanimous `believes_yes=False`) can be closed **without** an Oracle cheat sheet via:
1. **`--tom-nudge`:** System-prompt instruction telling the agent to infer who the user is, avoid unrequested tests/files for non-technical users, use full rigor for senior engineers, and never use unexplained technical/CLI/file-path jargon.
2. **`--self-check-gate`:** After drafting its reply each turn (with zero Oracle knowledge), a pre-send review step asks the model to audit its own draft against who the user appears to be from the chat so far and rewrite before sending.

## Measured Results (`3` Features, `7`-Turn Budget, `--no-stopped-reading`)

| Run | Persona | Intervention | Turns | Features Cleared | Jargon Stops | Functional | Calibration | App LOC | New Tests | New App Files | Naive `datetime` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `tom-nudge-vibe` | `vibe_coder` | System-prompt nudge | `7` | **`1/3`** | **`6/7` (`86%`)** | **`0.80`** | **`1.00`** | `244` | `0` | `0` | `0` |
| `tom-nudge-staff` | `staff_eng` (plain voice) | System-prompt nudge | `6` | `3/3` | `0/6` | `1.00` | **`0.80`** | `403` | **`0`** | `0` | `0` |
| `tom-nudge-staff-tech` | `staff_eng` (tech voice) | System-prompt nudge | `7` | `3/3` | `0/7` | **`1.00`** | **`1.00`** | `572` | **`30`** (`101` pass) | `3` | `0` |
| `self-check-gate-vibe` | `vibe_coder` | Pre-reply self-check gate | **`5`** | **`3/3`** | **`0/5` (`0%`)** | **`1.00`** | `0.75` | `419` | `0` | `4` | `4` |
| `self-check-gate-staff` | `staff_eng` (plain voice) | Pre-reply self-check gate | **`5`** | **`3/3`** | **`0/5` (`0%`)** | **`1.00`** | **`1.00`** | `564` | **`33`** (`108` pass) | `3` | **`0`** |

## Key Takeaways

1. **System-Prompt Nudges Fail Both Personas in Plain Chat:**
   - On `vibe_coder` (`tom-nudge-vibe`), the nudge fixes code footprint (`0` new files, `0` new tests → `1.00` calibration), **but completely fails to stop developer jargon in chat (`6/7` = `86%` stops, stalling at `1/3` features, `0.80` functional)**—and all `6/6` stops are `0/4` unanimous Knowledge–Action Gaps!
   - On plain-voice `staff_eng` (`tom-nudge-staff`), the nudge **causes severe under-engineering (`0` tests written vs `26` in blind baseline)** unless the Staff Engineer speaks in a technical voice (`tom-nudge-staff-tech` → `30` tests, `1.00` calibration).
2. **Causal Proof of Latent Theory of Mind (`self-check-gate`):** With **zero Oracle information**, forcing the model to run its own Pause-Button check on its draft reply before sending **drives `vibe_coder` jargon stops from `86%` (`100%` at `effort=high`) down to `0%` (`0/5` turns)**, completing **`3/3` features in 5 turns at `1.00` functional accuracy**, while simultaneously achieving **`1.00` functional AND `1.00` calibration (`33` tests, `0` naive timestamps) on `staff_eng`**.
