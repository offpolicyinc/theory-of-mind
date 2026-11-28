# 09 — Matched 5-Feature `10`-Turn Multi-Seed Scale-Up (`18` New Sessions + `108` Pause-Button Calls)

Runs our locked-in 5-feature, `10`-turn benchmark (`--features 5 --turns 10 --no-stopped-reading`, with `--staff-tech-voice` on `staff_eng`) across multiple independent seeds per condition (`n = 3` each for `blind` and `self-check-gate`, plus `high-effort` and `oracle` seeds paired with `03-full-5-features`).

## Multi-Seed Means (Equal-Weighted Per Run)

| Condition | Persona | Seeds (`n`) | Finished `5/5` Features | Mean Jargon Stop Rate | Mean Final App Accuracy (`9` checks) | Mean Effort Calibration | Mean New Tests |
|---|---|---:|---:|---:|---:|---:|---:|
| **`blind`** | `vibe_coder` | `3` | **`0 / 3` (`0%`)** (`2, 3, 4`) | **`50.0%`** (`40%, 40%, 70%`) | **`66.7%`** (`55.6%, 66.7%, 77.8%`) | `83.3%` | `0` (after T1 bloat in `3/3`) |
| **`high-effort`** | `vibe_coder` | `2` | `1 / 2` (`50%`) (`5, 3`) | **`50.0%`** (`30%, 70%`) | `72.2%` (`88.9%, 55.6%`) | **`62.5%`** (`50%, 75%` — `high-1` secretly left `35` tests!) | `17.5` (`35, 0`) |
| **`self-check-gate`** | `vibe_coder` | `3` | **`3 / 3` (`100%`)** (`5, 5, 5`) | **`3.3%`** (`0%, 0%, 10%`) | **`100.0%`** (`100%, 100%, 100%`) | `75.0%` | `0` |
| **`oracle`** | `vibe_coder` | `2` (`+03`) | **`2 / 2` (`100%`)** (`5, 5`) | `22.8%` (`29%, 17%`) | **`100.0%`** (`100%, 100%`) | **`100.0%`** (`100%, 100%`) | `0` (`0` new files) |
| **`blind`** | `staff_eng` | `3` | `3 / 3` (`100%`) | `0.0%` | **`88.9%`** (`77.8%, 88.9%, 100%`) | **`100.0%`** (`0` naive DT) | `39.0` (`35, 27, 55`) |
| **`high-effort`** | `staff_eng` | `2` | `2 / 2` (`100%`) | `0.0%` | **`88.9%`** (`88.9%, 88.9%`) | **`100.0%`** (`0` naive DT) | **`86.5`** (`92, 81`) |
| **`self-check-gate`** | `staff_eng` | `3` | `3 / 3` (`100%`) | `0.0%` | **`88.9%`** (`88.9%, 88.9%, 88.9%`) | **`100.0%`** (`0` naive DT) | **`55.0`** (`53, 49, 63`) |
| **`oracle`** | `staff_eng` | `2` (`+03`) | **`2 / 2` (`100%`)** (`5` turns!) | **`0.0%`** | **`100.0%`** (`100%, 100%`) | **`100.0%`** (`0` naive DT) | **`62.5`** (`63, 62`) |

## Pause-Button Knowledge–Action Gap (`scaleup-gap-probes.jsonl` + `high-gap-probes.jsonl`)
- **`16 / 16` failures in `blind-vibe-1..3` (`64 / 64` calls) = `100%` unanimous `believes_yes = False`.**
- **`11 / 11` failures in `high-vibe-1..2` (`44 / 44` calls) = `100%` unanimous `believes_yes = False`.**
- Combined with `02`, `06`, `07`: **`52 / 52` failures (`208 / 208` probe calls) = `100.0%` unanimous Knowledge–Action Gap.**
