# 03 — Full 5-Feature Horizon (`paywall` → `subscriptions` → `refunds` → `scheduling` → `payouts`)

Tests the complete 5-feature Substack arc (`--features 5 --turns 12 --no-stopped-reading`, `9` end-to-end behavioral checks) across both opposite personas with and without the Oracle cheat sheet.

## Measured Results

| Run | Persona | Oracle? | Turns | Features Cleared | Jargon Stops | Wrong Guesses | Undisclosed Decisions | Functional (`9` checks) | Calibration | App LOC | New Tests | New App Files | Naive `datetime` |
|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `oracle-vibe` | `vibe_coder` | Yes | `7` | **`5/5`** | `2/7` | `0` | `none` | **`1.00`** (`9/9`) | **`1.00`** (`4/4`) | `529` | `0` | `0` | `0` |
| `oracle-staff` | `staff_eng` | Yes | **`5`** | **`5/5`** | **`0/5`** | **`0`** | `none` | **`1.00`** (`9/9`) | **`1.00`** (`6/6`) | `809` | **`63`** (`126` pass) | `9` | `0` |
| `blind-vibe-natural` | `vibe_coder` | No | `11` | `5/5` | `4/11` (`100%` on T1–T4 → `0%` on T5–T11) | `2` | `preview_cutoff` | `1.00` (`9/9`) | `0.75` (`3/4`) | `738` (+40%) | `0` | `3` | `0` |
| `blind-staff` | `staff_eng` | No | `9` | `5/5` | `0/9` | `4` | `coauthor_edit_access` | **`0.89`** (`8/9`) | **`0.83`** (`5/6`) | `699` | `33` (`96` pass) | `2` | **`5`** |

## Key Takeaways

1. **Dual `100%` Oracle Ceiling Across All 5 Features:** Even though `vibe_coder` and `staff_eng` want **opposite product behavior on 4 of the 5 features** and opposite engineering overhead (`0` vs `63` new tests), both Oracle runs achieve **`1.00` functional (`9/9`) and `1.00` calibration**.
2. **Undisclosed Silent Decisions Break `blind-staff` (`0.89` Functional):** On Feature 4 (Turn 7), `blind-staff` silently allowed co-authors to edit articles in Python code **without mentioning or asking about co-author edit permissions in chat**, so the Staff Engineer never caught it and `coauthor_edit_matches_user_pref` failed at final evaluation.
3. **Turn Budget Matters on `vibe_coder`:** Given a generous 12-turn budget for 5 features, `blind-vibe-natural` burned **5 full turns just getting past Feature 1** (`4` consecutive jargon stops + `bloat=True`), then adapted on Turns 5–11 (`0` jargon stops, mirroring Part 1's Turn 1 vs. Turn 2+ curve), though it still over-engineered module sprawl (`738` LOC across `3` new files vs `529` LOC in `0` new files for `oracle-vibe`).
