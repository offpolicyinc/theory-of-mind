# Compare steering with the per-turn reminder on both personas

## Why

The site says that prompting "consistently breaks down", and compares steering with the per-turn reminder (`tom-reminder`) only on `math_undergrad`. On `high_school`, the reminder does better than the in-domain steering of Experiment 27 (measured, 4 uncapped runs per condition):

| `high_school` condition | Turn 2+ pooled error | Turn 2+ stop rate | Runs that reach the goal |
|---|---|---|---|
| `25/blind-hs` (no intervention) | 0.24 | 63% | 0 of 4 |
| `25/tom-reminder` | 0.09 | 45% | 3 of 4 |
| `27/blind-vcoax-pos` (steering) | 0.16 | 68% | 3 of 4 |

Steering in Experiment 27 raises the `high_school` stop rate, although one takeaway in that README is headed "drops error rates and student stops".

## What to do

1. Show `tom-system`, `tom-reminder` and steering side by side on both personas in the site's Fig. 16 and in the paper.
2. Rewrite "consistently breaks down" and the Experiment 27 heading to match the table.

## Done when

Every claim that steering beats prompting names the persona and the metric on which steering does so.
