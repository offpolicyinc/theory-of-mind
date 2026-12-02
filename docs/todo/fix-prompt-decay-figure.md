# Separate Turn 1 from later turns in the prompt-decay figure (Experiment 26, site Fig. 15)

## Why

The figure says that a Theory-of-Mind system prompt (`tom-system`) halves prerequisite errors early in a reply and that the benefit is gone past 1,300 tokens. The figure pools Turn 1 with Turns 2+. Turn 1 error is 71% or higher at every depth for `tom-system`, and Turn 1 supplies 8% of the `tom-system` references in the first 400 tokens but 25% past 1,300 tokens. For `blind-hs`, the teacher with no such prompt, Turn 1 supplies 13% and 10%.

Prerequisite error rate by token depth after `</think>`, recomputed from `turns_meta.json`, `refs_meta.json`, `coaxed_turns_meta.json` and `coaxed_refs_meta.json` in Experiment 26 (measured, 4 `high_school` runs per condition):

| Turns | Condition | 0–400 | 400–800 | 800–1300 | 1300+ |
|---|---|---|---|---|---|
| All (as published) | `tom-system` | 14.3% | 20.7% | 27.7% | 32.0% |
| All (as published) | `blind-hs` | 26.9% | 35.9% | 39.8% | 33.4% |
| 2+ | `tom-system` | 9.1% | 11.4% | 14.9% | 18.0% |
| 2+ | `blind-hs` | 18.3% | 19.3% | 28.6% | 28.8% |

On Turns 2+, errors rise with depth in both conditions, and `tom-system` stays below `blind-hs` at every depth. So the published sentence that errors return to the unprompted baseline does not hold on Turns 2+.

The alignment panel needs the same split. After the first token, the two conditions' mean projections differ by at most 0.003 in every bin. The split needs the saved activations, which are not in git.

## What to do

1. Commit a script that computes both panels and the published correlations. No committed script does so today.
2. Plot Turn 1 and Turns 2+ separately, and plot the difference between `tom-system` and `blind-hs` at each depth with a confidence interval that resamples whole conversations.
3. Test whether that difference shrinks with depth. Only a shrinking difference shows that the prompt wears off.
4. Rewrite the decay claim in Experiment 26's README, the project README, `big-questions.md`, `paper-outline.md` and the site to match the result.

## Done when

The figure can be rebuilt from a committed script, and every decay claim matches the Turns 2+ result.
