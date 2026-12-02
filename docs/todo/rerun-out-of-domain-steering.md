# Rerun the out-of-domain steering of Experiment 29 with a strength sweep and control vectors

## Why

Experiment 29 adds a teaching direction, extracted from 60 question pairs on 10 non-ML subjects, to every token that `Qwen/Qwen3.8-27B` writes. The steered teacher often stops mid-sentence, and those fragments distort the headline numbers.

- **Replies collapse (measured).** After Turn 1, 63 of 107 positively steered replies are under 60 words (38 of 65 on `high_school`, 25 of 42 on `math_undergrad`). The matching unsteered runs of Experiment 25 have 0 of 150. Three of the eight positively steered runs (`blind-vcoax-pos-1`, `blind-vcoax-pos-3` and `mu-blind-vcoax-pos-4`) spend 18 or 19 turns on replies such as "Third", "Before" and "Testing".
- **Collapse lowers the stop rate (measured).** A reply with almost no content cannot lose the student. Pooled over all Turn 2+ replies, the `high_school` stop rate is 6%, and it is 15% without replies under 60 words. The `math_undergrad` stop rate is 12%, and it is 29% without replies under 60 words.
- **The error drop survives removing short replies (measured).** Turn 2+ pooled error is 0.06 on `high_school` (0.24 unsteered) and 0.09 on `math_undergrad` (0.27 unsteered) over replies of 60 words or more. That comparison keeps only the replies that did not collapse.
- **The `high_school` student learns less (measured).** The mean final number of known concepts is 35.5 with steering and 45.8 without.
- **No control vector exists.** A random direction of the same size has not been tested, so general damage to the model is not ruled out as the reason that subtracting the direction breaks the Oracle teacher.

The cause of the collapse is not known. A steering strength too high for this vector is one candidate. Cut-off replies in the chat history that the model then imitates are another.

## What to do

1. Sweep the steering strength `alpha` below and up to `+0.48` on short chats, and record reply length, cut-offs and error at each strength.
2. Choose the strength by a rule fixed before the full runs, such as the largest strength with no more short replies than the unsteered teacher.
3. Add control conditions to `run/steering/run_steering_sweep.py`: several random unit vectors with the same per-layer size, added to the blind teacher and subtracted from the Oracle teacher.
4. Run more than 4 conversations per condition, and report each run as well as the mean.
5. Report reply length, the share of replies under 60 words, the share of replies that end mid-sentence and the number of concepts learned beside every error rate and stop rate.

## Done when

The steered teacher and the control vectors are compared at a strength where replies do not collapse, and Experiment 29's README, `paper-outline.md` and the site's Figs. 16 and 17 report those numbers.
