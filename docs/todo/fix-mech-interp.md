# Fix the mech interp section before the paper

Numbers are measured unless marked as estimates. Most conditions have only 4 conversations.

## 1. Rerun the Experiment 29 steering (first, because the headline rests on it)

- **Problem:** the steered teacher often stops mid-sentence. 63 of 107 positively steered Turn 2+ replies are under 60 words, against 0 of 150 unsteered. Near-empty replies cannot lose the student, so they lower the stop rate. The `high_school` student ends with 35.5 known concepts, against 45.8 unsteered.
- **Possible cause:** the push may be too strong. Steering could move activations 20 to 100 times further than the prompt does (upper estimate).
- **Fix:** sweep the steering strength, add random-vector controls, run more conversations, and report reply length and cut-offs beside every error rate.

## 2. Fix the alignment panel (site Fig. 15, left)

- **Problem:** the panel includes Turn 1, and its "Start" point is a different kind of token from the others. After "Start", the prompted teacher's lead is at most 0.0024, about 0.15 standard deviations (estimate). The published p-value ignores the unprompted teacher.
- **Fix:** plot Turns 2+ only, with "Start" apart. Plot the prompted-minus-unprompted difference, with intervals that resample whole conversations, and test whether it shrinks. This needs Experiment 26's activations from the GPU machine.
- **Done:** the error panel uses Turns 2+ only (`analysis/reply_depth_errors.py`). The prompt prevents 9.2 points of error early in a reply and 10.8 points late, so the errors do not show the prompt wearing off.
- **Test whether K Vector steering flattens error by reply depth:** once Experiment 29 is rerun cleanly, compute Turns 2+ pooled error across the `0–400`, `400–800`, `800–1,300` and `1,300+` token-depth bins for `+K Vector` (`blind-vcoax-pos`) and add `+K Vector` to site Fig. 15 (`analysis/reply_depth_errors.py`) to test whether holding the K Vector up at every token flattens the upward climb in error across a long reply. On the existing Experiment 29 `high_school` runs binned by word depth (`0–280`, `280–560`, `560–910`, `910+` words), Turns 2+ pooled error stays at `2.5%`, `4.8%` and `5.2%` across the first three bins, with only `24` concept references (`25.0%`) in the `910+` bin because of the 2,200-token cap.

## 3. Tighten the probe claim (Experiments 21 and 26)

- **Problem:** "near chance while teaching" rests on 73 pairs with no confidence interval, and on separate probes for teaching and asking.
- **Fix:** add confidence intervals, and test the probe trained on the asked activations on the teaching activations. A high score would mean that Qwen has the belief while teaching and ignores it. This needs Experiment 21's activations from the GPU machine.
- **Note for the methods details:** say in one sentence that the 0.88 AUROC predicts Qwen's own belief, not what the student knows.

## 4. Compare steering fairly

- **Problem:** on `high_school`, the per-turn reminder beats the in-domain steering of Experiment 27 on Turns 2+ (error 0.09 against 0.16, stops 45% against 68%). The site says that prompting "consistently breaks down".
- **Problem:** the extraction prompt says to explain unknown prerequisites "from scratch", so the vector may only encode caution.
- **Fix:** show the reminder beside steering on both personas, and steer with a second vector extracted from a "from scratch" prompt that does not mention tracking the student.

## 5. Make the work reproducible and consistent

- Commit the scripts for the alignment panel and the heading-corrected vector, and store the vectors and activations, which are not in git.
- Choose one name for the vector, which is now `v_coax`, Tutor Vector and Karpathy Vector.
- Remove the decay claim from the project README, `big-questions.md`, `paper-outline.md` and Experiment 26's README, and add Experiment 29 to the project README and `paper-outline.md`.
- Give each experiment its own number (23, 25 and 26 are used twice), and say that "uncapped" replies still end at 2,200 tokens.
