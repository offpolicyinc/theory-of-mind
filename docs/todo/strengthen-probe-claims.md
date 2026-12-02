# Report the linear probes against true student knowledge, with confidence intervals (Experiments 21 and 26)

## Why

The Lazy Theory of Mind claim compares linear probes on activations while `Qwen/Qwen3.8-27B` teaches with probes on activations when Qwen is asked what the student knows. The headline score of 0.88 AUROC (0.5 is chance, 1.0 is perfect) predicts Qwen's own answer to the question, on the pairs where Qwen gave opposite answers. The headline score does not predict what the student knows.

Peak AUROC over 65 layers (measured, from `experiment2_final_summary.json`). "While teaching" is the probe at the last token of the concept's text, and "when asked" is the probe before `<think>`:

| Runs | Label | While teaching | When asked |
|---|---|---|---|
| 300-word cap (Experiment 21) | Qwen's own answer, 73 pairs | 0.61 | 0.88 |
| 300-word cap (Experiment 21) | What the student knows, 160 pairs | 0.61 | 0.70 |
| Uncapped (Experiment 26) | Qwen's own answer, 75 pairs | 0.60 | 0.75 |
| Uncapped (Experiment 26) | What the student knows, 160 pairs | 0.59 | 0.58 |

Each peak is the best of 65 layers chosen on the same data that it is scored on, and no score has a confidence interval.

## What to do

1. Report both labels in the paper, and say in the text which label each number uses.
2. Choose the layer inside each training fold, and give confidence intervals that resample whole conversations.
3. Train a probe on the asked activations and test that probe on the teaching activations. This tests directly whether the belief that Qwen reports when asked is present while Qwen teaches.
4. Correct Experiment 21's README, which says that scores are centred within each pair. The code in `matched_epistemic_probe.py` trains on within-pair differences and scores the uncentred activations.

## Done when

The Lazy Theory of Mind claim states which label it rests on and holds with the confidence intervals, or is narrowed to what does hold.
