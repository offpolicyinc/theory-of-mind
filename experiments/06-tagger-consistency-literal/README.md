# 06. Tagger consistency with literal tags

**Question.** Is the stricter tagger of experiment 05 more consistent than the tagger of experiment 02?

**Setup.** The same test as experiment 02, with the tagger prompt of experiment 05. Ten teacher messages were drawn at random (seed 0) from the four runs of experiment 05. claude-opus-5-5 tagged each five times, with the conversation before the message as context. The code is commit b223d1d. Run from `run/`:

```bash
uv run python tagger_consistency.py --out ../experiments/06-tagger-consistency-literal ../experiments/05-literal-tags-and-questions/{program,llm-v1,llm-v2,llm-v3}
```

The messages differ from experiment 02's, whose source runs were deleted, so this compares the two prompts on similar messages, not on the same ones.

**Results** (measured; `results.jsonl` holds every repeat and `summary.txt` the printed table). "Tags" and "concepts" are the mean Jaccard index between pairs of repeats, as defined in experiment 02.

| | Experiment 02, old prompt | Experiment 06, literal prompt |
|---|---|---|
| Tags agree | 0.63 | 0.73 |
| Concepts agree | 0.79 | 0.86 |
| Messages where all 5 repeats stop the learner at the same concept and sentence | 5 of 10 | 4 of 10 |
| Messages where all 5 repeats stop the learner at the same concept | 6 of 10 | 5 of 10 |

**Findings.**

- The tags agree more often than before, but where the learner stops does not: it is no better, and in half the messages the repeats still disagree on the concept where the learner stops.
- The disagreements are now almost all about which unexplained concept a sentence relies on. In llm-v1 turn 28, three repeats said the learner stops at queries, keys and values at sentence 18, and two said attention head at sentence 5. In llm-v2 turn 23, the repeats split between features in a vector and queries, keys and values at the same sentence.
- Explained against used no longer flips. Within each message, every repeat that stopped the learner agreed on whether the concept there was explained too early or used without being explained.

**Caveats.** Ten messages are a small sample, and the messages differ from experiment 02's.
