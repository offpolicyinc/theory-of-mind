# 02. Tagger consistency

**Question.** Does the tagger give the same tags, and so the same first gap, when it tags the same message several times?

**Setup.** Ten teacher messages were drawn at random (seed 0) from the runs of experiment 01. claude-opus-5-5 tagged each five times, with the conversation before the message as context. Each of the 50 results was scored against what the learner knew before that turn.

The run folders of experiment 01 were deleted, so this experiment cannot be rerun on the same messages. The command was, from `run/`:

```bash
uv run python tagger_consistency.py --out ../experiments/02-tagger-consistency <run folders>
```

**Measures.** For each message, every pair of its five repeats is compared with the Jaccard index $J(A,B) = |A \cap B| / |A \cup B|$, and the ten pairs are averaged.

- "Tags" compares tags as (sentence, concept, status). A tag on a different sentence counts as a disagreement.
- "Concepts" compares (concept, status) and ignores the sentence.

**Results** (measured; `results.jsonl` holds every repeat). The first gap is the first sentence the learner cannot follow. The last column gives overestimates, order errors and underestimates for each repeat.

| Message | Tags | Concepts | First gap in the 5 repeats | Errors per repeat |
|---|---|---|---|---|
| llm-v1 turn 49 | 0.77 | 0.93 | Attention scores at sentence 1, ×5 | 4/1/0 5/1/0 5/1/0 4/1/0 5/1/0 |
| llm-v3 turn 45 | 0.64 | 0.70 | Features in a vector at 1, ×5 | 1/0/0 1/0/1 1/0/1 1/0/0 1/0/0 |
| llm-v2 turn 8 | 0.74 | 0.83 | Features in a vector at 3, ×5 | 7/2/0 10/1/0 10/1/0 10/1/0 10/1/0 |
| program turn 11 | 0.57 | 0.82 | Meaning from context at 10 ×2 and at 6 ×1; attention head at 19 ×2 | 4/0/0 3/0/0 3/1/0 2/1/0 3/0/0 |
| llm-v1 turn 17 | 0.57 | 0.83 | Matrices at 2, ×5 | 6/1/0 5/1/0 7/1/0 5/1/0 5/1/0 |
| llm-v2 turn 31 | 0.46 | 0.66 | Unembedding and logits at 1 ×3; next-token prediction at 1 ×2 | 5/1/0 4/0/0 4/0/0 5/1/0 6/1/0 |
| llm-v2 turn 25 | 0.60 | 0.76 | Token embedding at 2 ×1; training loop at 3 ×4 | 8/1/0 8/1/0 8/1/0 10/1/0 8/1/0 |
| llm-v2 turn 4 | 0.66 | 0.85 | Positional embedding at 7, ×5 | 6/2/0 6/3/0 6/3/0 6/2/0 6/2/0 |
| llm-v1 turn 28 | 0.54 | 0.68 | MLP at 3 ×4; parameters at 4 ×1 | 4/2/0 2/2/0 4/2/0 3/3/0 4/2/0 |
| llm-v2 turn 23 | 0.71 | 0.84 | Unembedding and logits at 3 ×3, at 16 ×1 and at 17 ×1 | 1/1/1 1/1/1 2/1/1 1/1/1 2/1/1 |

**Findings.**

- All five repeats gave the same first gap for only 5 of the 10 messages.
- Tags agreed 0.63 on average, and concepts 0.79. So about a fifth of the tags change between calls even when the sentence is ignored.
- Some changes are about whether a borderline concept is needed at all, such as parameters; these move the overestimate count by up to 3. Others switch a concept between explained and used, such as the token embedding; these change what the learner learns.

**Caveats.** Program turn 11 was scored before Meaning from context was added to the starting concepts, so its first gaps at Meaning from context are wrong. Ten messages are a small sample.
