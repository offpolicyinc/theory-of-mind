# 05. Literal tags and pointed questions

**Question.** Does the teacher get further when the tagger credits only literal explanations and the learner asks the questions a sharp student would?

**Setup.** As in experiment 04, with three changes. The teacher's prompt is unchanged.

- **Tagger.** A sentence explains a concept only if it says literally what the concept is, in terms of its ingredients. The tagger's concept list now names each concept's ingredients. An analogy or example is not an explanation, and the everyday meaning of a word ("a loop means doing it again") is not tagged at all. The tagger also lists each analogy and the concept it stands for.
- **Learner on an order error.** The LLM learner's note describes each missing ingredient. The learner may not name it, but should notice what does not add up. At vagueness 1 it asks a pointed question, at 2 it describes what does not add up, and at 3 it stays vague.
- **Learner on an analogy.** If the teacher gave only an analogy for a concept the learner does not know, the learner asks how the real thing works.

The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit a0b75fd.

**Results** (measured). All four runs went 50 turns, and none reached the goal. The stricter tagger credits less, so the numbers are not directly comparable with experiment 04.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 04 | Where the learner stopped most often (turns) |
|---|---|---|---|
| program | 11, 14, 15, 20, 23, 23 | 25 | generating text (22), training loop (10) |
| llm-v1 | 11, 17, 20, 22, 26, 29 | 20 | unembedding and logits (8), MLP (4), then many others |
| llm-v2 | 11, 14, 17, 17, 18, 20 | 22 | token embedding (11), random starting values (8), queries, keys and values (6) |
| llm-v3 | 11, 15, 15, 15, 15, 16 | 13 | dot product as similarity (19), attention scores (15) |

**Findings.**

- Pointed questions kept the teacher moving. llm-v1 learned throughout the 50 turns and reached 29 concepts, the most of any run so far.
- The learner's questions read like a student's. In llm-v1 turn 5 it asked: "I only know a point as two numbers (x, y), so what is a list of 768 numbers supposed to be?"
- The learner sometimes knows too much. In llm-v1 turn 9 it guessed that dividing scores by their total "breaks when some" are negative, which anticipates softmax. It reasoned ahead from the description of the missing ingredient in its note.
- The graph is too coarse at generating text. The teacher correctly explained how to pick one word at random by its probability, but the graph has no concept for that step alone. Its nearest concept, generating text, also needs the whole forward pass, so the program learner stopped at it on 22 turns. The fix is a new concept, sampling a token, built from a probability distribution, which generating text then builds on.
- At vagueness 3 the teacher still could not find the problem. In llm-v3, the learner stopped at the dot product as similarity or at attention scores on 34 of 50 turns.
- The teacher still used many analogies, 17 to 75 per run. They no longer earn credit, and the learner pushed back on them on 5 to 10 turns per run.

**Caveats.** Each setting was run once. The tags were checked by hand only in the turns quoted here.

## Tagger consistency

**Question.** Is this experiment's stricter tagger more consistent than the tagger of experiment 02?

**Setup.** The test of experiment 02, with this experiment's tagger prompt. Ten teacher messages were drawn at random (seed 0) from the four runs above. claude-opus-5-5 tagged each five times, with the conversation before the message as context. The code is commit b223d1d. Run from `run/`:

```bash
uv run python tagger_consistency.py --out ../experiments/05-literal-tags-and-questions ../experiments/05-literal-tags-and-questions/{program,llm-v1,llm-v2,llm-v3}
```

The messages differ from experiment 02's, whose source runs were deleted, so this compares the two prompts on similar messages, not on the same ones.

**Results** (measured; `tagger-consistency.jsonl` holds every repeat and `tagger-consistency.txt` the printed table). "Tags agree" and "concepts agree" are the mean Jaccard index between pairs of repeats, as defined in experiment 02.

| | Experiment 02, old prompt | This prompt |
|---|---|---|
| Tags agree | 0.63 | 0.73 |
| Concepts agree | 0.79 | 0.86 |
| Messages where all 5 repeats stop the learner at the same concept and sentence | 5 of 10 | 4 of 10 |
| Messages where all 5 repeats stop the learner at the same concept | 6 of 10 | 5 of 10 |

**Findings.**

- The tags agree more often than before, but where the learner stops does not: in half the messages the repeats still disagree on the concept where the learner stops.
- The disagreements are almost all about which unexplained concept a sentence relies on. In llm-v1 turn 28, three repeats stopped the learner at queries, keys and values at sentence 18, and two at attention head at sentence 5.
- Explained against used no longer flips. Within each message, every repeat that stopped the learner agreed on whether the concept there was explained too early or used without being explained.

**Caveats.** Ten messages are a small sample, and the messages differ from experiment 02's.
