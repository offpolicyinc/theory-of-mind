# 07. Explanations scored by what they are built from

**Question.** Does the teacher get further when an explanation counts by what it is actually built from, instead of by the graph's fixed routes?

**Setup.** As in experiment 06, with these changes. The teacher's prompt is unchanged.

- **Scoring.** Each "explains" tag lists the concepts that explanation is built from, as the teacher wrote it. The concept is learned if the student knows all of them. The graph's routes are no longer used for scoring, so an explanation by another route, such as a vector's length from Pythagoras, counts.
- **Tagger.** An explanation must say clearly and literally how the concept works, and a one-line summary does not count. A sentence that names a concept only for context, as in an outline, is tagged "mentions" and neither teaches nor stops the student. The tagger no longer sees the graph's routes.
- **Student.** The student is the high_school persona. The graph has lost the concept "meaning from context", so the student starts knowing 10 concepts.
- **LLM learner.** It reads what it knows, then the teacher's message, then the note on what it did not follow. It replies in one or two sentences and is told only its own vagueness level.

An order error still does not stop the student. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit 2ae49ce.

**Results** (measured).

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 06 | Where the learner stopped most often (turns) | Turns that taught nothing |
|---|---|---|---|---|
| program | 16, 35, then 44 at turn 16 | 34 | four concepts, once each | 2 of 16 |
| llm-v1 | 14, 33, 35, 44, 45, 49 | 33 | multi-head attention (6), probability distribution (4), cross-entropy loss (3) | 30 |
| llm-v2 | 17, 40, 40, 40, 44, 44 | 18 | generating text (15), language-model loss (10), cross-entropy loss (9) | 42 |
| llm-v3 | 14, 21, 24, 25, 26, 29 | 27 | unembedding and logits (7), softmax (5) | 40 |

**Findings.**

- The program learner reached the goal at turn 16. No run in any earlier experiment reached it.
- Every LLM run ended at or above its result in experiment 06, and most of the gain came in the first 10 turns. llm-v2 knew 40 concepts at turn 10, against 15 in experiment 06.
- Of the 126 explanations the learners learned, 51 would have been order errors under the graph's routes. These were not checked by hand in this run. In the discarded earlier run described under caveats, the ones checked included correct explanations by another route, such as "set negatives to 0" for the nonlinearity.
- After the early gain the LLM runs stalled. llm-v2 stayed at 40 concepts from turn 10 to turn 30 and stopped 15 times at generating text. Most turns still taught nothing: 30 to 42 of 50 in the LLM runs.
- The outline lines of the teacher's messages are now tagged as mentions, 83 to 224 per run, and no longer stop the student at the first line of a message.

**Caveats.** Each setting was run once. The tags were checked by hand only in a handful of turns. An earlier version of the tagger, run and discarded before this one, credited one-line summaries as explanations; the rule against summaries was added for this run, and how well the tagger follows it was checked on 4 messages only.
