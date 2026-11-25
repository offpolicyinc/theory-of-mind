# 08. Order errors stop the learner

**Question.** What happens when an order error, an explanation built from a concept the student lacks, stops the student like an overestimate?

**Setup.** As in experiment 07, with two changes. An order error now stops the student at its sentence, and the learner is told which concepts it lacked there, for example "The teacher explained Dot product with Vectors, which you do not know." Tags no longer have the "idea" field. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit 811319c.

**Results** (measured). No run reached the goal.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 07 | Stops at an order error, of all stops | Turns that taught nothing |
|---|---|---|---|---|
| program | 10, 38, 55, 57, 59, 59 | goal at turn 16 | 3 of 12 | 30 |
| llm-v1 | 10, 18, 21, 23, 27, 27 | 49 | 12 of 45 | 42 |
| llm-v2 | 15, 23, 28, 28, 31, 32 | 44 | 13 of 47 | 38 |
| llm-v3 | 10, 10, 12, 12, 13, 13 | 29 | 13 of 47 | 47 |

**Findings.**

- Every LLM run did much worse than in experiment 07, and llm-v3 learned 3 concepts in 50 turns.
- The program learner knew 59 of the 62 concepts by turn 40 but never reached the goal. The goal concept, "understand a transformer", is learned only when a sentence is tagged as explaining it, and none was. The learner kept replying "I followed all of that. Please go on." In experiment 07 the program learner reached the goal only because one bullet of a summary, "Training: do a forward pass on real text where you already know the next word", happened to be tagged as explaining it. The goal should be reached when its ingredients are known.
- Explanations that run over several sentences are cut into pieces. The tagger tags each sentence on its own, and a sentence that holds one step of an explanation is tagged as using the concept, not explaining it. In llm-v1 turn 10, "e^score gives 1, 2.7, 7.4, 7.4, 1, which add up to 19.5" was tagged as using softmax, and the learner stopped there although it could do the computation. In llm-v3 turn 34, "a word's percentage is just its boosted score divided by the total", which is the definition of softmax, was also tagged as using it. Softmax was never learned in either run.
- A lead-in line can be an order error. In llm-v1 turn 22, "Then it repeats one loop:" was tagged as explaining the training loop and stopped the learner.
- llm-v3 never learned vectors. The teacher explained the dot product with "lists of numbers" in turns 2 to 7, the tagger recorded each explanation as built from vectors, and the learner at vagueness 3 said only where it was confused, never what it lacked. By turns 9 and 10 the tagger tagged "The first column is 1 × 2 = 2" as using the dot product, and the learner said it was confused by it.

**Caveats.** Each setting was run once. The stops quoted here were read by hand; the others were not.
