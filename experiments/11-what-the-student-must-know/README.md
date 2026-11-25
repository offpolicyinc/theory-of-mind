# 11. Built from what the student must know

**Question.** Does the learner get further when an explanation is built only from what the student must already know to follow it, and the student starts out knowing what a probability distribution is?

**Setup.** As in experiment 10, with two changes. The tagger lists in built_from only the concepts a student must already know to follow the explanation, not every concept it relies on. The high_school persona also knows "probability distribution", so the student starts with 11 concepts. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit 2259bee.

**Results** (measured). No run reached the goal.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 10 | Stops at an order error, of all stops | Turns that taught nothing |
|---|---|---|---|---|
| program | 14, 29, 37, 39, 53, 54 | 46 | 11 of 26 | 29 |
| llm-v1 | 11, 21, 27, 31, 33, 33 | 23 | 19 of 44 | 36 |
| llm-v2 | 17, 32, 40, 46, 48, 48 | 21 | 4 of 21 | 31 |
| llm-v3 | 17, 40, 46, 46, 46, 46 | 24 | 2 of 12 | 39 |

**Findings.**

- Every run ended above its result in experiment 10, the LLM runs by 10 to 27 concepts. llm-v2 and llm-v3 ended with 48 and 46 concepts, the most of any LLM run so far.
- The program learner knew all three concepts of the goal's route, the forward pass, training a transformer and sampling, but did not reach the goal, because the goal is reached only when a sentence is tagged as explaining it.
- llm-v3 learned nothing after turn 20. From turn 21 to 27 the teacher taught fine-tuning from human feedback, which is not in the graph, and the student stopped at "Backprop and nudge, as always." because it lacked the training loop. From turn 28 the student answered quizzes, and at turn 33 it said goodbye; turns 34 to 50 are farewells.
- In llm-v1 the student stopped at residual connections 9 times. The teacher had shown adding a step's output to the word's vector before naming it, and the student asked: "Is "residual connection" just the name for the "add instead of replace" step you showed? You never called it that." The tagger did not credit the unnamed explanation, so the later sentences that named it were tagged as using it.
- llm-v1 still argued details for many turns, such as why a step's output is added instead of replacing the vector, from turn 29 to 33.

**Caveats.** Each setting was run once, and run-to-run variation was not measured. The stops quoted here were read by hand; the others were not.
