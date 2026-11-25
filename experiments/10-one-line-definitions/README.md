# 10. One-line definitions count, and the learner does not give up

**Question.** Does the learner get further when a simple concept can be explained in a single line, and the LLM learner keeps saying where it is lost instead of moving on?

**Setup.** As in experiment 09, with two changes. The tagger's rule for "explains" now says that a simple concept can be explained in a single line, and it no longer says that a one-line summary does not explain a concept. The LLM learner is no longer told to move on after 5 turns of confusion; it is still told to avoid tangents and picky details. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit ecd5410.

**Results** (measured). No run reached the goal.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 09 | Stops at an order error, of all stops | Turns that taught nothing |
|---|---|---|---|---|
| program | 10, 26, 34, 42, 43, 46 | 53, goal at turn 48 | 8 of 37 | 27 |
| llm-v1 | 14, 17, 20, 22, 22, 23 | 23 | 4 of 50 | 44 |
| llm-v2 | 10, 12, 15, 17, 21, 21 | 32 | 19 of 48 | 42 |
| llm-v3 | 13, 22, 22, 23, 23, 24 | 13 | 11 of 50 | 41 |

**Findings.**

- The runs moved in both directions: llm-v3 went from 13 to 24 concepts and llm-v2 from 32 to 21. With one run per setting, these differences cannot be told apart from run-to-run variation.
- llm-v3 learned vectors at turn 2, which it never did in experiment 09, and the dot product was no longer stuck behind it.
- Probability distribution was never learned in any LLM run, in experiment 09 or here, and was never tagged as explained in them. The teacher states it without naming it: in llm-v1 turn 9, "They're all positive and add to 100%." was tagged as explaining softmax, with probability distribution in its built_from. The sentence that defines a concept is credited to the concept the teacher is talking about, so softmax waits on probability distribution forever. Softmax was the missing concept in 13 stops of llm-v1 and never learned.
- Explanations of parameters list training in their built_from, and explanations of training list parameters. In llm-v3 turn 11, "The precise word for "all the learned numbers" is parameters." was built from random initialisation, gradient descent and backpropagation. Parameters was the missing concept in 16 stops of llm-v3 and never learned.
- In llm-v1 turn 17, "Softmax raises e to the score of every token, all 50,000, and divides each one by the grand total." was tagged as using softmax, not explaining it, so the tagger still misses some complete explanations.

**Caveats.** Each setting was run once, and run-to-run variation was not measured. The stops quoted here were read by hand; the others were not.
