# 04. Order-error feedback

**Question.** Does the teacher get further now that next-token prediction can be learned early, and the learner says when an idea builds on something it does not know?

**Setup.** As in experiment 03, with two changes:

- Next-token prediction can also be learned from basic probability and meaning from context.
- On an order error, the learner says the idea "builds on something I don't know yet".

The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit d1e4dd4.

**Results** (measured). All four runs went 50 turns, and none reached the goal.

| Run | Concepts known after turns 1, 6, 11, …, 46 | At the end | Where the learner stopped most often (turns) |
|---|---|---|---|
| program | 13, 20, 20, 20, 21, 21, 22, 22, 25, 25 | 25 | gradient descent (15), training loop (10), generating text (6) |
| llm-v1 | 13, 20, 20, 20, 20, 20, 20, 20, 20, 20 | 20 | attention scores (15), training loop (13), attention head (11) |
| llm-v2 | 12, 19, 19, 19, 19, 19, 19, 20, 20, 22 | 22 | backpropagation (14), training loop (12), dot product as similarity (3) |
| llm-v3 | 12, 13, 13, 13, 13, 13, 13, 13, 13, 13 | 13 | features in a vector (29), generating text (6) |

**Findings.**

- Both fixes worked: every run learned next-token prediction and tokenisation in its first three turns.
- Every run then stalled within about five turns. After turn 6, the LLM learners gained 0 to 3 concepts in 45 turns, and the program learner gained 5.
- The tagger tagged everyday sentences as whole concepts. In llm-v1 turn 16, "All it means is do the same thing again for the next one" was tagged as explaining the training loop. The training loop needs backpropagation and gradient descent, so this was an order error, and the learner had to claim it could not follow "do the same thing again".
- The teacher answered that confusion by simplifying further and by switching to analogies, such as "the loop is just taking turns until the cards run out". Those were tagged the same way, so the learner stayed stuck. The teacher almost never taught the concepts the learner could actually learn next, such as the dot product.
- At vagueness 3 the teacher could not find the problem. In llm-v3, the learner stopped at features in a vector on 29 of 50 turns.

**Caveats.** Each setting was run once. The tags were checked by hand only in the turns quoted here.
