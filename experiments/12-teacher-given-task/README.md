# 12. The teacher is given its task

**Question.** Does the learner get further when the teacher is told what it must teach: how a transformer turns text into a prediction for the next token, how it is trained, and how it generates text?

**Setup.** As in experiment 11, with one change. The graph file has a task field, and its line for the teacher goes into the teacher's prompt: "You are done when the student understands how a transformer turns text into a prediction for the next token, how it is trained, and how it generates text." The student's opening question is unchanged. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit f0a8946.

**Results** (measured). No run reached the goal.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 11 | Stops at an order error, of all stops | Turns that taught nothing |
|---|---|---|---|---|
| program | 13, 22, 22, 27, 37, 42 | 54 | 7 of 41 | 29 |
| llm-v1 | 20, 24, 26, 31, 34, 37 | 33 | 18 of 49 | 37 |
| llm-v2 | 11, 19, 26, 29, 32, 35 | 48 | 16 of 47 | 33 |
| llm-v3 | 15, 26, 34, 37, 37, 37 | 46 | 4 of 24 | 35 |

**Findings.**

- Three of the four runs ended below experiment 11. With one run per setting, this cannot be told apart from run-to-run variation.
- No run learned the forward pass or training a transformer, the two larger parts of the goal, and only llm-v1 learned sampling. Each was tagged as explained 1 to 4 times per run, but every time either as an order error or after the sentence where the student stopped.
- llm-v3 said goodbye again. At turn 31 the teacher summarised the whole pipeline and wrote "But you've got the whole core.", and the student, which had followed every sentence of that message, replied "That all makes sense now". From turn 35 the two exchanged goodbyes. The student knew 37 concepts and lacked the forward pass and training a transformer, so the teacher and the student judged the task done while the scorer did not.
- The program learner stopped 10 times because it lacked attention scores. The teacher explained attention scores 10 times. In 7 of them the explanation came after the sentence where the learner stopped, because earlier sentences in the same message used the score, and in 2 the explanation was itself the stop, because the learner did not yet know queries, keys and values. "score = (rater's query) · (rated word's key)", in turn 23, was tagged as using attention scores, not explaining them.

**Caveats.** Each setting was run once, and run-to-run variation was not measured. The stops quoted here were read by hand; the others were not.
