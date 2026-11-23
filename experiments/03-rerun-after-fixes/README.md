# 03. Rerun after the first fixes

**Question.** With the graph fixed, order errors stopping the learner, and the tagger seeing earlier turns, how far does the teacher get?

**Setup.** The four learners of experiment 01 (program, and the LLM at vagueness 1, 2 and 3), with claude-opus-5-5 in every role and the 11 high-school concepts at the start. Each run was to have at most 50 turns. The code is commit 7ce49b6.

Run from `run/`, and read the results in the viewer (`uv run python serve.py`):

```bash
uv run python run.py ../experiments/03-rerun-after-fixes/program --learner program
```

**Results** (measured). I stopped the runs early because the learner learned nothing in any of them.

| Run | Turns | Turns on which the learner stopped at next-token prediction |
|---|---|---|
| program | 10 | 9 |
| llm-v1 | 4 | 4 |
| llm-v2 | 3 | 3 |
| llm-v3 | 5 | 3 |

**Findings.**

- Every teacher opened with "a transformer predicts the next word". In the graph, next-token prediction needed tokenisation and probability distributions, which the learner did not know, so the opening was an order error and the learner stopped there.
- The teacher could not recover. On an order error the learner said only "I don't understand Next-token prediction", the same as for an unexplained term. So the teacher kept restating the idea more simply, for example "You looked at the words so far and guessed the word most likely to come next". That sentence is clear, but it was still an order error.
- Two fixes followed. Next-token prediction can now be learned from basic probability and meaning from context. On an order error, the learner now says the idea builds on something it does not know.
