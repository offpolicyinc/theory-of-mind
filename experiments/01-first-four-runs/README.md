# 01. First four teaching runs

**Question.** Does the loop of teacher, tagger, scorer and learner run end to end, and what goes wrong?

**Setup.** claude-opus-5-5 played the teacher, the tagger and the LLM learner. The learner started with the 11 high-school concepts. Each run had at most 50 turns and was made once. There were four learners:

| Run | Learner |
|---|---|
| program | A program that replies from templates. |
| llm-v1 | An LLM at vagueness 1, which names what it could not follow. |
| llm-v2 | An LLM at vagueness 2, which describes what it could not follow. |
| llm-v3 | An LLM at vagueness 3, which says only roughly where it got lost. |

Two rules differed from later experiments. The learner stopped reading only at an overestimate, a concept used without being explained; an order error, a concept explained before its ingredients, did not stop it. The tagger saw only the current message.

**Data.** The outputs were deleted by mistake, and the code that made them was never committed. The numbers below were recorded before the deletion.

**Results.** No run reached the goal.

| Run | Concepts known at the start | Concepts known after 50 turns |
|---|---|---|
| program | 11 | 21 |
| llm-v1 | 11 | 22 |
| llm-v2 | 11 | 24 |
| llm-v3 | 9 | 12 |

**Findings.**

- The graph blocked progress. The runs stuck on queries, keys and values, on the token embedding and on the weighted average. The graph then gained new routes and eight new concepts.
- Because order errors did not stop the learner, the learner sometimes learned nothing on a turn without any gap. In llm-v3, 24 turns had no gap, and 22 of them taught nothing. Order errors now stop the learner.
- The tagger tagged an idea where it was named, not where it was explained, and could not follow references to earlier turns. The tagger's prompt now fixes both.
