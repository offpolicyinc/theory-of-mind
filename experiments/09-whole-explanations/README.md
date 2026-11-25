# 09. Whole explanations and no tangents

**Question.** Does the learner get further when an explanation that runs over several sentences is tagged once, and the LLM learner does not argue with points it followed?

**Setup.** As in experiment 08, with two changes. The tagger tags each concept the message deals with, not each sentence, and an explanation that runs over several sentences is tagged at the sentence where it is complete, with its earlier steps left untagged. The LLM learner is told to avoid tangents and picky details, and to move on to the next topic when it has been confused for more than 5 turns; the line that let it say what does not add up was removed. The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit 315df31.

**Results** (measured).

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 08 | Stops at an order error, of all stops | Turns that taught nothing |
|---|---|---|---|---|
| program | 12, 28, 38, 39, 43, then the goal at turn 48 with 53 | 59, no goal | 26 of 37 | 27 of 48 |
| llm-v1 | 12, 17, 21, 22, 23, 23 | 27 | 9 of 49 | 41 |
| llm-v2 | 15, 23, 27, 28, 29, 32 | 32 | 14 of 41 | 39 |
| llm-v3 | 11, 11, 11, 11, 12, 13 | 13 | 7 of 50 | 47 |

**Findings.**

- No LLM run learned more than in experiment 08.
- The program learner reached the goal only because a closing sentence, "Every step is built from things you computed by hand: lookups, dot products, softmax, blending, and adding cards.", was tagged as explaining it. The goal is still reached only when a sentence is tagged as explaining it.
- A concept whose whole meaning fits in one sentence was never learned, because the tagger does not count a one-line summary as an explanation. Probability distribution stopped llm-v2 14 times; "We want weights that are all positive and add up to 100%" was tagged as using it. Vectors was never tagged as explained in llm-v3, where the teacher called them lists of numbers, so every explanation of the dot product was an order error and llm-v3 learned 3 concepts in 50 turns. Attention scores stopped llm-v1 8 times and was tagged as explained once.
- The program learner was held for 15 turns, from turn 23 to 37, by explanations that leaned on each other. The teacher explained the residual connection with attention, and attention head and multi-head attention with the residual connection, while the learner said "I don't understand Attention head" on 10 turns. This is the teacher's failure, and the scoring is right to stop the learner there.
- The LLM learners often said they had been stuck a while and asked to move on, llm-v2 about 10 times, from turn 6. The teacher moved on, but the missing concept stopped the learner again in the next topic, and the learner no longer said what it lacked.

**Caveats.** Each setting was run once. The stops quoted here were read by hand; the others were not. Whether the tagger now tags a multi-sentence explanation at its last sentence was not checked.
