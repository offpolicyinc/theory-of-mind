# 07. The learner reads on past order errors, and the tagger is one chat

**Question.** Does the teacher get further when an order error no longer stops the learner, and the tagger is one running chat with a simpler prompt?

**Setup.** As in experiment 05, with these changes. The teacher's prompt is unchanged.

- **Order errors.** An order error is a concept explained before the learner knows all the ingredients of any of its routes. It no longer stops the learner. The learner reads on and says that the concept "seemed too advanced". Only an overestimate, a concept used without being known or explained, stops the learner.
- **Graph.** The five concepts added to the graph after experiment 05 are removed again, so the graph is the one experiment 05 used.
- **Tagger.** The tagger is one running chat. Each turn sends only the student's latest words and the teacher's new message. Earlier messages and the tagger's own earlier tags stay in the chat as context. Each tag is one record {sentence, does, concept, quote, idea}, where `does` is explains, uses, pictures or asks. The prompt is about half as long as before, groups the concepts by topic and has no worked example.
- **LLM learner.** Its note no longer gives answers to the teacher's questions. The learner answers them from the list of concepts it knows.

The four learners are program, and the LLM at vagueness 1, 2 and 3 (llm-v1 to llm-v3). Each run has at most 50 turns and was made once. The code is commit 934070e.

**Results** (measured). All four runs went 50 turns, and none reached the goal.

| Run | Concepts known after turns 1, 10, 20, 30, 40, 50 | At the end of experiment 05 | Where the learner stopped most often (turns) | Turns that taught nothing |
|---|---|---|---|---|
| program | 12, 23, 23, 29, 32, 34 | 23 | backpropagation (6), attention scores (3), dot product as similarity (3) | 35 |
| llm-v1 | 12, 18, 23, 26, 30, 33 | 29 | positional embedding (9), queries, keys and values (9), attention head (4) | 34 |
| llm-v2 | 11, 15, 18, 18, 18, 18 | 20 | dot product (9), queries, keys and values (7), matrix times vector (6) | 46 |
| llm-v3 | 15, 23, 26, 26, 27, 27 | 16 | linear layer (9), forward pass (8), nonlinearity (7) | 42 |

**Findings.**

- program and llm-v1 got further than any earlier run, ending at 34 and 33 concepts. The best earlier run ended at 29. llm-v3 ended at 27, against 16 in experiment 05. The goal needs at least 42 concepts beyond the 11 the learner starts with, so at least 53 in all. Every run is still far from it.
- Reading on helped most in the early turns. Each run except llm-v2 knew 18 to 23 concepts by turn 10, against 14 to 17 in experiment 05. A message with an order error early on can still teach the concepts after it.
- "Too advanced" does not tell the teacher what is missing. The program learner stayed at 23 concepts from turn 10 to turn 20. The teacher kept explaining backpropagation, which needs the MLP, and the learner did not know the MLP yet. Each time the learner replied only that backpropagation "seemed too advanced", so the teacher re-explained backpropagation instead of teaching the MLP.
- The LLM learner knows more than the graph credits it with. llm-v2 stayed at 18 concepts from turn 20 to turn 50 and kept stopping at the dot product and at matrix times vector. Yet in turn 40 it asked, "Do I do the same multiply-and-add with column 2 to get the query's second number?" The teacher explained the dot product literally in turn 4, but the learner did not know vectors yet, so the scorer counted it as an order error. After that the teacher mostly gave pictures for the dot product, such as votes and class grades. The learner kept the turn 4 explanation in its chat history and used it, but the dot product never entered the set of known concepts.
- Most turns still teach nothing: 34 to 46 of the 50 turns in each run.
- The teacher gave many pictures: 18 in program and 39 to 49 in each LLM run.

**Caveats.** Each setting was run once. The tags were checked by hand only in the turns quoted here. The tagger's consistency was not measured again with the chat tagger.
