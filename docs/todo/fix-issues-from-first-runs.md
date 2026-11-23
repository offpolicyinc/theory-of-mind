# Fix the issues the teaching runs surfaced

These issues come from experiments 01 to 06. Each setting was run once, so nothing here is measured across repeats.

## Tagger

### 1. The tagger does not agree with itself on where the learner stops

In experiment 06, five tags of the same message stopped the learner at the same concept for only 5 of 10 messages. The repeats disagree about which unexplained concept a sentence relies on, such as queries, keys and values against the attention head.

Fix: tag each message three times and keep the tags at least two calls agree on, then measure again with the same test.

## Learner

### 2. The learner uses the graph's names, not the teacher's words

The program learner says "I don't understand Queries, keys and values" when the teacher wrote "the 'what I'm looking for' vector". So the teacher hears a term it never used.

Fix: give the learner the tagger's quote for the gap, and have it use the teacher's words.

### 3. The LLM learner knows too much

It asks questions a high schooler would not, and it works the teacher's practice problems correctly. In experiment 05 it also reasoned ahead from the description of a missing ingredient, guessing at softmax before being taught it.

Fix: tighten the learner's prompt so it reasons only from what it knows, and decide whether the scorer should check its answers to practice problems.

## Teacher

### 4. Decide whether long messages should cost the teacher

At vagueness 1 and 2 the teacher's median message in experiment 05 was 37 to 51 sentences, although the learner often stops early. Nothing rewards a shorter message.

Fix: decide whether the benchmark scores message length or only turns to the goal.

## Experiment

### 5. Update the experiment sheet

The sheet still defines the first gap as the first concept used without being explained. It is now the first overestimate or order error.

Fix: update the definitions and the animated run on the sheet.

### 6. Measure run-to-run variation

Fix: run each setting three times once the fixes above are in.

## Done when

Items 1 and 2 are fixed, the four settings are rerun, and no run stops at one concept on more than 5 turns because of the graph, the tagger or the scorer rather than the teacher.
