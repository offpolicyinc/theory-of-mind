# Test whether the teaching direction is only "explain everything from scratch"

## Why

The site says that the direction is not a generic caution vector. The system prompt used to extract the direction tells the model to "treat any concept not yet confirmed in the chat as unknown, and explain every unknown prerequisite clearly from scratch", so a caution direction is what the contrast would be expected to find.

The evidence against caution is the number of redundant definitions, which are explanations of concepts that the student already knows. In Experiment 29 that count is lowered by the collapsed runs. The two collapsed `high_school` runs have 0 and 1 redundant definitions, and the two others have 3 and 2. The unsteered mean is 2.3 (measured).

## What to do

1. Extract a second direction from a prompt that asks only for explanations from scratch, with no mention of tracking the student.
2. Report the cosine similarity of the two directions at each layer, and steer with both.
3. Count redundant definitions per explained concept, on runs whose replies do not collapse.

This ticket depends on `rerun-out-of-domain-steering.md` for the steering strength.

## Done when

The paper says, with both directions measured, whether the teaching direction does anything that the from-scratch direction does not.
