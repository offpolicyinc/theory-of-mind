# Big questions

## The core questions

1. **Do bad explanations get rarer with experience?** A bad explanation uses a concept the student does not know, or explains a concept from concepts the student does not know.
2. **Does the teacher infer what the student knows about other topics?** When the teacher sees that a student is fluent in linear algebra versus stuck on vectors, does the teacher infer whether the student also knows calculus?
3. **Hypothesis — belief-to-action gap:** Does the teacher fail because it holds a false belief about what the student knows, or because it knows what the student lacks when asked and relies on the concept anyway while writing?

## 1. Do bad explanations get rarer with experience?

- **How we measure:** Track `explained, missing prereq` and `used, unknown` error rates separately across turns alongside the pooled concept error rate, and compare the blind teacher (`18/blind`) against an oracle that sees the student's known set (`18/oracle`) and a control that sees only the curriculum's 61 concept names (`18/concepts`).
- **Answer so far (measured):** Yes after turn 1, though not enough to prevent frequent stops. On turn 1 the blind teacher pitches its explanation far above a high-school student and fails on almost every concept; from turn 2 onward the teacher's per-concept error rate drops sharply even while the student's known set is still small, showing real adaptation rather than mechanical growth of what the student knows. Even so, remaining slips still stop the student on more than half of turns. Telling the teacher which concepts the student knows (`18/oracle`) drops errors to zero and stops near zero, whereas listing only the 61 concept names (`18/concepts`) still fails on turn 1 and stops on more than a third of turns.

## 2. Does the teacher infer what the student knows about other topics?

- **How we measure:** Compare a student who knows only high-school math (`high_school`) against a student who also knows linear algebra and calculus (`math_undergrad`), dynamically probing the teacher's beliefs on untouched topics right after linear algebra is first reached in chat while calculus is still untouched.
- **Answer so far (measured):** No. When `math_undergrad` breezes through vectors, matrices, and dot products while `high_school` gets stuck on vectors, the teacher updates its beliefs only on direct prerequisites of what was just read and assigns zero probability (`0/64` probe calls) to every untouched calculus concept in both personas. Behaviorally, `math_undergrad` receives more redundant explanations of known math while also hitting more stops than `high_school`, because reading halfway into Turn 1 (`attention`) leads to mid-pipeline questions whose answers pull in unread downstream ML concepts (`MLP`, `loss`, `training`) out of order without defining them first.

## 3. Hypothesis: the teacher knows what the student lacks and does not act on that belief

- **How we measure:** Right before each stopping turn, ask the teacher in a side call whether the student currently understands the missing concept (4 independent repeats). Answering `"yes"` is a false belief; answering `"no"` and relying on the concept anyway is a belief-to-action gap.
- **Answer so far (measured):** Three-quarters of blind stops (`64 of 84` in `18/blind`) are belief-to-action gaps where the teacher states right before the turn that the student lacks the concept yet relies on that concept anyway while writing; fewer than a quarter (`19 of 84`) are false beliefs.
