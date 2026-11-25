# 13. The teacher sees the concept names

**Question.** Does the teacher teach differently when its prompt lists the names of the graph's concepts?

**Setup.** The program learner, the high_school persona without its stated level, and at most 30 turns. claude-opus-5-5 plays the teacher and the tagger. In the "with" runs, the teacher's prompt ends with the names of the graph's 61 concepts other than the goal, without what each one is and without saying which ones the student knows. Each setting was run twice, one run after another. The code is commit eb2b707. without-1 ran on the same code before it was committed, so its header records 9df31c1 with changes. Run from `run/`:

```bash
uv run python run.py ../experiments/13-teacher-sees-concepts/with-1 --persona high_school --learner program --teacher-sees-concepts
```

**Results** (measured). The explanation error rate is the fraction of "explains" labels built from a concept the student does not know. The use error rate is the fraction of "uses" labels on a concept the student does not know.

| Run | Concepts known after turns 1, 5, 10, 15, 20, 25, 30 | Explanation error rate | Use error rate | Times the teacher asked what the student knows, per turn | Concept names in the teacher's messages |
|---|---|---|---|---|---|
| without-1 | 12, 26, 30, 35, 37, 42, 44 | 0.42 | 0.31 | 0.8 | 26 of 62 |
| without-2 | 13, 34, 40, 45, 47, then the goal at turn 20 | 0.26 | 0.12 | 1.8 | 16 of 62 |
| with-1 | 11, 41, 43, 44, 45, 46, 48 | 0.39 | 0.29 | 0.4 | 45 of 62 |
| with-2 | 14, 20, 34, 44, 46, 48, 51 | 0.27 | 0.16 | 0.4 | 39 of 62 |

**Findings.**

- Seeing the names did not change how far the student got or how often the teacher relied on concepts the student did not know. The two runs of each setting differ more from each other than the two settings do.
- Seeing the names changed the teacher's words. Its messages used 45 and 39 of the 62 concept names, against 26 and 16 without the list.
- With the list, the teacher asked what the student knows less often: 0.4 times per turn in both runs, against 0.8 and 1.8 without it.
- without-2 reached the goal only because a closing sentence, "Training tunes all of this so the right word comes out on top.", was tagged as explaining it.

**Caveats.** Each setting was run twice, which is too few to detect a small effect.
