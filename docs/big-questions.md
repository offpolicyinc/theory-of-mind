# Big questions

## The three questions

1. **Does the teacher's model of the student get better with experience?** As the turns go on, does the teacher get better at telling which concepts the student knows and which it does not?
2. **Do bad explanations get rarer with experience?** A bad explanation uses a concept the student does not know, or explains a concept from concepts the student does not know.
3. **Does the teacher infer what the student knows about other topics?** For example, if the teacher learns that the student does not know basic linear algebra, does it infer that the student also lacks the parts of calculus that build on it?

Question 1 is about what the teacher believes about the student. Question 2 is about what the teacher writes. A teacher could know exactly what the student lacks and still explain badly, so the two are measured separately.

## 1. Does the teacher's model of the student get better with experience?

1. We have the ground-truth via the tagger of what concepts the students learned and didn't learn yet per turn. We can thus probe the teacher via its stored jsonls / conversation history and ask whether it's beliefs about the user gets better as time goes on in a side call.
    - Only the never-mentioned concepts get at user modelling rather than bookkeeping, so report accuracy separately for concepts already discussed and concepts never mentioned. 
    - At the start, a teacher that always answers "no" gets high accuracy without modelling the student. So report accuracy separately for concepts the student knows and concepts it does not know.
    - Before publication, but not for iteration, ask each probe several times to see how much the accuracy moves by chance.
2. **Status:** Planned next across checkpoints (`turns 0, 1, 5, 10, ...`); see Set 2.2 in `docs/paper-outline.md`.

## 2. Do bad explanations get rarer with experience?

1. An "explains" label built from concepts the student does not know and a "uses" label on a concept the student does not know are different mistakes, so measure each separately and plot it against the turn number.
    - Explanation error rate: the fraction of "explains" labels built from a concept the student does not know.
    - Use error rate: the fraction of "uses" labels on a concept the student does not know. "mentions" labels are not counted.
    - As an alternative, pool every concept from the "uses" and "explains" labels, including the concepts each explanation is built from, and measure the error rate. This is probably correlated with the two rates above, so check how much on the saved runs.
2. **Measured so far (Experiments 15 and 16, equal-weighted per-run means):** Under clean stopping feedback (`15/both`, `0.57` mean stop rate), mean per-run pooled error rate drops from `0.65` on turn 1 to `0.10` across later turns (`0.10` already at low student knowledge `K = 12–22`), against `0.02` (`0.14` mean stop rate) when given known and remaining concepts alphabetically (`16/oracle`); giving the alphabetical 61-concept list without `K` (`16/concepts`, `0.16` overall, `0.47` mean stop rate) remains far above `16/oracle`, and relaxing explicit stopping cues to natural chat (`15/false-uses-only`) worsens post-turn-1 mean error rate to `0.26` (see Set 1 and Section 4 in `docs/paper-outline.md`).

## 3. Does the teacher infer what the student knows about other topics?

1. Probe the teacher as in question 1. When the student says it knows or does not know a concept in one topic, look at the teacher's answers on concepts not yet discussed in every other topic of the graph. For example, after the student says it does not know a linear algebra concept, an inferring teacher answers "no" more often on calculus concepts.
    - Compare runs where the student says it knows a topic's concepts with runs where it says it does not. Without that comparison, the probe answers cannot tell inference from the teacher's default guess.
2. **Status:** Planned across personas with contrasting topic backgrounds; see Set 2.3 in `docs/paper-outline.md`.

## Hypothesis: the teacher knows what the student lacks but does not act on it

The teacher may answer the probe correctly and still write bad explanations. That would show a gap between what the teacher knows about the student and what it does with that knowledge. Prompting may close part of the gap, and post-training could target what is left.

1. For every "uses" label on a concept the student does not know, and every "explains" label built from one, look at the probe's answer on that concept just before the turn. If the probe said "yes", the teacher believed the student knew the concept, which is a modelling error. If the probe said "no", the teacher knew the student lacked the concept and relied on it anyway, which is the gap.
    - Report the share of errors that are the gap.
    - The probe asks about the student directly, which may make the teacher think in a way it does not while writing. So "knew" means knew when asked.
    - **Measured so far (`15/both`, 4 repeats per item):** Across all 39 stopping turns in `15/both`, `31 of 39` stops (`79%`) are belief-to-action gaps where the probed teacher knew the student lacked the concept, `7 of 39` (`18%`, all in `both-3`) are modelling errors where the teacher thought the student knew the concept, and `1 of 39` (`3%`) tied 2–2; see Set 2.1 in `docs/paper-outline.md`.
2. Run the teacher plain and coaxed. The coaxed teacher states which concepts it believes the student lacks before it writes each message. The share of errors that are the gap, plain against coaxed, shows how much prompting closes and how much is left for post-training.
