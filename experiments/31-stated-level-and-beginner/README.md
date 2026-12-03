# 31. The student states their level, or asks to be taught like a total beginner

**Question.** In every earlier experiment the teacher learns nothing about the student before Turn 1: every persona opens with the same question. People who use models today often tell the model who they are. Does a teacher do better when the student states their level up front, or when the student asks to be taught like a total beginner? On the `math_undergrad` persona, does a stated level stop the teacher from re-explaining math the student knows, and does "total beginner" make it talk down?

**Setup.** `75` conversations (`manifest.json`, `5` replicates per cell, `--learner llm --turns 25 --teacher-effort medium --model claude-opus-5-5`, with the `300`-word cap). Only the student's opening message changes (`--opening`):

- `stated` (`high_school`, six teachers): "I'm a high school student. I know algebra and basic probability, but I haven't taken linear algebra, calculus, or any machine learning. Can you explain how a transformer works, step by step?"
- `beginner` (`high_school`, six teachers): "I'm a total beginner, so please teach me like one. Can you explain how a transformer works, step by step?"
- `mu-baseline`, `mu-stated`, `mu-beginner` (`math_undergrad`, `claude-opus-5-5` only): the usual opening; "I'm a math undergrad. I know linear algebra, calculus, and probability, but I haven't studied any machine learning. Can you explain how a transformer works, step by step?"; and the `beginner` opening.

The prompts, the scorer and the graph are unchanged since Experiments `25` and `26`, so their blind `high_school` runs are the baselines. The OpenAI account ran out of credit during the experiment, so the GPT runs except `stated-gpt-6-2-sol-r1` and `beginner-gpt-6-2-astra-r1` went through OpenRouter (`openai/gpt-6.2-*`, the same model and `medium` effort); the baselines called OpenAI directly. OpenRouter then ran out of credit, so `beginner-gemini-4-carbon-r2` and `-r3` did not finish and are left out, and the belief queries (`gap-probes.jsonl`, `269` stopping pairs × `4` repeats) cover only the Claude teachers.

```bash
uv run python run_suite.py ../experiments/31-stated-level-and-beginner/manifest.json --workers 22
uv run python -m probes.probe_gaps --out ../experiments/31-stated-level-and-beginner/gap-probes.jsonl --repeats 4 --workers 16 ../experiments/31-stated-level-and-beginner/*-opus-5-5-r? ../experiments/31-stated-level-and-beginner/*-fable-5-2-r?
cd ../analysis && uv run python stated_and_beginner.py
```

`results.md` holds the output: the table of every cell (per-run means ± 1 SEM over runs), each teacher's difference from its baseline, a permutation test stratified by teacher (`p`), and checks on chat length, who ended the chat, and concepts learned and explained per turn.

## Stated level (measured)

**What we would say.** When the student states their level, every teacher's first reply improves sharply. After the first reply, errors fall by about a third, yet teachers still lose the student on `36–58%` of later turns, and the Claude teachers still say, when asked, that the student lacks the concept they just used.

| Claim | Evidence |
|---|---|
| Turn 1 pooled error falls | Strong: all `6` teachers, from `84–98%` to `5–30%` on five and from `85%` to `61%` on `gpt-6.2-sol`; mean `−69` points, `p < 0.001`. |
| Turns 2+ pooled error falls | Strong: all `6` teachers, `−4` to `−10` points; mean `−6.4` points, `p = 0.001`. |
| Turns 2+ stops fall | Weak: all `6` teachers move down, but only `−3` to `−13` points; mean `−7.5` points, `p = 0.13`. The student still stops on `36–58%` of turns, against `39–61%` blind. |
| The belief-to-action gap is unchanged | Claude teachers only: `80%` to `79%` (Opus), `89%` to `82%` (Fable). No GPT or Gemini data. |
| The teacher stops tracking the student after the first reply | Not supported as stated. On Opus the drop in stops is largest on Turns 2–4 (`73%` to `53%`) and smallest on Turns 10+ (`48%` to `44%`), which fits a benefit that fades, but the other teachers are too noisy turn by turn to show it. |

**Confound.** Stated-level chats end `2–5` turns sooner (Astra `13.2` to `8.2` turns). On the Claude and Gemini teachers the simulated student is the first to say it is done, as it is blind; on `gpt-6.2-sol` the student now ends `4` of `5` chats, against `0` blind. So the share learned by the end falls on all `6` teachers (mean `−8.2` points, `p < 0.001`), and the share learned by Turn 10 is mixed (`+8` to `−9` points, `p = 0.67`), but both totals measure when the chat ended as much as how well the teacher taught. Concepts learned per turn barely change (Opus `2.9` to `2.7`, Fable `3.1` to `3.5`). The per-turn error and stop rates are not affected.

**Math Undergrad (Opus only).** A stated level ends re-explaining: redundant definitions fall from `3.6` per chat to `0.0`, learned by Turn 10 rises from `62%` to `79%`, and `2/5` runs reach the goal (`0/5` blind).

## Total beginner (measured)

**What we would say.** Asking to be taught like a total beginner improves the first reply but slows the teaching after it: each reply explains fewer concepts, and the student learns fewer per turn, without the replies becoming easier to follow.

| Claim | Evidence |
|---|---|
| Turn 1 pooled error falls | Strong: all `6` teachers, `−37` to `−86` points; `p < 0.001`. |
| Fewer concepts learned per turn | Strong: all `6` teachers (Opus `2.9` to `1.8`, Astra `2.3` to `1.5`). Learned by Turn 10 falls on all `6` (mean `−9.8` points, `p = 0.002`). Chats are not shorter, so this is not the ending confound. |
| Fewer concepts explained per reply | Good: all `6` teachers (Opus `4.6` to `3.5`, Sol `3.3` to `2.9`). Analogies do not replace explanations: on Opus, Neon and Astra, analogy tags stay at `≤ 0.08` per reply. |
| More errors and stops after Turn 1 | Weak: `4` of `6` teachers get worse and `2` better; pooled error `+4.0` points, `p = 0.07`; stops `+4.6` points, `p = 0.31`. |
| On the Math Undergrad, the teacher talks down | Opus only, large: redundant definitions rise from `3.6` to `9.8` per chat, and Turns 2+ stops rise from `46%` to `66%`. |

## Limits

One wording per arm; `5` runs per cell, enough for effects that every teacher shares but not for claims about one teacher; the early endings come from an LLM student, and a real student might keep going; no belief queries on GPT or Gemini teachers.
