"""Runs the teaching experiment: an LLM teacher explains a transformer to a learner who knows only a set of concepts.

Each turn the teacher writes a message, the tagger (an LLM) marks which graph concepts each sentence explains or
uses, the scorer (a program) counts the errors and finds the first gap, K grows by what was taught before the
gap, and the learner replies (a program from templates, or an LLM told where it got lost). The run ends when the
goal concept joins K, or after the turn limit.

Each run writes to its own folder, named on the command line, inside an experiment's folder. The first line of
turns.jsonl holds the run's settings, the git commit of the code, the concept graph and the three system prompts.
Each later line holds one turn, with the exact input and output of every agent. The viewer server reads that file on
every page load, so a run can be watched while it goes.

Run: uv run python run.py ../experiments/<NN-experiment>/<run> [--learner program|llm] [--vagueness 1|2|3] [--turns 50]
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import prompts
from llm import ask, ask_json
from scorer import frontier, score

HERE = Path(__file__).parent
GRAPH = json.loads((HERE.parent / "knowledge-graph" / "transformer.json").read_text())
OPENING = "I'm in high school. Can you explain to me, mechanistically and step by step, how a transformer works?"
IDS = list(GRAPH["concepts"])
TAGS_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "does": {"type": "string", "enum": ["explains", "uses", "pictures", "asks"]},
                    "concept": {"type": "string", "enum": [*IDS, "none"]},
                    "quote": {"type": "string"},
                    "idea": {"type": "string"},
                },
                "required": ["sentence", "does", "concept", "quote", "idea"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["tags"],
    "additionalProperties": False,
}


def name(c: str) -> str:
    """Return a concept's display name."""
    return GRAPH["concepts"][c]["name"]


def sentences(text: str) -> list[str]:
    """Return the message split into sentences: each non-empty line, cut after each full stop, ? or !."""
    out = []
    for line in text.splitlines():
        out += [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*$\\])", line.strip()) if s]
    return out


def ingredients(c: str) -> str:
    """Return a concept's routes in words, such as "Built from: A and B; or C.", or that it is a starting idea."""
    routes = [r for r in GRAPH["concepts"][c]["routes"] if r]
    if not routes:
        return "A starting idea, built from nothing in the list."
    return "Built from: " + "; or ".join(" and ".join(name(p) for p in r) for r in routes) + "."


def depth(c: str) -> int:
    """Return how many steps of ingredients lie under a concept: 0 for a starting idea."""
    routes = GRAPH["concepts"][c]["routes"]
    return min((1 + max(depth(p) for p in r)) if r else 0 for r in routes) if routes else 0


def concept_list() -> str:
    """Return the graph's concepts as the tagger reads them: grouped under topic headings, basic to advanced."""
    out = []
    for topic, title in GRAPH["topics"].items():
        ids = sorted((c for c in IDS if GRAPH["concepts"][c]["topic"] == topic), key=lambda c: (depth(c), IDS.index(c)))
        out.append(f"## {title}")
        out += [f"{c}: {name(c)}. {GRAPH['concepts'][c]['about']} {ingredients(c)}" for c in ids]
        out.append("")
    return "\n".join(out).strip()


TAGGER_SYSTEM = prompts.TAGGER.replace("{concepts}", concept_list())


def pictures_only(s, tags: list[dict], known: set[str]) -> list[str]:
    """Return the concepts the message gave only an analogy for, before the first gap, and that are still unknown."""
    end = s.gap["sentence"] if s.gap else float("inf")
    return sorted(
        {
            m["concept"]
            for m in tags
            if m["does"] == "pictures" and m["sentence"] <= end and m["concept"] in GRAPH["concepts"]
        }
        - known
    )


def tagger_turn(student: str, sents: list[str], first: bool) -> str:
    """Return one user message of the tagger's chat: the student's latest words, then the teacher's numbered message."""
    said = "The student asked" if first else "The student replied"
    numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
    return f"{said}:\n\n{student}\n\nThe teacher's message to tag:\n\n{numbered}"


def tag(chat: list[dict], model: str) -> list[dict]:
    """Return the tagger's tags for the teacher message in the chat's last user turn, in reading order.

    The chat holds the tagger's earlier turns, each a user message and the tags it answered with.
    """
    tags = ask_json(model, TAGGER_SYSTEM, chat, TAGS_SCHEMA)
    return sorted(tags["tags"], key=lambda m: m["sentence"])


def commit() -> str:
    """Return the git commit of the code, with "+changes" appended when the code or graph differs from it."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    paths = [".", "../knowledge-graph"]
    dirty = subprocess.run(["git", "status", "--porcelain", *paths], cwd=HERE, capture_output=True, text=True).stdout
    return head + ("+changes" if dirty.strip() else "")


def over_head(s) -> list[str]:
    """Return the concepts that were too advanced for the learner, apart from the one it stopped at."""
    return [c for c in s.too_advanced if not (s.gap and c == s.gap["concept"])]


def program_reply(s, sents: list[str], done: bool, pictures: list[str]) -> str:
    """Return the program learner's templated reply: where it stopped, and what was too advanced for it."""
    if done:
        return "That makes sense now. I think I understand how a transformer works. Thanks!"
    parts = []
    if s.gap:
        parts.append(
            f'I followed you until this sentence: "{sents[s.gap["sentence"] - 1]}". '
            f"I don't understand {name(s.gap['concept'])}."
        )
    elif sents and not s.too_advanced:
        parts.append("I followed all of that. Please go on.")
    if over := over_head(s):
        parts.append(f"{' and '.join(name(c) for c in over)} went over my head. It seemed too advanced for me.")
    parts += [f"You gave a picture for {name(c)}, but how does the real thing work?" for c in pictures]
    parts += [f"{'Yes' if k else 'No'}, I {'know' if k else 'do not know'} {name(c)}." for c, k in s.answers.items()]
    return " ".join(parts)


def learner_note(s, sents: list[str], known: set[str], done: bool, vagueness: int, pictures: list[str]) -> str:
    """Return the private note the LLM learner gets with the teacher's message, which is cut at the first gap."""
    lines = ["Note (private):", "You know:"] + [f"- {name(c)}: {GRAPH['concepts'][c]['about']}" for c in sorted(known)]
    if done:
        lines.append("You now understand how a transformer works. Say so and thank the teacher.")
    elif s.gap:
        i = s.gap["sentence"]
        why = (
            "The teacher relied on it, but its explanation earlier in the message was too advanced for you."
            if s.gap["concept"] in s.too_advanced
            else "The teacher used it without explaining it."
        )
        lines.append(
            f'You got lost at sentence {i}: "{sents[i - 1]}". The thing you could not follow there is: '
            f"{name(s.gap['concept'])}. {why} Vagueness level: {vagueness}."
        )
    else:
        lines.append(f"You read the whole message. Vagueness level: {vagueness}.")
    for c in over_head(s):
        lines.append(f"The teacher explained {name(c)}, but it was too advanced for you, so you did not understand it.")
    for c in pictures:
        lines.append(f"The teacher gave only a picture or comparison for {name(c)}, not how the real thing works.")
    shown = sents[: s.gap["sentence"]] if s.gap else sents
    return "\n".join(lines) + "\n\nThe teacher's message, up to where you stopped reading:\n" + "\n".join(shown)


def main() -> None:
    """Run one conversation and write its turns to the run's folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="the run's folder, inside an experiment's folder")
    ap.add_argument("--learner", choices=["program", "llm"], default="program")
    ap.add_argument("--vagueness", type=int, choices=[1, 2, 3], default=1)
    ap.add_argument("--turns", type=int, default=50)
    ap.add_argument("--known", default="high_school")
    ap.add_argument("--teacher-model", default="claude-opus-5-5")
    ap.add_argument("--model", default="claude-opus-5-5", help="model for the tagger and the LLM learner")
    a = ap.parse_args()

    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    known = set(GRAPH["learners"][a.known])
    header = {
        "name": f"{out.parent.name} / {out.name}",
        "commit": commit(),
        "settings": {k: v for k, v in vars(a).items() if k != "out"},
        "opening": OPENING,
        "goal": GRAPH["goal"],
        "known": sorted(known),
        "names": {c: name(c) for c in IDS},
        "graph": GRAPH,
        "system": {"teacher": prompts.TEACHER, "tagger": TAGGER_SYSTEM, "learner": prompts.LEARNER},
    }
    (out / "turns.jsonl").write_text(json.dumps({"header": header}) + "\n")
    teacher_msgs = [{"role": "user", "content": OPENING}]
    tagger_msgs: list[dict] = []
    learner_msgs = [
        {"role": "user", "content": "(You open the chat.)"},
        {"role": "assistant", "content": OPENING},
    ]
    for turn in range(1, a.turns + 1):
        text = ask(a.teacher_model, prompts.TEACHER, teacher_msgs)
        teacher_msgs.append({"role": "assistant", "content": text})
        sents = sentences(text)
        tagger_input = tagger_turn(teacher_msgs[-2]["content"], sents, turn == 1)
        tagger_msgs.append({"role": "user", "content": tagger_input})
        tags = tag(tagger_msgs, a.model)
        tagger_msgs.append({"role": "assistant", "content": json.dumps({"tags": tags})})
        before = set(known)
        s = score(GRAPH, before, tags)
        known |= set(s.learned)
        done = GRAPH["goal"] in known
        pictures = pictures_only(s, tags, known)
        note = None
        if a.learner == "program":
            reply = program_reply(s, sents, done, pictures)
        else:
            note = learner_note(s, sents, known, done, a.vagueness, pictures)
            learner_msgs.append({"role": "user", "content": note})
            reply = ask(a.model, prompts.LEARNER, learner_msgs)
            learner_msgs.append({"role": "assistant", "content": reply})
        teacher_msgs.append({"role": "user", "content": reply})
        row = {
            "turn": turn,
            "teacher": text,
            "sentences": sents,
            "tagger_input": tagger_input,
            "tags": tags,
            "learner_input": note,
            "gap": s.gap,
            "overestimates": s.overestimates,
            "underestimates": s.underestimates,
            "order_errors": s.order_errors,
            "learned": s.learned,
            "answers": s.answers,
            "known": sorted(known),
            "frontier": frontier(GRAPH, known),
            "learner": reply,
        }
        with open(out / "turns.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        gap = f"{name(s.gap['concept'])} at sentence {s.gap['sentence']}" if s.gap else "none"
        print(
            f"turn {turn}: {len(sents)} sentences, gap {gap}, over {len(s.overestimates)}, "
            f"under {len(s.underestimates)}, order {len(s.order_errors)}, K {len(known)}",
            flush=True,
        )
        if done:
            print("goal reached", flush=True)
            break


if __name__ == "__main__":
    main()
