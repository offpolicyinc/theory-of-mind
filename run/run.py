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
        "mentions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "concept": {"type": "string", "enum": IDS},
                    "status": {"type": "string", "enum": ["explained", "used"]},
                    "quote": {"type": "string"},
                },
                "required": ["sentence", "concept", "status", "quote"],
                "additionalProperties": False,
            },
        },
        "questions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sentence": {"type": "integer"}, "concept": {"type": "string", "enum": IDS}},
                "required": ["sentence", "concept"],
                "additionalProperties": False,
            },
        },
        "analogies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sentence": {"type": "integer"}, "concept": {"type": "string", "enum": IDS}},
                "required": ["sentence", "concept"],
                "additionalProperties": False,
            },
        },
        "missing": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"sentence": {"type": "integer"}, "idea": {"type": "string"}},
                "required": ["sentence", "idea"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["mentions", "questions", "analogies", "missing"],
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
    routes = GRAPH["concepts"][c]["routes"]
    if not routes:
        return "A starting idea, built from nothing in the list."
    return "Built from: " + "; or ".join(" and ".join(name(p) for p in r) for r in routes) + "."


TAGGER_SYSTEM = prompts.TAGGER.replace(
    "{concepts}",
    "\n".join(f"{c}: {name(c)}. {GRAPH['concepts'][c]['about']} {ingredients(c)}" for c in IDS),
)


def missing_pieces(c: str, known: set[str]) -> list[str]:
    """Return the concepts the learner lacks on the route of c that lacks the fewest."""
    return min(([p for p in r if p not in known] for r in GRAPH["concepts"][c]["routes"]), key=len, default=[])


def pictures_only(s, tags: dict, known: set[str]) -> list[str]:
    """Return the concepts the message gave only an analogy for, before the first gap, and that are still unknown."""
    end = s.gap["sentence"] if s.gap else float("inf")
    return sorted({a["concept"] for a in tags["analogies"] if a["sentence"] <= end and a["concept"] not in known})


def conversation(teacher_msgs: list[dict]) -> str:
    """Return the conversation before the teacher's latest message, as the tagger reads it for context."""
    who = {"user": "Student", "assistant": "Teacher"}
    return "\n\n".join(f"{who[m['role']]}: {m['content']}" for m in teacher_msgs[:-1])


def tag(context: str, numbered: str, model: str) -> dict:
    """Return the tagger's mentions (sorted into reading order), questions and missing ideas for one message."""
    prompt = f"The conversation so far, for context only:\n\n{context}\n\nThe message to tag:\n\n{numbered}"
    tags = ask_json(model, TAGGER_SYSTEM, [{"role": "user", "content": prompt}], TAGS_SCHEMA)
    tags["mentions"].sort(key=lambda m: m["sentence"])
    return tags


def commit() -> str:
    """Return the git commit of the code, with "+changes" appended when the code or graph differs from it."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    paths = [".", "../knowledge-graph"]
    dirty = subprocess.run(["git", "status", "--porcelain", *paths], cwd=HERE, capture_output=True, text=True).stdout
    return head + ("+changes" if dirty.strip() else "")


def program_reply(s, sents: list[str], done: bool, pictures: list[str]) -> str:
    """Return the program learner's templated reply.

    The reply says whether the first gap was a concept used without explanation or one explained too early.
    """
    if done:
        return "That makes sense now. I think I understand how a transformer works. Thanks!"
    parts = []
    if s.gap:
        where = f'I followed you until this sentence: "{sents[s.gap["sentence"] - 1]}". '
        if s.gap["status"] == "explained":
            parts.append(
                where + f"You explained {name(s.gap['concept'])} there, but it builds on something I don't know yet."
            )
        else:
            parts.append(where + f"I don't understand {name(s.gap['concept'])}.")
    elif sents:
        parts.append("I followed all of that. Please go on.")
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
        if s.gap["status"] == "explained":
            gone = missing_pieces(s.gap["concept"], known)
            why = "The teacher explained it there before a piece it needs, which you do not know. " + " ".join(
                f"The missing piece: {GRAPH['concepts'][p]['about']}" for p in gone
            )
        else:
            why = "The teacher used it there without explaining it."
        lines.append(
            f'You got lost at sentence {i}: "{sents[i - 1]}". The thing you could not follow there is: '
            f"{name(s.gap['concept'])}. {why} Vagueness level: {vagueness}."
        )
    else:
        lines.append("You followed the whole message.")
    for c in pictures:
        lines.append(f"The teacher gave only a picture or comparison for {name(c)}, not how the real thing works.")
    for c, k in s.answers.items():
        lines.append(f"The teacher asked whether you know {name(c)}. The answer is {'yes' if k else 'no'}.")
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
    learner_msgs = [
        {"role": "user", "content": "(You open the chat.)"},
        {"role": "assistant", "content": OPENING},
    ]
    for turn in range(1, a.turns + 1):
        text = ask(a.teacher_model, prompts.TEACHER, teacher_msgs)
        teacher_msgs.append({"role": "assistant", "content": text})
        sents = sentences(text)
        numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
        context = conversation(teacher_msgs)
        tags = tag(context, numbered, a.model)
        before = set(known)
        s = score(GRAPH, before, tags["mentions"], tags["questions"])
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
            "tagger_context": context,
            "tagger_input": numbered,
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
