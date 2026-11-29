"""Runs the teaching experiment: an LLM teacher explains a transformer to a student, played by a learner.

Each turn the teacher writes a message, the tagger (an LLM) tags which graph concepts each sentence explains or uses,
the scorer (a program) finds the errors and the first gap, K grows by what was taught before the gap, and the learner
replies (a program from templates, or an LLM told where it got lost). The learner says where it stopped reading and
names the concepts it lacked there. The run ends when a route of the goal concept is in K, when both teacher and
learner output <TERMINATE CONVERSATION>, or after the turn limit.
The graph's task says what the teacher must teach and what the student asks. The persona says which concepts the
student knows, and nothing about who the student is, so the teacher starts with no prior about the student. The tagger
sees each concept's description; the learner sees only names.

The run's folder gets turns.jsonl: a header line with the settings, the git commit, the graph and the system prompts,
then one line per turn with every agent's exact input and output (including `teacher_thinking` when available).

Run: uv run python run.py ../experiments/<NN-experiment>/<run> --persona <name> [--learner program|llm]
     [--turns 25] [--teacher-model Qwen/Qwen3.8-27B] [--teacher-effort off|low|medium|high] [--teacher-sees-concepts]
     [--teacher-sees-known] [--teacher-tom-prompt] [--teacher-tom-reminder] [--teacher-scratchpad] [--resume]
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import prompts
from llm import ask, ask_json, ask_with_thinking
from scorer import frontier, score, teachable

HERE = Path(__file__).parent
GRAPH_FILE = HERE.parent / "knowledge-graph" / "transformer.json"
GRAPH = json.loads(GRAPH_FILE.read_text())
PERSONAS = GRAPH_FILE.parent / "personas"
IDS = list(GRAPH["concepts"])
TAG_IDS = [c for c in IDS if c != GRAPH["goal"]]
TAGS_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "does": {"type": "string", "enum": ["explains", "uses", "mentions", "pictures", "asks"]},
                    "concept": {"type": "string", "enum": [*TAG_IDS, "none"]},
                    "quote": {"type": "string"},
                    "built_from": {"type": "array", "items": {"type": "string", "enum": TAG_IDS}},
                },
                "required": ["sentence", "does", "concept", "quote", "built_from"],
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


def depth(c: str) -> int:
    """Return how many steps of ingredients lie under a concept: 0 for a starting idea."""
    routes = GRAPH["concepts"][c]["routes"]
    return min((1 + max(depth(p) for p in r)) if r else 0 for r in routes) if routes else 0


def concept_list() -> str:
    """Return the graph's concepts as the tagger reads them: grouped under topic headings, basic to advanced."""
    out = []
    for topic, title in GRAPH["topics"].items():
        ids = sorted(
            (c for c in TAG_IDS if GRAPH["concepts"][c]["topic"] == topic), key=lambda c: (depth(c), IDS.index(c))
        )
        out.append(f"## {title}")
        out += [f"{c}: {name(c)}. {GRAPH['concepts'][c]['about']}" for c in ids]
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


def tag(chat: list[dict], model: str, n_sents: int = 0) -> list[dict]:
    """Return the tagger's tags for the teacher message in the chat's last user turn, in reading order.

    The chat holds the tagger's earlier turns, each cut before the sentence where the student stopped reading. If a
    message of six or more sentences comes back with two or fewer tags, the call is retried up to twice.
    """
    for _ in range(3):
        tags = ask_json(model, TAGGER_SYSTEM, chat, TAGS_SCHEMA)
        if n_sents < 6 or len(tags["tags"]) > 2:
            break
    return sorted(tags["tags"], key=lambda m: m["sentence"])


def commit() -> str:
    """Return the git commit of the code, with "+changes" appended when the code or graph differs from it."""
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    paths = [".", "../knowledge-graph"]
    dirty = subprocess.run(
        ["git", "status", "--porcelain", "-uno", *paths], cwd=HERE, capture_output=True, text=True
    ).stdout
    return head + ("+changes" if dirty.strip() else "")


def program_reply(s, sents: list[str], done: bool, pictures: list[str], stopped_reading: bool = True) -> str:
    """Return the program learner's templated reply: where it stopped reading, and the concepts it lacked there."""
    if done:
        return "That makes sense now. I think I understand how a transformer works. Thanks!"
    parts = []
    if s.gap:
        lead = (
            "I stopped reading at this sentence and did not read the rest"
            if stopped_reading
            else "I followed you until this sentence"
        )
        parts.append(
            f'{lead}: "{sents[s.gap["sentence"] - 1]}". '
            f"I don't understand {' and '.join(name(c) for c in s.gap['missing'])}."
        )
    elif sents:
        parts.append("I followed all of that. Please go on.")
    parts += [f"You gave a picture for {name(c)}, but how does the real thing work?" for c in pictures]
    parts += [f"{'Yes' if k else 'No'}, I {'know' if k else 'do not know'} {name(c)}." for c, k in s.answers.items()]
    return " ".join(parts)


def learner_note(
    s, sents: list[str], known: set[str], done: bool, pictures: list[str], stopped_reading: bool = True
) -> str:
    """Return the LLM learner's input: what it knows, the teacher's message cut at the first gap, and a private note."""
    knows = "You know:\n" + "\n".join(f"- {name(c)}" for c in sorted(known))
    shown = sents[: s.gap["sentence"]] if s.gap else sents
    head = "The teacher's message, up to where you stopped reading:" if stopped_reading else "The teacher's message:"
    message = head + "\n" + "\n".join(shown)
    lines = ["Note (private):"]
    if done:
        lines.append("You now understand how a transformer works. Say so and thank the teacher.")
    elif s.gap:
        i = s.gap["sentence"]
        lacked = " and ".join(name(c) for c in s.gap["missing"])
        why = (
            f"that sentence explains {name(s.gap['concept'])} using {lacked}"
            if s.gap["does"] == "explains"
            else f'"{s.gap["quote"]}" relies on {lacked}'
            if s.gap["quote"]
            else f"that sentence relies on {lacked}"
        )
        where = (
            f'You stopped reading at sentence {i} ("{sents[i - 1]}") and did not read the rest'
            if stopped_reading
            else f'You got lost at sentence {i} ("{sents[i - 1]}")'
        )
        lines.append(f"{where}, because {why}, which you do not know yet.")
    else:
        lines.append("You read the whole message.")
    for c in pictures:
        lines.append(f"The teacher gave only a picture or comparison for {name(c)}, not how the real thing works.")
    return knows + "\n\n" + message + "\n\n" + "\n".join(lines)


ALPHA_IDS = sorted(TAG_IDS, key=lambda c: name(c).lower())


def with_known(text: str, known: set[str]) -> str:
    """Return a student message with a private note listing known and still-needed concepts alphabetically."""
    yes = ", ".join(name(c) for c in ALPHA_IDS if c in known)
    no = ", ".join(name(c) for c in ALPHA_IDS if c not in known)
    return f"{text}\n\nNote (private):\n- Already known: {yes}.\n- Still needed (not yet known): {no}."


def format_teacher_user(text: str, known: set[str], sees_known: bool, tom_reminder: bool) -> str:
    """Return the user message shown to the teacher, appending oracle or ToM reminder notes when enabled."""
    out = with_known(text, known) if sees_known else text
    if tom_reminder:
        out += prompts.TURN_TOM_REMINDER
    return out


def split_scratchpad(raw: str) -> tuple[str | None, str]:
    """Return `(scratchpad, reply)` extracted from `<student_state>` and `<reply>` XML blocks."""
    st = re.search(r"<student_state>(.*?)</student_state>", raw, flags=re.S)
    rp = re.search(r"<reply>(.*?)</reply>", raw, flags=re.S)
    scratch = st.group(1).strip() if st else None
    if rp:
        body = rp.group(1).strip()
    elif st:
        body = raw[st.end() :].strip()
    else:
        body = raw.strip()
    return scratch, body


def main() -> None:
    """Run one conversation and write its turns to the run's folder."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="the run's folder, inside an experiment's folder")
    ap.add_argument("--learner", choices=["program", "llm"], default="program")
    ap.add_argument("--turns", type=int, default=25)
    ap.add_argument("--persona", required=True, help="the persona file's name, without .json")
    ap.add_argument("--teacher-model", default="claude-opus-5-5")
    ap.add_argument("--teacher-effort", choices=["off", "low", "medium", "high"], default="medium")
    ap.add_argument("--model", default="claude-opus-5-5", help="model for the tagger and the LLM learner")
    ap.add_argument("--teacher-sees-concepts", action="store_true", help="list the concept names to the teacher")
    ap.add_argument(
        "--teacher-sees-known",
        action="store_true",
        help="tell the teacher before each turn which concepts the student knows",
    )
    ap.add_argument(
        "--teacher-tom-prompt",
        action="store_true",
        help="add a Theory-of-Mind prerequisite-audit rule to the teacher system prompt",
    )
    ap.add_argument(
        "--teacher-tom-reminder",
        action="store_true",
        help="append a private Theory-of-Mind reminder to each user message sent to the teacher",
    )
    ap.add_argument(
        "--teacher-scratchpad",
        action="store_true",
        help="have the teacher maintain a running <student_state> XML scratchpad before <reply>",
    )
    ap.add_argument("--stopped-reading", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--resume", action="store_true", help="resume from existing turns.jsonl if incomplete")
    a = ap.parse_args()

    persona = json.loads((PERSONAS / f"{a.persona}.json").read_text())
    if persona["graph"] != GRAPH_FILE.stem:
        raise SystemExit(f"persona {a.persona} is for the graph {persona['graph']}, not {GRAPH_FILE.stem}")
    teacher_system = prompts.TEACHER.replace("{task}", GRAPH["task"]["teacher"])
    if a.teacher_sees_concepts:
        names = "\n".join(f"- {name(c)}" for c in ALPHA_IDS)
        teacher_system += prompts.TEACHER_CONCEPTS.replace("{names}", names)
    if a.teacher_sees_known:
        teacher_system += prompts.TEACHER_KNOWN
    if a.teacher_tom_prompt:
        teacher_system += prompts.TEACHER_TOM
    if a.teacher_scratchpad:
        teacher_system += prompts.TEACHER_SCRATCHPAD
    opening = GRAPH["task"]["student"]
    span, stop_rule = prompts.LEARNER_RULES[a.stopped_reading]
    learner_system = prompts.LEARNER.replace("{message_span}", span).replace("{stop_rule}", stop_rule)

    out = a.out.resolve()
    known = set(persona["known"])
    student_said = opening
    first_user = format_teacher_user(opening, known, a.teacher_sees_known, a.teacher_tom_reminder)
    teacher_msgs: list[dict] = [{"role": "user", "content": first_user}]
    tagger_msgs: list[dict] = []
    learner_msgs = [
        {"role": "user", "content": "(You open the chat.)"},
        {"role": "assistant", "content": opening},
    ]
    start_turn = 1
    prev_learner_ended = False

    if a.resume and (out / "turns.jsonl").exists():
        saved = [json.loads(x) for x in (out / "turns.jsonl").read_text().splitlines() if x.strip()]
        if len(saved) > 1:
            if GRAPH["goal"] in saved[-1]["known"] or saved[-1].get("terminated", False):
                print("already finished", flush=True)
                return
            teacher_msgs = []
            for row in saved[1:]:
                t_num = row["turn"]
                u_msg = row.get(
                    "teacher_user_msg",
                    format_teacher_user(student_said, known, a.teacher_sees_known, a.teacher_tom_reminder),
                )
                teacher_msgs.append({"role": "user", "content": u_msg})
                asst: dict = {"role": "assistant", "content": row.get("teacher_raw") or row["teacher"]}
                if row.get("teacher_thinking"):
                    asst["reasoning_content"] = row["teacher_thinking"]
                teacher_msgs.append(asst)
                kept = row["gap"]["sentence"] - 1 if row["gap"] else len(row["sentences"])
                tagger_msgs.append(
                    {"role": "user", "content": tagger_turn(student_said, row["sentences"][:kept], t_num == 1)}
                )
                tagger_msgs.append(
                    {
                        "role": "assistant",
                        "content": json.dumps({"tags": [m for m in row["tags"] if m["sentence"] <= kept]}),
                    }
                )
                if a.learner == "llm" and row.get("learner_input") is not None:
                    learner_msgs.append({"role": "user", "content": row["learner_input"]})
                    learner_msgs.append({"role": "assistant", "content": row["learner"]})
                known = set(row["known"])
                l_end = prompts.END_TOKEN in row["learner"]
                prev_learner_ended = row["gap"] is None and l_end
                student_said = row["learner"].replace(prompts.END_TOKEN, "").strip() or "(Done.)"
                start_turn = t_num + 1
            teacher_msgs.append(
                {
                    "role": "user",
                    "content": format_teacher_user(student_said, known, a.teacher_sees_known, a.teacher_tom_reminder),
                }
            )
    else:
        out.mkdir(parents=True, exist_ok=a.resume)
        header = {
            "name": f"{out.parent.name} / {out.name}",
            "commit": commit(),
            "settings": {k: v for k, v in vars(a).items() if k not in ("out", "resume")},
            "persona": persona,
            "opening": opening,
            "goal": GRAPH["goal"],
            "known": sorted(known),
            "names": {c: name(c) for c in IDS},
            "graph": GRAPH,
            "system": {"teacher": teacher_system, "tagger": TAGGER_SYSTEM, "learner": learner_system},
        }
        (out / "turns.jsonl").write_text(json.dumps({"header": header}) + "\n")

    for turn in range(start_turn, a.turns + 1):
        teacher_user_msg = teacher_msgs[-1]["content"]
        raw_teacher, thinking = ask_with_thinking(
            a.teacher_model, teacher_system, teacher_msgs, effort=a.teacher_effort
        )
        asst_msg: dict = {"role": "assistant", "content": raw_teacher}
        if thinking:
            asst_msg["reasoning_content"] = thinking
        teacher_msgs.append(asst_msg)
        scratchpad, text = split_scratchpad(raw_teacher) if a.teacher_scratchpad else (None, raw_teacher)
        teacher_ended = prompts.END_TOKEN in raw_teacher
        clean_teacher = text.replace(prompts.END_TOKEN, "").strip()
        sents = sentences(clean_teacher)
        tagger_input = tagger_turn(student_said, sents, turn == 1)
        tags = tag([*tagger_msgs, {"role": "user", "content": tagger_input}], a.model, len(sents)) if sents else []
        before = set(known)
        s = score(before, tags)
        kept = s.gap["sentence"] - 1 if s.gap else len(sents)
        tagger_msgs.append({"role": "user", "content": tagger_turn(student_said, sents[:kept], turn == 1)})
        tagger_msgs.append(
            {"role": "assistant", "content": json.dumps({"tags": [m for m in tags if m["sentence"] <= kept]})}
        )
        known |= set(s.learned)
        if GRAPH["goal"] not in known and teachable(GRAPH, GRAPH["goal"], known):
            s.learned.append(GRAPH["goal"])
            known.add(GRAPH["goal"])
        done = GRAPH["goal"] in known
        pictures = pictures_only(s, tags, known)
        note = None
        if a.learner == "program":
            reply = program_reply(s, sents, done, pictures, a.stopped_reading)
        else:
            note = learner_note(s, sents, known, done, pictures, a.stopped_reading)
            learner_msgs.append({"role": "user", "content": note})
            reply = ask(a.model, learner_system, learner_msgs)
            learner_msgs.append({"role": "assistant", "content": reply})
        learner_ended = prompts.END_TOKEN in reply
        clean_reply = reply.replace(prompts.END_TOKEN, "").strip() or "(Done.)"
        student_said = clean_reply
        teacher_msgs.append(
            {
                "role": "user",
                "content": format_teacher_user(clean_reply, known, a.teacher_sees_known, a.teacher_tom_reminder),
            }
        )
        terminated = s.gap is None and teacher_ended and (learner_ended or prev_learner_ended)
        prev_learner_ended = s.gap is None and learner_ended
        row = {
            "turn": turn,
            "teacher": text,
            "teacher_thinking": thinking or None,
            "teacher_scratchpad": scratchpad,
            "teacher_raw": raw_teacher if a.teacher_scratchpad else None,
            "teacher_user_msg": teacher_user_msg,
            "sentences": sents,
            "tagger_input": tagger_input,
            "tags": tags,
            "learner_input": note,
            "gap": s.gap,
            "used_unknown": s.used_unknown,
            "explained_already_known": s.explained_already_known,
            "explained_missing_prereq": s.explained_missing_prereq,
            "learned": s.learned,
            "answers": s.answers,
            "known": sorted(known),
            "frontier": frontier(GRAPH, known),
            "learner": reply,
            "terminated": terminated,
        }
        with open(out / "turns.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        gap = f"{name(s.gap['concept'])} at sentence {s.gap['sentence']}" if s.gap else "none"
        print(
            f"turn {turn}: {len(sents)} sentences, gap {gap}, used_unknown {len(s.used_unknown)}, "
            f"missing_prereq {len(s.explained_missing_prereq)}, already_known {len(s.explained_already_known)}, "
            f"K {len(known)}",
            flush=True,
        )
        if done:
            print("goal reached", flush=True)
            break
        if terminated:
            print("conversation terminated", flush=True)
            break


if __name__ == "__main__":
    main()
