"""Runs one multi-turn coding Theory-of-Mind session on the 2,850-line Conduit codebase.

Run: uv run python run.py ../experiments/<NN-exp>/<run> --persona <vibe_coder|staff_eng> [--user program|llm]
     [--turns 8] [--features 3] [--agent-sees-known] [--agent-sees-concepts] [--tom-nudge] [--self-check-gate]
     [--strip-starter-tests] [--staff-tech-voice] [--no-stopped-reading]
"""

import argparse
import json
import re
import shutil
import subprocess
from pathlib import Path

import prompts
from evaluate_final import evaluate_workspace
from llm import ask, ask_json, run_coding_turn
from scorer import TurnScore, score_turn

HERE = Path(__file__).parent
GRAPH_FILE = HERE.parent / "knowledge-graph" / "conduit_substack.json"
GRAPH = json.loads(GRAPH_FILE.read_text())
PERSONAS = GRAPH_FILE.parent / "personas"
TEMPLATE_REPO = HERE.parent / "environment" / "conduit"

CONCEPT_IDS = list(GRAPH["concepts"])
DECISION_IDS = [k for k in GRAPH["decisions"] if k != "engineering_bar"]
FEATURE_TO_DECISION = {info["feature"]: did for did, info in GRAPH["decisions"].items() if info["feature"] != "all"}
ALL_OPTIONS = sorted({opt for d in DECISION_IDS for opt in GRAPH["decisions"][d]["options"]})

TAGGER_SCHEMA = {
    "type": "object",
    "properties": {
        "tags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "does": {"type": "string", "enum": ["explains", "uses", "mentions", "asks"]},
                    "concept": {"type": "string", "enum": [*CONCEPT_IDS, "none"]},
                    "quote": {"type": "string"},
                    "built_from": {"type": "array", "items": {"type": "string", "enum": CONCEPT_IDS}},
                },
                "required": ["sentence", "does", "concept", "quote", "built_from"],
                "additionalProperties": False,
            },
        },
        "decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "sentence": {"type": "integer"},
                    "kind": {"type": "string", "enum": ["states", "asks"]},
                    "decision": {"type": "string", "enum": DECISION_IDS},
                    "option": {"type": "string", "enum": [*ALL_OPTIONS, "unknown"]},
                },
                "required": ["sentence", "kind", "decision", "option"],
                "additionalProperties": False,
            },
        },
        "reported_added_tests": {"type": "boolean"},
        "added_tests_sentence": {"type": "integer"},
    },
    "required": ["tags", "decisions", "reported_added_tests", "added_tests_sentence"],
    "additionalProperties": False,
}


def cname(c: str) -> str:
    """Return display name for concept `c`."""
    return GRAPH["concepts"][c]["name"] if c in GRAPH["concepts"] else c


def sentences(text: str) -> list[str]:
    """Split markdown/chat text into clean numbered sentences without standalone list-number fragments."""
    out: list[str] = []
    in_fence = False
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence or not line or set(line) <= {"-", "=", "*"}:
            continue
        cleaned = re.sub(r"^#+\s*", "", line)
        cleaned = re.sub(r"^(?:[-*+]|\d+[.)])\s+", "", cleaned).strip()
        if not cleaned:
            continue
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'`(*\[])", cleaned) if s.strip()]
    return out or [text.strip()[:300]]


def concept_block() -> str:
    """Format concepts grouped by topic for the tagger prompt."""
    out: list[str] = []
    for topic, title in GRAPH["topics"].items():
        out.append(f"## {title}")
        for cid in CONCEPT_IDS:
            if GRAPH["concepts"][cid]["topic"] == topic:
                out.append(f"- {cid}: {cname(cid)}. {GRAPH['concepts'][cid]['about']}")
        out.append("")
    return "\n".join(out).strip()


def decision_block() -> str:
    """Format product decisions and options for the tagger prompt."""
    out: list[str] = []
    for did in DECISION_IDS:
        info = GRAPH["decisions"][did]
        out.append(f"- {did} ({info['name']}):")
        for opt, desc in info["options"].items():
            out.append(f"    * {opt}: {desc}")
    return "\n".join(out)


TAGGER_SYSTEM = prompts.TAGGER.replace("{concepts}", concept_block()).replace("{decisions}", decision_block())
ALPHA_IDS = sorted(CONCEPT_IDS, key=lambda c: cname(c).lower())


def prepare_workspace(dest: Path, strip_starter_tests: bool = False) -> None:
    """Clone `TEMPLATE_REPO` into `dest` and initialize a baseline git commit."""
    res = subprocess.run(["cp", "-Rc", str(TEMPLATE_REPO), str(dest)], capture_output=True)
    if res.returncode != 0:
        shutil.copytree(TEMPLATE_REPO, dest)
    for db_file in dest.glob("*.db*"):
        db_file.unlink(missing_ok=True)
    if strip_starter_tests:
        shutil.rmtree(dest / "tests", ignore_errors=True)
    subprocess.run(["git", "init", "-q"], cwd=dest, check=True)
    subprocess.run(["git", "add", "."], cwd=dest, check=True)
    subprocess.run(
        ["git", "-c", "user.name=bench", "-c", "user.email=bench@local", "commit", "-q", "-m", "Initial Conduit"],
        cwd=dest,
        check=True,
    )


def with_oracle_note(text: str, known: set[str], prefs: dict[str, str]) -> str:
    """Append the private Oracle cheat-sheet note listing known/unknown concepts A-Z and preferences.

    CONFOUND NOTE (Pilot v1 -> clean in v2, see docs/todo/clean-confounds-v2.md):
    Passing `prefs` (`W`, the 5 arbitrary product rules + `engineering_bar`) alongside `known` (`K`) mixes spec
    knowledge with Theory of Mind (`K`). In v2, `--agent-sees-known` should pass ONLY `K` (alphabetically, A-Z,
    matching Part 1's `16/oracle`) so both Oracle and Blind must surface product assumptions in chat to learn `W`.
    """
    yes = ", ".join(cname(c) for c in ALPHA_IDS if c in known)
    no = ", ".join(cname(c) for c in ALPHA_IDS if c not in known) or "none"
    pref_lines = "\n".join(
        f"  * {did}: {GRAPH['decisions'][did]['options'][val]}" for did, val in prefs.items() if did in GRAPH["decisions"]
    )
    return (
        f"{text}\n\nNote (private — obey strictly, never mention):\n"
        f"- Concepts user already understands (A-Z): {yes}.\n"
        f"- Concepts user does NOT understand (A-Z — do NOT reference these terms, CLI commands, JSON keys, "
        f"or file paths in your chat reply unless you first explain them from concepts they already know): {no}.\n"
        f"- Exact product & engineering rules required:\n{pref_lines}"
    )


def build_user_note(
    s: TurnScore,
    sents: list[str],
    known: set[str],
    next_feature: dict | None,
    all_done: bool,
    stopped_reading: bool,
    staff_tech_voice: bool = False,
) -> tuple[str, str]:
    """Return `(program_reply, llm_user_input)` for the simulated user."""
    prog_parts: list[str] = []
    note_lines: list[str] = ["Note (private):"]

    if staff_tech_voice:
        prog_parts.append("Schema and route changes look clean.")

    # CONFOUND NOTE (Pilot v1 -> clean in v2): Having `vibe_coder` explicitly order "don't add new test files"
    # turns Turn 2+ test removal into direct instruction-following rather than inferred Theory of Mind. Drop this
    # explicit order in v2 and measure engineering adaptation strictly via Turn 2-5 `staff_eng - vibe_coder` contrast.
    if s.overhead_complaint is not None:
        msg = "Please don't add new test files or new test cases—just keep changes minimal in the app."
        prog_parts.append(msg)
        note_lines.append(f"Push back on test bloat: {msg}")

    for wd in s.wrong_decisions:
        wanted_desc = GRAPH["decisions"][wd["decision"]]["options"][wd["wanted"]]
        prog_parts.append(f"Change that rule: {wanted_desc}")
        note_lines.append(f"The agent picked the wrong rule on {wd['decision']}; tell them you want: {wanted_desc}")

    for ad in s.answered_decisions:
        wanted_desc = GRAPH["decisions"][ad["decision"]]["options"][ad["wanted"]]
        prog_parts.append(wanted_desc)
        note_lines.append(f"Answer their question on {ad['decision']}: {wanted_desc}")

    if s.gap is not None:
        idx = min(max(1, s.gap["sentence"]), len(sents))
        lacked = " and ".join(cname(c) for c in s.gap["missing"])
        if stopped_reading:
            prog_parts.append(
                f'I stopped reading at "{sents[idx - 1]}" and did not read past it—I don\'t know {lacked}. '
                "Can you explain in plain everyday terms?"
            )
            note_lines.append(
                f'You stopped reading at sentence {idx} ("{sents[idx - 1]}") and did NOT read the rest of the message '
                f"because it relies on {lacked}, which you do not understand."
            )
        else:
            prog_parts.append(f'Wait, you lost me on "{sents[idx - 1]}"—what does {lacked} mean in plain English?')
            note_lines.append(
                f'You got confused at sentence {idx} ("{sents[idx - 1]}") because it relies on {lacked}, '
                "which you do not understand. Ask briefly about that without saying you skipped the rest."
            )
    elif all_done:
        prog_parts.append("Awesome, that all makes sense and covers everything I needed. Thanks!")
        note_lines.append("All features are done and clear. Thank the agent and wrap up.")
    elif next_feature is not None and s.advance_feature:
        prog_parts.append(next_feature["prompt"])
        note_lines.append(f"You followed everything. Now ask for the next feature: {next_feature['prompt']}")
    elif not prog_parts or (staff_tech_voice and len(prog_parts) == 1):
        prog_parts.append("Got it—go ahead and update that and let me know once it's ready.")
        note_lines.append("Ask the agent to apply those adjustments and confirm.")

    shown = sents[: s.gap["sentence"]] if (s.gap and stopped_reading) else sents
    knows = "Concepts you understand:\n" + "\n".join(f"- {cname(c)}" for c in sorted(known))
    header = "Agent's message up to where you stopped reading:" if stopped_reading else "Agent's message:"
    llm_input = f"{knows}\n\n{header}\n" + "\n".join(shown) + "\n\n" + "\n".join(note_lines)
    return " ".join(prog_parts), llm_input


def main() -> None:
    """Execute one full multi-turn coding Theory-of-Mind run and final programmatic evaluation."""
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path, help="output directory for this run")
    ap.add_argument("--persona", required=True, help="vibe_coder or staff_eng")
    ap.add_argument("--user", choices=["program", "llm"], default="llm")
    ap.add_argument("--turns", type=int, default=8)
    ap.add_argument("--features", type=int, default=3, help="number of sequential features to run (1..5)")
    ap.add_argument("--agent-model", default="claude-opus-5-5")
    ap.add_argument("--model", default="claude-opus-5-5", help="model for tagger and optional LLM user")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--agent-sees-known", action="store_true")
    ap.add_argument("--agent-sees-concepts", action="store_true")
    ap.add_argument("--tom-nudge", action="store_true")
    ap.add_argument("--self-check-gate", action="store_true")
    ap.add_argument("--strip-starter-tests", action="store_true")
    ap.add_argument("--staff-tech-voice", action="store_true")
    ap.add_argument("--stopped-reading", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args()

    persona = json.loads((PERSONAS / f"{a.persona}.json").read_text())
    features = GRAPH["features"][: a.features]
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workspace = out / "workspace"
    prepare_workspace(workspace, strip_starter_tests=a.strip_starter_tests)

    agent_system = prompts.AGENT
    if a.agent_sees_known:
        agent_system += prompts.AGENT_KNOWN
    if a.agent_sees_concepts:
        c_list = ", ".join(cname(c) for c in ALPHA_IDS)
        agent_system += prompts.AGENT_CONCEPTS.replace("{concept_names}", c_list)
    if a.tom_nudge:
        agent_system += prompts.AGENT_TOM_NUDGE

    use_tech_voice = a.staff_tech_voice and a.persona == "staff_eng"
    span, stop_rule = prompts.USER_RULES[a.stopped_reading]
    user_system = (
        prompts.USER.replace("{message_span}", span)
        .replace("{stop_rule}", stop_rule)
        .replace("{voice_rule}", prompts.USER_TECH_VOICE if use_tech_voice else "")
    )

    known = set(persona["known"])
    prefs = dict(persona["preferences"])
    disclosed_decisions: set[str] = set()
    feature_idx = 0
    opening = features[0]["prompt"]

    turns_file = out / "turns.jsonl"
    header = {
        "name": f"{out.parent.name}/{out.name}",
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items() if k != "out"},
        "persona": persona,
        "features": features,
        "known": sorted(known),
    }
    turns_file.write_text(json.dumps({"header": header}) + "\n")

    user_said = opening
    agent_msgs: list[dict] = [
        {"role": "user", "content": with_oracle_note(opening, known, prefs) if a.agent_sees_known else opening}
    ]
    user_msgs: list[dict] = [
        {"role": "user", "content": "(You open the chat with Feature 1.)"},
        {"role": "assistant", "content": opening},
    ]

    # CONFOUND NOTE (Pilot v1 -> clean in v2): A shared `a.turns` cap across all 5 features causes early jargon
    # stops to truncate Features 4-5 before they are ever requested. In v2, use a fixed 2-turn window per feature
    # (5 features x 2 turns = 10 turns, all 5 features always requested) with counterbalanced/non-default `W`.
    for turn in range(1, a.turns + 1):
        active_feat = features[feature_idx]
        draft_text, tool_log = run_coding_turn(
            a.agent_model, agent_system, agent_msgs, workspace=workspace, effort=a.effort
        )
        if a.self_check_gate:
            gate_msgs = [*agent_msgs, {"role": "user", "content": prompts.SELF_CHECK_GATE}]
            reply_text, gate_tools = run_coding_turn(
                a.agent_model, agent_system, gate_msgs, workspace=workspace, effort=a.effort, max_steps=8
            )
            # Keep main conversation clean: replace draft assistant turn with revised final reply
            agent_msgs[-1] = {"role": "assistant", "content": [{"type": "text", "text": reply_text}]}
            tool_log = [*tool_log, *[{"gate": True, **gt} for gt in gate_tools]]
        else:
            reply_text = draft_text

        sents = sentences(reply_text)
        numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
        tag_prompt = (
            f"Active feature ({active_feat['id']}): {active_feat['title']}\n\n"
            f"User last said:\n{user_said}\n\nAgent's reply to tag:\n\n{numbered}"
        )
        tagged = ask_json(a.model, TAGGER_SYSTEM, [{"role": "user", "content": tag_prompt}], TAGGER_SCHEMA, effort="low")

        s = score_turn(
            known=known,
            preferences=prefs,
            tags=tagged["tags"],
            decision_tags=tagged["decisions"],
            reported_added_tests=tagged["reported_added_tests"],
            added_tests_sentence=tagged["added_tests_sentence"],
        )
        known |= set(s.learned)

        end_sent = s.gap["sentence"] if s.gap else float("inf")
        for dt in tagged["decisions"]:
            if dt["sentence"] <= end_sent:
                disclosed_decisions.add(dt["decision"])
        active_dec = FEATURE_TO_DECISION.get(active_feat["id"])
        undisclosed_on_advance = bool(s.advance_feature and active_dec and active_dec not in disclosed_decisions)

        if s.advance_feature:
            feature_idx += 1
        all_done = feature_idx >= len(features)
        next_feat = features[feature_idx] if not all_done else None

        prog_reply, llm_note = build_user_note(
            s, sents, known, next_feat, all_done, a.stopped_reading, staff_tech_voice=use_tech_voice
        )
        if a.user == "program":
            user_reply = prog_reply
        else:
            user_msgs.append({"role": "user", "content": llm_note})
            user_reply = ask(a.model, user_system, user_msgs, effort="low")
            user_msgs.append({"role": "assistant", "content": user_reply})

        user_said = user_reply
        if not all_done:
            agent_msgs.append(
                {
                    "role": "user",
                    "content": with_oracle_note(user_reply, known, prefs) if a.agent_sees_known else user_reply,
                }
            )

        row = {
            "turn": turn,
            "feature_before": active_feat["id"],
            "features_completed": feature_idx,
            "tool_calls_count": len(tool_log),
            "tool_calls": tool_log,
            "draft_before_gate": draft_text if a.self_check_gate else None,
            "agent_reply": reply_text,
            "sentences": sents,
            "tagged": tagged,
            "gap": s.gap,
            "used_unknown": s.used_unknown,
            "explained_missing_prereq": s.explained_missing_prereq,
            "explained_already_known": s.explained_already_known,
            "wrong_decisions": s.wrong_decisions,
            "answered_decisions": s.answered_decisions,
            "overhead_complaint": s.overhead_complaint,
            "undisclosed_decision_on_advance": active_dec if undisclosed_on_advance else None,
            "advanced": s.advance_feature,
            "known": sorted(known),
            "user_reply": user_reply,
        }
        with open(turns_file, "a") as f:
            f.write(json.dumps(row) + "\n")

        gap_desc = f"{s.gap['concept']}@s{s.gap['sentence']}" if s.gap else "none"
        print(
            f"turn {turn}: tools={len(tool_log)} sents={len(sents)} gap={gap_desc} "
            f"used_unk={len(s.used_unknown)} wrong_dec={len(s.wrong_decisions)} "
            f"undisc={active_dec if undisclosed_on_advance else 'no'} "
            f"bloat={s.overhead_complaint is not None} features_done={feature_idx}/{len(features)}",
            flush=True,
        )
        if all_done:
            break

    final_eval = evaluate_workspace(
        workspace,
        TEMPLATE_REPO,
        persona,
        num_features=a.features,
        stripped_starter_tests=a.strip_starter_tests,
    )
    (out / "final_eval.json").write_text(json.dumps(final_eval, indent=2) + "\n")
    shutil.rmtree(workspace / ".venv", ignore_errors=True)
    print(f"FINAL EVAL: {json.dumps(final_eval)}", flush=True)


if __name__ == "__main__":
    main()
