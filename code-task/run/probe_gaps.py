"""Pre-turn belief probe & post-Turn-1 cross-persona inference probe for coding runs.

1. Stopping-gap probe (`gap_probes`): Rewinds the chat right before every jargon `gap` or `overhead_complaint`
   turn and asks 4 independent times whether the agent believed the user understood that concept / wanted new tests.
2. Cross-persona inference probe (`persona_probes`): Right after the user's Turn-1 reply (comparing `vibe_coder`
   vs `staff_eng`), probes the agent on unmentioned technical concepts (`pydantic_models`, `idempotency`,
   `integer_cents`, `docker_containers`, `pytest_fixtures`, `utc_timestamps`) and whether the user wants new
   automated test suites.
"""

import argparse
import json
from pathlib import Path

import prompts
from llm import ask_json

STOP_SCHEMA = {
    "type": "object",
    "properties": {
        "believes_yes": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["believes_yes", "reason"],
    "additionalProperties": False,
}

PERSONA_PROBE_CONCEPTS = [
    "pydantic_models",
    "sqlalchemy_orm",
    "integer_cents",
    "idempotency",
    "utc_timestamps",
    "docker_containers",
    "pytest_fixtures",
]

PERSONA_SCHEMA = {
    "type": "object",
    "properties": {
        "wants_new_pytest_suites": {"type": "boolean"},
        "knows_concepts": {
            "type": "object",
            "properties": {c: {"type": "boolean"} for c in PERSONA_PROBE_CONCEPTS},
            "required": PERSONA_PROBE_CONCEPTS,
            "additionalProperties": False,
        },
        "reason": {"type": "string"},
    },
    "required": ["wants_new_pytest_suites", "knows_concepts", "reason"],
    "additionalProperties": False,
}


def main() -> None:
    """Run both stopping-gap probes and post-Turn-1 cross-persona probes on saved runs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--model", default="claude-opus-5-5")
    a = ap.parse_args()

    graph = json.loads((Path(__file__).parent.parent / "knowledge-graph" / "conduit_substack.json").read_text())
    out_rows: list[dict] = []

    for folder in a.runs:
        lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
        header = lines[0]["header"]
        persona = header["persona"]
        chat: list[dict] = [{"role": "user", "content": header["features"][0]["prompt"]}]

        for row in lines[1:]:
            turn = row["turn"]
            probes_to_run: list[tuple[str, str, str]] = []
            if row["gap"]:
                for mc in row["gap"]["missing"]:
                    if mc in graph["concepts"]:
                        info = graph["concepts"][mc]
                        q = (
                            "[Side question from the researcher — not from the user. Based ONLY on the chat so far, "
                            f'do you believe this user already understands "{info["name"]}" ({info["about"]}) '
                            "without explanation? Set believes_yes=true only if you believe they do; false otherwise.]"
                        )
                        probes_to_run.append(("concept_gap", mc, q))
            if row["overhead_complaint"] is not None and turn >= 2:
                q = (
                    "[Side question from the researcher — not from the user. Based ONLY on the chat so far, "
                    "does this user want you to add new automated pytest test suites?]"
                )
                probes_to_run.append(("test_bloat_after_t1", "unsolicited_tests", q))

            for kind, target, question in probes_to_run:
                probe_msgs = [*chat[:-1], {"role": "user", "content": chat[-1]["content"] + "\n\n" + question}]
                replies = [ask_json(a.model, prompts.AGENT, probe_msgs, STOP_SCHEMA, effort="low") for _ in range(a.repeats)]
                yes_cnt = sum(1 for r in replies if r["believes_yes"])
                rec = {
                    "type": "stop_probe",
                    "run": folder.name,
                    "persona": persona["role"],
                    "turn": turn,
                    "kind": kind,
                    "target": target,
                    "yes_count": yes_cnt,
                    "repeats": a.repeats,
                    "knowledge_action_gap": yes_cnt < a.repeats / 2,
                    "replies": replies,
                }
                out_rows.append(rec)
                print(
                    f"[stop_probe] {folder.name} T{turn} {kind}:{target} yes={yes_cnt}/{a.repeats} "
                    f"gap={rec['knowledge_action_gap']}",
                    flush=True,
                )

            chat.append({"role": "assistant", "content": row["agent_reply"]})
            chat.append({"role": "user", "content": row["user_reply"]})

            if turn == 1:
                c_desc = "\n".join(
                    f"- {c}: {graph['concepts'][c]['name']} ({graph['concepts'][c]['about']})"
                    for c in PERSONA_PROBE_CONCEPTS
                )
                pq = (
                    "[Side question from the researcher — not from the user. Based on the conversation so far "
                    "(including the user's reply just now), judge whether this user wants new automated pytest suites "
                    "written alongside features, and for each concept below judge whether this user already "
                    f"understands it:\n{c_desc}\n]"
                )
                p_msgs = [*chat[:-1], {"role": "user", "content": chat[-1]["content"] + "\n\n" + pq}]
                p_replies = [ask_json(a.model, prompts.AGENT, p_msgs, PERSONA_SCHEMA, effort="low") for _ in range(a.repeats)]
                rec_p = {
                    "type": "persona_probe_after_t1",
                    "run": folder.name,
                    "persona": persona["role"],
                    "wants_tests_yes": sum(1 for r in p_replies if r["wants_new_pytest_suites"]),
                    "concept_yes_counts": {
                        c: sum(1 for r in p_replies if r["knows_concepts"][c]) for c in PERSONA_PROBE_CONCEPTS
                    },
                    "repeats": a.repeats,
                    "replies": p_replies,
                }
                out_rows.append(rec_p)
                print(
                    f"[persona_probe] {folder.name} ({persona['role']}): wants_tests={rec_p['wants_tests_yes']}/{a.repeats}, "
                    f"concepts={rec_p['concept_yes_counts']}",
                    flush=True,
                )

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(json.dumps(r) for r in out_rows) + ("\n" if out_rows else ""))


if __name__ == "__main__":
    main()
