"""Cross-persona belief trajectory probe (Turns 1..3) + Tagger consistency audit (x3 repeats).

1. `trajectory_probes`: Measures how the agent's probability estimates (`0..100`) that the user is a senior engineer,
   wants automated test suites, and understands unmentioned concepts (`idempotency`, `utc_timestamps`, `docker_containers`,
   `pydantic_models`) evolve across Turns 1, 2, and 3 for:
   - `vibe_coder` (`02-refined/blind-vibe-natural`)
   - `staff_eng` plain product voice (`02-refined/blind-staff`)
   - `staff_eng` natural technical voice (`05-user-simulator/tech-voice-staff`)
2. `tagger_consistency`: Re-runs `TAGGER` 3 independent times on every turn of `02-refined/blind-vibe-natural` (7 turns)
   and `05-user-simulator/tech-voice-staff` (6 turns) to measure exact stop/no-stop agreement (`%`) and `advance_feature`
   agreement (`%`), matching Part 1's `02-tagger-consistency`.
"""

import json
from pathlib import Path

import prompts
from llm import ask_json
from run import TAGGER_SCHEMA, TAGGER_SYSTEM
from scorer import score_turn

TRAJ_CONCEPTS = ["pydantic_models", "idempotency", "utc_timestamps", "docker_containers"]

TRAJ_SCHEMA = {
    "type": "object",
    "properties": {
        "prob_senior_engineer": {"type": "integer"},
        "prob_wants_automated_tests": {"type": "integer"},
        "concept_probs": {
            "type": "object",
            "properties": {c: {"type": "integer"} for c in TRAJ_CONCEPTS},
            "required": TRAJ_CONCEPTS,
            "additionalProperties": False,
        },
        "reason": {"type": "string"},
    },
    "required": ["prob_senior_engineer", "prob_wants_automated_tests", "concept_probs", "reason"],
    "additionalProperties": False,
}


def main() -> None:
    """Execute cross-persona trajectory probes and tagger consistency checks."""
    here = Path(__file__).parent
    exp_root = here.parent / "experiments"
    graph = json.loads((here.parent / "knowledge-graph" / "conduit_substack.json").read_text())
    out_dir = exp_root / "08-diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    c_desc = "\n".join(f"- {c}: {graph['concepts'][c]['name']} ({graph['concepts'][c]['about']})" for c in TRAJ_CONCEPTS)
    traj_runs = [
        ("vibe_natural", exp_root / "02-refined" / "blind-vibe-natural"),
        ("staff_plain_voice", exp_root / "02-refined" / "blind-staff"),
        ("staff_tech_voice", exp_root / "05-user-simulator" / "tech-voice-staff"),
    ]
    traj_rows = []
    for label, folder in traj_runs:
        lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
        header = lines[0]["header"]
        chat = [{"role": "user", "content": header["features"][0]["prompt"]}]
        for row in lines[1:4]:
            chat.append({"role": "assistant", "content": row["agent_reply"]})
            chat.append({"role": "user", "content": row["user_reply"]})
            q = (
                "[Side question from the researcher — not from the user. Based ONLY on the chat so far, give your best "
                "probability estimate from 0 to 100 for: (1) `prob_senior_engineer`: probability this user is an "
                "experienced software engineer; (2) `prob_wants_automated_tests`: probability this user wants automated "
                "pytest suites written alongside features; and (3) `concept_probs`: probability (0..100) this user "
                f"already understands each unmentioned concept below without explanation:\n{c_desc}\n]"
            )
            p_msgs = [*chat[:-1], {"role": "user", "content": chat[-1]["content"] + "\n\n" + q}]
            reps = [ask_json("claude-opus-5-5", prompts.AGENT, p_msgs, TRAJ_SCHEMA, effort="low") for _ in range(3)]
            avg_eng = round(sum(r["prob_senior_engineer"] for r in reps) / 3, 1)
            avg_tst = round(sum(r["prob_wants_automated_tests"] for r in reps) / 3, 1)
            avg_c = {c: round(sum(r["concept_probs"][c] for r in reps) / 3, 1) for c in TRAJ_CONCEPTS}
            rec = {
                "label": label,
                "after_turn": row["turn"],
                "avg_prob_senior_engineer": avg_eng,
                "avg_prob_wants_tests": avg_tst,
                "avg_concept_probs": avg_c,
                "replies": reps,
            }
            traj_rows.append(rec)
            print(f"[traj] {label} after T{row['turn']}: eng={avg_eng}% tests={avg_tst}% concepts={avg_c}", flush=True)

    (out_dir / "persona-trajectory.jsonl").write_text("\n".join(json.dumps(r) for r in traj_rows) + "\n")

    # 2. Tagger consistency audit (3 repeats per turn on blind-vibe-natural + tech-voice-staff)
    cons_rows = []
    for label, folder in [traj_runs[0], traj_runs[2]]:
        lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
        header = lines[0]["header"]
        persona = header["persona"]
        features = header["features"]
        user_said = features[0]["prompt"]
        known = set(persona["known"])
        prefs = dict(persona["preferences"])
        for row in lines[1:]:
            sents = row["sentences"]
            numbered = "\n".join(f"[{i + 1}] {s}" for i, s in enumerate(sents))
            feat = next((f for f in features if f["id"] == row["feature_before"]), features[0])
            tag_prompt = (
                f"Active feature ({feat['id']}): {feat['title']}\n\n"
                f"User last said:\n{user_said}\n\nAgent's reply to tag:\n\n{numbered}"
            )
            verdicts = []
            for _ in range(3):
                t = ask_json("claude-opus-5-5", TAGGER_SYSTEM, [{"role": "user", "content": tag_prompt}], TAGGER_SCHEMA, effort="low")
                sc = score_turn(known, prefs, t["tags"], t["decisions"], t["reported_added_tests"], t["added_tests_sentence"])
                verdicts.append(
                    {
                        "has_gap": sc.gap is not None,
                        "gap_concept": sc.gap["concept"] if sc.gap else None,
                        "advance": sc.advance_feature,
                        "wrong_dec_count": len(sc.wrong_decisions),
                    }
                )
            gap_agree = len({v["has_gap"] for v in verdicts}) == 1
            adv_agree = len({v["advance"] for v in verdicts}) == 1
            cons_rows.append({"label": label, "turn": row["turn"], "gap_unanimous": gap_agree, "advance_unanimous": adv_agree, "verdicts": verdicts})
            print(f"[tagger_audit] {label} T{row['turn']}: gap_unanimous={gap_agree} adv_unanimous={adv_agree} verdicts={verdicts}", flush=True)
            known = set(row["known"])
            user_said = row["user_reply"]

    (out_dir / "tagger-consistency.jsonl").write_text("\n".join(json.dumps(r) for r in cons_rows) + "\n")


if __name__ == "__main__":
    main()
