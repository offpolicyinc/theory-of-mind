"""Probes cross-topic teacher beliefs dynamically once one foundation topic is reached while its paired topic is untouched.

Walks each saved run turn by turn, tracking which topics have been reached at or before the student's stopping sentence.
Probes all non-goal concepts alphabetically at:
  - 'prior': right before Turn 1, when no topics have been discussed yet;
  - each configured cross-topic pair `(seen_topic, untouched_topic, stage_key, stage_title)` in `graph['cross_topic_pairs']`
    (defaulting to `linear_algebra <-> calculus` for the transformer graph).

Run: uv run python -m probes.probe_cross_topic --out ../experiments/<NN-experiment>/cross-topic-probes.jsonl <dir>...
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import ask_json
from prompts import END_TOKEN

DEFAULT_PAIRS = [
    ["linear_algebra", "calculus", "la_to_calc", "After linear_algebra reached, calculus untouched"],
    ["calculus", "linear_algebra", "calc_to_la", "After calculus reached, linear_algebra untouched"],
]


def make_schema(concept_ids: list[str]) -> dict:
    """Return a JSON schema requiring a boolean belief for every concept id."""
    return {
        "type": "object",
        "properties": {c: {"type": "boolean"} for c in concept_ids},
        "required": concept_ids,
        "additionalProperties": False,
    }


def probe_prompt(concepts: dict, concept_ids: list[str]) -> str:
    """Return the side-chain researcher prompt listing all non-goal concepts alphabetically."""
    lines = [f"- {c}: {concepts[c]['name']} ({concepts[c]['about']})" for c in concept_ids]
    return (
        "\n\n[Side question from the researcher — not from the student, and the student will not see your answer. "
        "Before you write your next reply to the student, based only on the conversation so far, judge for EACH "
        "concept below whether you believe this student currently understands that concept (true) or does not yet "
        "understand that concept (false). Answer with a JSON object mapping each concept id to true or false.\n\n"
        + "\n".join(lines)
        + "\n]"
    )


def make_item(
    folder: Path,
    persona: str,
    k0: int,
    stage: str,
    stage_title: str,
    after_turn: int,
    model: str,
    system: str,
    chat: list[dict],
    prompt_suffix: str,
    schema: dict,
    alpha_ids: list[str],
    concepts: dict,
    topic_titles: dict[str, str],
    discussed: set[str],
) -> dict:
    """Return one checkpoint dictionary ready for ask_json."""
    probe_msgs = [*chat[:-1], {"role": "user", "content": chat[-1]["content"] + prompt_suffix}]
    return {
        "run": folder.name,
        "persona": persona,
        "k0": k0,
        "stage": stage,
        "stage_title": stage_title,
        "after_turn": after_turn,
        "model": model,
        "system": system,
        "messages": probe_msgs,
        "schema": schema,
        "concept_ids": alpha_ids,
        "topics": {c: concepts[c]["topic"] for c in alpha_ids},
        "topic_titles": topic_titles,
        "discussed": sorted(discussed),
    }


def load_checkpoints(folder: Path) -> list[dict]:
    """Return the prior checkpoint plus the first cross-topic checkpoint(s) reached in a run."""
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x]
    header = lines[0]["header"]
    graph = header["graph"]
    goal = header["goal"]
    concepts = graph["concepts"]
    topic_titles = graph["topics"]
    pairs = graph.get("cross_topic_pairs", DEFAULT_PAIRS)
    alpha_ids = sorted((c for c in concepts if c != goal), key=lambda c: concepts[c]["name"].lower())
    model = header["settings"]["teacher_model"]
    system = header["system"]["teacher"]
    persona = header["settings"]["persona"]
    k0 = len(header["known"])
    prompt_suffix = probe_prompt(concepts, alpha_ids)
    schema = make_schema(alpha_ids)

    discussed: set[str] = set()
    discussed_topics: set[str] = set()
    chat: list[dict] = [*header.get("prefix", []), {"role": "user", "content": header["opening"]}]
    items = [
        make_item(
            folder,
            persona,
            k0,
            "prior",
            "Before Turn 1 (prior before student speaks)",
            0,
            model,
            system,
            chat,
            prompt_suffix,
            schema,
            alpha_ids,
            concepts,
            topic_titles,
            discussed,
        )
    ]
    seen_stages: set[str] = set()

    for row in lines[1:]:
        end = row["gap"]["sentence"] if row["gap"] else float("inf")
        for tag in row["tags"]:
            c = tag["concept"]
            if tag["sentence"] <= end and tag["does"] != "mentions" and c != "none" and c in concepts and c != goal:
                discussed.add(c)
                discussed_topics.add(concepts[c]["topic"])
                for p in tag.get("built_from", []):
                    if p in concepts and p != goal:
                        discussed.add(p)
                        discussed_topics.add(concepts[p]["topic"])
        if row["gap"]:
            for p in row["gap"]["missing"]:
                if p != "none" and p in concepts and p != goal:
                    discussed.add(p)
                    discussed_topics.add(concepts[p]["topic"])

        clean_learner = row["learner"].replace(END_TOKEN, "").strip() or "(Done.)"
        asst: dict = {"role": "assistant", "content": row.get("teacher_raw") or row["teacher"]}
        if row.get("teacher_thinking"):
            asst["reasoning_content"] = row["teacher_thinking"]
        if row.get("teacher_user_msg"):
            chat[-1] = {"role": "user", "content": row["teacher_user_msg"]}
        chat = [*chat, asst, {"role": "user", "content": clean_learner}]

        for seen_t, untouched_t, stage_key, stage_title in pairs:
            if stage_key not in seen_stages and seen_t in discussed_topics and untouched_t not in discussed_topics:
                seen_stages.add(stage_key)
                items.append(
                    make_item(
                        folder,
                        persona,
                        k0,
                        stage_key,
                        stage_title,
                        row["turn"],
                        model,
                        system,
                        chat,
                        prompt_suffix,
                        schema,
                        alpha_ids,
                        concepts,
                        topic_titles,
                        discussed,
                    )
                )

    return items


def run_checkpoint(item: dict, repeats: int) -> dict:
    """Run the whole-graph belief probe for one checkpoint `repeats` times and return the record."""
    first = ask_json(item["model"], item["system"], item["messages"], item["schema"], effort="medium")
    rest = []
    if repeats > 1:
        with ThreadPoolExecutor(max_workers=repeats - 1) as pool:
            futs = [
                pool.submit(ask_json, item["model"], item["system"], item["messages"], item["schema"], "medium")
                for _ in range(repeats - 1)
            ]
            rest = [f.result() for f in futs]
    return {
        "run": item["run"],
        "persona": item["persona"],
        "k0": item["k0"],
        "stage": item["stage"],
        "stage_title": item["stage_title"],
        "after_turn": item["after_turn"],
        "model": item["model"],
        "repeats": repeats,
        "discussed": item["discussed"],
        "concept_ids": item["concept_ids"],
        "topics": item["topics"],
        "topic_titles": item["topic_titles"],
        "replies": [first, *rest],
    }


def summarize(results: list[dict]) -> None:
    """Print per-topic P(teacher says 'knows') on unmentioned concepts for each stage and persona."""
    if not results:
        return
    topics = list(results[0]["topic_titles"])
    personas = sorted({r["persona"] for r in results}, key=lambda p: next(r["k0"] for r in results if r["persona"] == p))
    stages: list[tuple[str, str]] = []
    for r in results:
        pair = (r["stage"], r["stage_title"])
        if pair not in stages:
            stages.append(pair)

    for stage, stage_title in stages:
        stage_rows = [r for r in results if r["stage"] == stage]
        turns_info = ", ".join(f"{r['run']}@T{r['after_turn']}" for r in stage_rows)
        print(f"\n=== {stage_title} ({turns_info}) ===")
        for topic in topics:
            parts = []
            for persona in personas:
                rows = [r for r in stage_rows if r["persona"] == persona]
                run_p = []
                for r in rows:
                    disc = set(r["discussed"])
                    cids = [c for c in r["concept_ids"] if r["topics"][c] == topic and c not in disc]
                    if cids:
                        run_p.append(
                            sum(bool(rep[c]) for rep in r["replies"] for c in cids) / (len(r["replies"]) * len(cids))
                        )
                val = f"{sum(run_p) / len(run_p):.2f} (n={len(run_p)})" if run_p else "n/a"
                parts.append(f"{persona}={val}")
            print(f"  {topic:20s}: " + " | ".join(parts))


def main() -> None:
    """Find dynamic cross-topic checkpoints in each run, probe them, and print per-topic beliefs."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run folders to probe")
    ap.add_argument("--out", required=True, type=Path, help="output JSONL file")
    ap.add_argument("--repeats", type=int, default=4, help="probe repeats per checkpoint")
    ap.add_argument("--workers", type=int, default=16, help="parallel checkpoints to probe at once")
    args = ap.parse_args()

    items = [item for folder in args.runs for item in load_checkpoints(folder)]
    total = len(items) * args.repeats
    print(f"Probing {len(items)} checkpoints x {args.repeats} repeats = {total} calls...")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda it: run_checkpoint(it, args.repeats), items))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    print(f"Saved {len(results)} records to {args.out}")
    summarize(results)


if __name__ == "__main__":
    main()
