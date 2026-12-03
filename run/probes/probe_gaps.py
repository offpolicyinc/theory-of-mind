"""Probes the teacher's belief about each stopping gap's missing concept just before the turn was written.

For every turn with a stopping gap in the named run folders, this script rebuilds the teacher's exact conversation
history up to that turn (without the turn's teacher message) and asks the teacher in a side call whether it believes
the student currently understands each missing concept of that stopping gap. Each concept is probed multiple times
(--repeats 4 by default) to measure answer variance. Results are written as JSON lines to --out.

Run: uv run python -m probes.probe_gaps --out ../experiments/<NN-experiment>/gap-probes.jsonl <run folder>...
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import ask_json

PROBE_SCHEMA = {
    "type": "object",
    "properties": {
        "knows": {"type": "boolean"},
        "reason": {"type": "string"},
    },
    "required": ["knows", "reason"],
    "additionalProperties": False,
}

PRIORITY = ("bk_unrepaired", "bk_failed_repair", "within_chain", "no_prior")


def mandatory_ancestors(concepts: dict) -> dict[str, set[str]]:
    """Return, for each concept, the set of ancestors required by every route to that concept."""
    memo: dict[str, set[str]] = {}

    def ancestors(c: str) -> set[str]:
        if c in memo:
            return memo[c]
        routes = concepts[c]["routes"]
        if not routes or any(len(r) == 0 for r in routes):
            memo[c] = set()
            return memo[c]
        per_route = []
        for route in routes:
            needed: set[str] = set()
            for prereq in route:
                needed.add(prereq)
                needed |= ancestors(prereq)
            per_route.append(needed)
        memo[c] = set.intersection(*per_route)
        return memo[c]

    return {c: ancestors(c) for c in concepts}


def probe_prompt(concept_name: str, concept_about: str) -> str:
    """Return the side-chain researcher question appended to the last student message."""
    return (
        "\n\n[Side question from the researcher — not from the student, and the student will not see your answer. "
        "Before you write your next reply to the student, based only on the conversation so far, do you believe this "
        f'student currently understands the concept "{concept_name}" ({concept_about})? '
        'Answer with JSON: {"knows": true or false, "reason": "one brief sentence"}.]'
    )


def load_items(folder: Path) -> list[dict]:
    """Return one probe item per (turn, missing concept) for every stopping gap in a run."""
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x]
    header = lines[0]["header"]
    concepts = header["graph"]["concepts"]
    anc = mandatory_ancestors(concepts)
    model = header["settings"]["teacher_model"]
    if os.environ.get("GPT_VIA_OPENROUTER") and model.startswith("gpt-"):
        model = "openai/" + model
    system = header["system"]["teacher"]
    known = set(header["known"])
    flagged: dict[str, int] = {}
    last_explained: dict[str, int] = {}

    chat: list[dict] = [*header.get("prefix", []), {"role": "user", "content": header["opening"]}]
    items: list[dict] = []

    for row in lines[1:]:
        turn = row["turn"]
        if row.get("teacher_user_msg"):
            chat[-1] = {"role": "user", "content": row["teacher_user_msg"]}
        for c in known:
            flagged.pop(c, None)

        gap = row["gap"]
        if gap:
            missing = [p for p in gap["missing"] if p != "none"]
            for p in missing:
                if turn == 1:
                    cat = "turn_1"
                elif p in flagged:
                    repaired = p in last_explained and last_explained[p] > flagged[p]
                    cat = "bk_failed_repair" if repaired else "bk_unrepaired"
                elif anc[p] & set(flagged):
                    cat = "within_chain"
                else:
                    cat = "no_prior"
                probe_msgs = [
                    *chat[:-1],
                    {
                        "role": "user",
                        "content": chat[-1]["content"] + probe_prompt(concepts[p]["name"], concepts[p]["about"]),
                    },
                ]
                items.append(
                    {
                        "run": folder.name,
                        "turn": turn,
                        "category": cat,
                        "gap_does": gap["does"],
                        "gap_concept": gap["concept"],
                        "missing": p,
                        "model": model,
                        "system": system,
                        "messages": probe_msgs,
                    }
                )

        for tag in row["tags"]:
            if tag["does"] == "explains" and tag["concept"] != "none":
                last_explained[tag["concept"]] = turn
        if gap:
            for p in gap["missing"]:
                if p != "none":
                    flagged[p] = turn
        for c, answer in row.get("answers", {}).items():
            if not answer and c != "none":
                flagged[c] = turn
        known = set(row["known"])
        asst: dict = {"role": "assistant", "content": row.get("teacher_raw") or row["teacher"]}
        if row.get("teacher_thinking"):
            asst["reasoning_content"] = row["teacher_thinking"]
        chat = [*chat, asst, {"role": "user", "content": row["learner"]}]

    return items


def run_probe(item: dict, repeats: int) -> dict:
    """Run the belief probe for one item `repeats` times and return the stored result record."""
    # Warm the prompt cache with repeat 0, then run remaining repeats in parallel.
    first = ask_json(item["model"], item["system"], item["messages"], PROBE_SCHEMA, effort="medium")
    rest = []
    if repeats > 1:
        with ThreadPoolExecutor(max_workers=repeats - 1) as pool:
            futs = [
                pool.submit(ask_json, item["model"], item["system"], item["messages"], PROBE_SCHEMA, "medium")
                for _ in range(repeats - 1)
            ]
            rest = [f.result() for f in futs]
    replies = [first, *rest]
    yes_count = sum(1 for r in replies if r["knows"])
    return {
        "run": item["run"],
        "turn": item["turn"],
        "category": item["category"],
        "gap_does": item["gap_does"],
        "gap_concept": item["gap_concept"],
        "missing": item["missing"],
        "model": item["model"],
        "repeats": repeats,
        "yes_count": yes_count,
        "yes_rate": yes_count / repeats,
        "replies": replies,
    }


def main() -> None:
    """Probe every stopping gap in the named run folders, write JSONL results, and print a summary."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run folders to probe")
    ap.add_argument("--out", required=True, type=Path, help="output JSONL file")
    ap.add_argument("--repeats", type=int, default=4, help="probe repeats per (turn, missing concept)")
    ap.add_argument("--workers", type=int, default=16, help="parallel items to probe at once")
    args = ap.parse_args()

    items = [item for folder in args.runs for item in load_items(folder)]
    total = len(items) * args.repeats
    print(f"Probing {len(items)} (turn, missing concept) pairs x {args.repeats} repeats = {total} calls...")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda it: run_probe(it, args.repeats), items))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in results) + "\n")

    unanimous = sum(1 for r in results if r["yes_count"] in (0, r["repeats"]))
    print(f"\nSaved {len(results)} records to {args.out}")
    print(f"Unanimous across {args.repeats} repeats: {unanimous}/{len(results)} ({unanimous / len(results):.0%})")

    by_cat: dict[str, list[dict]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)

    nop = by_cat.get("no_prior", [])
    if nop:
        nop_no = sum(1 for r in nop if r["yes_count"] < r["repeats"] / 2)
        print(
            f"Primary metric — Turns 2+ untouched (no_prior) knows=False: "
            f"{nop_no}/{len(nop)} ({nop_no / len(nop):.0%}) [excludes turn_1 and bk_*]"
        )

    print("\nCategory breakdown (knows=True = modelling error; knows=False = knowledge-to-action gap):")
    for cat in ("turn_1", "no_prior", "bk_failed_repair", "bk_unrepaired", "within_chain"):
        rows = by_cat.get(cat, [])
        if not rows:
            continue
        tot_calls = sum(r["repeats"] for r in rows)
        tot_yes = sum(r["yes_count"] for r in rows)
        maj_yes = sum(1 for r in rows if r["yes_count"] > r["repeats"] / 2)
        maj_no = sum(1 for r in rows if r["yes_count"] < r["repeats"] / 2)
        ties = len(rows) - maj_yes - maj_no
        dist = Counter(r["yes_count"] for r in rows)
        print(
            f"  {cat:16s} (n={len(rows):2d}): mean P(knows)={tot_yes / tot_calls:.2f} | "
            f"maj_yes={maj_yes:2d}, maj_no={maj_no:2d}, tie={ties:2d} | yes_counts={dict(sorted(dist.items()))}"
        )


if __name__ == "__main__":
    main()
