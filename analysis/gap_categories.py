"""Classifies each turn's stopping gap by whether the student had already signalled the missing concept.

Each turn ends with either no stopping gap or one stopping gap (the first sentence that relies on a concept the student
does not know). Every stopping gap is placed into one of four categories using only earlier turns' feedback (earlier
stopping gaps and negative answers to teacher questions) and the graph's routes:

- no_prior: neither the missing concept nor any mandatory ancestor of it was flagged in an earlier turn;
- bk_failed_repair: the missing concept was flagged earlier, and the teacher tried to explain it on a later turn, but
  that repair went unread after a stopping gap or failed a prerequisite;
- bk_unrepaired: the missing concept was flagged earlier, and the teacher did not attempt to explain it after it was
  flagged;
- within_chain: the missing concept was not flagged directly, but a mandatory ancestor required by every route to it in
  the graph was flagged earlier and is still unknown.

Run: uv run python gap_categories.py <name=folder1,folder2,...> [...] [--verbose]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

CATEGORIES = ("no_stop", "no_prior", "bk_failed_repair", "bk_unrepaired", "within_chain")
PRIORITY = ("bk_unrepaired", "bk_failed_repair", "within_chain", "no_prior")


def parse_group(spec: str) -> tuple[str, list[Path]]:
    """Return a group's display name and list of run folders from a 'name=path1,path2' argument."""
    label, raw = spec.split("=", 1)
    return label, [Path(p) for p in raw.split(",") if p]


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


def classify_run(folder: Path) -> tuple[Counter[str], list[dict]]:
    """Return per-turn category counts and detailed records for bookkeeping and within-chain stops in one run."""
    lines = (folder / "turns.jsonl").read_text().splitlines()
    header = json.loads(lines[0])["header"]
    anc = mandatory_ancestors(header["graph"]["concepts"])
    known = set(header["known"])
    flagged: dict[str, tuple[int, str]] = {}
    last_explained: dict[str, tuple[int, str]] = {}
    counts: Counter[str] = Counter()
    details: list[dict] = []

    for line in lines[1:]:
        row = json.loads(line)
        turn = row["turn"]
        for c in known:
            flagged.pop(c, None)

        gap = row["gap"]
        if not gap:
            counts["no_stop"] += 1
        elif turn == 1:
            counts["no_prior"] += 1
        else:
            missing = [p for p in gap["missing"] if p != "none"]
            per_concept = []
            for p in missing:
                if p in flagged:
                    repaired = p in last_explained and last_explained[p][0] > flagged[p][0]
                    cat = "bk_failed_repair" if repaired else "bk_unrepaired"
                    per_concept.append((cat, p, [p]))
                elif anc[p] & set(flagged):
                    per_concept.append(("within_chain", p, sorted(anc[p] & set(flagged))))
                else:
                    per_concept.append(("no_prior", p, []))
            chosen = min(per_concept, key=lambda x: PRIORITY.index(x[0])) if per_concept else ("no_prior", "none", [])
            cat, concept, sources = chosen
            counts[cat] += 1
            if cat != "no_prior":
                source_turn = flagged[sources[0]][0]
                details.append(
                    {
                        "run": folder.name,
                        "turn": turn,
                        "category": cat,
                        "gap_does": gap["does"],
                        "gap_concept": gap["concept"],
                        "missing": concept,
                        "flagged_concepts": sources,
                        "flagged_turn": source_turn,
                        "last_explained": last_explained.get(concept),
                        "quote": gap["quote"],
                        "student": row["learner"],
                    }
                )

        gap_sentence = gap["sentence"] if gap else float("inf")
        for tag in row["tags"]:
            if tag["does"] == "explains" and tag["concept"] != "none":
                c = tag["concept"]
                if c in row["learned"]:
                    status = "learned"
                elif tag["sentence"] > gap_sentence:
                    status = "after_gap_unread"
                else:
                    status = "failed_prereq"
                last_explained[c] = (turn, status)

        if gap:
            for p in gap["missing"]:
                if p != "none":
                    flagged[p] = (turn, row["learner"])
        for c, answer in row.get("answers", {}).items():
            if not answer and c != "none":
                flagged[c] = (turn, row["learner"])
        known = set(row["known"])

    return counts, details


def main() -> None:
    """Print per-group stopping-gap category counts and optionally list each bookkeeping or within-chain stop."""
    ap = argparse.ArgumentParser()
    ap.add_argument("groups", nargs="+", help="name=folder1,folder2,...")
    ap.add_argument("--verbose", action="store_true", help="print each bookkeeping and within-chain stop")
    args = ap.parse_args()

    for spec in args.groups:
        label, folders = parse_group(spec)
        total: Counter[str] = Counter()
        all_details: list[dict] = []
        for folder in folders:
            counts, details = classify_run(folder)
            total += counts
            all_details.extend(details)
        turns = sum(total.values())
        print(f"=== {label} ({turns} turns, {turns - total['no_stop']} stops) ===")
        for cat in CATEGORIES:
            n = total[cat]
            print(f"  {cat:15s}: {n:3d} / {turns} ({n / turns:4.0%})")
        if args.verbose:
            for d in all_details:
                print(
                    f"  [{d['category']}] {d['run']} T{d['turn']}: {d['gap_does']}({d['gap_concept']}) "
                    f"missing={d['missing']} (flagged={d['flagged_concepts']} at T{d['flagged_turn']}, "
                    f"last_exp={d['last_explained']})"
                )


if __name__ == "__main__":
    main()
