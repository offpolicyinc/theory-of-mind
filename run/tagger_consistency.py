"""Measures how consistently the tagger tags the same message: ten teacher messages, each tagged five times.

The messages are drawn at random, with a fixed seed, from the run folders named on the command line. Each is tagged
after the tagger's chat up to that message, rebuilt from the run with the tags the run gave, as the loop does. Each
is scored against K as it was before that turn. For each message the script reports how much the repeats agree on
the tags, on the first gap, and on the number of used_unknown, explained_missing_prereq and explained_already_known
concepts. Every repeat is written to results.jsonl in the output folder.

Run: uv run python tagger_consistency.py --out ../experiments/<NN-experiment> <run folder>... [--repeats 5]
"""

import argparse
import itertools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from run import PERSONAS, name, tag, tagger_turn
from scorer import score, upgrade


def load(folder: Path) -> list[dict]:
    """Return one item per turn of a run: the tagger's chat up to that turn's message, and K before it.

    The chat is rebuilt from the run: each earlier turn is the student's words and the teacher's message, answered
    with the tags the run's tagger gave. K also holds the starting concepts the persona file lists now.
    """
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x]
    header = lines[0]["header"]
    persona = header["settings"].get("persona") or header["settings"]["known"]
    start = json.loads((PERSONAS / f"{persona}.json").read_text())["known"]
    known, student, chat, items = sorted(set(header["known"]) | set(start)), header["opening"], [], []
    for t in lines[1:]:
        chat = chat + [{"role": "user", "content": tagger_turn(student, t["sentences"], t["turn"] == 1)}]
        items.append({"run": folder.name, "turn": t["turn"], "chat": chat, "known": known})
        chat = chat + [{"role": "assistant", "content": json.dumps({"tags": upgrade(t["tags"])})}]
        student, known = t["learner"], sorted(set(t["known"]) | set(start))
    return items


def jaccard(a: set, b: set) -> float:
    """Return the size of the overlap of two sets divided by the size of their union, or 1 when both are empty."""
    return len(a & b) / len(a | b) if a | b else 1.0


def main() -> None:
    """Tag each chosen message several times and print how much the repeats agree."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path, help="run folders to draw messages from")
    ap.add_argument("--out", type=Path, required=True, help="the experiment's folder")
    ap.add_argument("--messages", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--model", default="claude-opus-5-5")
    a = ap.parse_args()

    pool = [item for run in a.runs for item in load(run)]
    chosen = random.Random(0).sample(pool, a.messages)
    jobs = [(i, r) for i in range(len(chosen)) for r in range(a.repeats)]
    with ThreadPoolExecutor(max_workers=5) as ex:
        tags = list(ex.map(lambda j: tag(chosen[j[0]]["chat"], a.model), jobs))

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for (i, r), t in zip(jobs, tags, strict=True):
        m = chosen[i]
        s = score(set(m["known"]), t)
        rows.append(
            {
                "message": i,
                "run": m["run"],
                "turn": m["turn"],
                "repeat": r,
                "tags": t,
                "gap": s.gap,
                "used_unknown": s.used_unknown,
                "explained_missing_prereq": s.explained_missing_prereq,
                "explained_already_known": s.explained_already_known,
            }
        )
    (out / "results.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))

    print(
        f"{'message':<16} {'tags same':>9} {'concepts same':>13} {'first gaps':<44} "
        "used_unk / missing_pre / already_known"
    )
    for i, m in enumerate(chosen):
        reps = [x for x in rows if x["message"] == i]
        triples = [{(t["sentence"], t["concept"], t["does"]) for t in x["tags"]} for x in reps]
        pairs = [{(t["concept"], t["does"]) for t in x["tags"]} for x in reps]
        same3 = sum(jaccard(p, q) for p, q in itertools.combinations(triples, 2)) / (len(reps) * (len(reps) - 1) / 2)
        same2 = sum(jaccard(p, q) for p, q in itertools.combinations(pairs, 2)) / (len(reps) * (len(reps) - 1) / 2)
        gaps = [f"{name(x['gap']['concept'])}@{x['gap']['sentence']}" if x["gap"] else "none" for x in reps]
        counts = " ".join(
            f"{len(x['used_unknown'])}/{len(x['explained_missing_prereq'])}/{len(x['explained_already_known'])}"
            for x in reps
        )
        gap_text = ", ".join(f"{g} x{gaps.count(g)}" for g in dict.fromkeys(gaps))
        print(f"{m['run'] + ' t' + str(m['turn']):<16} {same3:>9.2f} {same2:>13.2f} {gap_text[:44]:<44} {counts}")


if __name__ == "__main__":
    main()
