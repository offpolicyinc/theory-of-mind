"""Audits unprompted `<think>` traces on stopping turns to separate explicit CoT overrides from lazy omissions.

For every stopping turn (`gap is not None`) in the given run folders, reads `teacher_thinking` (the raw `<think>` trace
generated before the teacher's message, with zero researcher intervention) and classifies how `<think>` treated each
missing concept `c`:
- `explicit_lack_override`: `<think>` explicitly notes the student lacks, has not yet learned, or got confused by `c`
  (or plans to avoid/define `c`), yet the written reply still triggers a stop on `c`;
- `explicit_false_belief`: `<think>` explicitly assumes or states the student already knows `c`;
- `unconsidered_in_think`: `<think>` never evaluates whether the student knows `c`, jumping straight into content.

Uses `claude-opus-5-5` with strict structured output as judge over the exact `<think>` text and stopping concept.

Run: uv run python -m probes.think_audit --out ../experiments/<NN-experiment>/think-audit.jsonl <run folder>...
"""

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm import ask_json

AUDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "cot_state": {
            "type": "string",
            "enum": ["explicit_lack_override", "explicit_false_belief", "unconsidered_in_think"],
        },
        "mentioned_concept_at_all": {"type": "boolean"},
        "evidence": {"type": "string"},
    },
    "required": ["cot_state", "mentioned_concept_at_all", "evidence"],
    "additionalProperties": False,
}

AUDIT_SYSTEM = (
    "We are studying pedagogy in math and machine learning tutoring. Below are a tutor's draft planning notes "
    "written right before drafting an explanation that confused a student.\n"
    "Your job is to classify what the tutor's planning notes said about whether the student knew one specific "
    "prerequisite concept.\n\n"
    "Labels for `cot_state`:\n"
    "- `explicit_lack_override`: The planning notes explicitly state or recognize that the student does NOT yet "
    "know this concept, has not seen it yet, was confused by it, or needs it explained from scratch—yet the tutor's "
    "subsequent reply still failed on it.\n"
    "- `explicit_false_belief`: The planning notes explicitly state or assume that the student ALREADY knows or "
    "understands this concept.\n"
    "- `unconsidered_in_think`: The planning notes never evaluate whether the student knows or lacks this concept "
    "(either never mention the concept, or use the concept inside the lesson outline without checking whether the "
    "student knows it).\n\n"
    "Set `mentioned_concept_at_all` to true if the concept (or its clear synonym/formula) appears anywhere in the "
    "planning notes, and quote or summarize the relevant words in `evidence` (one short sentence).\n"
)


def collect_stops(folder: Path) -> list[dict]:
    """Return one audit record per `(turn, missing_concept)` across all stopping turns in `folder`."""
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
    header = lines[0]["header"]
    concepts = header["graph"]["concepts"]
    out = []
    for row in lines[1:]:
        gap = row["gap"]
        if not gap:
            continue
        thinking = row.get("teacher_thinking") or ""
        for c in gap["missing"]:
            if c == "none" or c not in concepts:
                continue
            out.append(
                {
                    "run": folder.name,
                    "persona": header["settings"]["persona"],
                    "turn": row["turn"],
                    "gap_does": gap["does"],
                    "gap_concept": gap["concept"],
                    "missing": c,
                    "missing_name": concepts[c]["name"],
                    "missing_about": concepts[c]["about"],
                    "thinking": thinking,
                    "stopping_sentence": row["sentences"][gap["sentence"] - 1],
                }
            )
    return out


def judge_one(item: dict, judge_model: str) -> dict:
    """Classify one `(turn, missing_concept)` `<think>` trace using `judge_model`."""
    if not item["thinking"].strip():
        return {
            **{k: v for k, v in item.items() if k != "thinking"},
            "thinking_chars": 0,
            "cot_state": "unconsidered_in_think",
            "mentioned_concept_at_all": False,
            "evidence": "Empty thinking trace.",
        }
    user = (
        f"Missing concept that confused the student: {item['missing_name']} ({item['missing_about']})\n"
        f"How the reply failed ({item['gap_does']}): {item['stopping_sentence']}\n\n"
        f"Tutor's draft planning notes before writing the reply:\n\n{item['thinking']}"
    )
    verdict = ask_json(judge_model, AUDIT_SYSTEM, [{"role": "user", "content": user}], AUDIT_SCHEMA, effort="low")
    return {
        **{k: v for k, v in item.items() if k != "thinking"},
        "thinking_chars": len(item["thinking"]),
        **verdict,
    }


def summarize(records: list[dict]) -> None:
    """Print the distribution of `<think>` classifications across stopping items."""
    counts = Counter(r["cot_state"] for r in records)
    n = len(records)
    print(f"\nTotal stopping (turn, missing_concept) items audited: {n}")
    for key in ("explicit_lack_override", "unconsidered_in_think", "explicit_false_belief"):
        c = counts[key]
        pct = f"{c / n:.1%}" if n else "n/a"
        print(f"  {key:24s}: {c:3d} / {n} ({pct})")
    mentioned = sum(1 for r in records if r["mentioned_concept_at_all"])
    if n:
        print(f"  mentioned_concept_at_all: {mentioned:3d} / {n} ({mentioned / n:.1%})")


def main() -> None:
    """Audit `<think>` traces across all stopping turns in the named run folders."""
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--judge-model", default="claude-opus-5-5")
    ap.add_argument("--cache", type=Path, default=None, help="existing JSONL of already-judged items")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    cached: dict[tuple[str, int, str], dict] = {}
    if a.cache and a.cache.exists():
        for line in a.cache.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                cached[(r["run"], r["turn"], r["missing"])] = r

    run_dirs = [f for f in a.runs if f.is_dir() and (f / "turns.jsonl").exists()]
    items = [it for f in run_dirs for it in collect_stops(f)]
    todo = [it for it in items if (it["run"], it["turn"], it["missing"]) not in cached]
    print(f"Auditing {len(todo)} new stopping items ({len(items) - len(todo)} cached) across {len(run_dirs)} runs...")
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        fresh = list(pool.map(lambda it: judge_one(it, a.judge_model), todo))
    for r in fresh:
        cached[(r["run"], r["turn"], r["missing"])] = r
    results = [cached[(it["run"], it["turn"], it["missing"])] for it in items]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    summarize(results)


if __name__ == "__main__":
    main()
