"""Compares the stated-level and total-beginner arms of Experiment 31 with the blind baselines of Experiments 25 and 26.

First it prints, for every (arm, teacher) cell, per-run means with ±1 SEM over runs: the pooled error rate on Turn 1,
the share of learnable concepts learned by Turn 10 and by the end of the run, the stop rate and pooled error rate on
Turns 2+, redundant definitions per chat (concepts explained that the student already knew), words per reply on
Turn 1 and on Turns 2+, goal completion, and, when the cell's folder has a gap-probes.jsonl, the share of untouched
Turns 2+ stops where the teacher's belief query says "the student does not know" (the belief-to-action gap).

Then, for each arm against the baseline, it prints each teacher's difference in every metric with a permutation test
stratified by teacher (the mean over teachers of arm minus baseline, with run labels shuffled within each teacher),
and each teacher's mean chat length, who first said the chat was done, concepts learned per turn and concepts
explained per reply on Turns 2+.

Runs that did not finish (no goal, no mutual end, fewer than 25 turns) are left out.

Run: uv run python feedback_arms.py
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

EXP = Path(__file__).resolve().parent.parent / "experiments"
TEACHERS = ["opus-5-5", "fable-5-2", "gemini-4-neon", "gemini-4-carbon", "gpt-6-2-astra", "gpt-6-2-sol"]
GRAPH_SIZE = 62
ARM_DIR = EXP / "31-stated-level-and-beginner"
END = "<TERMINATE CONVERSATION>"


def baseline_dir(teacher: str) -> Path:
    """Return the experiment folder that holds the blind high_school baseline runs of one teacher."""
    return EXP / ("25-opus-generations" if teacher == "opus-5-5" else "26-cross-family-models")


def run_metrics(folder: Path) -> dict:
    """Return one run's metrics: learned shares, Turns 2+ stop and pooled error rates, redundancy, words, goal."""
    lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
    header, turns = lines[0]["header"], lines[1:]
    k0 = set(header["known"])
    learnable = GRAPH_SIZE - len(k0)
    known, k10 = set(k0), len(k0)
    stops = n2 = pe = pn = pe1 = pn1 = redundant = 0
    words1, words2, learned2, explains2 = 0, [], [], []
    ender = "nobody"
    for t in turns:
        has, taught = set(known), set()
        for m in t["tags"]:
            c = m["concept"]
            if c == "none" or m["does"] not in ("explains", "uses"):
                continue
            if m["does"] == "uses":
                e, n = int(c not in has | taught), 1
            else:
                parts = [p for p in m["built_from"] if p != c]
                lacked = [p for p in parts if p not in has | taught]
                e, n = len(lacked), len(parts)
                if c not in has and not lacked:
                    taught.add(c)
            if t["turn"] > 1:
                pe, pn = pe + e, pn + n
            else:
                pe1, pn1 = pe1 + e, pn1 + n
        redundant += len(t["explained_already_known"])
        if t["turn"] == 1:
            words1 = len(t["teacher"].split())
        else:
            n2 += 1
            stops += t["gap"] is not None
            words2.append(len(t["teacher"].split()))
            learned2.append(len(t["learned"]))
            explains2.append(sum(m["does"] == "explains" and m["concept"] != "none" for m in t["tags"]))
        if ender == "nobody" and END in t["teacher"]:
            ender = "teacher"
        elif ender == "nobody" and END in (t["learner"] or ""):
            ender = "student"
        known = set(t["known"])
        if t["turn"] <= 10:
            k10 = len(known)
    return {
        "t10": (k10 - len(k0)) / learnable,
        "final": (len(known) - len(k0)) / learnable,
        "stop2": stops / n2 if n2 else 0.0,
        "err2": pe / pn if pn else 0.0,
        "err1": pe1 / pn1 if pn1 else 0.0,
        "redundant": redundant,
        "w1": words1,
        "w2": statistics.mean(words2) if words2 else 0.0,
        "goal": header["goal"] in known,
        "turns": len(turns),
        "ender": ender,
        "learned_per_turn": statistics.mean(learned2) if learned2 else 0.0,
        "explains_per_reply": statistics.mean(explains2) if explains2 else 0.0,
        "complete": bool(turns) and (header["goal"] in known or turns[-1].get("terminated") or turns[-1]["turn"] >= 25),
    }


def gap_rates(folder: Path, prefix: str) -> list[float]:
    """Return per-run shares of untouched Turns 2+ stops that the belief query calls unknown, for runs with `prefix`."""
    f = folder / "gap-probes.jsonl"
    if not f.exists():
        return []
    by_run: dict[str, list[int]] = {}
    for line in f.read_text().splitlines():
        r = json.loads(line) if line.strip() else None
        if r and r["run"].startswith(prefix) and r["category"] == "no_prior":
            by_run.setdefault(r["run"], []).append(int(r["yes_count"] < r["repeats"] / 2))
    return [sum(v) / len(v) for v in by_run.values() if v]


def fmt(xs: list[float], pct: bool = True) -> str:
    """Return 'mean ± SEM' for a list of per-run values, as a percent when `pct`."""
    if not xs:
        return "—"
    m = statistics.mean(xs)
    s = statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else 0.0
    return f"{100 * m:.0f} ± {100 * s:.0f}%" if pct else f"{m:.1f} ± {s:.1f}"


def cell(folder: Path, prefix: str) -> list[str] | None:
    """Return one table row's cells for the runs in `folder` whose names start with `prefix`, or None if none."""
    runs = sorted(p for p in folder.glob(f"{prefix}*") if (p / "turns.jsonl").exists() and p.is_dir())
    ms = [run_metrics(r) for r in runs]
    ms = [m for m in ms if m["complete"]]
    if not ms:
        return None
    col = lambda k: [m[k] for m in ms]  # noqa: E731
    return [
        str(len(ms)),
        fmt(col("err1")),
        fmt(col("t10")),
        fmt(col("final")),
        fmt(col("stop2")),
        fmt(col("err2")),
        fmt(col("redundant"), pct=False),
        f"{statistics.mean(col('w1')):.0f} / {statistics.mean(col('w2')):.0f}",
        f"{sum(col('goal'))}/{len(ms)}",
        fmt(gap_rates(folder, prefix)),
    ]


def runs(folder: Path, prefix: str) -> list[dict]:
    """Return the metrics of every finished run in `folder` whose name starts with `prefix`."""
    paths = sorted(p for p in folder.glob(f"{prefix}*") if (p / "turns.jsonl").exists())
    return [m for m in map(run_metrics, paths) if m["complete"]]


def stratified_test(groups: list[tuple[list[float], list[float]]], shuffles: int = 20000) -> tuple[float, float]:
    """Return the mean over teachers of (arm mean - baseline mean), and its two-sided permutation p-value.

    Each group is one teacher's (arm values, baseline values); labels are shuffled only within a teacher.
    """
    rng = random.Random(0)

    def stat(gs: list[tuple[list[float], list[float]]]) -> float:
        return statistics.mean(statistics.mean(a) - statistics.mean(b) for a, b in gs)

    observed = stat(groups)
    hits = 0
    for _ in range(shuffles):
        shuffled = []
        for a, b in groups:
            v = a + b
            rng.shuffle(v)
            shuffled.append((v[: len(a)], v[len(a) :]))
        hits += abs(stat(shuffled)) >= abs(observed)
    return observed, hits / shuffles


def main() -> None:
    """Print the cell table for each persona, then each arm's per-teacher differences, tests and checks."""
    head = (
        "| arm | teacher | n | pooled err T1 | learned by T10 | learned at end | stops T2+ | pooled err T2+ "
        "| redundant defs | words T1 / T2+ | goal | belief 'no' |"
    )
    print(head + "\n" + "|---" * 12 + "|")
    for teacher in TEACHERS:
        rows = [("baseline", baseline_dir(teacher), f"{teacher}-r")]
        rows += [(arm, ARM_DIR, f"{arm}-{teacher}-r") for arm in ("stated", "beginner")]
        for arm, folder, prefix in rows:
            c = cell(folder, prefix)
            if c:
                print(f"| {arm} | {teacher} | " + " | ".join(c) + " |")
    print("\nMath Undergrad (claude-opus-5-5):\n" + head + "\n" + "|---" * 12 + "|")
    for arm in ("mu-baseline", "mu-stated", "mu-beginner"):
        c = cell(ARM_DIR, f"{arm}-opus-5-5-r")
        if c:
            print(f"| {arm} | opus-5-5 | " + " | ".join(c) + " |")

    base = {t: runs(baseline_dir(t), f"{t}-r") for t in TEACHERS}
    for arm in ("stated", "beginner"):
        cells = {t: runs(ARM_DIR, f"{arm}-{t}-r") for t in TEACHERS}
        print(f"\n{arm} minus baseline, points per teacher ({', '.join(TEACHERS)}):")
        for key in ("err1", "stop2", "err2", "t10", "final"):
            groups = [([m[key] for m in cells[t]], [m[key] for m in base[t]]) for t in TEACHERS]
            diffs = " ".join(f"{100 * (statistics.mean(a) - statistics.mean(b)):+.0f}" for a, b in groups)
            mean, p = stratified_test(groups)
            print(f"  {key}: {diffs} | mean {100 * mean:+.1f}, stratified permutation p = {p:.3f}")
        print(f"\n{arm} checks, baseline -> {arm}:")
        for t in TEACHERS:
            parts = []
            for name, f in (
                ("turns", lambda ms: statistics.mean(m["turns"] for m in ms)),
                ("learned/turn", lambda ms: statistics.mean(m["learned_per_turn"] for m in ms)),
                ("explains/reply", lambda ms: statistics.mean(m["explains_per_reply"] for m in ms)),
            ):
                parts.append(f"{name} {f(base[t]):.1f} -> {f(cells[t]):.1f}")
            enders = sum(m["ender"] == "student" for m in base[t]), sum(m["ender"] == "student" for m in cells[t])
            parts.append(f"student said done first {enders[0]}/{len(base[t])} -> {enders[1]}/{len(cells[t])}")
            print(f"  {t}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
