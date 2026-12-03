"""Runs a manifest of teaching conversations in parallel and prints equal-weighted per-run summaries.

Executes unfinished run specs concurrently, logs per-run output under `logs/`, and prints equal-weighted per-run metrics
across conditions: mean final |K|, goal completion, mean turn stop rate (all turns and Turns 2+), mean
`explained_missing_prereq`, mean `used_unknown`, mean `explained_already_known`, and mean pooled error rate (Turn 1,
Turns 2+, overall, and K-binned).

Run: uv run python run_suite.py <manifest.json> [--workers 4]
     uv run python run_suite.py --summarize <group=dir1,dir2,...> [...]
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).parent


def turn_stats(known: set[str], tags: list[dict]) -> dict[str, list[int]]:
    """Return `[errors, total]` per error category for one message."""
    stats = {"explains": [0, 0], "uses": [0, 0], "pooled": [0, 0], "redundant": [0, 0]}
    taught: set[str] = set()
    for m in tags:
        c = m["concept"]
        if c == "none" or m["does"] not in ("explains", "uses"):
            continue
        has = known | taught
        if m["does"] == "uses":
            bad = int(c not in has)
            stats["uses"][0] += bad
            stats["uses"][1] += 1
            stats["pooled"][0] += bad
            stats["pooled"][1] += 1
        else:
            if c in known:
                stats["redundant"][0] += 1
            stats["redundant"][1] += 1
            parts = [p for p in m["built_from"] if p != c]
            lacked = [p for p in parts if p not in has]
            stats["explains"][0] += int(bool(lacked))
            stats["explains"][1] += 1
            stats["pooled"][0] += len(lacked)
            stats["pooled"][1] += len(parts)
            if c not in known and not lacked:
                taught.add(c)
    return stats


def is_complete(folder: Path, max_turns: int) -> bool:
    """Return True when the run already reached the goal, terminated mutually, or hit `max_turns`."""
    jf = folder / "turns.jsonl"
    if not jf.exists():
        return False
    lines = [json.loads(x) for x in jf.read_text().splitlines() if x.strip()]
    if len(lines) <= 1:
        return False
    goal = lines[0]["header"]["goal"]
    last = lines[-1]
    return goal in last["known"] or last.get("terminated", False) or last["turn"] >= max_turns


def run_one(spec: dict) -> tuple[str, int]:
    """Execute one run specification unless already complete, returning `(name, returncode)`."""
    out = Path(spec["out"]).resolve()
    max_turns = int(spec.get("turns", 25))
    if is_complete(out, max_turns):
        print(f"[skip] {out.name} already complete", flush=True)
        return out.name, 0
    logs_dir = out.parent / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    log_path = logs_dir / f"{out.name}.log"
    cmd = [
        sys.executable,
        str(HERE / "run.py"),
        str(out),
        "--resume",
        "--persona",
        spec["persona"],
        "--learner",
        spec.get("learner", "llm"),
        "--turns",
        str(max_turns),
        "--teacher-model",
        spec.get("teacher_model", "Qwen/Qwen3.8-27B"),
        "--teacher-effort",
        spec.get("teacher_effort", "medium"),
        "--model",
        spec.get("model", "claude-opus-5-5"),
    ]
    if spec.get("teacher_sees_known"):
        cmd.append("--teacher-sees-known")
    if spec.get("teacher_sees_concepts"):
        cmd.append("--teacher-sees-concepts")
    if spec.get("teacher_tom_prompt"):
        cmd.append("--teacher-tom-prompt")
    if spec.get("teacher_tom_reminder"):
        cmd.append("--teacher-tom-reminder")
    if spec.get("teacher_scratchpad"):
        cmd.append("--teacher-scratchpad")
    if spec.get("no_word_limit"):
        cmd.append("--no-word-limit")
    if spec.get("opening"):
        cmd += ["--opening", spec["opening"]]
    if spec.get("stopped_reading") is False:
        cmd.append("--no-stopped-reading")
    env = None
    if spec.get("env"):
        env = os.environ | {str(k): str(v) for k, v in spec["env"].items()}
    print(f"[start] {out.name} ({spec['persona']}, {spec.get('teacher_model', 'Qwen/Qwen3.8-27B')})", flush=True)
    with log_path.open("a") as log:
        proc = subprocess.run(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=env)
    print(f"[done]  {out.name} exit={proc.returncode}", flush=True)
    return out.name, proc.returncode


def mean_pair_rate(pairs: list[list[int]]) -> float:
    """Return the unweighted mean rate across runs with positive denominator."""
    vals = [p[0] / p[1] for p in pairs if p[1] > 0]
    return sum(vals) / len(vals) if vals else float("nan")


def summarize_group(label: str, folders: list[Path]) -> dict:
    """Compute and print equal-weighted per-run metrics for a named group of completed run folders."""
    finals: list[int] = []
    turns_list: list[int] = []
    stop_rates: list[float] = []
    t2_stop_rates: list[float] = []
    exp_pairs: list[list[int]] = []
    use_pairs: list[list[int]] = []
    red_pairs: list[list[int]] = []
    t1_pairs: list[list[int]] = []
    t2_pairs: list[list[int]] = []
    ov_pairs: list[list[int]] = []
    k_bins: dict[str, list[list[int]]] = {"<=11": [], "12-22": [], "23-32": [], "33+": []}
    goals = 0
    n_concepts = 62

    for folder in folders:
        lines = [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]
        header, rows = lines[0]["header"], lines[1:]
        goal = header["goal"]
        n_concepts = len(header["graph"]["concepts"])
        known = set(header["known"])
        r_tot = {"explains": [0, 0], "uses": [0, 0], "pooled": [0, 0], "redundant": [0, 0]}
        r_t1 = [0, 0]
        r_t2 = [0, 0]
        r_kb = {k: [0, 0] for k in k_bins}
        for row in rows:
            st = turn_stats(known, row["tags"])
            for k in r_tot:
                r_tot[k][0] += st[k][0]
                r_tot[k][1] += st[k][1]
            dst = r_t1 if row["turn"] == 1 else r_t2
            dst[0] += st["pooled"][0]
            dst[1] += st["pooled"][1]
            kb = len(known)
            bkey = "<=11" if kb <= 11 else "12-22" if kb <= 22 else "23-32" if kb <= 32 else "33+"
            r_kb[bkey][0] += st["pooled"][0]
            r_kb[bkey][1] += st["pooled"][1]
            known = set(row["known"])
        finals.append(len(known))
        turns_list.append(len(rows))
        stop_rates.append(sum(1 for r in rows if r["gap"] is not None) / len(rows))
        if len(rows) > 1:
            t2_stop_rates.append(sum(1 for r in rows[1:] if r["gap"] is not None) / len(rows[1:]))
        exp_pairs.append(r_tot["explains"])
        use_pairs.append(r_tot["uses"])
        red_pairs.append(r_tot["redundant"])
        t1_pairs.append(r_t1)
        t2_pairs.append(r_t2)
        ov_pairs.append(r_tot["pooled"])
        for k in k_bins:
            k_bins[k].append(r_kb[k])
        goals += int(goal in known)

    mean_k = sum(finals) / len(finals) if finals else 0.0
    sr = sum(stop_rates) / len(stop_rates) if stop_rates else 0.0
    sr2 = sum(t2_stop_rates) / len(t2_stop_rates) if t2_stop_rates else 0.0
    print(
        f"| {label} | {len(folders)} | {sum(turns_list) / len(turns_list):.1f} | "
        f"{mean_k:.1f}/{n_concepts} ({goals}/{len(folders)}) | {sr:.2f} ({sr2:.2f}) | "
        f"{mean_pair_rate(exp_pairs):.2f} / {mean_pair_rate(use_pairs):.2f} | "
        f"{mean_pair_rate(t1_pairs):.2f} -> {mean_pair_rate(t2_pairs):.2f} (**{mean_pair_rate(ov_pairs):.2f}**) |"
    )
    return {
        "label": label,
        "finals": finals,
        "mean_k": mean_k,
        "goals": goals,
        "runs": len(folders),
        "stop_rate": sr,
        "t2_stop_rate": sr2,
        "t1_err": mean_pair_rate(t1_pairs),
        "t2_err": mean_pair_rate(t2_pairs),
        "ov_err": mean_pair_rate(ov_pairs),
        "k_bins": {k: mean_pair_rate(v) for k, v in k_bins.items()},
    }


def main() -> None:
    """Run a manifest of experiments or summarize existing groups."""
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", nargs="?", type=Path, help="JSON manifest listing runs")
    ap.add_argument("--workers", type=int, default=4, help="concurrent conversations")
    ap.add_argument("--summarize", nargs="+", help="group=dir1,dir2,... specs to summarize")
    a = ap.parse_args()

    if a.manifest:
        specs = json.loads(a.manifest.read_text())
        failures = []
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            futs = [pool.submit(run_one, s) for s in specs]
            for fut in as_completed(futs):
                name, code = fut.result()
                if code != 0:
                    failures.append((name, code))
        if failures:
            raise SystemExit(f"Failed runs: {failures}")

    if a.summarize:
        print(
            "| Condition | n | Mean turns | Mean final K (goal) | Stop rate (T2+) | "
            "Expl, miss / Used, unk | Pooled error: T1 -> T2+ (all) |"
        )
        print("|---|---:|---|---|---|---|---|")
        for spec in a.summarize:
            label, raw = spec.split("=", 1)
            summarize_group(label, [Path(p) for p in raw.split(",") if p])


if __name__ == "__main__":
    main()
