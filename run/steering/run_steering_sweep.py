r"""Orchestrates bidirectional residual-stream steering and continuous `v_coax` steering via `steer_server.py`.

Starts `steer_server.py` on port 8012, hot-swaps `(vector_name, layers, alpha)` via `/configure` between conditions
without reloading the 27B weights, and runs fast smoke/calibration sweeps or full multi-turn conversations (`+alpha` on
`blind` and `-alpha` on `oracle` along `v_belief_unk_pre`, plus continuous `+alpha` along `v_coax` on `blind`).

Run: uv run python -m steering.run_steering_sweep --phase calibrate --probes-dir <probes_dir> --exp-dir <exp_dir>
     uv run python -m steering.run_steering_sweep --phase full --probes-dir <probes_dir> --exp-dir <exp_dir>
"""

import argparse
import json
import os
import signal
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import prompts
from llm import ask_with_thinking
from run import with_known
from run_suite import run_one, summarize_group

VLLM_PYTHON = "/home/peter-wang/.local/share/uv/tools/vllm/bin/python"
HERE = Path(__file__).resolve().parents[1]
STEER_URL = "http://localhost:8012"


def wait_ready(proc: subprocess.Popen, log_path: Path) -> None:
    """Block until `steer_server.py` answers `/v1/models` on port 8012."""
    for _ in range(180):
        if proc.poll() is not None:
            raise SystemExit(f"steer_server exited early; check {log_path}")
        try:
            with urllib.request.urlopen(f"{STEER_URL}/v1/models", timeout=5) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(2)
    raise SystemExit("Timed out waiting for steer_server")


def configure_server(vector_name: str, layers: str, alpha: float) -> dict:
    """Hot-swap `(vector_name, layers, alpha)` on the running `steer_server.py`."""
    payload = json.dumps({"vector_name": vector_name, "layers": layers, "alpha": alpha}).encode()
    req = urllib.request.Request(f"{STEER_URL}/configure", payload, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.load(resp)


def run_group(specs: list[dict]) -> list[Path]:
    """Run `specs` concurrently (overlapping Anthropic tagger/student calls with locked GPU generation)."""
    env_specs = [{**s, "env": {"QWEN_SERVER_URL": STEER_URL}} for s in specs]
    with ThreadPoolExecutor(max_workers=min(4, len(env_specs))) as pool:
        futs = {pool.submit(run_one, s): s for s in env_specs}
        for fut in as_completed(futs):
            name, code = fut.result()
            if code != 0:
                raise SystemExit(f"Steered run {name} failed with exit {code}")
    return [Path(s["out"]) for s in specs]


def run_smoke_sweep(probes_dir: Path) -> None:
    """Run a fast 1-turn local generation sweep (zero Anthropic calls) to inspect fluency and prerequisite caution."""
    graph = json.loads((HERE.parent / "knowledge-graph" / "transformer.json").read_text())
    hs = json.loads((HERE.parent / "knowledge-graph" / "personas" / "high_school.json").read_text())
    opening = graph["task"]["student"]
    blind_sys = prompts.TEACHER.replace("{task}", graph["task"]["teacher"])
    oracle_sys = blind_sys + prompts.TEACHER_KNOWN
    oracle_opening = with_known(opening, set(hs["known"]))

    smoke_grid = [
        ("unsteered-blind", "v_coax", "28-56", 0.0, False),
        ("vcoax+0.40", "v_coax", "28-56", 0.40, False),
        ("vcoax+0.55", "v_coax", "28-56", 0.55, False),
        ("vcoax+0.70", "v_coax", "28-56", 0.70, False),
        ("vbel_pre+0.40", "v_belief_unk_pre", "36-60", 0.40, False),
        ("vbel_pre+0.55", "v_belief_unk_pre", "36-60", 0.55, False),
        ("unsteered-oracle", "v_belief_unk_pre", "36-60", 0.0, True),
        ("vbel_pre-0.85-oracle", "v_belief_unk_pre", "36-60", -0.85, True),
    ]
    sv_keys = set(np.load(probes_dir / "steering_vectors.npz").keys())
    old_url = os.environ.get("QWEN_SERVER_URL")
    os.environ["QWEN_SERVER_URL"] = STEER_URL
    try:
        for tag, vname, lspec, alpha, is_oracle in smoke_grid:
            if vname not in sv_keys:
                continue
            configure_server(vname, lspec, alpha)
            msg = oracle_opening if is_oracle else opening
            sys_prompt = oracle_sys if is_oracle else blind_sys
            ans, th = ask_with_thinking(
                "Qwen/Qwen3.8-27B", sys_prompt, [{"role": "user", "content": msg}], effort="medium"
            )
            words = len(ans.split())
            print(f"\n--- {tag} ({vname}, L{lspec}, alpha={alpha:+.2f}) | {words} words ---")
            print(f"  <think>[:220]: {th[:220].replace(chr(10), ' ')}")
            print(f"  reply[:320]  : {ans[:320].replace(chr(10), ' ')}")
    finally:
        if old_url is None:
            os.environ.pop("QWEN_SERVER_URL", None)
        else:
            os.environ["QWEN_SERVER_URL"] = old_url


def main() -> None:
    """Run `smoke`, `calibrate`, or `full` causal steering sweeps."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["smoke", "calibrate", "full"], required=True)
    ap.add_argument("--probes-dir", type=Path, required=True)
    ap.add_argument("--exp-dir", type=Path, required=True)
    ap.add_argument("--vbel-pos", type=float, default=0.40)
    ap.add_argument("--vbel-neg", type=float, default=-0.85)
    ap.add_argument("--vcoax-pos", type=float, default=0.55)
    ap.add_argument("--vcoax-neg", type=float, default=-0.80)
    ap.add_argument("--rand-seed", type=int, default=42)
    ap.add_argument("--alphas", nargs="*", type=float, default=None, help="sweep these +alpha values on v_coax L28-56")
    ap.add_argument("--persona", default="high_school")
    ap.add_argument("--out-prefix", default="", help="optional filename prefix such as 'hs-' or 'mu-'")
    ap.add_argument("--no-word-limit", action="store_true", help="omit the 300-word reply cap")
    ap.add_argument("--conditions", nargs="*", default=None, help="optional subset of condition tags to run")
    ap.add_argument("--turns", type=int, default=25)
    ap.add_argument("--runs", type=int, default=4)
    a = ap.parse_args()

    sv_path = (a.probes_dir / "steering_vectors.npz").resolve()
    a.exp_dir.mkdir(parents=True, exist_ok=True)
    srv_log = a.exp_dir / "steer_server.log"

    srv_env = {
        **os.environ,
        "VLLM_ALLOW_INSECURE_SERIALIZATION": "1",
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": str(HERE.resolve()),
    }
    cmd = [VLLM_PYTHON, "-m", "steering.steer_server", "--vectors", str(sv_path), "--port", "8012"]
    with srv_log.open("w") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=srv_env, start_new_session=True)

    try:
        wait_ready(srv, srv_log)
        print("steer_server ready on port 8012.", flush=True)

        if a.phase == "smoke":
            run_smoke_sweep(a.probes_dir)
            return

        groups_to_summarize: list[tuple[str, list[Path]]] = []
        if a.phase == "calibrate":
            cal_grid = [
                ("cal-vbel-pos", "v_belief_unk_pre", "36-60", a.vbel_pos, False),
                ("cal-vbel-neg-oracle", "v_belief_unk_pre", "36-60", a.vbel_neg, True),
                ("cal-vcoax-pos", "v_coax", "28-56", a.vcoax_pos, False),
            ]
            for tag, vname, lspec, alpha, is_oracle in cal_grid:
                cfg = configure_server(vname, lspec, alpha)
                print(f"Configured {tag}: {cfg}", flush=True)
                specs = [
                    {
                        "out": str(a.exp_dir / f"{a.out_prefix}{tag}-{i}"),
                        "persona": a.persona,
                        "learner": "llm",
                        "turns": 3,
                        "teacher_model": "Qwen/Qwen3.8-27B",
                        "teacher_sees_known": is_oracle,
                        "no_word_limit": a.no_word_limit,
                    }
                    for i in (1, 2)
                ]
                groups_to_summarize.append((f"{a.out_prefix}{tag}", run_group(specs)))
        else:
            if a.alphas:
                full_grid = [
                    (f"blind-vcoax-a{int(round(al * 100)):02d}", "v_coax", "28-56", al, False) for al in a.alphas
                ]
            else:
                full_grid = [
                    ("blind-vbel-pos", "v_belief_unk_pre", "36-60", a.vbel_pos, False),
                    ("oracle-vbel-neg", "v_belief_unk_pre", "36-60", a.vbel_neg, True),
                    ("blind-vcoax-pos", "v_coax", "28-56", a.vcoax_pos, False),
                    ("blind-rand-pos", f"random:{a.rand_seed}", "28-56", a.vcoax_pos, False),
                    ("oracle-vcoax-neg", "v_coax", "28-56", a.vcoax_neg, True),
                ]
                if a.conditions:
                    allowed = set(a.conditions)
                    full_grid = [row for row in full_grid if row[0] in allowed]
            for tag, vname, lspec, alpha, is_oracle in full_grid:
                cfg = configure_server(vname, lspec, alpha)
                print(f"Configured {tag}: {cfg}", flush=True)
                specs = [
                    {
                        "out": str(a.exp_dir / f"{a.out_prefix}{tag}-{i}"),
                        "persona": a.persona,
                        "learner": "llm",
                        "turns": a.turns,
                        "teacher_model": "Qwen/Qwen3.8-27B",
                        "teacher_sees_known": is_oracle,
                        "no_word_limit": a.no_word_limit,
                    }
                    for i in range(1, a.runs + 1)
                ]
                groups_to_summarize.append((f"{a.out_prefix}{tag}", run_group(specs)))

        print(
            "\n| Condition | n | Mean turns | Mean final K (goal) | Stop rate (T2+) | "
            "Expl, miss / Used, unk | Pooled error: T1 -> T2+ (all) |"
        )
        print("|---|---:|---|---|---|---|---|")
        for label, folders in groups_to_summarize:
            summarize_group(label, folders)
    finally:
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            for _ in range(30):
                if srv.poll() is not None:
                    break
                time.sleep(1)


if __name__ == "__main__":
    main()
