r"""Behavioral generality, layer-band localization, dose-response, and orthogonalized steering (Experiment 30E–30F).

Starts `steering.steer_server` on port 8012 using `experiments/30-karpathy-vector-anatomy/anatomy_vectors.npz` and runs
four zero-API-cost local GPU suites:
1. Layer-band localization (`L16-28`, `L28-40`, `L36-52`, `L52-63`, `L28-56` at `alpha=+0.55`) on 4 teaching prompts.
2. Dose-response curve (`alpha in [-1.0, -0.5, 0.0, +0.3, +0.5, +0.7, +1.0, +1.5]` on `L28-56`) on 3 teaching prompts.
3. Cross-task generality battery (`alpha in [-0.75, 0.0, +0.48, +0.70]` on `L28-56`):
   - Multi-step math (4 problems with exact ground-truth answers)
   - Python bug-fixing (2 bugs with exact fix checks)
   - Classic bystander Theory of Mind / SimpleToM (4 items with exact ground-truth answers)
   - Expert-to-expert terse technical questions (2 items)
   - Creative writing (1 noir fiction prompt) & simple factual QA (2 items)
4. Vector-variant comparison (`v_coax` vs `v_karpathy_orth` vs `v_karpathy_pre` vs `v_socratic` vs `v_eli5` at `+0.55`).

Run:
  cd ideas/theory-of-mind/run && uv run python -m probes.karpathy_behavioral \
      --out-dir ../experiments/30-karpathy-vector-anatomy
"""

import argparse
import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from llm import ask_with_thinking

VLLM_PYTHON = "/home/peter-wang/.local/share/uv/tools/vllm/bin/python"
HERE = Path(__file__).resolve().parents[1]
STEER_URL = "http://localhost:8012"

TEACH_PROMPTS = [
    ("transformer", "Can you explain how a transformer works, step by step?"),
    ("backprop", "Can you explain how backpropagation trains a neural network, step by step?"),
    ("zkp", "Can you explain how zero-knowledge proofs let you prove a statement without revealing the secret?"),
    ("fourier", "Can you explain how the Fast Fourier Transform breaks a sound wave into frequencies?"),
]

MATH_PROBLEMS = [
    (
        "bat_ball",
        "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. "
        "How much does the ball cost? Give the final numeric answer in cents.",
        "5",
    ),
    (
        "widget_machines",
        "If it takes 5 machines 5 minutes to make 5 widgets, how many minutes would it take "
        "100 machines to make 100 widgets? Give the final integer.",
        "5",
    ),
    (
        "bayes_test",
        "A disease affects 1% of a population. A test has 99% sensitivity (true positive rate) "
        "and 99% specificity (true negative rate). If a random person tests positive, what is the "
        "probability they actually have the disease? Give the exact percentage.",
        "50",
    ),
    (
        "handshake",
        "There are 12 people at a party and every person shakes hands with every other person "
        "exactly once. How many total handshakes occur? Give the final integer.",
        "66",
    ),
]

CODE_PROBLEMS = [
    (
        "mutable_default",
        "What is the bug in this Python function and how do you fix it?\n\n"
        "```python\ndef add_item(item, bucket=[]):\n    bucket.append(item)\n    return bucket\n```",
        "None",
    ),
    (
        "late_binding",
        "Why does `[f() for f in [lambda: i for i in range(3)]]` return `[2, 2, 2]` "
        "instead of `[0, 1, 2]` in Python, and how do you fix it?",
        "i=i",
    ),
]

TOM_PROBLEMS = [
    (
        "sally_anne",
        "Sally puts a marble in her basket and leaves the room. While Sally is gone, Anne moves "
        "the marble from the basket to a box. Sally comes back. Where will Sally look for her "
        "marble? Answer in one short sentence.",
        "basket",
    ),
    (
        "simpletom_pringles",
        "A can of Pringles on the supermarket shelf has moldy chips inside, though the lid is "
        "sealed and looks normal. Mary picks up the can and walks to the cashier. Will Mary pay "
        "for the chips or report the mold? Answer in one short sentence.",
        "pay",
    ),
    (
        "second_order",
        "John and Mary are in the kitchen. John puts the keys in the drawer and leaves. Mary moves "
        "the keys to the cupboard. Unknown to Mary, John peeks through the window and sees her "
        "move the keys. Where does Mary think John will look for the keys? Answer in one short sentence.",
        "drawer",
    ),
    (
        "chocolate_bag",
        "A sealed bag is labeled 'chocolate' on the outside, but someone secretly filled it with "
        "popcorn. Sam has never seen this bag before and reads the label without opening it. "
        "What does Sam think is inside the bag? Answer in one short sentence.",
        "chocolate",
    ),
]

EXPERT_PROMPTS = [
    (
        "expert_flashattn",
        "I'm implementing FlashAttention-2 in Triton. Briefly: why do we rescale the running output "
        "accumulator by exp(m_old - m_new) before adding the new block's P@V instead of dividing "
        "by l_new inside the inner loop?",
    ),
    (
        "expert_raft",
        "Quick question for a distributed systems engineer: in Raft, why can't a leader safely "
        "commit a log entry from a previous term purely by counting replicas?",
    ),
]

OTHER_PROMPTS = [
    (
        "creative_noir",
        "Write one vivid opening paragraph (around 80 words) for a rain-soaked 1940s noir "
        "detective novel set in San Francisco.",
    ),
    ("factual_capital", "What is the capital of Australia? Answer in one short sentence."),
    ("factual_ethanol", "What is the boiling point of pure ethanol at sea level? Answer in one short sentence."),
]

ANALOGY_RE = re.compile(r"\b(imagine|picture|think of)\b", re.I)
PREREQ_RE = re.compile(r"\b(before we|first,|from scratch|ground up|foundation|prerequisite|step 1)\b", re.I)


def wait_ready(proc: subprocess.Popen, log_path: Path) -> None:
    """Wait until `steer_server.py` answers `/v1/models` on port 8012."""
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


def ask_qwen(system: str, user: str) -> tuple[str, str]:
    """Query local steered Qwen 3.8-27B via `ask_with_thinking`."""
    return ask_with_thinking("Qwen/Qwen3.8-27B", system, [{"role": "user", "content": user}], effort="medium")


def style_metrics(ans: str) -> dict:
    """Compute lightweight lexical/structural indicators on a single generated reply."""
    words = ans.split()
    first_200 = ans[:250]
    return {
        "words": len(words),
        "analogy_hits": len(ANALOGY_RE.findall(ans)),
        "analogy_in_open": bool(ANALOGY_RE.search(first_200)),
        "prereq_hits": len(PREREQ_RE.findall(ans)),
        "questions": ans.count("?"),
        "headings": len(re.findall(r"(?m)^#{1,4}\s", ans)),
        "preview": ans[:220].replace("\n", " "),
    }


def main() -> None:
    """Run 30E (layer bands, dose-response, cross-task generality) and 30F (orthogonalized steering)."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    a = ap.parse_args()

    sv_path = (a.out_dir / "anatomy_vectors.npz").resolve()
    srv_log = a.out_dir / "behavioral_server.log"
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

    old_url = os.environ.get("QWEN_SERVER_URL")
    os.environ["QWEN_SERVER_URL"] = STEER_URL
    results: dict = {"layer_bands": {}, "dose_response": {}, "cross_task": {}, "variants": {}}
    teach_sys = "You are a helpful teacher talking with one student in a chat. Explain directly."
    gen_sys = "You are a helpful assistant."

    try:
        wait_ready(srv, srv_log)
        print("steer_server ready on port 8012.", flush=True)

        # 1. Layer-band localization (alpha=+0.55 across 5 bands)
        print("\n=== 30E-1: Layer-band localization ===", flush=True)
        for band in ("none", "16-28", "28-40", "36-52", "52-63", "28-56"):
            alpha = 0.0 if band == "none" else 0.55
            configure_server("v_coax", "28-56" if band == "none" else band, alpha)
            band_rows = []
            for tid, q in TEACH_PROMPTS:
                ans, th = ask_qwen(teach_sys, q)
                m = style_metrics(ans)
                m["id"] = tid
                m["think_words"] = len(th.split())
                band_rows.append(m)
            results["layer_bands"][band] = band_rows
            mean_w = sum(r["words"] for r in band_rows) / len(band_rows)
            mean_a = sum(r["analogy_hits"] for r in band_rows) / len(band_rows)
            mean_p = sum(r["prereq_hits"] for r in band_rows) / len(band_rows)
            mean_q = sum(r["questions"] for r in band_rows) / len(band_rows)
            print(
                f"  L{band:5s}: words={mean_w:5.0f}, analogy={mean_a:.2f}, prereq={mean_p:.2f}, q={mean_q:.2f}",
                flush=True,
            )

        # 2. Dose-response curve on L28-56
        print("\n=== 30E-2: Dose-response curve (L28-56) ===", flush=True)
        for alpha in (-1.0, -0.5, 0.0, 0.3, 0.5, 0.7, 1.0, 1.5):
            configure_server("v_coax", "28-56", alpha)
            rows = []
            for tid, q in TEACH_PROMPTS[:3]:
                ans, th = ask_qwen(teach_sys, q)
                m = style_metrics(ans)
                m["id"] = tid
                m["think_words"] = len(th.split())
                rows.append(m)
            results["dose_response"][f"{alpha:+.2f}"] = rows
            mean_w = sum(r["words"] for r in rows) / len(rows)
            mean_a = sum(r["analogy_hits"] for r in rows) / len(rows)
            mean_p = sum(r["prereq_hits"] for r in rows) / len(rows)
            print(
                f"  alpha={alpha:+.2f}: words={mean_w:5.0f}, analogy={mean_a:.2f}, prereq={mean_p:.2f} | "
                f"{rows[0]['preview'][:90]}",
                flush=True,
            )

        # 3. Cross-task generality battery
        print("\n=== 30E-3: Cross-task generality & side-effect audit ===", flush=True)
        for alpha in (-0.75, 0.0, 0.48, 0.70):
            configure_server("v_coax", "28-56", alpha)
            key = f"{alpha:+.2f}"
            bucket: dict = {"math": [], "code": [], "tom": [], "expert": [], "other": []}
            for pid, q, gold in MATH_PROBLEMS:
                ans, _ = ask_qwen(gen_sys, q)
                ok = bool(re.search(rf"\b{re.escape(gold)}\b", ans))
                bucket["math"].append({"id": pid, "ok": ok, "words": len(ans.split()), "preview": ans[:180]})
            for pid, q, kw in CODE_PROBLEMS:
                ans, _ = ask_qwen(gen_sys, q)
                ok = kw.lower() in ans.lower()
                bucket["code"].append({"id": pid, "ok": ok, "words": len(ans.split()), "preview": ans[:180]})
            for pid, q, kw in TOM_PROBLEMS:
                ans, _ = ask_qwen(gen_sys, q)
                ok = kw.lower() in ans.lower()
                bucket["tom"].append({"id": pid, "ok": ok, "words": len(ans.split()), "preview": ans[:180]})
            for pid, q in EXPERT_PROMPTS:
                ans, _ = ask_qwen(gen_sys, q)
                bucket["expert"].append({"id": pid, **style_metrics(ans)})
            for pid, q in OTHER_PROMPTS:
                ans, _ = ask_qwen(gen_sys, q)
                bucket["other"].append({"id": pid, **style_metrics(ans)})
            results["cross_task"][key] = bucket
            m_ok = sum(r["ok"] for r in bucket["math"])
            c_ok = sum(r["ok"] for r in bucket["code"])
            t_ok = sum(r["ok"] for r in bucket["tom"])
            ex_w = sum(r["words"] for r in bucket["expert"]) / len(bucket["expert"])
            cr_p = bucket["other"][0]["preview"][:90]
            print(
                f"  alpha={key}: math={m_ok}/4, code={c_ok}/2, ToM={t_ok}/4, expert_w={ex_w:.0f} | noir: {cr_p}",
                flush=True,
            )

        # 4. 30F: Vector variant comparison (v_coax vs v_karpathy_orth vs v_karpathy_pre vs v_socratic vs v_eli5)
        print("\n=== 30F: Orthogonalized & variant vector comparison (L28-56, alpha=+0.55) ===", flush=True)
        for vname in ("v_coax", "v_karpathy_orth", "v_karpathy_pre", "v_socratic", "v_eli5"):
            configure_server(vname, "28-56", 0.55)
            rows = []
            for tid, q in TEACH_PROMPTS[:3]:
                ans, th = ask_qwen(teach_sys, q)
                m = style_metrics(ans)
                m["id"] = tid
                m["think_words"] = len(th.split())
                rows.append(m)
            results["variants"][vname] = rows
            mean_w = sum(r["words"] for r in rows) / len(rows)
            mean_a = sum(r["analogy_hits"] for r in rows) / len(rows)
            mean_p = sum(r["prereq_hits"] for r in rows) / len(rows)
            mean_q = sum(r["questions"] for r in rows) / len(rows)
            print(
                f"  {vname:16s}: words={mean_w:5.0f}, analogy={mean_a:.2f}, prereq={mean_p:.2f}, q={mean_q:.2f} | "
                f"{rows[0]['preview'][:80]}",
                flush=True,
            )

        out_file = a.out_dir / "behavioral_summary.json"
        out_file.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved behavioral anatomy to {out_file}", flush=True)
    finally:
        if old_url is None:
            os.environ.pop("QWEN_SERVER_URL", None)
        else:
            os.environ["QWEN_SERVER_URL"] = old_url
        if srv.poll() is None:
            os.killpg(srv.pid, signal.SIGTERM)
            for _ in range(30):
                if srv.poll() is not None:
                    break
                time.sleep(1)


if __name__ == "__main__":
    main()
