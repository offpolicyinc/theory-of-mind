r"""Fast local `/v1/completions` server for `Qwen/Qwen3.8-27B` with live residual-stream steering via `vllm.LLM`.

Runs under `/home/peter-wang/.local/share/uv/tools/vllm/bin/python` with `enforce_eager=True` on the exact
`RedHatAI/Qwen3.8-27B-INT4` checkpoint used in the baseline, reminder, and oracle runs. Uses `LLM.apply_model` to
attach or hot-swap PyTorch forward hooks on `model.language_model.model.layers[lid]` inside `EngineCore`, adding
`delta_l = (alpha / |L|) * (rms_l * sqrt(D)) * v_l` into `(hidden_states + delta_l, residual)`.
Serves `/v1/models`, `/v1/completions`, and `/configure` on port 8012 for `QWEN_SERVER_URL=http://localhost:8012`.

Run: PYTHONPATH=. /home/peter-wang/.local/share/uv/tools/vllm/bin/python -m steering.steer_server --vectors <v.npz>
"""

import argparse
import json
import os
import queue
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

INT4_SNAPSHOT = str(
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--RedHatAI--Qwen3.8-27B-INT4"
    / "snapshots"
    / "91bd022d5b49442a868bc35008f6c21e1860edfa"
)


def parse_layers(spec: str) -> list[int]:
    """Parse `'28-56'` or `'20,24,28'` into a sorted list of integer layer indices."""
    if not spec or spec == "none":
        return []
    out: set[int] = set()
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return sorted(out)


class ResidualAddHook:
    """Top-level callable PyTorch forward hook adding `delta` to decoder-layer hidden states."""

    def __init__(self, delta: torch.Tensor):
        """Store bfloat16 steering vector `delta` on CUDA."""
        self.delta = delta

    def __call__(self, _mod, _args, output):
        """Add `self.delta` to `hidden_states` in `(hidden_states, residual)`."""
        hidden_states, residual = output
        return hidden_states + self.delta, residual


class SteerHookInstaller:
    """Pickleable top-level callable passed to `LLM.apply_model` inside `EngineCore`."""

    def __init__(self, vectors_path: str, vector_name: str, layers: list[int], alpha: float):
        """Record steering parameters to install inside `EngineCore`."""
        self.vectors_path = vectors_path
        self.vector_name = vector_name
        self.layers = layers
        self.alpha = alpha

    def __call__(self, model) -> int:
        """Clear prior steering hooks on `model` and attach fresh `ResidualAddHook` instances."""
        for h in getattr(model, "_steer_handles", []):
            h.remove()
        model._steer_handles = []
        if self.alpha == 0.0 or not self.layers:
            return 0
        data = np.load(self.vectors_path)
        lids = list(data["layer_ids"])
        rms = data["layer_rms"]
        if self.vector_name.startswith("random:"):
            seed = int(self.vector_name.split(":", 1)[1])
            rng = np.random.default_rng(seed)
            shape = data["v_coax"].shape
            vecs = rng.standard_normal(shape).astype(np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
        else:
            vecs = data[self.vector_name]
        dim_sqrt = float(vecs.shape[1]) ** 0.5
        scale = self.alpha / len(self.layers)
        dec_layers = model.language_model.model.layers
        for lid in self.layers:
            col = lids.index(lid)
            h_norm = float(rms[col]) * dim_sqrt
            delta = torch.tensor(scale * h_norm * vecs[col], dtype=torch.bfloat16, device="cuda")
            model._steer_handles.append(dec_layers[lid].register_forward_hook(ResidualAddHook(delta)))
        return len(model._steer_handles)


class VLLMSteeredEngine:
    """Thread-safe `vllm.LLM` wrapper with hot-swappable residual-stream forward hooks inside `EngineCore`."""

    def __init__(self, vectors_path: Path, vector_name: str, layers: list[int], alpha: float):
        """Initialize eager `vllm.LLM` on `RedHatAI/Qwen3.8-27B-INT4` and install initial steering hooks."""
        self.lock = threading.Lock()
        self.vectors_path = str(vectors_path.resolve())
        self.llm = LLM(
            model=INT4_SNAPSHOT,
            max_model_len=20000,
            max_num_seqs=4,
            max_num_batched_tokens=1536,
            gpu_memory_utilization=0.90,
            kv_cache_dtype="bfloat16",
            attention_backend="FLASH_ATTN",
            limit_mm_per_prompt={"image": 0, "video": 0},
            enforce_eager=True,
        )
        self.active_config = {"vector_name": vector_name, "layers": layers, "alpha": alpha}
        self.req_queue: queue.Queue = queue.Queue()
        self.configure(vector_name, layers, alpha)
        threading.Thread(target=self._batch_loop, daemon=True).start()

    def _batch_loop(self) -> None:
        """Continuously batch up to 4 concurrent completion requests into a single `llm.generate` pass."""
        while True:
            first = self.req_queue.get()
            batch = [first]
            deadline = threading.Event()
            deadline.wait(0.12)
            while len(batch) < 4:
                try:
                    batch.append(self.req_queue.get_nowait())
                except queue.Empty:
                    break
            prompts = [item[0] for item in batch]
            sps = [item[1] for item in batch]
            try:
                with self.lock:
                    outs = self.llm.generate(prompts, sps, use_tqdm=False)
                for (_, _, ev, box), out in zip(batch, outs, strict=True):
                    gen0 = out.outputs[0]
                    box["res"] = {
                        "choices": [{"text": gen0.text}],
                        "usage": {
                            "prompt_tokens": len(out.prompt_token_ids),
                            "completion_tokens": len(gen0.token_ids),
                        },
                        "steering": self.active_config,
                    }
                    ev.set()
            except Exception as exc:
                for _, _, ev, box in batch:
                    box["err"] = exc
                    ev.set()

    def configure(self, vector_name: str, layers: list[int], alpha: float) -> dict:
        """Install or clear residual-stream steering hooks inside `EngineCore` via `apply_model`."""
        self.active_config = {"vector_name": vector_name, "layers": layers, "alpha": alpha}
        installer = SteerHookInstaller(self.vectors_path, vector_name, layers, alpha)
        installed = self.llm.apply_model(installer)
        return {"installed_hooks": installed, **self.active_config}

    def complete(self, body: dict) -> dict:
        """Execute one completion request and return an OpenAI-style JSON dict."""
        prompt = body["prompt"]
        max_tokens = int(body.get("max_tokens", 1024))
        temp = float(body.get("temperature", 1.0))
        top_p = float(body.get("top_p", 0.95))
        top_k = int(body.get("top_k", 20))
        penalty = float(body.get("presence_penalty", 0.0))
        stops = body.get("stop") or []

        sp = SamplingParams(
            max_tokens=max_tokens,
            temperature=temp,
            top_p=top_p if temp > 0 else 1.0,
            top_k=top_k if temp > 0 else -1,
            presence_penalty=penalty,
            stop=stops,
        )
        ev = threading.Event()
        box: dict = {}
        self.req_queue.put((prompt, sp, ev, box))
        ev.wait()
        if "err" in box:
            raise box["err"]
        return box["res"]


def main() -> None:
    """Start the steered vLLM HTTP completions server on `--port`."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--vectors", required=True, type=Path)
    ap.add_argument("--vector-name", default="v_gate")
    ap.add_argument("--layers", default="28-56")
    ap.add_argument("--alpha", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8012)
    a = ap.parse_args()

    engine = VLLMSteeredEngine(a.vectors, a.vector_name, parse_layers(a.layers), a.alpha)
    print(f"VLLMSteeredEngine ready on port {a.port}: {engine.active_config}", flush=True)

    class Handler(BaseHTTPRequestHandler):
        """Answers `/v1/models`, `/v1/completions`, and `/configure` HTTP requests."""

        def log_message(self, fmt: str, *args) -> None:
            """Keep console output quiet per request."""
            return

        def _send(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            """Serve `/v1/models`."""
            if self.path == "/v1/models":
                self._send(200, {"data": [{"id": "qwen", "root": INT4_SNAPSHOT, **engine.active_config}]})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:
            """Serve `/v1/completions` and `/configure`."""
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length)) if length else {}
            if self.path == "/v1/completions":
                self._send(200, engine.complete(body))
            elif self.path == "/configure":
                with engine.lock:
                    vname = body.get("vector_name", engine.active_config["vector_name"])
                    raw_layers = body.get("layers", engine.active_config["layers"])
                    layers = parse_layers(raw_layers) if isinstance(raw_layers, str) else list(raw_layers)
                    alpha = float(body.get("alpha", engine.active_config["alpha"]))
                    info = engine.configure(vname, layers, alpha)
                self._send(200, {"ok": True, **info})
            else:
                self._send(404, {"error": "not found"})

    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
