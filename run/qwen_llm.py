"""Serves and calls local Qwen models over an OpenAI-style `/v1/completions` endpoint.

Starts `vllm serve` on port 8011 when needed, formats chats with the local Hugging Face tokenizer (keeping prior
turns' `reasoning_content` until the context budget trims the oldest thoughts first), generates `<think>` up to an
effort-matched token budget, closes `</think>`, and generates the final text or schema-constrained JSON reply. Also
supports pointing at an alternate local `/v1/completions` port (such as a steered server) via `QWEN_SERVER_URL`.

Run: uv run python qwen_llm.py start [Qwen/Qwen3.8-27B]
     uv run python qwen_llm.py stop
"""

import glob
import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from transformers import AutoTokenizer, PreTrainedTokenizerBase


@dataclass(frozen=True)
class ServedModel:
    """How vLLM loads one local Qwen model on the 24 GB GPU."""

    weights: str
    context: int
    at_once: int
    penalty: float
    options: tuple[str, ...] = ()


HUB = Path.home() / ".cache" / "huggingface" / "hub"
VLLM_BIN = Path.home() / ".local" / "share" / "uv" / "tools" / "vllm" / "bin" / "vllm"
MODELS = {
    "Qwen/Qwen3.5-9B": ServedModel("Qwen/Qwen3.5-9B", 32768, 32, 1.5, ("--gpu-memory-utilization", "0.88")),
    "Qwen/Qwen3.8-27B": ServedModel(
        str(HUB / "models--RedHatAI--Qwen3.8-27B-INT4" / "snapshots" / "91bd022d5b49442a868bc35008f6c21e1860edfa"),
        20000,
        24,
        0.0,
        ("--attention-backend", "FLASH_ATTN", "--kv-cache-dtype", "bfloat16"),
    ),
}
SAMPLING = {
    True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
    False: {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5},
}
THINK_BUDGETS = {"low": 1024, "medium": 2200, "high": 4500, "xhigh": 4500}
TEMPLATE_EFFORT = {"low": "low", "medium": "medium", "high": "xhigh", "xhigh": "xhigh"}
MAX_TEXT_TOKENS = 1400
MAX_JSON_TOKENS = 1000
DEFAULT_URL = "http://localhost:8011"
CACHE_DIR = Path.home() / ".cache" / "calls"
PID_FILE = CACHE_DIR / "qwen-server.pid"
LOG_FILE = CACHE_DIR / "qwen-server.log"
_TOKENIZERS: dict[str, PreTrainedTokenizerBase] = {}


def server_url() -> str:
    """Return the active Qwen completions server URL."""
    return os.environ.get("QWEN_SERVER_URL", DEFAULT_URL)


def base_model_name(model: str) -> str:
    """Return the underlying `Qwen/...` key for a model string that may carry a `+tag` suffix."""
    return model.split("+", 1)[0]


def tokenizer_for(model: str) -> PreTrainedTokenizerBase:
    """Return the cached local Hugging Face tokenizer for `model`."""
    base = base_model_name(model)
    if base not in _TOKENIZERS:
        weights = MODELS[base].weights
        if Path(weights).exists():
            _TOKENIZERS[base] = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        else:
            pattern = str(HUB / f"models--{weights.replace('/', '--')}" / "snapshots" / "*")
            matches = sorted(glob.glob(pattern))
            source = matches[-1] if matches else weights
            _TOKENIZERS[base] = AutoTokenizer.from_pretrained(source, local_files_only=bool(matches))
    return _TOKENIZERS[base]


def serving(url: str | None = None) -> str | None:
    """Return the model root currently served at `url`, or None when no server responds."""
    target = url or server_url()
    try:
        data = json.load(urllib.request.urlopen(f"{target}/v1/models", timeout=30))
    except (urllib.error.URLError, OSError, TimeoutError):
        return None
    return data["data"][0].get("root") or data["data"][0].get("id")


def _server_pgid() -> int | None:
    """Return the process-group id of the vLLM server started by this module, if still alive."""
    try:
        pgid = int(PID_FILE.read_text().strip())
        os.killpg(pgid, 0)
        return pgid
    except (FileNotFoundError, ValueError, ProcessLookupError):
        return None


def stop() -> None:
    """Stop the vLLM server started by this module and wait until its process group exits."""
    if pgid := _server_pgid():
        os.killpg(pgid, signal.SIGTERM)
        for _ in range(60):
            if not _server_pgid():
                break
            time.sleep(1)


def start(model: str = "Qwen/Qwen3.8-27B") -> None:
    """Start `vllm serve` for `model` and block until ready."""
    stop()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    spec = MODELS[base_model_name(model)]
    port = DEFAULT_URL.rsplit(":", 1)[1]
    vllm_exe = str(VLLM_BIN) if VLLM_BIN.exists() else "vllm"
    cmd = [
        vllm_exe,
        "serve",
        spec.weights,
        "--port",
        port,
        "--served-model-name",
        "qwen",
        "--max-model-len",
        str(spec.context),
        "--max-num-seqs",
        "8",
        "--max-num-batched-tokens",
        "1536",
        "--gpu-memory-utilization",
        "0.90",
        "--limit-mm-per-prompt",
        '{"image": 0, "video": 0}',
        *spec.options,
    ]
    env = os.environ | {
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
        "HF_HUB_OFFLINE": "1",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    }
    with LOG_FILE.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    PID_FILE.write_text(str(proc.pid))
    while not serving(DEFAULT_URL):
        if proc.poll() is not None:
            raise SystemExit(f"vLLM exited during startup; check {LOG_FILE}")
        time.sleep(2)


def _post(body: dict, served_name: str = "qwen") -> dict:
    """Send one `/v1/completions` request and return the parsed JSON response."""
    payload = json.dumps({"model": served_name, **body}).encode()
    req = urllib.request.Request(f"{server_url()}/v1/completions", payload, {"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=1800) as resp:
                return json.load(resp)
        except (urllib.error.URLError, TimeoutError, OSError):
            if attempt == 3:
                raise
            time.sleep(4 * (attempt + 1))
    raise RuntimeError("unreachable")


def format_prompt(
    model: str,
    system: str,
    messages: list[dict],
    effort: str | None = "medium",
    reserve_tokens: int = 3600,
) -> str:
    """Return the exact chat-templated prompt string, trimming oldest thoughts (then oldest middle turns) to fit."""
    base = base_model_name(model)
    spec = MODELS[base]
    tok = tokenizer_for(base)
    think = effort not in (None, "off")
    effort_kw = {"reasoning_effort": TEMPLATE_EFFORT.get(effort, effort)} if (think and isinstance(effort, str)) else {}
    room = spec.context - reserve_tokens - 64
    chat = [{"role": "system", "content": system}, *(dict(m) for m in messages)]
    thought_msgs = [m for m in chat if "reasoning_content" in m]
    while True:
        text = tok.apply_chat_template(
            chat, tokenize=False, add_generation_prompt=True, enable_thinking=think, **effort_kw
        )
        if len(tok(text, add_special_tokens=False).input_ids) <= room:
            return text
        if thought_msgs:
            del thought_msgs.pop(0)["reasoning_content"]
        elif len(chat) >= 6:
            del chat[3:5]
        else:
            return text


def _extract_json_str(raw: str) -> str:
    """Strip optional markdown code fences around a JSON object string."""
    s = raw.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        s = "\n".join(lines[1:-1] if lines[-1].strip().startswith("```") else lines[1:]).strip()
    start_i = s.find("{")
    end_i = s.rfind("}")
    if start_i != -1 and end_i != -1 and end_i > start_i:
        return s[start_i : end_i + 1]
    return s


def ask_qwen(
    model: str,
    system: str,
    messages: list[dict],
    effort: str | None = "medium",
    schema: dict | None = None,
) -> tuple[str, str]:
    """Return `(answer_text, thinking_text)` from a served local Qwen model, respecting exact context bounds."""
    base = base_model_name(model)
    spec = MODELS[base]
    tok = tokenizer_for(base)
    if server_url() == DEFAULT_URL and _server_pgid() is None and serving(DEFAULT_URL) is None:
        start(base)
    think = effort not in (None, "off")
    budget = THINK_BUDGETS.get(effort or "medium", 2200)
    eff_think = min(budget, 600) if schema else budget
    max_answer = MAX_JSON_TOKENS if schema else MAX_TEXT_TOKENS
    reserve = (eff_think if think else 0) + max_answer
    base_prompt = format_prompt(base, system, messages, effort=effort, reserve_tokens=reserve)
    sampling = SAMPLING[think] | ({"presence_penalty": spec.penalty} if think else {})
    thinking = ""
    answer = ""
    prompt = base_prompt
    for attempt in range(4):
        prompt = base_prompt
        if think:
            p_len = len(tok(prompt, add_special_tokens=False).input_ids)
            cur_think = max(256, min(eff_think, spec.context - p_len - max_answer - 48))
            thought = _post({"prompt": prompt, "max_tokens": cur_think, "stop": ["</think>"], **sampling})
            thinking = thought["choices"][0]["text"].strip()
            prompt = f"{prompt}{thinking}\n</think>\n\n"
        p2_len = len(tok(prompt, add_special_tokens=False).input_ids)
        cur_answer = max(256, min(max_answer, spec.context - p2_len - 32))
        extra: dict = {"min_tokens": 4} if (attempt > 0 and not schema) else {}
        if schema and server_url() == DEFAULT_URL:
            extra["structured_outputs"] = {"json": schema}
        answered = _post({"prompt": prompt, "max_tokens": cur_answer, **sampling, **extra})
        answer = answered["choices"][0]["text"].strip()
        if answer:
            break
    if schema:
        candidate = _extract_json_str(answer)
        req_keys = set(schema.get("required", ()))
        try:
            parsed = json.loads(candidate)
            if not isinstance(parsed, dict) or not req_keys <= set(parsed):
                raise ValueError("missing required schema keys")
            answer = candidate
        except (json.JSONDecodeError, ValueError):
            forced = _post(
                {"prompt": prompt, "max_tokens": cur_answer, **sampling, "structured_outputs": {"json": schema}}
            )
            answer = _extract_json_str(forced["choices"][0]["text"])
    if not answer:
        raise RuntimeError("Qwen returned an empty answer")
    return answer, thinking


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "start"
    if cmd == "stop":
        stop()
    elif cmd == "start":
        target = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3.8-27B"
        start(target)
        print(f"Serving {serving()} at {server_url()}")
    else:
        raise SystemExit(f"Unknown command: {cmd}")
