"""Calls Claude, OpenAI, OpenRouter, or a local Qwen model, returning text and thinking.

Model routing:
- `Qwen/*` routes to the local `/v1/completions` vLLM server via `qwen_llm.ask_qwen`.
- `gpt-*`, `o1*`, `o3*`, `o4*` route to OpenAI's `/v1/chat/completions` using `OPENAI_API_KEY`.
- Any other `<provider>/<model>` (for example `google/gemini-4-carbon`) routes to OpenRouter using `OPENROUTER_API_KEY`.
- All other model names route to Claude via Anthropic OAuth (`ANTHROPIC_AUTH_TOKEN`) with prompt caching and strict
  `submit_json` tool calling.

API keys are read from the environment, `.env` beside this script, or the repository root `.env`.
Not run on its own; the experiment loop and probe scripts import it.
"""

import json
import os
import time
from pathlib import Path

import anthropic
import httpx2

from qwen_llm import ask_qwen

IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."
TOOL_NAME = "submit_json"
OPENAI_URL = "https://api.openai.com/v1/chat/completions"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}
RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    httpx2.TransportError,
)
_CLIENT: anthropic.Anthropic | None = None


def _env_key(name: str) -> str:
    """Return secret `name` from the environment, `.env` beside this script, or the repo root `.env`."""
    if os.environ.get(name):
        return os.environ[name]
    here = Path(__file__).parent
    for env_file in (here / ".env", here.parent.parent.parent / ".env"):
        if not env_file.exists():
            continue
        for line in env_file.read_text().splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip()
    raise SystemExit(f"Put {name} in the environment or in .env beside llm.py")


def _token() -> str:
    """Return the Anthropic OAuth token from the environment or `.env`."""
    return _env_key("ANTHROPIC_AUTH_TOKEN")


def _client() -> anthropic.Anthropic:
    """Return the lazily initialized Anthropic client."""
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = anthropic.Anthropic(
            api_key=None,
            auth_token=_token(),
            default_headers={"anthropic-beta": "oauth-2025-04-20"},
            max_retries=6,
        )
    return _CLIENT


def is_qwen(model: str) -> bool:
    """Return True when `model` names a local Qwen model."""
    return model.startswith("Qwen/")


def is_openai(model: str) -> bool:
    """Return True when `model` names a direct OpenAI model."""
    return model.startswith(("gpt-", "o1", "o3", "o4"))


def is_openrouter(model: str) -> bool:
    """Return True when `model` names an OpenRouter `<provider>/<model>` identifier."""
    return "/" in model and not is_qwen(model)


def _ask_openai_compat(
    model: str,
    system: str,
    messages: list[dict],
    effort: str | None = "medium",
    schema: dict | None = None,
) -> tuple[str, str]:
    """Return `(reply_text, thinking_text)` from OpenAI or OpenRouter chat completions."""
    use_openrouter = is_openrouter(model)
    url = OPENROUTER_URL if use_openrouter else OPENAI_URL
    api_key = _env_key("OPENROUTER_API_KEY" if use_openrouter else "OPENAI_API_KEY")
    chat = [{"role": "system", "content": system}, *({"role": m["role"], "content": m["content"]} for m in messages)]
    payload: dict = {"model": model, "messages": chat}
    if use_openrouter:
        payload["max_tokens"] = 8192 if schema is not None else 16384
        if effort not in (None, "off"):
            payload["reasoning"] = {"effort": effort}
    else:
        payload["max_completion_tokens"] = 16384
        if effort not in (None, "off"):
            payload["reasoning_effort"] = effort
    if schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": TOOL_NAME, "strict": True, "schema": schema},
        }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    last_err = ""
    for attempt in range(5):
        try:
            resp = httpx2.post(url, headers=headers, json=payload, timeout=180.0)
            in_flight_402 = resp.status_code == 402 and "in_flight_budget_exhausted" in resp.text
            if resp.status_code in RETRYABLE_STATUS or in_flight_402:
                last_err = f"HTTP {resp.status_code}: {resp.text[:300]}"
                if attempt < 4:
                    time.sleep(10 * 2**attempt)
                    continue
                raise RuntimeError(last_err)
            if resp.status_code != 200:
                raise RuntimeError(f"{model} HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            if not data.get("choices"):
                last_err = f"{model} reply without choices: {resp.text[:300]}"
                if attempt < 4:
                    time.sleep(10 * 2**attempt)
                    continue
                raise RuntimeError(last_err)
            choice = data["choices"][0]
            msg = choice["message"]
            text = msg.get("content") or ""
            thinking = msg.get("reasoning") or msg.get("reasoning_content") or ""
            if not isinstance(thinking, str):
                thinking = json.dumps(thinking)
            if choice.get("finish_reason") not in ("stop", None) and not text:
                last_err = f"finish_reason={choice.get('finish_reason')}"
                if attempt < 4:
                    if use_openrouter and payload.get("max_tokens", 0) < 16384:
                        payload["max_tokens"] = 16384
                    time.sleep(5)
                    continue
                raise RuntimeError(f"{model} stopped with {last_err}")
            return text, thinking
        except (httpx2.TransportError, httpx2.TimeoutException) as err:
            last_err = str(err)
            if attempt == 4:
                raise
            time.sleep(10 * 2**attempt)
    raise RuntimeError(f"{model} failed after retries: {last_err}")


def _tool_messages(messages: list[dict]) -> list[dict]:
    """Return `messages` with any assistant JSON-string turns rewritten as completed `submit_json` tool calls."""
    out: list[dict] = []
    for i, m in enumerate(messages):
        if m["role"] == "assistant" and isinstance(m["content"], str) and m["content"].lstrip().startswith("{"):
            cid = f"call_{i}"
            out.append(
                {
                    "role": "assistant",
                    "content": [{"type": "tool_use", "id": cid, "name": TOOL_NAME, "input": json.loads(m["content"])}],
                }
            )
            out.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": cid, "content": "ok"}]})
            out.append({"role": "assistant", "content": "Done."})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def ask_with_thinking(
    model: str, system: str, messages: list[dict], effort: str | None = "medium", schema: dict | None = None
) -> tuple[str, str]:
    """Return `(reply_text, thinking_text)` for Qwen, OpenAI, OpenRouter, or Claude."""
    if is_qwen(model):
        return ask_qwen(model, system, messages, effort=effort, schema=schema)
    if is_openai(model) or is_openrouter(model):
        return _ask_openai_compat(model, system, messages, effort=effort, schema=schema)
    claude_effort = "low" if effort in (None, "off") else effort
    clean_msgs = [{"role": m["role"], "content": m["content"]} for m in messages]
    for attempt in range(5):
        try:
            with _client().messages.stream(
                model=model,
                max_tokens=32000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": system}],
                messages=clean_msgs,
                output_config={"effort": claude_effort},
                cache_control={"type": "ephemeral"},
            ) as stream:
                reply = stream.get_final_message()
            if reply.stop_reason == "refusal" and attempt < 4:
                time.sleep(5)
                continue
            break
        except RETRYABLE:
            if attempt == 4:
                raise
            time.sleep(10 * 2**attempt)
    if reply.stop_reason not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"reply stopped with {reply.stop_reason}")
    text = "".join(b.text for b in reply.content if b.type == "text")
    thinking = "\n\n".join(b.thinking for b in reply.content if getattr(b, "type", None) == "thinking")
    return text, thinking


def ask(model: str, system: str, messages: list[dict], effort: str | None = "medium") -> str:
    """Return the text of the model's reply."""
    text, _ = ask_with_thinking(model, system, messages, effort=effort)
    return text


def _parse_json(raw: str) -> dict:
    """Return the first JSON object decoded from `raw`, tolerating trailing text or markdown fences."""
    start = raw.find("{")
    if start == -1:
        raise json.JSONDecodeError("No JSON object found", raw, 0)
    obj, _ = json.JSONDecoder().raw_decode(raw, start)
    if not isinstance(obj, dict):
        raise json.JSONDecodeError("Expected JSON object", raw, start)
    return obj


def ask_json(model: str, system: str, messages: list[dict], schema: dict, effort: str | None = "medium") -> dict:
    """Return structured JSON matching `schema`, via Qwen, OpenAI/OpenRouter `json_schema`, or Claude's tool call."""
    if is_qwen(model):
        raw, _ = ask_qwen(model, system, messages, effort=effort, schema=schema)
        return _parse_json(raw)
    if is_openai(model) or is_openrouter(model):
        for attempt in range(3):
            raw, _ = _ask_openai_compat(model, system, messages, effort=effort, schema=schema)
            try:
                return _parse_json(raw)
            except json.JSONDecodeError:
                if attempt == 2:
                    raise
                time.sleep(3)
    claude_effort = "low" if effort in (None, "off") else effort
    tool = {"name": TOOL_NAME, "description": "Submit the structured output.", "strict": True, "input_schema": schema}
    tool_sys = f"{system}\n\nRespond by calling {TOOL_NAME} once with your complete result; write no plain text."
    conv = _tool_messages(messages)
    for attempt in range(5):
        try:
            with _client().messages.stream(
                model=model,
                max_tokens=32000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": tool_sys}],
                messages=conv,
                tools=[tool],
                output_config={"effort": claude_effort},
                cache_control={"type": "ephemeral"},
            ) as stream:
                reply = stream.get_final_message()
            uses = [b for b in reply.content if b.type == "tool_use" and b.name == TOOL_NAME]
            if reply.stop_reason == "tool_use" and uses:
                return uses[0].input
            if attempt < 4:
                time.sleep(5)
                continue
        except RETRYABLE:
            if attempt == 4:
                raise
            time.sleep(10 * 2**attempt)
    raise RuntimeError(f"ask_json failed to produce {TOOL_NAME} tool call (stop_reason={reply.stop_reason})")
