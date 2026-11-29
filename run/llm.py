"""Calls Claude (Anthropic OAuth with strict tool calling) or a local Qwen model, returning text and thinking.

Claude requests read `ANTHROPIC_AUTH_TOKEN` from the environment or `.env` beside this script, prepend Claude Code's
identity line, enable prompt caching, and use strict `submit_json` tool calling for structured outputs. Model names
starting with `Qwen/` route to the local `/v1/completions` server and return both the final reply and `<think>` text.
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
RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    httpx2.TransportError,
)
_CLIENT: anthropic.Anthropic | None = None


def _token() -> str:
    """Return the OAuth token from the environment or the `.env` file beside this script."""
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return os.environ["ANTHROPIC_AUTH_TOKEN"]
    for line in (Path(__file__).parent / ".env").read_text().splitlines():
        if line.startswith("ANTHROPIC_AUTH_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("Put ANTHROPIC_AUTH_TOKEN in the environment or in .env beside llm.py")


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
    """Return `(reply_text, thinking_text)` for either a local Qwen model or a Claude model."""
    if is_qwen(model):
        return ask_qwen(model, system, messages, effort=effort, schema=schema)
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


def ask_json(model: str, system: str, messages: list[dict], schema: dict, effort: str | None = "medium") -> dict:
    """Return structured JSON matching `schema`, via `ask_qwen` or Claude's strict `submit_json` tool."""
    if is_qwen(model):
        raw, _ = ask_qwen(model, system, messages, effort=effort, schema=schema)
        return json.loads(raw)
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
