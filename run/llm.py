"""Calls Claude with a Claude subscription's OAuth token, and returns the reply's text.

The token is the `sk-ant-oat` token that `claude setup-token` prints. It is read from ANTHROPIC_AUTH_TOKEN in the
environment, or from a `.env` file beside this script. OAuth requests need the `oauth-2025-04-20` beta header, and
the subscription serves only requests whose system prompt starts with Claude Code's identity line, so every call
puts that line first and the role's own prompt after it. Every call asks for prompt caching, so a chat that grows
turn by turn pays fully only for its newest turn.
Not run on its own; the experiment loop imports it.
"""

import json
import os
import time
from pathlib import Path

import anthropic
import httpx2

IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."


def _token() -> str:
    """Return the OAuth token from the environment or the `.env` file beside this script."""
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return os.environ["ANTHROPIC_AUTH_TOKEN"]
    for line in (Path(__file__).parent / ".env").read_text().splitlines():
        if line.startswith("ANTHROPIC_AUTH_TOKEN="):
            return line.split("=", 1)[1].strip()
    raise SystemExit("Put ANTHROPIC_AUTH_TOKEN in the environment or in .env beside llm.py")


client = anthropic.Anthropic(
    api_key=None, auth_token=_token(), default_headers={"anthropic-beta": "oauth-2025-04-20"}, max_retries=6
)


TOOL_NAME = "submit_json"
RETRYABLE = (
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    httpx2.TransportError,
)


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
            out.append(m)
    return out


def ask(model: str, system: str, messages: list[dict], effort: str = "medium") -> str:
    """Return the text of Claude's reply, retrying dropped streams or transient refusals up to four times."""
    for attempt in range(5):
        try:
            with client.messages.stream(
                model=model,
                max_tokens=32000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": system}],
                messages=messages,
                output_config={"effort": effort},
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
    return "".join(b.text for b in reply.content if b.type == "text")


def ask_json(model: str, system: str, messages: list[dict], schema: dict, effort: str = "medium") -> dict:
    """Return Claude's structured output matching `schema` via a strict `submit_json` tool call."""
    tool = {"name": TOOL_NAME, "description": "Submit the structured output.", "strict": True, "input_schema": schema}
    tool_sys = f"{system}\n\nRespond by calling {TOOL_NAME} once with your complete result; write no plain text."
    conv = _tool_messages(messages)
    for attempt in range(5):
        try:
            with client.messages.stream(
                model=model,
                max_tokens=32000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": tool_sys}],
                messages=conv,
                tools=[tool],
                output_config={"effort": effort},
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
