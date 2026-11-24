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


def ask(model: str, system: str, messages: list[dict], effort: str = "medium", schema: dict | None = None) -> str:
    """Return the text of Claude's reply, or the JSON string matching the schema when one is given.

    A connection that drops, even in the middle of a reply, is retried up to four times.
    """
    params: dict = {"effort": effort}
    if schema:
        params["format"] = {"type": "json_schema", "schema": schema}
    for attempt in range(5):
        try:
            with client.messages.stream(
                model=model,
                max_tokens=32000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": system}],
                messages=messages,
                output_config=params,
                cache_control={"type": "ephemeral"},
            ) as stream:
                reply = stream.get_final_message()
            break
        except (anthropic.APIConnectionError, httpx2.TransportError):
            if attempt == 4:
                raise
            time.sleep(10 * 2**attempt)
    if reply.stop_reason not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"reply stopped with {reply.stop_reason}")
    return "".join(b.text for b in reply.content if b.type == "text")


def ask_json(model: str, system: str, messages: list[dict], schema: dict, effort: str = "medium") -> dict:
    """Return Claude's reply parsed as JSON matching the schema."""
    return json.loads(ask(model, system, messages, effort, schema))
