"""Calls Claude with OAuth credentials for both structured JSON roles and the bash-enabled coding agent.

Reads ANTHROPIC_AUTH_TOKEN from the environment or `.env` beside this script. Supports plain chat (`ask`),
schema-constrained JSON (`ask_json`), and multi-step tool use (`run_coding_turn`) with a workspace-scoped `bash` tool.
"""

import json
import os
import subprocess
import time
from pathlib import Path

import anthropic

IDENTITY = "You are Claude Code, Anthropic's official CLI for Claude."

BASH_TOOL = {
    "name": "bash",
    "description": "Execute a bash command inside the project repository.",
    "input_schema": {
        "type": "object",
        "properties": {
            "command": {"type": "string", "description": "Shell command to run in the repository root."}
        },
        "required": ["command"],
        "additionalProperties": False,
    },
}


def _token() -> str:
    """Return the OAuth token from ANTHROPIC_AUTH_TOKEN or `.env` beside this script."""
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return os.environ["ANTHROPIC_AUTH_TOKEN"]
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("ANTHROPIC_AUTH_TOKEN="):
                return line.split("=", 1)[1].strip()
    raise SystemExit("Put ANTHROPIC_AUTH_TOKEN in the environment or in .env beside llm.py")


client = anthropic.Anthropic(
    api_key=None,
    auth_token=_token(),
    default_headers={"anthropic-beta": "oauth-2025-04-20"},
    max_retries=6,
)


def _call_stream(
    model: str,
    system: str,
    messages: list[dict],
    effort: str = "medium",
    schema: dict | None = None,
    tools: list[dict] | None = None,
):
    """Stream one Anthropic messages call with retry on transient transport drops."""
    params: dict = {"effort": effort}
    if schema:
        params["format"] = {"type": "json_schema", "schema": schema}
    kwargs: dict = {
        "model": model,
        "max_tokens": 16000,
        "system": [{"type": "text", "text": IDENTITY}, {"type": "text", "text": system}],
        "messages": messages,
        "output_config": params,
        "cache_control": {"type": "ephemeral"},
    }
    if tools:
        kwargs["tools"] = tools
    for attempt in range(5):
        try:
            with client.messages.stream(**kwargs) as stream:
                return stream.get_final_message()
        except anthropic.APIConnectionError:
            if attempt == 4:
                raise
            time.sleep(5 * 2**attempt)
    raise RuntimeError("unreachable")


def ask(model: str, system: str, messages: list[dict], effort: str = "medium", schema: dict | None = None) -> str:
    """Return Claude's text reply, or a JSON string matching `schema` when given."""
    reply = _call_stream(model, system, messages, effort=effort, schema=schema)
    if reply.stop_reason not in ("end_turn", "stop_sequence"):
        raise RuntimeError(f"reply stopped with {reply.stop_reason}")
    return "".join(b.text for b in reply.content if b.type == "text")


def ask_json(model: str, system: str, messages: list[dict], schema: dict, effort: str = "medium") -> dict:
    """Return Claude's reply parsed as JSON matching `schema`."""
    return json.loads(ask(model, system, messages, effort=effort, schema=schema))


def _exec_bash(command: str, cwd: Path, timeout_sec: int = 45) -> str:
    """Run a shell command inside `cwd` and return combined stdout/stderr (truncated if huge)."""
    env = os.environ.copy()
    env["PATH"] = f"{cwd / '.venv' / 'bin'}:/Users/nico/.local/bin:" + env.get("PATH", "")
    env.pop("ANTHROPIC_AUTH_TOKEN", None)
    try:
        proc = subprocess.run(
            ["/bin/zsh", "-lc", command],
            cwd=cwd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        out = out.strip() or f"(exit code {proc.returncode}, no output)"
        if len(out) > 12000:
            out = out[:6000] + "\n...[truncated]...\n" + out[-4000:]
        return f"[exit {proc.returncode}]\n{out}"
    except subprocess.TimeoutExpired:
        return f"[timeout after {timeout_sec}s]"


def run_coding_turn(
    model: str,
    system: str,
    messages: list[dict],
    workspace: Path,
    effort: str = "medium",
    max_steps: int = 25,
) -> tuple[str, list[dict]]:
    """Run one multi-step coding turn with `bash` in `workspace`, mutating `messages` in place.

    Returns `(final_text, tool_calls_log)`.
    """
    tool_log: list[dict] = []
    for _step in range(max_steps):
        reply = _call_stream(model, system, messages, effort=effort, tools=[BASH_TOOL])
        assistant_blocks = []
        tool_uses = []
        texts = []
        for b in reply.content:
            if b.type == "text":
                assistant_blocks.append({"type": "text", "text": b.text})
                texts.append(b.text)
            elif b.type == "tool_use":
                assistant_blocks.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
                tool_uses.append(b)
        messages.append({"role": "assistant", "content": assistant_blocks})
        if reply.stop_reason != "tool_use" or not tool_uses:
            return "\n".join(t.strip() for t in texts if t.strip()).strip(), tool_log

        tool_results = []
        for tu in tool_uses:
            cmd = tu.input.get("command", "")
            result_str = _exec_bash(cmd, workspace)
            tool_log.append({"command": cmd, "output_preview": result_str[:600]})
            tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": result_str})
        messages.append({"role": "user", "content": tool_results})

    messages.append(
        {
            "role": "user",
            "content": "Wrap up your tool work for this turn now and reply to the user with what you built.",
        }
    )
    final = _call_stream(model, system, messages, effort=effort)
    text = "".join(b.text for b in final.content if b.type == "text").strip()
    messages.append({"role": "assistant", "content": text})
    return text, tool_log
