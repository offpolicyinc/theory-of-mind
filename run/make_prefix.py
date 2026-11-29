"""Runs one read-only bash exploration of a repository and freezes the transcript as a reusable prefix JSON file.

Before any student joins the chat, the teacher explores a temporary copy of the target repository with a read-only bash
tool until the teacher replies 'Ready.' All executed commands and outputs are written to a two-message JSON prefix file
that `run.py --prefix` prepends identically to every conversation, removing exploration variance across runs.

Run: uv run python make_prefix.py ../code-task/environment/conduit ../knowledge-graph/conduit_prefix.json
"""

import argparse
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from llm import IDENTITY, client

EXPLORE_SYSTEM = """\
You are preparing to teach a student how a backend codebase works. Use the bash tool to inspect the repository with
read-only commands (such as find, head, cat, or grep) until you understand the application structure, authentication,
dependency injection, database models and sessions, and repository queries and writes. Do not modify any files. Once you
have read the relevant source files and are ready to answer questions, stop calling bash and reply with one word: Ready.
"""

BASH_TOOL = {
    "name": "bash",
    "description": "Run a read-only shell command in the repository root.",
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}


def run_readonly(cmd: str, cwd: Path) -> str:
    """Execute one shell command in `cwd` and return combined stdout and stderr truncated to 24000 characters."""
    proc = subprocess.run(cmd, shell=True, cwd=cwd, capture_output=True, text=True, timeout=15)
    out = (proc.stdout + proc.stderr).strip() or "(no output)"
    return out[:24000]


def main() -> None:
    """Run the one-time repository exploration and save the frozen two-message prefix JSON."""
    ap = argparse.ArgumentParser()
    ap.add_argument("repo", type=Path, help="source repository directory to copy and explore")
    ap.add_argument("out", type=Path, help="output prefix JSON path")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--max-steps", type=int, default=15)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "repo"
        shutil.copytree(
            args.repo.resolve(),
            work,
            ignore=shutil.ignore_patterns(".venv", "__pycache__", ".pytest_cache", ".ruff_cache", "*.db", ".git"),
        )
        messages: list[dict] = [{"role": "user", "content": "Explore this repository so you are ready to explain it."}]
        transcript: list[str] = []

        for step in range(1, args.max_steps + 1):
            with client.messages.stream(
                model=args.model,
                max_tokens=16000,
                system=[{"type": "text", "text": IDENTITY}, {"type": "text", "text": EXPLORE_SYSTEM}],
                messages=messages,
                tools=[BASH_TOOL],
                output_config={"effort": "medium"},
                cache_control={"type": "ephemeral"},
            ) as stream:
                reply = stream.get_final_message()

            messages.append(
                {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": b.text}
                        if b.type == "text"
                        else {"type": "tool_use", "id": b.id, "name": b.name, "input": b.input}
                        for b in reply.content
                        if b.type in ("text", "tool_use")
                    ],
                }
            )
            uses = [b for b in reply.content if b.type == "tool_use" and b.name == "bash"]
            if not uses:
                print(f"Exploration finished after {step - 1} bash step(s).")
                break

            results = []
            for u in uses:
                cmd = u.input["command"]
                out = run_readonly(cmd, work)
                transcript.append(f"$ {cmd}\n{out}")
                results.append({"type": "tool_result", "tool_use_id": u.id, "content": out})
                print(f"step {step}: $ {cmd} ({len(out)} chars)", flush=True)
            messages.append({"role": "user", "content": results})

    prefix = [
        {
            "role": "user",
            "content": (
                "[Read-only bash exploration of the repository completed before the student joined the chat:]\n\n"
                + "\n\n".join(transcript)
            ),
        },
        {"role": "assistant", "content": "Ready."},
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(prefix, indent=2) + "\n")
    total_chars = sum(len(m["content"]) for m in prefix)
    print(f"Saved {len(transcript)} command(s) ({total_chars} chars) to {args.out}")


if __name__ == "__main__":
    main()
