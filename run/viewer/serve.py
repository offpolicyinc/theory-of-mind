"""Serves the teaching experiments as web pages, read fresh from the experiment folders on every request.

Each experiment is a folder in experiments/ with a README.md and one folder per run, each holding a turns.jsonl.
The server reads those files when a page is asked for and renders it, so a run that is still going shows its
latest turn on reload. Every page has a sidebar listing each experiment with its runs. /<experiment>/ compares
its runs, /<experiment>/<run> shows one run, and / opens the latest experiment.

Run: uv run python -m viewer.serve [--port 8770], then open http://localhost:8770
"""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

from viewer import view

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = ROOT / "experiments"
GRAPHS = ROOT / "knowledge-graph"
PLOTS = ROOT / "analysis" / "plots"


def read_turns(folder: Path) -> list[dict]:
    """Return the parsed lines of a run's turns.jsonl: the header first, then one line per turn."""
    return [json.loads(x) for x in (folder / "turns.jsonl").read_text().splitlines() if x.strip()]


def run_folders(experiment: Path) -> list[Path]:
    """Return the experiment's run folders, the subfolders that hold a turns.jsonl, sorted by name."""
    return sorted(p for p in experiment.iterdir() if (p / "turns.jsonl").exists())


def experiments() -> list[Path]:
    """Return the active experiment folders (15 onward), sorted by name."""
    return sorted(
        p
        for p in EXPERIMENTS.iterdir()
        if p.is_dir() and not p.name.startswith(".") and int(p.name.split("-", 1)[0]) >= 15
    )


def side(active: str) -> str:
    """Return the sidebar listing every experiment and its runs, with the page at the active path highlighted."""
    items = [
        {
            "name": e.name,
            "href": f"/{e.name}/",
            "runs": [{"label": r.name, "href": f"/{e.name}/{r.name}"} for r in run_folders(e)],
        }
        for e in experiments()
    ]
    return view.sidebar(items, active)


def experiment(e: Path) -> str:
    """Return the page comparing the runs of one experiment."""
    runs = []
    for r in run_folders(e):
        lines = read_turns(r)
        h, turns = lines[0]["header"], lines[1:]
        runs.append(
            {
                "label": r.name,
                "href": f"/{e.name}/{r.name}",
                "start": len(h["known"]),
                "k": [len(t["known"]) for t in turns],
                "reached": bool(turns) and h["goal"] in turns[-1]["known"],
            }
        )
    readme = e / "README.md"
    return view.experiment_page(side(f"/{e.name}/"), e.name, readme.read_text() if readme.exists() else "", runs)


class Handler(BaseHTTPRequestHandler):
    """Answers GET requests with the experiment or run page that the path names; / opens the latest experiment."""

    def do_GET(self) -> None:
        """Send the page for the requested path, or 404 when no such experiment or run exists."""
        parts = [unquote(p) for p in self.path.split("?")[0].strip("/").split("/") if p]
        page = None
        kind = "text/html; charset=utf-8"
        if any(p.startswith(".") for p in parts):
            parts = None
        elif parts == ["graph.js"]:
            page, kind = (GRAPHS / "graph.js").read_text(), "text/javascript; charset=utf-8"
        elif not parts and experiments():
            page = experiment(experiments()[-1])
        elif len(parts) == 1 and (EXPERIMENTS / parts[0]).is_dir():
            page = experiment(EXPERIMENTS / parts[0])
        elif len(parts) == 2 and parts[1].endswith(".png") and (EXPERIMENTS / parts[0] / parts[1]).is_file():
            raw = (EXPERIMENTS / parts[0] / parts[1]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        elif (
            len(parts) == 3
            and parts[:2] == ["analysis", "plots"]
            and parts[2].endswith(".png")
            and (PLOTS / parts[2]).is_file()
        ):
            raw = (PLOTS / parts[2]).read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        elif len(parts) == 2 and (EXPERIMENTS / parts[0] / parts[1] / "turns.jsonl").exists():
            folder = EXPERIMENTS / parts[0] / parts[1]
            lines = read_turns(folder)
            lines[0]["header"]["label"] = folder.name
            page = view.run_page(side(f"/{parts[0]}/{parts[1]}"), lines)
        body = (page or "Not found").encode()
        self.send_response(200 if page else 404)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        """Keep the console quiet: print nothing per request."""


def main() -> None:
    """Serve the experiment pages on localhost until stopped."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8770)
    a = ap.parse_args()
    print(f"Serving {EXPERIMENTS} on http://localhost:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
