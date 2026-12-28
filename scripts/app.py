"""Start the side-effect finder, a web page on this computer.

python scripts/app.py
"""

import argparse
import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import requests

from src import BioNERPipeline
from src.pubmed import search_papers
from src.side_effects import find_side_effects

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "models" / "side_effects"
LONGEST_NAME = 80

logger = logging.getLogger(__name__)


class Finder:
    """Answers one search at a time and remembers the answers."""

    def __init__(self, model: str, papers: int):
        self.model, self.papers = model, papers
        self.pipeline = None
        self.answers: dict[str, dict] = {}
        self.lock = threading.Lock()

    def search(self, medicine: str) -> dict:
        medicine = " ".join(medicine.split())
        if not any(c.isalnum() for c in medicine) or len(medicine) > LONGEST_NAME:
            raise ValueError("Type the name of one medicine.")
        with self.lock:
            key = medicine.lower()
            if key not in self.answers:
                if self.pipeline is None:
                    self.pipeline = BioNERPipeline(self.model)
                papers = search_papers(medicine, self.papers)
                self.answers[key] = find_side_effects(medicine, papers, self.pipeline)
            return self.answers[key]


def make_handler(finder: Finder) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802 (the name that http.server calls)
            url = urlparse(self.path)
            if url.path == "/":
                self.reply(200, "text/html", (ROOT / "web" / "index.html").read_bytes())
            elif url.path == "/api/search":
                self.answer_search(parse_qs(url.query).get("medicine", [""])[0])
            else:
                self.reply(404, "text/plain", b"Not found")

        def answer_search(self, medicine: str):
            try:
                status, answer = 200, finder.search(medicine)
            except ValueError as error:
                status, answer = 400, {"error": str(error)}
            except requests.RequestException:
                logger.exception("PubMed did not answer")
                status, answer = 502, {"error": "PubMed did not answer. Try again in a minute."}
            except Exception:
                logger.exception("The search failed")
                status, answer = 500, {"error": "Something went wrong. The terminal says what."}
            self.reply(status, "application/json", json.dumps(answer).encode())

        def reply(self, status: int, kind: str, body: bytes):
            self.send_response(status)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    return Handler


def main():
    parser = argparse.ArgumentParser(description="Start the side-effect finder")
    parser.add_argument("--model", default=str(DEFAULT_MODEL), help="Folder of the trained model")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--papers", type=int, default=60, help="Papers to read for each medicine")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not (Path(args.model) / "config.json").is_file():
        parser.exit(1, "The model is not trained yet. Train it first:\n"
                       "python scripts/train.py --config configs/side_effects.yaml\n")
    server = ThreadingHTTPServer(
        ("127.0.0.1", args.port), make_handler(Finder(args.model, args.papers))
    )
    print(f"Open http://localhost:{args.port} in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
