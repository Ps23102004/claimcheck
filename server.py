"""stdlib http.server, bound to 127.0.0.1 ONLY. Serves the static UI and a
small JSON API. No third-party web framework - this is a local single-user
tool, not a service.
"""
from __future__ import annotations

import json
import mimetypes
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from ollama_client import CHAT_MODEL, OllamaError
from pipeline import reevaluate_claim, run_pipeline
from sources import Source

STATIC_DIR = Path(__file__).parent / "static"
FIXTURES_DIR = Path(__file__).parent / "fixtures"


def _sources_from_json(raw: list[dict]) -> list[Source]:
    return [Source(name=s.get("name", "source"), text=s.get("text", "")) for s in raw]


class Handler(BaseHTTPRequestHandler):
    model = CHAT_MODEL

    def log_message(self, fmt, *args):  # quieter default logging
        print(f"[claimcheck] {self.address_string()} {fmt % args}")

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self) -> dict:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _serve_static(self, rel_path: str) -> None:
        rel_path = rel_path.lstrip("/") or "index.html"
        target = (STATIC_DIR / rel_path).resolve()
        if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
            self.send_error(403, "forbidden")
            return
        if not target.is_file():
            self.send_error(404, "not found")
            return
        ctype = mimetypes.guess_type(str(target))[0] or "application/octet-stream"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        if self.path == "/api/demo":
            answer = (FIXTURES_DIR / "demo_answer.txt").read_text(encoding="utf-8")
            sources = [
                {"name": p.name, "text": p.read_text(encoding="utf-8")}
                for p in sorted(FIXTURES_DIR.glob("demo_source_*.txt"))
            ]
            self._send_json({"answer": answer, "sources": sources})
            return
        self._serve_static(self.path.split("?")[0])

    def do_POST(self) -> None:
        try:
            if self.path == "/api/check":
                body = self._read_json_body()
                sources = _sources_from_json(body.get("sources", []))
                result = run_pipeline(
                    body.get("answer", ""), sources, no_llm=bool(body.get("no_llm")), model=self.model
                )
                self._send_json(result)
                return
            if self.path == "/api/reevaluate":
                body = self._read_json_body()
                sources = _sources_from_json(body.get("sources", []))
                result = reevaluate_claim(body.get("claim_text", ""), sources, model=self.model)
                self._send_json(result)
                return
            self.send_error(404, "not found")
        except OllamaError as e:
            self._send_json({"error": str(e)}, status=502)
        except Exception as e:  # last-resort: loud, visible failure, never a silent 200
            self._send_json({"error": f"{type(e).__name__}: {e}"}, status=500)


def serve(port: int = 8420, model: str = CHAT_MODEL) -> None:
    Handler.model = model
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"claimcheck serving on http://127.0.0.1:{port} (127.0.0.1 only, not exposed to the network)")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    serve()
