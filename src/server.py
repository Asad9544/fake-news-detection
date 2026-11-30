"""HTTP server and REST API for Fake News Detection."""

from __future__ import annotations

import csv
import json
import mimetypes
import threading
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from src.pipeline import FakeNewsDetector


class HistoryStore:
    """Thread-safe JSON store for classification history."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def list_items(self) -> list[dict[str, Any]]:
        with self._lock:
            raw = self.path.read_text(encoding="utf-8").strip() or "[]"
            return list(reversed(json.loads(raw)))

    def append_item(self, item: dict[str, Any]) -> dict[str, Any]:
        record = {
            "id": f"fnd-{uuid.uuid4().hex[:8]}",
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            **item,
        }
        with self._lock:
            raw = self.path.read_text(encoding="utf-8").strip() or "[]"
            items = json.loads(raw)
            items.append(record)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(items[-100:], indent=2), encoding="utf-8")
            tmp.replace(self.path)
        return record

    def clear(self) -> None:
        with self._lock:
            self.path.write_text("[]", encoding="utf-8")


def load_sample_articles(csv_path: Path) -> list[dict[str, str]]:
    samples_ids = {"1", "2", "13", "61", "62", "126", "127"}
    out: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["id"] in samples_ids:
                out.append(
                    {
                        "id": row["id"],
                        "title": row["title"],
                        "text": row["text"],
                        "category": row["category"],
                        "true_label": row["label"],
                    }
                )
    return out


def make_handler(project_root: Path):
    frontend_dir = project_root / "frontend"
    assets_dir = project_root / "assets"
    detector = FakeNewsDetector(project_root)
    history = HistoryStore(project_root / "data" / "history.json")
    samples = load_sample_articles(project_root / "data" / "fake_news_dataset.csv")

    downloadables = {
        "/downloads/Fake_News_Detection.pptx": (
            project_root / "presentation" / "Fake_News_Detection.pptx",
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        ),
        "/downloads/Fake_News_Detection_Project_Report.pdf": (
            project_root / "report" / "Fake_News_Detection_Project_Report.pdf",
            "application/pdf",
        ),
    }

    class FakeNewsHandler(BaseHTTPRequestHandler):
        server_version = "FakeNewsDetection/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, data: Any) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(
            self, path: Path, content_type_override: str | None = None, as_attachment: bool = False
        ) -> None:
            if not path.exists() or not path.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "File not found"})
                return
            mime, _ = mimetypes.guess_type(str(path))
            content = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", content_type_override or mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(content)))
            if as_attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            try:
                self.wfile.write(content)
            except BrokenPipeError:
                pass

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def do_GET(self) -> None:
            path = urlparse(self.path).path

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok", "service": "Fake News Detection"})
                return

            if path == "/api/metrics":
                metrics_path = project_root / "models" / "metrics.json"
                data = json.loads(metrics_path.read_text(encoding="utf-8"))
                self._send_json(HTTPStatus.OK, data)
                return

            if path == "/api/samples":
                self._send_json(HTTPStatus.OK, {"samples": samples})
                return

            if path == "/api/history":
                self._send_json(HTTPStatus.OK, {"history": history.list_items()})
                return

            if path in downloadables:
                dl_path, dl_mime = downloadables[path]
                self._send_file(dl_path, content_type_override=dl_mime, as_attachment=True)
                return

            if path.startswith("/assets/"):
                rel = path.removeprefix("/assets/")
                target = (assets_dir / rel).resolve()
                if assets_dir.resolve() not in target.parents:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
                    return
                self._send_file(target)
                return

            if path in ("/", "/index.html"):
                self._send_file(frontend_dir / "index.html")
                return

            target = (frontend_dir / path.lstrip("/")).resolve()
            if frontend_dir.resolve() in target.parents and target.is_file():
                self._send_file(target)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            if path != "/api/predict":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})
                return
            try:
                payload = self._read_json()
            except json.JSONDecodeError:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid JSON body"})
                return

            title = str(payload.get("title") or "").strip()
            text = str(payload.get("text") or "").strip()
            if not title and not text:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide a headline or article text"})
                return

            model_name = str(payload.get("model") or "logistic_regression")
            result = detector.predict(title=title, text=text, model_name=model_name)
            if payload.get("save_history", True):
                history.append_item(
                    {
                        "title": title or "(Untitled snippet)",
                        "text_preview": text[:160],
                        "label": result["label"],
                        "confidence": result["confidence"],
                        "model_used": result["model_used"],
                    }
                )
            self._send_json(HTTPStatus.OK, result)

        def do_DELETE(self) -> None:
            path = urlparse(self.path).path
            if path == "/api/history":
                history.clear()
                self._send_json(HTTPStatus.OK, {"cleared": True})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Route not found"})

    return FakeNewsHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8780,
    project_root: Path | None = None,
) -> ThreadingHTTPServer:
    root = project_root or Path(__file__).resolve().parent.parent
    return ThreadingHTTPServer((host, port), make_handler(root))
