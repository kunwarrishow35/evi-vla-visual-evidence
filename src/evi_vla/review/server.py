"""Strict localhost-only (127.0.0.1) blind review HTTP server."""
from __future__ import annotations

import csv
import json
import mimetypes
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .schema import FIXED_CLAIM, RUBRIC_VERSION
from .storage import ReviewStore

CASE_ID_RE = re.compile(r"^c_[0-9a-f]{16}$")
STATIC_DIR = Path(__file__).resolve().parent / "static"


def load_blind_panel_assets(
    panel_csv: Path,
    stage1b_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[int, Path]]]:
    """Build strictly anonymous panel records and whitelisted frame file paths.

    No scenario IDs, camera names, phase numbers, scene kinds, captions, or
    splits are included in the public list sent to the browser.
    """
    with panel_csv.open("r", encoding="utf-8", newline="") as fh:
        panel_rows = list(csv.DictReader(fh))
    case_ids = [r["opaque_case_id"].strip() for r in panel_rows]

    rel_times: dict[str, dict[int, float]] = {}
    frame_paths: dict[str, dict[int, Path]] = {}
    frames_manifest = stage1b_dir / "manifests" / "frame_manifest.csv"
    case_set = set(case_ids)
    with frames_manifest.open("r", encoding="utf-8", newline="") as fh:
        for fr in csv.DictReader(fh):
            cid = fr["opaque_case_id"].strip()
            if cid not in case_set:
                continue
            slot = int(fr["slot_1based"])
            rel_times.setdefault(cid, {})[slot] = round(float(fr["relative_time_sec"]), 3)
            frame_paths.setdefault(cid, {})[slot] = (stage1b_dir / fr["rel_frame_path"]).resolve()

    public_cases: list[dict[str, Any]] = []
    for order, cid in enumerate(case_ids, 1):
        times_map = rel_times.get(cid, {})
        public_cases.append({
            "case_id": cid,
            "panel_order": order,
            "frame_numbers": list(range(1, 9)),
            "relative_times_sec": [times_map.get(s, 0.0) for s in range(1, 9)],
            "frame_urls": [f"/frame/{cid}/{s}" for s in range(1, 9)],
        })
    return public_cases, frame_paths


def make_handler(
    *,
    reviewer: str,
    panel_name: str,
    public_cases: list[dict[str, Any]],
    frame_paths: dict[str, dict[int, Path]],
    store: ReviewStore,
) -> type[BaseHTTPRequestHandler]:
    case_ids = [c["case_id"] for c in public_cases]
    case_set = set(case_ids)

    class BlindReviewHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep terminal output clean

        def _send_json(self, code: int, payload: Any) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                html = (STATIC_DIR / "index.html").read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if path == "/api/meta":
                statuses = store.status_summary(case_ids)
                self._send_json(200, {
                    "reviewer": reviewer,
                    "panel": panel_name,
                    "rubric_version": RUBRIC_VERSION,
                    "claim": FIXED_CLAIM,
                    "total_cases": len(public_cases),
                    "statuses": statuses,
                    "cases": public_cases,
                })
                return

            if path.startswith("/api/review/"):
                cid = path[len("/api/review/") :]
                if not CASE_ID_RE.match(cid) or cid not in case_set:
                    self._send_json(404, {"error": "unknown_case"})
                    return
                self._send_json(200, store.load(cid))
                return

            if path.startswith("/frame/"):
                parts = path.strip("/").split("/")
                if len(parts) != 3:
                    self._send_json(404, {"error": "invalid_frame_route"})
                    return
                _, cid, slot_str = parts
                if not CASE_ID_RE.match(cid) or cid not in case_set or not slot_str.isdigit():
                    self._send_json(404, {"error": "forbidden_or_unknown_asset"})
                    return
                slot = int(slot_str)
                fp = frame_paths.get(cid, {}).get(slot)
                if fp is None or not fp.is_file():
                    self._send_json(404, {"error": "missing_frame"})
                    return
                data = fp.read_bytes()
                ctype = mimetypes.guess_type(fp.name)[0] or "image/jpeg"
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            self._send_json(404, {"error": "not_found"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            if parsed.path not in ("/api/save", "/api/submit"):
                self._send_json(404, {"error": "not_found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                self._send_json(400, {"error": "invalid_payload_size"})
                return
            try:
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                self._send_json(400, {"error": "invalid_json"})
                return
            cid = str(payload.get("case_id", ""))
            if not CASE_ID_RE.match(cid) or cid not in case_set:
                self._send_json(403, {"error": "invalid_case_id"})
                return
            try:
                if parsed.path == "/api/save":
                    saved = store.save_draft(payload)
                    self._send_json(200, {"ok": True, "record": saved})
                else:
                    saved, snap = store.submit(payload)
                    self._send_json(200, {"ok": True, "record": saved, "snapshot": snap.name})
            except (ValueError, FileExistsError) as exc:
                self._send_json(400, {"ok": False, "error": str(exc)})

    return BlindReviewHandler


def create_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    reviewer: str,
    panel_name: str,
    panel_csv: Path,
    stage1b_dir: Path,
    reviewer_dir: Path,
) -> ThreadingHTTPServer:
    if host != "127.0.0.1":
        raise ValueError("Blind review server must bind strictly to 127.0.0.1")
    public_cases, frame_paths = load_blind_panel_assets(panel_csv, stage1b_dir)
    store = ReviewStore(reviewer_dir, reviewer)
    handler = make_handler(
        reviewer=reviewer,
        panel_name=panel_name,
        public_cases=public_cases,
        frame_paths=frame_paths,
        store=store,
    )
    return ThreadingHTTPServer((host, port), handler)
