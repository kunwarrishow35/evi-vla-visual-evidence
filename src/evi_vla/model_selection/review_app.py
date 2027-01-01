"""Simplified localhost-only blind human review server for Stage 3D LOW/HIGH pairs.

Enforces strict blinding (no predictions, labels, filenames, camera IDs, staged/normal,
phase numbers, scenario IDs, or native answers) and LOW-first gating per paired case.
"""
from __future__ import annotations

import hashlib
import json
import mimetypes
import os
import random
import tempfile
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

VALID_STANCES = frozenset({"supports", "contradicts", "not_visible"})

SIMPLIFIED_REVIEW_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EVI-VLA Simplified Blind Review</title>
<style>
  body { font-family: system-ui, sans-serif; background: #12151a; color: #e8edf2; margin: 0; padding: 16px; }
  .bar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 12px; gap: 12px; flex-wrap: wrap; }
  .stage { display: flex; flex-direction: column; align-items: center; background: #1b2028; border-radius: 10px; padding: 12px; }
  img#frame { max-width: 960px; width: 100%; height: auto; border-radius: 6px; background: #000; }
  .controls { display: flex; gap: 8px; margin-top: 10px; flex-wrap: wrap; align-items: center; }
  button { background: #293241; color: #fff; border: 1px solid #415066; padding: 8px 14px; border-radius: 6px; cursor: pointer; font-size: 14px; }
  button:hover { background: #364357; }
  button.active { background: #1d6fa5; border-color: #4aa3df; }
  button.sup.active { background: #b33939; border-color: #ff6b6b; }
  button.con.active { background: #218c74; border-color: #38ada9; }
  button.nv.active { background: #706fd3; border-color: #9c88ff; }
  .claim { background: #1b2028; border-left: 4px solid #4aa3df; padding: 10px 14px; margin: 12px 0; border-radius: 4px; }
  textarea { width: 100%; max-width: 960px; background: #0e1116; color: #e8edf2; border: 1px solid #354152; border-radius: 6px; padding: 8px; font-size: 14px; }
  .panel { margin-top: 12px; display: flex; flex-direction: column; gap: 10px; align-items: center; }
  .meta { color: #9fb0c4; font-size: 13px; }
</style>
</head>
<body>
<div class="bar">
  <div><strong id="title">Blind Review</strong> <span class="meta" id="progress"></span></div>
  <div class="meta">Shortcuts: 1=SUPPORTS, 2=CONTRADICTS, 3=NOT_VISIBLE, U=Unresolved, Space=Play/Pause, ←/→=Frame, P/N=Case, S=Save</div>
</div>
<div class="claim"><strong>Claim:</strong> This camera shows a pedestrian and vehicle in conflict during the supplied interval.</div>
<div class="stage">
  <img id="frame" alt="Frame">
  <div class="controls">
    <button onclick="stepFrame(-1)">◀ Prev Frame</button>
    <button id="playBtn" onclick="togglePlay()">▶ Play</button>
    <button onclick="stepFrame(1)">Next Frame ▶</button>
    <span class="meta" id="frameIdx"></span>
  </div>
</div>
<div class="panel">
  <div class="controls">
    <button id="btnSup" class="sup" onclick="setStance('supports')">1 — SUPPORTS (conflict visible)</button>
    <button id="btnCon" class="con" onclick="setStance('contradicts')">2 — CONTRADICTS (clear non-conflict)</button>
    <button id="btnNv" class="nv" onclick="setStance('not_visible')">3 — NOT_VISIBLE (insufficient evidence)</button>
    <label><input type="checkbox" id="flagUnres" onchange="saveCurrent()"> Unresolved / Adjudicate (U)</label>
  </div>
  <textarea id="obs" rows="2" placeholder="Optional short observation..." onblur="saveCurrent()"></textarea>
  <div class="controls">
    <button onclick="stepCase(-1)">⟨ Prev Case (P)</button>
    <button onclick="saveCurrent()">💾 Save (S)</button>
    <button onclick="stepCase(1)">Next Case (N) ⟩</button>
    <span class="meta" id="status"></span>
  </div>
</div>
<script>
let items = [], idx = 0, fidx = 0, timer = null, currentStance = "";
async function loadList() {
  const r = await fetch("/api/items");
  const d = await r.json();
  items = d.items;
  document.getElementById("title").textContent = `Reviewer ${d.reviewer} — ${d.items.length} accessible item(s)`;
  const savedIdx = items.findIndex(x => !x.saved);
  idx = savedIdx >= 0 ? savedIdx : 0;
  showCase();
}
function showCase() {
  if (!items.length) return;
  const it = items[idx];
  fidx = 0;
  currentStance = (it.record && it.record.stance) || "";
  document.getElementById("flagUnres").checked = !!(it.record && it.record.unresolved);
  document.getElementById("obs").value = (it.record && it.record.observation) || "";
  const done = items.filter(x => x.saved).length;
  document.getElementById("progress").textContent = `Case ${idx+1}/${items.length} | ID: ${it.review_id} | Saved: ${done}/${items.length}`;
  updateStanceBtns();
  showFrame();
}
function showFrame() {
  const it = items[idx];
  document.getElementById("frame").src = `/api/frame/${it.review_id}/${fidx}`;
  document.getElementById("frameIdx").textContent = `Frame ${fidx+1}/8`;
}
function stepFrame(delta) { fidx = (fidx + delta + 8) % 8; showFrame(); }
function togglePlay() {
  if (timer) { clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "▶ Play"; }
  else { timer = setInterval(() => stepFrame(1), 450); document.getElementById("playBtn").textContent = "⏸ Pause"; }
}
function updateStanceBtns() {
  document.getElementById("btnSup").classList.toggle("active", currentStance === "supports");
  document.getElementById("btnCon").classList.toggle("active", currentStance === "contradicts");
  document.getElementById("btnNv").classList.toggle("active", currentStance === "not_visible");
}
async function setStance(s) { currentStance = s; updateStanceBtns(); await saveCurrent(); }
async function saveCurrent() {
  if (!items.length) return;
  const it = items[idx];
  const unres = document.getElementById("flagUnres").checked;
  if (!currentStance && !unres) return;
  const payload = { review_id: it.review_id, stance: currentStance || null, unresolved: unres, observation: document.getElementById("obs").value.trim() };
  const r = await fetch("/api/save", { method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload) });
  if (r.ok) {
    document.getElementById("status").textContent = "Saved.";
    await refreshItemsKeepId(it.review_id);
  } else {
    const e = await r.json();
    document.getElementById("status").textContent = "Error: " + (e.error || r.status);
  }
}
async function refreshItemsKeepId(rid) {
  const r = await fetch("/api/items");
  const d = await r.json();
  items = d.items;
  const ni = items.findIndex(x => x.review_id === rid);
  if (ni >= 0) idx = ni;
  const done = items.filter(x => x.saved).length;
  document.getElementById("progress").textContent = `Case ${idx+1}/${items.length} | ID: ${items[idx].review_id} | Saved: ${done}/${items.length}`;
}
function stepCase(delta) { if (items.length) { idx = (idx + delta + items.length) % items.length; showCase(); } }
document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "TEXTAREA") return;
  if (e.key === "1") setStance("supports");
  else if (e.key === "2") setStance("contradicts");
  else if (e.key === "3") setStance("not_visible");
  else if (e.key.toLowerCase() === "u") { const cb = document.getElementById("flagUnres"); cb.checked = !cb.checked; saveCurrent(); }
  else if (e.key === " ") { e.preventDefault(); togglePlay(); }
  else if (e.key === "ArrowLeft") stepFrame(-1);
  else if (e.key === "ArrowRight") stepFrame(1);
  else if (e.key.toLowerCase() === "n") stepCase(1);
  else if (e.key.toLowerCase() === "p") stepCase(-1);
  else if (e.key.toLowerCase() === "s") saveCurrent();
});
loadList();
</script>
</body>
</html>
"""


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tp = Path(tmp)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tp, path)
    finally:
        if tp.exists():
            tp.unlink()


class SimplifiedReviewStore:
    """Thread-safe, atomic per-reviewer storage enforcing LOW-first gating per paired case."""

    def __init__(self, manifest_path: Path, run_root: Path, reviewer_dir: Path, reviewer: str) -> None:
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.run_root = run_root.resolve()
        self.reviewer_dir = reviewer_dir.resolve()
        self.reviewer = reviewer
        self.reviewer_dir.mkdir(parents=True, exist_ok=True)

        self.all_items: list[dict[str, Any]] = list(self.manifest["items"])
        self.by_review_id: dict[str, dict[str, Any]] = {it["review_id"]: it for it in self.all_items}
        self.low_for_sample: dict[str, dict[str, Any]] = {
            it["sample_id"]: it for it in self.all_items if it["resolution"] == "LOW"
        }

        # Deterministic counterbalanced case ordering per reviewer (LOW always eligible first)
        rng = random.Random(f"ms_review_order:{reviewer}")
        low_ids = [it["review_id"] for it in self.all_items if it["resolution"] == "LOW"]
        high_ids = [it["review_id"] for it in self.all_items if it["resolution"] == "HIGH"]
        rng.shuffle(low_ids)
        rng.shuffle(high_ids)
        self.ordered_ids = low_ids + high_ids

    def _rec_path(self, review_id: str) -> Path:
        return self.reviewer_dir / f"{review_id}.json"

    def load_record(self, review_id: str) -> dict[str, Any] | None:
        p = self._rec_path(review_id)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def is_accessible(self, item: dict[str, Any]) -> bool:
        """LOW items are always accessible; HIGH items require saved LOW judgment first."""
        if item["resolution"] != "HIGH" or not self.manifest.get("low_first_gating", True):
            return True
        low_it = self.low_for_sample.get(item["sample_id"])
        if low_it is None:
            return True
        return self._rec_path(low_it["review_id"]).is_file()

    def list_accessible_public_items(self) -> list[dict[str, Any]]:
        """Return strictly blinded accessible items (never exposes resolution/sample_id/paths)."""
        out: list[dict[str, Any]] = []
        for rid in self.ordered_ids:
            it = self.by_review_id[rid]
            if not self.is_accessible(it):
                continue
            rec = self.load_record(rid)
            out.append({
                "review_id": rid,
                "saved": rec is not None,
                "record": (
                    {"stance": rec.get("stance"), "unresolved": bool(rec.get("unresolved")), "observation": rec.get("observation", "")}
                    if rec is not None
                    else None
                ),
            })
        return out

    def save_judgment(self, *, review_id: str, stance: str | None, unresolved: bool, observation: str = "") -> dict[str, Any]:
        if review_id not in self.by_review_id:
            raise ValueError(f"Unknown review_id: {review_id!r}")
        it = self.by_review_id[review_id]
        if not self.is_accessible(it):
            raise PermissionError("LOW-resolution review must be completed before accessing HIGH-resolution pair.")
        if stance is not None and stance not in VALID_STANCES:
            raise ValueError(f"Invalid stance: {stance!r}")
        if stance is None and not unresolved:
            raise ValueError("Provide a stance (supports/contradicts/not_visible) or mark unresolved=True.")

        rec = {
            "review_id": review_id,
            "case_key": it["case_key"],
            "sample_id": it["sample_id"],
            "resolution": it["resolution"],
            "reviewer": self.reviewer,
            "stance": stance,
            "unresolved": bool(unresolved),
            "observation": str(observation).strip()[:500],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_write_json(self._rec_path(review_id), rec)
        return rec

    def resolve_frame_path(self, review_id: str, frame_idx: int) -> Path:
        if review_id not in self.by_review_id:
            raise FileNotFoundError(f"Unknown review_id: {review_id!r}")
        it = self.by_review_id[review_id]
        if not self.is_accessible(it):
            raise PermissionError("HIGH-resolution frame gated until LOW-resolution review is saved.")
        if not (0 <= frame_idx < len(it["frames"])):
            raise FileNotFoundError("Frame index out of range")
        target = (self.run_root / it["frames"][frame_idx]).resolve()
        target.relative_to(self.run_root)
        if not target.is_file():
            raise FileNotFoundError(f"Missing frame file: {target}")
        return target


def export_reviews_and_disagreements(manifest_path: Path, reviews_root: Path) -> dict[str, Any]:
    """Load saved reviewer A/B/adjudication labels without fabricating missing judgments."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_reviewer: dict[str, dict[str, dict[str, Any]]] = {"A": {}, "B": {}, "adjudication": {}}
    for rev in ("A", "B", "adjudication"):
        d = reviews_root / ("adjudication" if rev == "adjudication" else f"reviewer_{rev}")
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            if "case_key" in obj:
                by_reviewer[rev][obj["case_key"]] = obj

    disagreements: list[str] = []
    final_labels: list[dict[str, Any]] = []
    for it in manifest["items"]:
        ck = it["case_key"]
        ra = by_reviewer["A"].get(ck)
        rb = by_reviewer["B"].get(ck)
        adj = by_reviewer["adjudication"].get(ck)
        if adj is not None:
            final_labels.append({**adj, "label_source": "adjudication"})
        elif ra is not None and rb is not None:
            if (ra.get("stance"), bool(ra.get("unresolved"))) == (rb.get("stance"), bool(rb.get("unresolved"))):
                final_labels.append({**ra, "label_source": "consensus_AB"})
            else:
                disagreements.append(ck)
        elif ra is not None:
            final_labels.append({**ra, "label_source": "provisional_A_only"})
        elif rb is not None:
            final_labels.append({**rb, "label_source": "provisional_B_only"})

    status = "PENDING" if not final_labels else ("COMPLETE" if len(final_labels) == len(manifest["items"]) and not disagreements else "PARTIAL")
    return {
        "status": status,
        "total_items": len(manifest["items"]),
        "counts_by_reviewer": {k: len(v) for k, v in by_reviewer.items()},
        "disagreement_case_keys": disagreements,
        "labels": final_labels,
    }


def create_simplified_review_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8766,
    manifest_path: Path,
    run_root: Path,
    reviewer_dir: Path,
    reviewer: str,
) -> ThreadingHTTPServer:
    store = SimplifiedReviewStore(manifest_path, run_root, reviewer_dir, reviewer)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = SIMPLIFIED_REVIEW_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/items":
                self._send_json(HTTPStatus.OK, {"reviewer": store.reviewer, "items": store.list_accessible_public_items()})
                return
            if path.startswith("/api/frame/"):
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid frame path"})
                    return
                try:
                    fp = store.resolve_frame_path(parts[2], int(parts[3]))
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                    return
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                raw = fp.read_bytes()
                ctype = mimetypes.guess_type(str(fp))[0] or "image/jpeg"
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/save":
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                rec = store.save_judgment(
                    review_id=str(payload["review_id"]),
                    stance=payload.get("stance"),
                    unresolved=bool(payload.get("unresolved", False)),
                    observation=str(payload.get("observation", "")),
                )
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.OK, {"ok": True, "review_id": rec["review_id"]})

    return ThreadingHTTPServer((host, port), Handler)
