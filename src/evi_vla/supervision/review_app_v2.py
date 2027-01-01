"""Two-mode localhost blind human review server for Stage 4A (48-item T6 panel).

- MODE A (MODEL EVIDENCE, always shown first): exact 16 HIGH (896x504) chronological
  frames with timestamp-correct playback, seek, replay, zoom, fullscreen, 0.5x/1x/2x.
- MODE B (FULL SOURCE VIDEO, locked until Mode A initial blinded decision is saved):
  continuous native 1080p H.264 MP4 playback via read-only HTTP 206 Range streaming.
  Includes optional flag "full_video_revealed_absent_action" without overwriting Mode A.
- Minimal contract: 1=supports, 2=contradicts, 3=not_visible, U=unresolved, Enter/S=Save & Next.
- Strict blinding: never exposes model predictions, native answers, staged/normal, filenames,
  camera IDs, or scenario IDs. Isolated reviewer_A / reviewer_B / adjudication storage with
  atomic writes, read-back verification, double-submit guard, and revision history.
"""
from __future__ import annotations

import json
import mimetypes
import os
import random
import tempfile
from collections import Counter
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from evi_vla.review.agreement import cohens_kappa

VALID_STANCES = frozenset({"supports", "contradicts", "not_visible"})
VALID_REVIEWERS = frozenset({"A", "B", "adjudication"})

REVIEW_V2_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EVI-VLA Blind Review (48-Item T6 Panel)</title>
<style>
  :root { --bg:#0f1318; --card:#171d26; --line:#2c3748; --txt:#e8edf2; --mut:#9fb0c4; }
  * { box-sizing: border-box; }
  body { font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--txt); margin: 0; padding: 10px 16px; }
  .topbar { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
  .stats { display:flex; gap:10px; flex-wrap:wrap; font-size:13px; color:var(--mut); }
  .pill { background:var(--card); border:1px solid var(--line); border-radius:999px; padding:3px 10px; }
  .pill b { color:#fff; }
  .claim { background:var(--card); border-left:4px solid #3d9df2; padding:8px 12px; border-radius:4px; font-size:14px; margin-bottom:8px; display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; align-items:center; }
  .tabs { display:flex; gap:6px; }
  .stage { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px; display:flex; flex-direction:column; align-items:center; }
  .viewport { width:100%; max-width:960px; max-height:56vh; display:flex; justify-content:center; align-items:center; background:#000; border-radius:6px; overflow:hidden; position:relative; }
  .viewport img, .viewport video { max-width:100%; max-height:56vh; object-fit:contain; transition:transform .15s ease; transform-origin:center center; }
  .viewport.zoomed { overflow:auto; }
  .viewport.zoomed img { transform:scale(1.85); max-height:none; }
  .row { display:flex; gap:8px; align-items:center; justify-content:center; flex-wrap:wrap; margin-top:8px; width:100%; max-width:960px; }
  input[type=range] { flex:1; min-width:160px; }
  button { background:#253041; color:#fff; border:1px solid #3f4f66; padding:7px 12px; border-radius:6px; cursor:pointer; font-size:13px; }
  button:hover:not(:disabled) { background:#334257; }
  button:disabled { opacity:.45; cursor:not-allowed; }
  button.active { background:#1d6fa5; border-color:#4aa3df; }
  button.sup.active { background:#b33939; border-color:#ff6b6b; }
  button.con.active { background:#1e8268; border-color:#38ada9; }
  button.nv.active { background:#5e5bc4; border-color:#9c88ff; }
  button.unr.active { background:#b37400; border-color:#f5b041; }
  button.primary { background:#1f7a3e; border-color:#3dc66c; font-weight:600; }
  .actions { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:10px; margin-top:8px; display:flex; flex-direction:column; gap:8px; align-items:center; }
  .obs { width:100%; max-width:960px; background:#0d1015; color:var(--txt); border:1px solid var(--line); border-radius:6px; padding:6px 10px; font-size:13px; }
  .mut { color:var(--mut); font-size:12px; }
  .ok { color:#5de08b; font-size:13px; font-weight:500; }
  .err { color:#ff7675; font-size:13px; }
  .hidden { display:none !important; }
</style>
</head>
<body>
<div class="topbar">
  <div><strong id="title">Blind Review</strong></div>
  <div class="stats">
    <span class="pill" id="pCase">Case 0/0</span>
    <span class="pill" id="pSaved">Saved: 0</span>
    <span class="pill" id="pRem">Remaining: 0</span>
    <span class="pill" id="pUnr">Unresolved: 0</span>
    <span class="pill" id="pDur">Duration: —</span>
  </div>
</div>

<div class="claim">
  <span><strong>Hypothesis:</strong> This camera shows a pedestrian and vehicle in conflict during the supplied interval.</span>
  <div class="tabs">
    <button id="tabA" class="active" onclick="setMode('A')">Mode A — Model Evidence (16 frames)</button>
    <button id="tabB" disabled onclick="setMode('B')" title="Save Mode A blinded decision first">Mode B — Full Source Video 🔒</button>
  </div>
</div>

<div id="modeA" class="stage">
  <div class="viewport" id="vpA"><img id="frame" alt="Model frame"></div>
  <div class="row">
    <button onclick="stepFrame(-1)">◀ Prev</button>
    <button id="playBtn" onclick="togglePlay()">▶ Play (Space)</button>
    <button onclick="stepFrame(1)">Next ▶</button>
    <button onclick="replay()">↺ Replay</button>
    <input type="range" id="seekA" min="0" max="15" value="0" oninput="jumpFrame(+this.value)">
    <select id="speedSel" onchange="changeSpeed()">
      <option value="0.5">0.5×</option>
      <option value="1" selected>1×</option>
      <option value="2">2×</option>
    </select>
    <button onclick="toggleZoom()">🔍 Zoom</button>
    <button onclick="fullScr('vpA')">⛶ Full</button>
    <span class="mut" id="fInfo">Frame 1/16 | 0.00s</span>
  </div>
</div>

<div id="modeB" class="stage hidden">
  <div class="viewport" id="vpB"><video id="srcVid" controls preload="metadata" playsinline></video></div>
  <div class="row">
    <button onclick="setVidSpeed(0.5)">0.5×</button>
    <button onclick="setVidSpeed(1)">1×</button>
    <button onclick="setVidSpeed(2)">2×</button>
    <button onclick="replayVid()">↺ Replay</button>
    <label style="font-size:13px;"><input type="checkbox" id="chkAbsentAction" onchange="saveContextFlag()"> Full video revealed action absent from sampled frames</label>
    <span class="mut">Note: Mode A blinded decision stays locked independently.</span>
  </div>
</div>

<div class="actions">
  <div class="row" style="margin-top:0;">
    <button id="btnSup" class="sup" onclick="pick('supports')">1 — SUPPORTS</button>
    <button id="btnCon" class="con" onclick="pick('contradicts')">2 — CONTRADICTS</button>
    <button id="btnNv"  class="nv"  onclick="pick('not_visible')">3 — NOT_VISIBLE</button>
    <button id="btnUnr" class="unr" onclick="pickUnresolved()">U — UNRESOLVED / ADJUDICATE</button>
  </div>
  <input class="obs" id="obs" type="text" maxlength="280" placeholder="Optional one-sentence observation (never required)...">
  <div class="row" style="margin-top:0;">
    <button onclick="stepCase(-1)">⟨ Prev Case (P)</button>
    <button id="saveBtn" class="primary" onclick="saveAndNext()">Save &amp; Next (Enter / S)</button>
    <button onclick="stepCase(1)">Next Case (N) ⟩</button>
    <span id="status" class="mut">Shortcuts: 1/2/3/U • Space • ←/→ • Enter/S</span>
  </div>
</div>

<script>
let items = [], idx = 0, fidx = 0, playing = false, timer = null, saving = false;
let currentStance = "", currentUnresolved = false, speed = 1.0, mode = "A";

async function loadList(keepId) {
  const r = await fetch("/api/items");
  const d = await r.json();
  items = d.items;
  document.getElementById("title").textContent = `EVI-VLA Reviewer ${d.reviewer} (${d.items.length} items)`;
  if (keepId) {
    const ni = items.findIndex(x => x.review_id === keepId);
    idx = ni >= 0 ? ni : 0;
  } else {
    const firstUnsaved = items.findIndex(x => !x.saved);
    idx = firstUnsaved >= 0 ? firstUnsaved : 0;
  }
  updateHeader();
  showCase();
}
function updateHeader() {
  const total = items.length;
  const saved = items.filter(x => x.saved).length;
  const unr = items.filter(x => x.saved && x.record && x.record.unresolved).length;
  const it = items[idx];
  document.getElementById("pCase").innerHTML = `Case <b>${idx+1}/${total}</b>`;
  document.getElementById("pSaved").innerHTML = `Saved: <b>${saved}</b>`;
  document.getElementById("pRem").innerHTML = `Remaining: <b>${total - saved}</b>`;
  document.getElementById("pUnr").innerHTML = `Unresolved: <b>${unr}</b>`;
  document.getElementById("pDur").innerHTML = `Duration: <b>${it ? it.duration_sec.toFixed(2)+'s' : '—'}</b>`;
}
function showCase() {
  stopPlay();
  if (!items.length) return;
  const it = items[idx];
  fidx = 0;
  currentStance = (it.record && it.record.stance) || "";
  currentUnresolved = !!(it.record && it.record.unresolved);
  document.getElementById("obs").value = (it.record && it.record.observation) || "";
  document.getElementById("chkAbsentAction").checked = !!(it.record && it.record.full_video_revealed_absent_action);
  document.getElementById("seekA").max = Math.max(0, it.num_frames - 1);
  document.getElementById("seekA").value = 0;
  const tabB = document.getElementById("tabB");
  tabB.disabled = !it.saved;
  tabB.textContent = it.saved ? "Mode B — Full Source Video" : "Mode B — Full Source Video 🔒";
  setMode("A");
  updateBtns();
  updateHeader();
  showFrame();
}
function setMode(m) {
  const it = items[idx];
  if (m === "B" && (!it || !it.saved)) return;
  mode = m;
  stopPlay();
  document.getElementById("modeA").classList.toggle("hidden", m !== "A");
  document.getElementById("modeB").classList.toggle("hidden", m !== "B");
  document.getElementById("tabA").classList.toggle("active", m === "A");
  document.getElementById("tabB").classList.toggle("active", m === "B");
  if (m === "B") {
    const v = document.getElementById("srcVid");
    const url = `/api/video/${it.review_id}`;
    if (!v.src.endsWith(url)) { v.src = url; v.load(); }
  }
}
function showFrame() {
  const it = items[idx];
  document.getElementById("frame").src = `/api/frame/${it.review_id}/${fidx}`;
  document.getElementById("seekA").value = fidx;
  const pts = it.frame_pts_sec[fidx] || 0;
  document.getElementById("fInfo").textContent = `Frame ${fidx+1}/${it.num_frames} | ${pts.toFixed(2)}s / ${it.duration_sec.toFixed(2)}s`;
}
function stepFrame(d) {
  const it = items[idx];
  fidx = (fidx + d + it.num_frames) % it.num_frames;
  showFrame();
}
function jumpFrame(n) { fidx = n; showFrame(); }
function scheduleNext() {
  if (!playing) return;
  const it = items[idx];
  const cur = it.frame_pts_sec[fidx] || 0;
  const nxt = (fidx + 1 < it.num_frames) ? it.frame_pts_sec[fidx + 1] : cur + 0.6;
  const delayMs = Math.max(80, Math.min(2500, ((nxt - cur) * 1000) / speed));
  timer = setTimeout(() => {
    if (!playing) return;
    if (fidx + 1 >= it.num_frames) { stopPlay(); return; }
    fidx += 1; showFrame(); scheduleNext();
  }, delayMs);
}
function togglePlay() {
  if (playing) stopPlay();
  else {
    const it = items[idx];
    if (fidx + 1 >= it.num_frames) fidx = 0;
    playing = true; document.getElementById("playBtn").textContent = "⏸ Pause (Space)";
    showFrame(); scheduleNext();
  }
}
function stopPlay() { playing = false; if (timer) { clearTimeout(timer); timer = null; } document.getElementById("playBtn").textContent = "▶ Play (Space)"; }
function replay() { stopPlay(); fidx = 0; togglePlay(); }
function changeSpeed() { speed = parseFloat(document.getElementById("speedSel").value) || 1.0; }
function toggleZoom() { document.getElementById("vpA").classList.toggle("zoomed"); }
function fullScr(id) { const el = document.getElementById(id); if (el.requestFullscreen) el.requestFullscreen(); }
function setVidSpeed(s) { document.getElementById("srcVid").playbackRate = s; }
function replayVid() { const v = document.getElementById("srcVid"); v.currentTime = 0; v.play(); }
function updateBtns() {
  document.getElementById("btnSup").classList.toggle("active", !currentUnresolved && currentStance === "supports");
  document.getElementById("btnCon").classList.toggle("active", !currentUnresolved && currentStance === "contradicts");
  document.getElementById("btnNv").classList.toggle("active",  !currentUnresolved && currentStance === "not_visible");
  document.getElementById("btnUnr").classList.toggle("active", currentUnresolved);
}
function pick(s) { currentStance = s; currentUnresolved = false; updateBtns(); }
function pickUnresolved() { currentUnresolved = !currentUnresolved; if (currentUnresolved) currentStance = ""; updateBtns(); }
function setMsg(txt, ok) { const el = document.getElementById("status"); el.textContent = txt; el.className = ok ? "ok" : "err"; }

async function saveAndNext() {
  if (saving || !items.length) return;
  if (!currentStance && !currentUnresolved) { setMsg("Pick 1, 2, 3, or U first.", false); return; }
  saving = true; document.getElementById("saveBtn").disabled = true;
  const it = items[idx];
  try {
    const r = await fetch("/api/save", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        review_id: it.review_id,
        stance: currentUnresolved ? null : currentStance,
        unresolved: currentUnresolved,
        observation: document.getElementById("obs").value.trim()
      })
    });
    const d = await r.json();
    if (!r.ok) { setMsg("Save failed: " + (d.error || r.status), false); return; }
    // Refresh & advance to next unsaved item
    const lr = await fetch("/api/items");
    const ld = await lr.json();
    items = ld.items;
    const nextUnsaved = items.findIndex((x, i) => i > idx && !x.saved);
    const anyUnsaved = items.findIndex(x => !x.saved);
    if (nextUnsaved >= 0) idx = nextUnsaved;
    else if (anyUnsaved >= 0) idx = anyUnsaved;
    setMsg(`Saved ${it.review_id.slice(0,9)} (${d.saved_at_utc})`, true);
    showCase();
  } finally {
    saving = false; document.getElementById("saveBtn").disabled = false;
  }
}
async function saveContextFlag() {
  const it = items[idx];
  if (!it || !it.saved) return;
  const r = await fetch("/api/context_flag", {
    method: "POST", headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ review_id: it.review_id, full_video_revealed_absent_action: document.getElementById("chkAbsentAction").checked })
  });
  const d = await r.json();
  if (r.ok) setMsg("Context flag saved (Mode A unchanged).", true);
  else setMsg("Flag save failed: " + (d.error || r.status), false);
}
function stepCase(d) { if (items.length) { idx = (idx + d + items.length) % items.length; showCase(); } }

document.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT") {
    if (e.key === "Enter") { e.preventDefault(); saveAndNext(); }
    return;
  }
  if (e.key === "1") pick("supports");
  else if (e.key === "2") pick("contradicts");
  else if (e.key === "3") pick("not_visible");
  else if (e.key.toLowerCase() === "u") pickUnresolved();
  else if (e.key === " ") { e.preventDefault(); if (mode === "A") togglePlay(); else { const v = document.getElementById("srcVid"); v.paused ? v.play() : v.pause(); } }
  else if (e.key === "ArrowLeft" && mode === "A") stepFrame(-1);
  else if (e.key === "ArrowRight" && mode === "A") stepFrame(1);
  else if (e.key === "Enter" || e.key.toLowerCase() === "s") { e.preventDefault(); saveAndNext(); }
  else if (e.key.toLowerCase() === "n") stepCase(1);
  else if (e.key.toLowerCase() === "p") stepCase(-1);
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
    # Read-back verification
    _ = json.loads(path.read_text(encoding="utf-8"))


class TwoModeReviewStore:
    """Thread-safe atomic reviewer storage enforcing Mode A blind-first before Mode B."""

    def __init__(
        self,
        *,
        manifest_path: Path,
        private_lineage_csv: Path,
        stage4a_root: Path,
        raw_dataset_root: Path,
        reviews_root: Path,
        reviewer: str,
    ) -> None:
        if reviewer not in VALID_REVIEWERS:
            raise ValueError(f"Invalid reviewer: {reviewer!r}")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.stage4a_root = stage4a_root.resolve()
        self.raw_dataset_root = raw_dataset_root.resolve()
        self.reviewer = reviewer
        self.reviewer_dir = (
            (reviews_root / "adjudication") if reviewer == "adjudication" else (reviews_root / f"reviewer_{reviewer}")
        ).resolve()
        self.reviewer_dir.mkdir(parents=True, exist_ok=True)

        self.by_id: dict[str, dict[str, Any]] = {it["review_id"]: it for it in self.manifest["items"]}
        import csv
        self.video_rel_by_id: dict[str, str] = {
            r["review_id"]: r["rel_video_path"]
            for r in csv.DictReader(private_lineage_csv.open(encoding="utf-8", newline=""))
        }
        rng = random.Random(f"stage4a_order::{reviewer}")
        self.ordered_ids = [it["review_id"] for it in self.manifest["items"]]
        rng.shuffle(self.ordered_ids)

    def _rec_path(self, rid: str) -> Path:
        return self.reviewer_dir / f"{rid}.json"

    def load_record(self, rid: str) -> dict[str, Any] | None:
        p = self._rec_path(rid)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def list_public_items(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for rid in self.ordered_ids:
            it = self.by_id[rid]
            rec = self.load_record(rid)
            out.append({
                "review_id": rid,
                "num_frames": it["num_frames"],
                "frame_pts_sec": it["frame_pts_sec"],
                "duration_sec": it["duration_sec"],
                "saved": rec is not None,
                "record": (
                    {
                        "stance": rec.get("stance"),
                        "unresolved": bool(rec.get("unresolved")),
                        "observation": rec.get("observation", ""),
                        "full_video_revealed_absent_action": bool(rec.get("full_video_revealed_absent_action", False)),
                        "saved_at_utc": rec.get("saved_at_utc", ""),
                    }
                    if rec is not None else None
                ),
            })
        return out

    def save_mode_a(self, *, review_id: str, stance: str | None, unresolved: bool, observation: str = "") -> dict[str, Any]:
        if review_id not in self.by_id:
            raise ValueError(f"Unknown review_id: {review_id!r}")
        if stance is not None and stance not in VALID_STANCES:
            raise ValueError(f"Invalid stance: {stance!r}")
        if stance is None and not unresolved:
            raise ValueError("Select 1 (supports), 2 (contradicts), 3 (not_visible), or U (unresolved).")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        prev = self.load_record(review_id)
        history = list(prev.get("history", [])) if prev else []
        if prev is not None:
            history.append({
                "stance": prev.get("stance"),
                "unresolved": prev.get("unresolved"),
                "observation": prev.get("observation", ""),
                "saved_at_utc": prev.get("saved_at_utc", ""),
            })
        rec = {
            "review_id": review_id,
            "reviewer": self.reviewer,
            "representation": self.manifest.get("representation", "T6_FULL_VIDEO_16_HIGH"),
            "stance": None if unresolved else stance,
            "unresolved": bool(unresolved),
            "observation": str(observation).strip()[:280],
            "initial_blinded_stance": (
                prev.get("initial_blinded_stance") if prev and "initial_blinded_stance" in prev else (None if unresolved else stance)
            ),
            "full_video_revealed_absent_action": bool(prev.get("full_video_revealed_absent_action", False)) if prev else False,
            "saved_at_utc": now,
            "history": history,
        }
        _atomic_write_json(self._rec_path(review_id), rec)
        return rec

    def set_context_flag(self, *, review_id: str, revealed_absent_action: bool) -> dict[str, Any]:
        """Update Mode B contextual inspection flag WITHOUT altering Mode A blinded decision."""
        prev = self.load_record(review_id)
        if prev is None:
            raise PermissionError("Save Mode A blinded decision before accessing Mode B context flag.")
        rec = {
            **prev,
            "full_video_revealed_absent_action": bool(revealed_absent_action),
            "context_flag_updated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        _atomic_write_json(self._rec_path(review_id), rec)
        return rec

    def resolve_frame(self, review_id: str, frame_idx: int) -> Path:
        if review_id not in self.by_id:
            raise FileNotFoundError(review_id)
        frames = self.by_id[review_id]["frames"]
        if not (0 <= frame_idx < len(frames)):
            raise FileNotFoundError(f"Frame index out of range: {frame_idx}")
        fp = (self.stage4a_root / frames[frame_idx]).resolve()
        fp.relative_to(self.stage4a_root)
        if not fp.is_file():
            raise FileNotFoundError(str(fp))
        return fp

    def resolve_source_video(self, review_id: str) -> Path:
        if review_id not in self.by_id:
            raise FileNotFoundError(review_id)
        if self.load_record(review_id) is None:
            raise PermissionError("Save Mode A blinded decision before unlocking Mode B full source video.")
        rel = self.video_rel_by_id[review_id]
        vp = (self.raw_dataset_root / rel).resolve()
        vp.relative_to(self.raw_dataset_root)
        if not vp.is_file():
            raise FileNotFoundError(str(vp))
        return vp


def compute_agreement_and_export(manifest_path: Path, reviews_root: Path) -> dict[str, Any]:
    """Summarize Reviewer A, Reviewer B, Cohen's kappa, disagreements, and adjudication queue."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_r: dict[str, dict[str, dict[str, Any]]] = {"A": {}, "B": {}, "adjudication": {}}
    for key, sub in (("A", "reviewer_A"), ("B", "reviewer_B"), ("adjudication", "adjudication")):
        d = reviews_root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            if "review_id" in obj:
                by_r[key][obj["review_id"]] = obj

    joint = sorted(set(by_r["A"]) & set(by_r["B"]))
    la = [("__UNRESOLVED__" if by_r["A"][r].get("unresolved") else str(by_r["A"][r].get("stance"))) for r in joint]
    lb = [("__UNRESOLVED__" if by_r["B"][r].get("unresolved") else str(by_r["B"][r].get("stance"))) for r in joint]
    agree_n = sum(1 for a, b in zip(la, lb) if a == b)
    kappa, k_stat = cohens_kappa(la, lb)

    disagreements = []
    final_records = []
    for it in manifest["items"]:
        rid = it["review_id"]
        ra, rb, adj = by_r["A"].get(rid), by_r["B"].get(rid), by_r["adjudication"].get(rid)
        if adj is not None:
            final_records.append({**adj, "label_source": "adjudication"})
        elif ra is not None and rb is not None:
            sa = "__UNRESOLVED__" if ra.get("unresolved") else ra.get("stance")
            sb = "__UNRESOLVED__" if rb.get("unresolved") else rb.get("stance")
            if sa == sb:
                final_records.append({**ra, "label_source": "consensus_AB"})
            else:
                disagreements.append({"review_id": rid, "reviewer_a": sa, "reviewer_b": sb})
        elif ra is not None:
            final_records.append({**ra, "label_source": "single_reviewer_A"})
        elif rb is not None:
            final_records.append({**rb, "label_source": "single_reviewer_B"})

    unres_final = sum(1 for r in final_records if r.get("unresolved"))
    resolved_counts = dict(Counter(r["stance"] for r in final_records if not r.get("unresolved") and r.get("stance")))
    return {
        "total_items": len(manifest["items"]),
        "counts_by_reviewer": {k: len(v) for k, v in by_r.items()},
        "joint_ab_count": len(joint),
        "raw_agreement_rate": round(agree_n / len(joint), 6) if joint else None,
        "cohens_kappa": kappa,
        "cohens_kappa_status": k_stat,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
        "final_record_count": len(final_records),
        "final_unresolved_count": unres_final,
        "final_resolved_stance_counts": resolved_counts,
        "human_adjudication_complete": bool(by_r["B"]) and not disagreements and len(final_records) == len(manifest["items"]),
        "records": final_records,
    }


def create_two_mode_server(
    *,
    host: str = "127.0.0.1",
    port: int = 8767,
    manifest_path: Path,
    private_lineage_csv: Path,
    stage4a_root: Path,
    raw_dataset_root: Path,
    reviews_root: Path,
    reviewer: str,
) -> ThreadingHTTPServer:
    store = TwoModeReviewStore(
        manifest_path=manifest_path,
        private_lineage_csv=private_lineage_csv,
        stage4a_root=stage4a_root,
        raw_dataset_root=raw_dataset_root,
        reviews_root=reviews_root,
        reviewer=reviewer,
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, obj: Any) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = urlparse(self.path).path
            if path == "/":
                body = REVIEW_V2_HTML.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path == "/api/items":
                self._send_json(HTTPStatus.OK, {"reviewer": store.reviewer, "items": store.list_public_items()})
                return
            if path.startswith("/api/frame/"):
                parts = path.strip("/").split("/")
                if len(parts) != 4:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Bad frame path"})
                    return
                try:
                    fp = store.resolve_frame(parts[2], int(parts[3]))
                except (FileNotFoundError, ValueError) as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                raw = fp.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mimetypes.guess_type(str(fp))[0] or "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if path.startswith("/api/video/"):
                parts = path.strip("/").split("/")
                if len(parts) != 3:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Bad video path"})
                    return
                try:
                    vp = store.resolve_source_video(parts[2])
                except PermissionError as exc:
                    self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                    return
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                fsize = vp.stat().st_size
                rng = self.headers.get("Range")
                start, end = 0, fsize - 1
                code = HTTPStatus.OK
                if rng and rng.startswith("bytes="):
                    spec = rng[6:].split(",")[0].strip()
                    s_part, e_part = spec.split("-", 1)
                    if s_part:
                        start = int(s_part)
                    if e_part:
                        end = min(fsize - 1, int(e_part))
                    if start >= fsize or start > end:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{fsize}")
                        self.end_headers()
                        return
                    code = HTTPStatus.PARTIAL_CONTENT
                length = end - start + 1
                self.send_response(code)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Accept-Ranges", "bytes")
                if code == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start}-{end}/{fsize}")
                self.send_header("Content-Length", str(length))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                with vp.open("rb") as fh:
                    fh.seek(start)
                    rem = length
                    while rem > 0:
                        chunk = fh.read(min(1 << 18, rem))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        rem -= len(chunk)
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                payload = json.loads(raw.decode("utf-8"))
                if path == "/api/save":
                    rec = store.save_mode_a(
                        review_id=str(payload["review_id"]),
                        stance=payload.get("stance"),
                        unresolved=bool(payload.get("unresolved", False)),
                        observation=str(payload.get("observation", "")),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "review_id": rec["review_id"], "saved_at_utc": rec["saved_at_utc"]})
                    return
                if path == "/api/context_flag":
                    rec = store.set_context_flag(
                        review_id=str(payload["review_id"]),
                        revealed_absent_action=bool(payload.get("full_video_revealed_absent_action", False)),
                    )
                    self._send_json(HTTPStatus.OK, {"ok": True, "review_id": rec["review_id"]})
                    return
            except PermissionError as exc:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": str(exc)})
                return
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

    return ThreadingHTTPServer((host, port), Handler)
