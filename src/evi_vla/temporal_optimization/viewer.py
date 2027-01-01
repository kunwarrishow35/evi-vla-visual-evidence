"""Lightweight standalone HTML side-by-side comparison viewer for T1–T5 (no labels/leaks)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VIEWER_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>EVI-VLA T1–T5 Visual Comparison Viewer</title>
<style>
  body { font-family: system-ui, sans-serif; background: #11141a; color: #e8edf2; margin: 0; padding: 14px; }
  .bar { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; margin-bottom: 10px; background: #1a1f28; padding: 10px; border-radius: 8px; }
  button, select { background: #293241; color: #fff; border: 1px solid #415066; padding: 6px 11px; border-radius: 5px; cursor: pointer; font-size: 13px; }
  button:hover { background: #364357; }
  button.active { background: #1d6fa5; border-color: #4aa3df; }
  .grid { display: grid; gap: 12px; }
  .grid.two { grid-template-columns: 1fr 1fr; }
  .grid.five { grid-template-columns: repeat(3, 1fr); }
  .card { background: #1a1f28; border: 1px solid #2b3544; border-radius: 8px; padding: 10px; display: flex; flex-direction: column; align-items: center; }
  .hdr { width: 100%; display: flex; justify-content: space-between; font-size: 12px; color: #b5c4d6; margin-bottom: 6px; }
  .stage { width: 100%; min-height: 260px; display: flex; align-items: center; justify-content: center; background: #090b0f; border-radius: 6px; overflow: auto; }
  .stage img { display: block; border-radius: 4px; }
  .stage.equal img { width: 100%; height: auto; }
  .stage.native img { width: auto; height: auto; max-width: none; }
  .oow { color: #ff8a65; font-weight: 700; font-size: 15px; padding: 40px 12px; text-align: center; }
  .meta { color: #9fb0c4; font-size: 12px; margin-top: 6px; width: 100%; text-align: center; }
</style>
</head>
<body>
<div class="bar">
  <strong id="caseLabel">Case</strong>
  <button onclick="stepCase(-1)">⟨ Prev Case</button>
  <button onclick="stepCase(1)">Next Case ⟩</button>
  <span>|</span>
  <button onclick="preset('T1','T5')">T1 vs T5</button>
  <button onclick="preset('T1','T2')">T1 vs T2</button>
  <button onclick="preset('T2','T3')">T2 vs T3</button>
  <button onclick="preset('T2','T4')">T2 vs T4</button>
  <button id="overviewBtn" onclick="toggleOverview()">5-Up Overview</button>
  <span>|</span>
  <select id="selA" onchange="render()"></select>
  <select id="selB" onchange="render()"></select>
  <button id="zoomBtn" onclick="toggleZoom()">Mode: Equal Size</button>
  <button onclick="goFull()">Fullscreen</button>
</div>
<div class="bar">
  <button onclick="stepTime(-1)">◀ Prev Step</button>
  <button id="playBtn" onclick="togglePlay()">▶ Play</button>
  <button onclick="replay()">↺ Replay</button>
  <button onclick="stepTime(1)">Next Step ▶</button>
  <label>Speed <select id="speedSel" onchange="restartTimer()"><option value="0.25">0.25x</option><option value="0.5">0.5x</option><option value="1" selected>1x</option><option value="2">2x</option></select></label>
  <input id="scrubber" type="range" min="0" max="100" value="0" style="flex:1; min-width:160px;" oninput="scrub(this.value)">
  <span id="timeLabel" class="meta" style="width:auto; margin:0;">t = 0.000 s</span>
</div>
<div id="grid" class="grid two"></div>
<script>
const DATA = __VIEWER_DATA_JSON__;
const CONFIGS = ["T1", "T2", "T3", "T4", "T5"];
let caseIdx = 0, cfgA = "T1", cfgB = "T5", overview = false, nativeZoom = false;
let curT = 0, minT = 0, maxT = 1, timer = null;

function init() {
  for (const id of ["selA", "selB"]) {
    const s = document.getElementById(id);
    for (const c of CONFIGS) {
      const o = document.createElement("option"); o.value = c; o.textContent = c; s.appendChild(o);
    }
  }
  document.getElementById("selA").value = cfgA;
  document.getElementById("selB").value = cfgB;
  loadCaseBounds();
  render();
}
function loadCaseBounds() {
  const c = DATA.cases[caseIdx];
  const allStart = [], allEnd = [];
  for (const k of CONFIGS) {
    const v = c.variants[k];
    if (!v) continue;
    allStart.push(v.window_start_sec);
    allEnd.push(v.window_end_sec);
  }
  minT = Math.min(...allStart);
  maxT = Math.max(...allEnd);
  curT = minT;
}
function preset(a, b) {
  overview = false;
  cfgA = a; cfgB = b;
  document.getElementById("selA").value = a;
  document.getElementById("selB").value = b;
  render();
}
function toggleOverview() { overview = !overview; document.getElementById("overviewBtn").classList.toggle("active", overview); render(); }
function toggleZoom() { nativeZoom = !nativeZoom; document.getElementById("zoomBtn").textContent = nativeZoom ? "Mode: Native Pixels" : "Mode: Equal Size"; render(); }
function goFull() { if (document.documentElement.requestFullscreen) document.documentElement.requestFullscreen(); }
function stepCase(d) { stopPlay(); caseIdx = (caseIdx + d + DATA.cases.length) % DATA.cases.length; loadCaseBounds(); render(); }
function stepTime(dir) {
  const step = Math.max(0.05, (maxT - minT) / 32);
  curT = Math.max(minT, Math.min(maxT, curT + dir * step));
  render();
}
function scrub(val) { curT = minT + (Number(val) / 100.0) * (maxT - minT); render(); }
function replay() { curT = minT; render(); if (!timer) togglePlay(); }
function stopPlay() { if (timer) { clearInterval(timer); timer = null; document.getElementById("playBtn").textContent = "▶ Play"; } }
function togglePlay() {
  if (timer) { stopPlay(); return; }
  document.getElementById("playBtn").textContent = "⏸ Pause";
  restartTimer();
}
function restartTimer() {
  if (!timer && document.getElementById("playBtn").textContent === "▶ Play") return;
  if (timer) clearInterval(timer);
  const spd = Number(document.getElementById("speedSel").value);
  const tickMs = 50;
  timer = setInterval(() => {
    curT += (tickMs / 1000.0) * spd;
    if (curT > maxT) curT = minT;
    render();
  }, tickMs);
}
function pickFrameAtTime(v, t) {
  if (!v) return null;
  if (t < v.window_start_sec - 1e-6 || t > v.window_end_sec + 1e-6) return null;
  // Nearest frame strictly within [window_start, window_end]; never hold outside window
  let best = 0, bestD = Infinity;
  for (let i = 0; i < v.pts_sec.length; i++) {
    const d = Math.abs(v.pts_sec[i] - t);
    if (d < bestD) { bestD = d; best = i; }
  }
  return best;
}
function render() {
  cfgA = document.getElementById("selA").value;
  cfgB = document.getElementById("selB").value;
  const c = DATA.cases[caseIdx];
  document.getElementById("caseLabel").textContent = `Case ${caseIdx+1}/${DATA.cases.length} (${c.display_id})`;
  const pct = maxT > minT ? ((curT - minT) / (maxT - minT)) * 100 : 0;
  document.getElementById("scrubber").value = String(pct);
  document.getElementById("timeLabel").textContent = `t = ${curT.toFixed(3)} s  [${minT.toFixed(2)}–${maxT.toFixed(2)} s]`;

  const show = overview ? CONFIGS : [cfgA, cfgB];
  const grid = document.getElementById("grid");
  grid.className = overview ? "grid five" : "grid two";
  grid.innerHTML = "";
  for (const k of show) {
    const v = c.variants[k];
    const card = document.createElement("div");
    card.className = "card";
    const hdr = document.createElement("div");
    hdr.className = "hdr";
    hdr.innerHTML = `<strong>${k}</strong><span>${v ? `${v.num_frames}f | ${v.resolution} | ${v.window_duration_sec.toFixed(2)}s` : "UNAVAILABLE"}</span>`;
    card.appendChild(hdr);
    const stage = document.createElement("div");
    stage.className = "stage " + (nativeZoom ? "native" : "equal");
    const fi = pickFrameAtTime(v, curT);
    if (fi === null) {
      const oow = document.createElement("div");
      oow.className = "oow";
      oow.textContent = v ? `OUT OF WINDOW (${v.window_start_sec.toFixed(2)}–${v.window_end_sec.toFixed(2)} s)` : "UNAVAILABLE";
      stage.appendChild(oow);
    } else {
      const img = document.createElement("img");
      img.src = v.frames[fi];
      img.alt = `${k} frame ${fi+1}`;
      stage.appendChild(img);
    }
    card.appendChild(stage);
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = (fi !== null && v)
      ? `Frame ${fi+1}/${v.num_frames} | pts=${v.pts_sec[fi].toFixed(3)} s | span=[${v.window_start_sec.toFixed(2)}, ${v.window_end_sec.toFixed(2)}) s`
      : (v ? `Active span: [${v.window_start_sec.toFixed(2)}, ${v.window_end_sec.toFixed(2)}) s` : "");
    card.appendChild(meta);
    grid.appendChild(card);
  }
}
init();
</script>
</body>
</html>
"""


def build_comparison_viewer(run_dir: Path, viewer_cases: list[dict[str, Any]]) -> Path:
    """Write standalone ``viewer/index.html`` with zero answers/scenarios/predictions/boxes."""
    viewer_dir = run_dir / "viewer"
    viewer_dir.mkdir(parents=True, exist_ok=True)
    # Use portable relative paths from viewer/index.html -> ../frames/...
    payload = {"cases": viewer_cases}
    html = VIEWER_HTML_TEMPLATE.replace("__VIEWER_DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    out_p = viewer_dir / "index.html"
    out_p.write_bytes(html.encode("utf-8"))
    return out_p
