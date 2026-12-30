"""Prompt 10A — Paired temporal-window math (PHASE_8 vs CONTEXT_4S_8) and diagnostics."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

EPS = 1e-6


def compute_context_4s_interval(
    *,
    phase_start: float,
    phase_end: float,
    source_start: float,
    source_end: float,
) -> dict[str, Any]:
    """Compute offline CONTEXT_4S_8 half-open interval [start, end) per Prompt 10A Sec 3.

    Uses the native phase midpoint ``a = (phase_start + phase_end) / 2`` as a
    reproducible proxy anchor (NOT a measured event peak or live trigger time).
    """
    if source_end <= source_start:
        return {"eligible": False, "skip_reason": "UNRESOLVED_OR_NONPOSITIVE_SOURCE_DURATION"}
    if phase_end <= phase_start:
        return {"eligible": False, "skip_reason": "NONPOSITIVE_PHASE_DURATION"}

    phase_dur = phase_end - phase_start
    anchor = (phase_start + phase_end) / 2.0
    src_len = source_end - source_start
    desired_start = anchor - 2.0
    desired_end = anchor + 2.0

    flags: list[str] = []
    if src_len < 2.0 - EPS:
        return {
            "eligible": False,
            "skip_reason": f"SOURCE_SHORTER_THAN_2S ({src_len:.3f}s<2.0s)",
            "proxy_anchor_sec": round(anchor, 6),
            "source_duration_sec": round(src_len, 6),
        }

    if src_len < 4.0 - EPS:
        ctx_start = source_start
        ctx_end = source_end
        flags.append("SHORT_SOURCE")
    else:
        ctx_start = max(source_start, min(desired_start, source_end - 4.0))
        ctx_end = ctx_start + 4.0

    ctx_dur = ctx_end - ctx_start
    pre_anchor = anchor - ctx_start
    post_anchor = ctx_end - anchor
    shift_sec = ctx_start - desired_start

    if abs(shift_sec) > EPS and "SHORT_SOURCE" not in flags:
        flags.append("BOUNDARY_SHIFTED")
        if ctx_start <= source_start + EPS and desired_start < source_start - EPS:
            flags.append("SHIFTED_RIGHT_AT_START")
        if ctx_end >= source_end - EPS and desired_end > source_end + EPS:
            flags.append("SHIFTED_LEFT_AT_END")

    if post_anchor > 2.0 + EPS:
        flags.append("POST_ANCHOR_GT_2S")

    cropped = phase_dur > 4.0 + EPS or ctx_start > phase_start + EPS or ctx_end < phase_end - EPS
    if phase_dur > 4.0 + EPS:
        flags.append("CROPPED_PHASE_GT_4S")

    ov_start = max(phase_start, ctx_start)
    ov_end = min(phase_end, ctx_end)
    overlap_sec = max(0.0, ov_end - ov_start)
    phase_lost_sec = max(0.0, phase_dur - overlap_sec)
    phase_content_lost = phase_lost_sec > EPS

    if abs(ctx_start - phase_start) <= EPS and abs(ctx_end - phase_end) <= EPS:
        relation = "identical"
    elif ctx_start <= phase_start + EPS and ctx_end >= phase_end - EPS and ctx_dur > phase_dur + EPS:
        relation = "expanded"
    elif phase_dur > ctx_dur + EPS and phase_content_lost:
        relation = "shortened"
    else:
        relation = "shifted"

    return {
        "eligible": True,
        "skip_reason": "",
        "proxy_anchor_sec": round(anchor, 6),
        "phase_start_sec": round(phase_start, 6),
        "phase_end_sec": round(phase_end, 6),
        "phase_duration_sec": round(phase_dur, 6),
        "desired_start_sec": round(desired_start, 6),
        "desired_end_sec": round(desired_end, 6),
        "ctx_start_sec": round(ctx_start, 6),
        "ctx_end_sec": round(ctx_end, 6),
        "ctx_duration_sec": round(ctx_dur, 6),
        "source_duration_sec": round(src_len, 6),
        "pre_anchor_sec": round(pre_anchor, 6),
        "post_anchor_sec": round(post_anchor, 6),
        "shift_from_desired_sec": round(shift_sec, 6),
        "overlap_with_phase_sec": round(overlap_sec, 6),
        "phase_lost_sec": round(phase_lost_sec, 6),
        "phase_content_lost": phase_content_lost,
        "cropped_gt_4s": phase_dur > 4.0 + EPS,
        "needs_gt_2s_post_anchor": post_anchor > 2.0 + EPS,
        "relation_to_phase": relation,
        "flags": flags,
    }


def probe_decoded_frame_pts(video_path: Path, ffprobe_bin: str = "ffprobe") -> list[float]:
    """Extract exact per-frame decoded presentation timestamps via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time,pts_time",
        "-of", "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed ({proc.returncode}) on {video_path.name}: {proc.stderr[:240]}")
    data = json.loads(proc.stdout)
    pts_list: list[float] = []
    for fr in data.get("frames", []):
        raw = fr.get("best_effort_timestamp_time")
        if raw is None or raw == "N/A":
            raw = fr.get("pts_time")
        if raw is None or raw == "N/A":
            raise RuntimeError(f"Unresolved N/A timestamp in {video_path.name}")
        pts_list.append(float(raw))
    return pts_list


def evaluate_sibling_timing(
    *,
    scenario_key: str,
    selected_camera_id: str,
    ctx_start: float,
    ctx_end: float,
    scenario_videos: list[dict[str, str]],
    sync_rows_for_scenario: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Record whether exact proposed [ctx_start, ctx_end) maps to each sibling camera.

    Never shifts any sibling camera independently to manufacture alignment.
    """
    has_matched_native = any(r.get("sync_status") == "MATCHED_NATIVE_TIMESTAMPS" for r in sync_rows_for_scenario)
    out: list[dict[str, Any]] = []
    for v in sorted(scenario_videos, key=lambda x: (x["view_type"], x["camera_id"])):
        if v["camera_id"] == selected_camera_id:
            continue
        v_start = float(v["first_verified_frame_ts"]) if v.get("first_verified_frame_ts") else None
        v_end = float(v["estimated_display_end_ts"]) if v.get("estimated_display_end_ts") else None
        if v_start is None or v_end is None:
            status = "UNRESOLVED_SIBLING_BOUNDS"
        elif v_start <= ctx_start + EPS and ctx_end <= v_end + EPS:
            status = "EXACT_INTERVAL_WITHIN_BOUNDS_NATIVE_ONLY" if has_matched_native else "WITHIN_BOUNDS_SYNC_UNVERIFIED"
        else:
            status = "PROPOSED_INTERVAL_OUT_OF_SIBLING_BOUNDS"
        out.append({
            "scenario_key": scenario_key,
            "selected_camera_id": selected_camera_id,
            "sibling_camera_id": v["camera_id"],
            "sibling_view_type": v["view_type"],
            "proposed_start_sec": round(ctx_start, 6),
            "proposed_end_sec": round(ctx_end, 6),
            "sibling_start_sec": v_start,
            "sibling_display_end_sec": v_end,
            "native_sync_flag": has_matched_native,
            "mapping_status": status,
            "limitation": "Matching native timestamps alone do NOT verify hardware frame synchronization.",
        })
    return out


def render_paired_contact_sheet(
    *,
    phase_paths: list[Path],
    ctx_paths: list[Path],
    dest: Path,
    header_a: str,
    header_b: str,
    tile_w: int = 224,
    tile_h: int = 126,
) -> None:
    """Create a readable 2×8 diagnostic contact sheet (strictly outside model inputs)."""
    pad = 6
    label_h = 24
    cols = 8
    total_w = pad + cols * (tile_w + pad)
    total_h = 2 * (label_h + tile_h + pad) + pad
    canvas = Image.new("RGB", (total_w, total_h), (24, 26, 30))
    draw = ImageDraw.Draw(canvas)

    for row_idx, (paths, header) in enumerate([(phase_paths, header_a), (ctx_paths, header_b)]):
        y_hdr = pad + row_idx * (label_h + tile_h + pad)
        draw.text((pad + 2, y_hdr + 4), header, fill=(235, 240, 245))
        y_img = y_hdr + label_h
        for col_idx, p in enumerate(paths[:cols]):
            x_img = pad + col_idx * (tile_w + pad)
            with Image.open(p) as im:
                thumb = im.convert("RGB").resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            canvas.paste(thumb, (x_img, y_img))
            draw.rectangle([x_img, y_img, x_img + 26, y_img + 16], fill=(0, 0, 0))
            draw.text((x_img + 4, y_img + 2), f"{col_idx + 1}", fill=(255, 255, 0))

    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest, format="JPEG", quality=90)
