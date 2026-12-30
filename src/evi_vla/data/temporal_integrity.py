"""Read-only temporal integrity probing and window classification for SynWTS."""
from __future__ import annotations

import json
import math
import statistics
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any

# Explicit temporal status vocabulary
STATUS_VALID = "VALID"
STATUS_INVALID_AFTER_END = "INVALID_STARTS_AFTER_VIDEO_END"
STATUS_INVALID_BEFORE_START = "INVALID_ENDS_BEFORE_VIDEO_START"
STATUS_INVALID_NONPOSITIVE = "INVALID_NONPOSITIVE_DURATION"
STATUS_PARTIAL_START = "PARTIAL_START"
STATUS_PARTIAL_END = "PARTIAL_END"
STATUS_PARTIAL_BOTH = "PARTIAL_BOTH"
STATUS_MISSING_TEMPORAL = "MISSING_TEMPORAL_ANNOTATION"
STATUS_UNRESOLVED_ORIGIN = "UNRESOLVED_TIME_ORIGIN"
STATUS_DECODE_FAILURE = "DECODE_FAILURE"
STATUS_UNVERIFIED = "UNVERIFIED"


def parse_float_strict(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _rational_to_float(rat: str) -> float | None:
    if not rat or rat in ("0/0", "N/A"):
        return None
    try:
        return float(Fraction(rat))
    except (ValueError, ZeroDivisionError):
        return None


def probe_video_stream_detailed(path: Path, ffprobe_bin: str) -> dict[str, Any]:
    """Read-only container and stream metadata inspection via ffprobe."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-select_streams",
        "v:0",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "error": f"ffprobe_exit_{proc.returncode}"}
        payload = json.loads(proc.stdout)
        streams = payload.get("streams") or []
        fmt = payload.get("format") or {}
        if not streams:
            return {"ok": False, "error": "no_video_stream"}
        stream = streams[0]
        nb_frames_raw = stream.get("nb_frames")
        nb_frames = int(nb_frames_raw) if str(nb_frames_raw).isdigit() else None
        return {
            "ok": True,
            "error": "",
            "codec": str(stream.get("codec_name", "")),
            "width": stream.get("width"),
            "height": stream.get("height"),
            "r_frame_rate": str(stream.get("r_frame_rate", "")),
            "avg_frame_rate": str(stream.get("avg_frame_rate", "")),
            "time_base": str(stream.get("time_base", "")),
            "container_duration_sec": parse_float_strict(fmt.get("duration")),
            "stream_duration_sec": parse_float_strict(stream.get("duration")),
            "stream_start_time_sec": parse_float_strict(stream.get("start_time")),
            "nb_frames": nb_frames,
        }
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)}


def analyze_decoded_timestamps(
    best_effort_ts: list[float],
    pts_ts: list[float],
    frame_durations: list[float],
    na_pts_count: int,
    fallback_fps_rational: str = "",
) -> dict[str, Any]:
    """Compute display interval, frame-rate variability, and bounds from decoded timestamps."""
    if not best_effort_ts:
        return {
            "ok": False,
            "error": "no_decoded_timestamps",
            "decoded_frame_count": 0,
            "first_frame_ts": None,
            "last_frame_ts": None,
            "last_non_na_pts_ts": None,
            "na_pts_frame_count": na_pts_count,
            "median_frame_interval_sec": None,
            "max_frame_interval_sec": None,
            "min_frame_interval_sec": None,
            "last_frame_duration_sec": None,
            "last_frame_duration_source": "unavailable",
            "estimated_display_end_ts": None,
            "is_vfr_detected": False,
        }

    ordered = sorted(best_effort_ts)
    deltas = [round(ordered[i] - ordered[i - 1], 9) for i in range(1, len(ordered)) if ordered[i] > ordered[i - 1]]
    median_dt = statistics.median(deltas) if deltas else None
    min_dt = min(deltas) if deltas else None
    max_dt = max(deltas) if deltas else None
    is_vfr = False
    if min_dt is not None and max_dt is not None:
        is_vfr = (max_dt - min_dt) > 0.002  # >2ms variation indicates variable frame spacing

    last_dur: float | None = None
    dur_src = "unavailable"
    valid_frame_durs = [d for d in frame_durations if d is not None and d > 0]
    if frame_durations and frame_durations[-1] is not None and frame_durations[-1] > 0:
        last_dur = frame_durations[-1]
        dur_src = "ffprobe_last_frame_duration_time"
    elif valid_frame_durs:
        last_dur = statistics.median(valid_frame_durs)
        dur_src = "ffprobe_median_frame_duration_time"
    elif median_dt is not None:
        last_dur = median_dt
        dur_src = "median_inter_frame_delta"
    else:
        fps_val = _rational_to_float(fallback_fps_rational)
        if fps_val and fps_val > 0:
            last_dur = 1.0 / fps_val
            dur_src = "fallback_r_frame_rate"

    first_ts = ordered[0]
    last_ts = ordered[-1]
    est_end = (last_ts + last_dur) if last_dur is not None else None

    return {
        "ok": True,
        "error": "",
        "decoded_frame_count": len(ordered),
        "first_frame_ts": round(first_ts, 6),
        "last_frame_ts": round(last_ts, 6),
        "last_non_na_pts_ts": round(max(pts_ts), 6) if pts_ts else None,
        "na_pts_frame_count": na_pts_count,
        "median_frame_interval_sec": round(median_dt, 6) if median_dt is not None else None,
        "max_frame_interval_sec": round(max_dt, 6) if max_dt is not None else None,
        "min_frame_interval_sec": round(min_dt, 6) if min_dt is not None else None,
        "last_frame_duration_sec": round(last_dur, 6) if last_dur is not None else None,
        "last_frame_duration_source": dur_src,
        "estimated_display_end_ts": round(est_end, 6) if est_end is not None else None,
        "is_vfr_detected": is_vfr,
    }


def decode_frame_timestamps(path: Path, ffprobe_bin: str, fallback_fps_rational: str = "") -> dict[str, Any]:
    """Read-only ffprobe frame-timestamp inspection without writing pixels or files."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time,pts_time,duration_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": f"ffprobe_frames_exit_{proc.returncode}",
                "decoded_frame_count": 0,
                "first_frame_ts": None,
                "last_frame_ts": None,
                "last_non_na_pts_ts": None,
                "na_pts_frame_count": 0,
                "median_frame_interval_sec": None,
                "max_frame_interval_sec": None,
                "min_frame_interval_sec": None,
                "last_frame_duration_sec": None,
                "last_frame_duration_source": "unavailable",
                "estimated_display_end_ts": None,
                "is_vfr_detected": False,
            }
        best_ts: list[float] = []
        pts_ts: list[float] = []
        frame_durs: list[float] = []
        na_pts = 0
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if parts and parts[0] not in ("", "N/A"):
                val = parse_float_strict(parts[0])
                if val is not None:
                    best_ts.append(val)
            if len(parts) >= 2:
                if parts[1] in ("", "N/A"):
                    na_pts += 1
                else:
                    val = parse_float_strict(parts[1])
                    if val is not None:
                        pts_ts.append(val)
            if len(parts) >= 3 and parts[2] not in ("", "N/A"):
                dval = parse_float_strict(parts[2])
                if dval is not None:
                    frame_durs.append(dval)
        return analyze_decoded_timestamps(best_ts, pts_ts, frame_durs, na_pts, fallback_fps_rational)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {
            "ok": False,
            "error": str(exc),
            "decoded_frame_count": 0,
            "first_frame_ts": None,
            "last_frame_ts": None,
            "last_non_na_pts_ts": None,
            "na_pts_frame_count": 0,
            "median_frame_interval_sec": None,
            "max_frame_interval_sec": None,
            "min_frame_interval_sec": None,
            "last_frame_duration_sec": None,
            "last_frame_duration_source": "unavailable",
            "estimated_display_end_ts": None,
            "is_vfr_detected": False,
        }


def overrun_diagnostic_bucket(
    status: str,
    end_overrun_sec: float | None,
    frame_interval_sec: float | None,
) -> str:
    """Categorize end overruns for diagnostic reporting (never auto-approves!)."""
    if status == STATUS_VALID:
        return "none"
    if status in (STATUS_INVALID_AFTER_END, STATUS_INVALID_BEFORE_START):
        return "entirely_unavailable"
    if status in (STATUS_INVALID_NONPOSITIVE, STATUS_MISSING_TEMPORAL, STATUS_UNRESOLVED_ORIGIN, STATUS_DECODE_FAILURE, STATUS_UNVERIFIED):
        return "non_overrun_issue"
    if end_overrun_sec is None or end_overrun_sec <= 0:
        return "start_only_underrun"
    if frame_interval_sec and frame_interval_sec > 0 and end_overrun_sec <= frame_interval_sec + 1e-6:
        return "within_1_frame_rounding"
    if end_overrun_sec <= 0.5:
        return "gt_1_frame_up_to_0p5s"
    if end_overrun_sec <= 2.0:
        return "0p5s_to_2s"
    return "substantial_gt_2s"


def classify_temporal_window(
    *,
    ann_start: float | None,
    ann_end: float | None,
    video_start: float | None,
    video_display_end: float | None,
    last_frame_ts: float | None,
    frame_interval_sec: float | None,
    decode_status: str,
    origin_resolved: bool = True,
    is_vfr: bool = False,
) -> dict[str, Any]:
    """Classify a native temporal window against verified video bounds.

    Never clamps, pads, or silently approves partial windows.
    """
    base: dict[str, Any] = {
        "original_duration_sec": None,
        "available_overlap_sec": None,
        "start_underrun_sec": None,
        "end_overrun_sec": None,
        "end_overrun_past_last_pts_sec": None,
        "missing_duration_sec": None,
        "available_fraction": None,
        "approx_missing_frames": None,
        "overrun_vs_frame_interval": None,
        "temporal_status": STATUS_UNVERIFIED,
        "overrun_bucket": "non_overrun_issue",
        "technical_eligibility": "QUARANTINED",
    }

    if ann_start is None or ann_end is None:
        base["temporal_status"] = STATUS_MISSING_TEMPORAL
        base["overrun_bucket"] = "non_overrun_issue"
        return base

    orig_dur = ann_end - ann_start
    base["original_duration_sec"] = round(orig_dur, 6)
    if orig_dur <= 0:
        base["temporal_status"] = STATUS_INVALID_NONPOSITIVE
        base["overrun_bucket"] = "non_overrun_issue"
        return base

    if not origin_resolved:
        base["temporal_status"] = STATUS_UNRESOLVED_ORIGIN
        base["overrun_bucket"] = "non_overrun_issue"
        return base

    if decode_status == "failed":
        base["temporal_status"] = STATUS_DECODE_FAILURE
        base["overrun_bucket"] = "non_overrun_issue"
        return base

    if video_start is None or video_display_end is None:
        base["temporal_status"] = STATUS_UNVERIFIED
        base["overrun_bucket"] = "non_overrun_issue"
        return base

    start_underrun = max(0.0, video_start - ann_start)
    end_overrun = max(0.0, ann_end - video_display_end)
    overrun_last_pts = max(0.0, ann_end - last_frame_ts) if last_frame_ts is not None else None
    overlap_start = max(ann_start, video_start)
    overlap_end = min(ann_end, video_display_end)
    overlap = max(0.0, overlap_end - overlap_start)
    missing = max(0.0, orig_dur - overlap)
    avail_frac = overlap / orig_dur if orig_dur > 0 else 0.0

    # Determine status strictly without silent tolerance approval
    if ann_start >= video_display_end:
        status = STATUS_INVALID_AFTER_END
    elif ann_end <= video_start:
        status = STATUS_INVALID_BEFORE_START
    elif start_underrun > 0 and end_overrun > 0:
        status = STATUS_PARTIAL_BOTH
    elif start_underrun > 0:
        status = STATUS_PARTIAL_START
    elif end_overrun > 0:
        status = STATUS_PARTIAL_END
    else:
        status = STATUS_VALID

    approx_missing_frames: float | None = None
    if missing > 0 and frame_interval_sec and frame_interval_sec > 0 and not is_vfr:
        approx_missing_frames = round(missing / frame_interval_sec, 2)

    overrun_ratio: float | None = None
    if end_overrun > 0 and frame_interval_sec and frame_interval_sec > 0:
        overrun_ratio = round(end_overrun / frame_interval_sec, 2)

    bucket = overrun_diagnostic_bucket(status, end_overrun, frame_interval_sec)

    base.update({
        "available_overlap_sec": round(overlap, 6),
        "start_underrun_sec": round(start_underrun, 6),
        "end_overrun_sec": round(end_overrun, 6),
        "end_overrun_past_last_pts_sec": round(overrun_last_pts, 6) if overrun_last_pts is not None else None,
        "missing_duration_sec": round(missing, 6),
        "available_fraction": round(avail_frac, 6),
        "approx_missing_frames": approx_missing_frames,
        "overrun_vs_frame_interval": overrun_ratio,
        "temporal_status": status,
        "overrun_bucket": bucket,
        "technical_eligibility": "ELIGIBLE" if status == STATUS_VALID else "QUARANTINED",
    })
    return base
