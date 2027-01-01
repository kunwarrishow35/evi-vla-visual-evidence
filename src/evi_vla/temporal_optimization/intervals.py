"""Temporal interval builders (T1–T5) and exact timestamp-based sampling metadata."""
from __future__ import annotations

import math
import statistics
from typing import Any

from evi_vla.data.frame_sampling import select_midpoint_frames

EPS = 1e-6


def compute_trigger_context_6s_interval(
    *,
    anchor_sec: float,
    source_start: float,
    source_end: float,
    pre_sec: float = 4.0,
    post_sec: float = 2.0,
) -> dict[str, Any]:
    """Compute bounded trigger-oriented interval ``[anchor - pre_sec, anchor + post_sec)``.

    Strict boundary policy (Prompt 14A Sec 9 — T4):
    - Clamp to verified ``[source_start, source_end)``.
    - Never exceed ``post_sec`` (2.0 s) after the chosen anchor.
    - Never shift later to recover missing pre-trigger footage.
    - Shorten interval where source bounds limit either side and flag explicitly.
    """
    if not all(math.isfinite(x) for x in (anchor_sec, source_start, source_end, pre_sec, post_sec)):
        raise ValueError("Non-finite timestamp supplied to trigger interval builder")
    if source_end <= source_start:
        raise ValueError(f"Invalid source bounds: [{source_start}, {source_end})")
    if pre_sec <= 0.0 or post_sec < 0.0:
        raise ValueError("pre_sec must be > 0 and post_sec >= 0")

    desired_start = anchor_sec - pre_sec
    desired_end = anchor_sec + post_sec
    win_start = max(source_start, desired_start)
    win_end = min(source_end, desired_end)
    if win_end <= win_start:
        raise ValueError(
            f"Clamped trigger interval empty: anchor={anchor_sec}, bounds=[{source_start}, {source_end})"
        )

    pre_limited = desired_start < source_start - EPS
    post_limited = desired_end > source_end + EPS
    flags: list[str] = []
    if pre_limited:
        flags.append("PRE_TRIGGER_BOUNDARY_LIMITED")
    if post_limited:
        flags.append("POST_TRIGGER_BOUNDARY_LIMITED")
    actual_pre = max(0.0, min(anchor_sec, win_end) - win_start)
    actual_post = max(0.0, win_end - max(anchor_sec, win_start))
    if actual_post > post_sec + EPS:
        raise RuntimeError(f"Post-trigger overrun violated bound: {actual_post} > {post_sec}")

    return {
        "anchor_sec": round(anchor_sec, 6),
        "desired_start_sec": round(desired_start, 6),
        "desired_end_sec": round(desired_end, 6),
        "win_start_sec": round(win_start, 6),
        "win_end_sec": round(win_end, 6),
        "duration_sec": round(win_end - win_start, 6),
        "actual_pre_trigger_sec": round(actual_pre, 6),
        "actual_post_trigger_sec": round(actual_post, 6),
        "boundary_limited": bool(pre_limited or post_limited),
        "flags": flags,
    }


def compute_temporal_metadata(
    *,
    selected_indices: list[int],
    selected_pts: list[float],
    window_start: float,
    window_end: float,
    source_start: float,
    source_end: float,
    source_fps: float | None = None,
) -> dict[str, Any]:
    """Compute exact actual-timestamp sampling metrics and Qwen processor FPS metadata."""
    n = len(selected_pts)
    if n == 0 or len(selected_indices) != n:
        raise ValueError("selected_indices and selected_pts must be non-empty and equal length")
    if any(not math.isfinite(t) for t in selected_pts):
        raise ValueError("Non-finite presentation timestamp in selected_pts")
    if any(selected_indices[i] >= selected_indices[i + 1] for i in range(n - 1)):
        raise ValueError(f"Selected source_frame_indices are not strictly increasing: {selected_indices}")
    if any(selected_pts[i] >= selected_pts[i + 1] for i in range(n - 1)):
        raise ValueError(f"Selected presentation timestamps are not strictly increasing: {selected_pts}")

    win_dur = window_end - window_start
    src_dur = source_end - source_start
    if win_dur <= 0.0 or src_dur <= 0.0:
        raise ValueError("Window and source durations must be positive")

    elapsed = selected_pts[-1] - selected_pts[0]
    gaps = [selected_pts[i + 1] - selected_pts[i] for i in range(n - 1)]
    mean_gap = float(statistics.fmean(gaps)) if gaps else 0.0
    max_gap = float(max(gaps)) if gaps else 0.0
    min_gap = float(min(gaps)) if gaps else 0.0
    std_gap = float(statistics.pstdev(gaps)) if len(gaps) >= 2 else 0.0
    irreg_cv = (std_gap / mean_gap) if mean_gap > 0.0 else 0.0
    effective_fps = ((n - 1) / elapsed) if (n >= 2 and elapsed > 0.0) else 0.0

    return {
        "num_frames": n,
        "distinct_source_indices": len(set(selected_indices)),
        "source_fps": round(float(source_fps), 6) if source_fps else None,
        "sampling_start_sec": round(window_start, 6),
        "sampling_end_sec": round(window_end, 6),
        "window_duration_sec": round(win_dur, 6),
        "source_duration_sec": round(src_dur, 6),
        "first_frame_pts_sec": round(selected_pts[0], 6),
        "last_frame_pts_sec": round(selected_pts[-1], 6),
        "elapsed_first_to_last_sec": round(elapsed, 6),
        "effective_sampling_fps": round(effective_fps, 6),
        "mean_frame_interval_sec": round(mean_gap, 6),
        "min_frame_interval_sec": round(min_gap, 6),
        "max_frame_interval_sec": round(max_gap, 6),
        "temporal_irregularity_cv": round(irreg_cv, 6),
        "is_nonuniform": bool(irreg_cv > 0.05),
        "single_fps_limitation": bool(irreg_cv > 0.05),
        "window_video_coverage_ratio": round(min(1.0, win_dur / src_dur), 6),
        "span_video_coverage_ratio": round(min(1.0, elapsed / src_dur), 6),
    }


def select_uniform_frames(
    frame_timestamps: list[float],
    window_start: float,
    window_end: float,
    num_frames: int,
) -> dict[str, Any]:
    """Reuse verified Stage 1B exact-DP midpoint frame selection (no duplicates)."""
    return select_midpoint_frames(frame_timestamps, window_start, window_end, num_frames=num_frames)


def parse_fps_rational(rate_str: str | None) -> float | None:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return None
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        d = float(den)
        return (float(num) / d) if d > 0 else None
    return float(rate_str)
