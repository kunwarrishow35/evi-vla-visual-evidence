"""Deterministic timestamp-midpoint frame sampling and opaque case IDs."""
from __future__ import annotations

import hashlib
from typing import Any

NUM_FRAMES_DEFAULT = 8
BASELINE_WIDTH = 448
BASELINE_HEIGHT = 252
BASELINE_JPEG_QUALITY = 95


def make_opaque_case_id(window_key: str) -> str:
    """Deterministic opaque case ID containing zero scenario/phase/camera/split cues."""
    digest = hashlib.sha256(f"evi_vla_b2_case_v1::{window_key}".encode("utf-8")).hexdigest()
    return f"c_{digest[:16]}"


def select_midpoint_frames(
    frame_timestamps: list[float],
    window_start: float,
    window_end: float,
    num_frames: int = NUM_FRAMES_DEFAULT,
) -> dict[str, Any]:
    """Select ``num_frames`` distinct chronological frames using half-open [start, end).

    Procedure:
      1. Identify all decoded frames with ``window_start <= ts < window_end``.
      2. Require at least ``num_frames`` distinct valid source frames.
      3. Divide ``[window_start, window_end)`` into ``num_frames`` equal bins
         and compute each bin's temporal midpoint.
      4. Assign strictly increasing, distinct frame indices minimizing total
         absolute distance to bin midpoints using exact dynamic programming
         (with earliest-frame deterministic tie-breaking).

    Note: Exact DP guarantees:
      - Strictly chronological ordering (i_0 < i_1 < ... < i_{k-1}).
      - Zero duplicate source-frame selection.
      - Globally optimal midpoint proximity (never fails greedily when a bin
        boundary has sparse frames!).
      - Deterministic tie-breaking preferring lower source frame index.
    """
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if window_end <= window_start:
        return {
            "ok": False,
            "reason": "NONPOSITIVE_WINDOW_DURATION",
            "eligible_count": 0,
            "selected": [],
        }

    # Preserve original 0-based decoded source-frame index
    eligible: list[tuple[int, float]] = [
        (idx, ts)
        for idx, ts in enumerate(frame_timestamps)
        if window_start <= ts < window_end
    ]
    n_elig = len(eligible)
    if n_elig < num_frames:
        return {
            "ok": False,
            "reason": f"INSUFFICIENT_DISTINCT_FRAMES ({n_elig}<{num_frames})",
            "eligible_count": n_elig,
            "selected": [],
        }

    dur = window_end - window_start
    bin_width = dur / num_frames
    targets = [window_start + (k + 0.5) * bin_width for k in range(num_frames)]

    # Exact DP: dp[k][j] = (min_cost, prev_j) choosing k+1 frames ending at eligible[j]
    # Round cost comparison tolerance at 1e-12 so ties deterministically pick lower j.
    inf = float("inf")
    prev_cost = [abs(eligible[j][1] - targets[0]) for j in range(n_elig)]
    backptrs: list[list[int]] = [[-1] * n_elig]

    for k in range(1, num_frames):
        curr_cost = [inf] * n_elig
        curr_bp = [-1] * n_elig
        best_prev_cost = inf
        best_prev_idx = -1
        for j in range(k, n_elig):
            # Advance candidate prev = j - 1
            cand = prev_cost[j - 1]
            if cand < best_prev_cost - 1e-12:
                best_prev_cost = cand
                best_prev_idx = j - 1
            dist = abs(eligible[j][1] - targets[k])
            curr_cost[j] = best_prev_cost + dist
            curr_bp[j] = best_prev_idx
        prev_cost = curr_cost
        backptrs.append(curr_bp)

    best_last = num_frames - 1
    best_total = prev_cost[best_last]
    for j in range(num_frames, n_elig):
        if prev_cost[j] < best_total - 1e-12:
            best_total = prev_cost[j]
            best_last = j

    chosen_pos: list[int] = [0] * num_frames
    cur = best_last
    for k in range(num_frames - 1, -1, -1):
        chosen_pos[k] = cur
        cur = backptrs[k][cur]

    selected: list[dict[str, Any]] = []
    for k, pos in enumerate(chosen_pos):
        src_idx, ts = eligible[pos]
        tgt = targets[k]
        selected.append({
            "slot_1based": k + 1,
            "source_frame_index": src_idx,
            "pts_time_sec": round(ts, 6),
            "relative_time_sec": round(ts - window_start, 6),
            "target_time_sec": round(tgt, 6),
            "sampling_error_sec": round(ts - tgt, 6),
        })

    return {
        "ok": True,
        "reason": "",
        "eligible_count": n_elig,
        "window_duration_sec": round(dur, 6),
        "selected": selected,
    }


def compute_letterbox_transform(
    src_width: int,
    src_height: int,
    dst_width: int = BASELINE_WIDTH,
    dst_height: int = BASELINE_HEIGHT,
) -> dict[str, Any]:
    """Compute aspect-ratio-preserving resize + symmetric black padding parameters."""
    if src_width <= 0 or src_height <= 0 or dst_width <= 0 or dst_height <= 0:
        raise ValueError("Dimensions must be positive integers")
    scale = min(dst_width / src_width, dst_height / src_height)
    new_w = int(round(src_width * scale))
    new_h = int(round(src_height * scale))
    new_w = max(1, min(dst_width, new_w))
    new_h = max(1, min(dst_height, new_h))
    pad_left = (dst_width - new_w) // 2
    pad_top = (dst_height - new_h) // 2
    pad_right = dst_width - new_w - pad_left
    pad_bottom = dst_height - new_h - pad_top
    return {
        "src_width": src_width,
        "src_height": src_height,
        "dst_width": dst_width,
        "dst_height": dst_height,
        "resized_width": new_w,
        "resized_height": new_h,
        "scale_x": round(new_w / src_width, 6),
        "scale_y": round(new_h / src_height, 6),
        "pad_left": pad_left,
        "pad_top": pad_top,
        "pad_right": pad_right,
        "pad_bottom": pad_bottom,
        "has_padding": (pad_left + pad_top + pad_right + pad_bottom) > 0,
    }
