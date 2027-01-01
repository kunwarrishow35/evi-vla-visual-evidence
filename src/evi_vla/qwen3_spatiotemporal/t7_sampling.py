"""Deterministic T7 interaction-centered 16-frame nonuniform allocation (4 / 8 / 4)."""
from __future__ import annotations

from typing import Any

from evi_vla.data.frame_sampling import select_midpoint_frames

EPS = 1e-6


def select_interaction_centered_16_frames(
    *,
    frame_timestamps: list[float],
    source_start: float,
    source_end: float,
    anchor_sec: float,
    dense_half_width_sec: float = 2.0,
    target_early: int = 4,
    target_dense: int = 8,
    target_late: int = 4,
) -> dict[str, Any]:
    """Allocate 16 distinct chronological frames across early / dense / late regions.

    Preferred quotas: ``early=4``, ``dense=8`` within ``[anchor-2, anchor+2)``,
    ``late=4``. Unused quotas redistribute deterministically to regions with spare
    distinct frames (dense first, then whichever outer region has more spare frames).
    Never duplicates frames, never crosses source bounds, and discloses oracle proxy.
    """
    total_target = target_early + target_dense + target_late
    if source_end <= source_start:
        return {"ok": False, "reason": "NONPOSITIVE_SOURCE_DURATION"}

    dense_start = max(source_start, anchor_sec - dense_half_width_sec)
    dense_end = min(source_end, anchor_sec + dense_half_width_sec)
    if dense_end <= dense_start:
        return {"ok": False, "reason": "EMPTY_DENSE_REGION"}

    # Partition strictly disjoint half-open regions preserving 0-based source indices
    early_avail = [(i, t) for i, t in enumerate(frame_timestamps) if source_start <= t < dense_start]
    dense_avail = [(i, t) for i, t in enumerate(frame_timestamps) if dense_start <= t < dense_end]
    late_avail = [(i, t) for i, t in enumerate(frame_timestamps) if dense_end <= t < source_end]

    caps = {"early": len(early_avail), "dense": len(dense_avail), "late": len(late_avail)}
    if sum(caps.values()) < total_target:
        return {
            "ok": False,
            "reason": f"INSUFFICIENT_DISTINCT_FRAMES ({sum(caps.values())}<{total_target})",
            "available_by_region": caps,
        }

    # Initial clamped quotas
    quotas = {
        "early": min(target_early, caps["early"]),
        "dense": min(target_dense, caps["dense"]),
        "late": min(target_late, caps["late"]),
    }
    remaining = total_target - sum(quotas.values())
    # Deterministic redistribution: dense first, then larger spare outer region (tie: early)
    while remaining > 0:
        spares = {k: caps[k] - quotas[k] for k in ("early", "dense", "late")}
        if spares["dense"] > 0:
            quotas["dense"] += 1
        elif spares["early"] >= spares["late"] and spares["early"] > 0:
            quotas["early"] += 1
        elif spares["late"] > 0:
            quotas["late"] += 1
        else:
            break
        remaining -= 1

    # Select exact midpoint frames inside each region using Stage 1B exact DP
    region_defs = (
        ("early", early_avail, source_start, dense_start),
        ("dense", dense_avail, dense_start, dense_end),
        ("late", late_avail, dense_end, source_end),
    )
    selected_all: list[dict[str, Any]] = []
    for rname, avail, r_start, r_end in region_defs:
        q = quotas[rname]
        if q == 0:
            continue
        local_pts = [t for _, t in avail]
        res = select_midpoint_frames(local_pts, r_start, r_end, num_frames=q)
        if not res["ok"]:
            return {"ok": False, "reason": f"region_{rname}_failed:{res['reason']}"}
        for s in res["selected"]:
            orig_idx, orig_ts = avail[int(s["source_frame_index"])]
            selected_all.append({
                "region": rname,
                "source_frame_index": int(orig_idx),
                "pts_time_sec": round(float(orig_ts), 6),
                "target_time_sec": s["target_time_sec"],
                "sampling_error_sec": s["sampling_error_sec"],
            })

    # Enforce strict chronological ordering and distinctness
    selected_all.sort(key=lambda r: r["source_frame_index"])
    indices = [r["source_frame_index"] for r in selected_all]
    pts_vals = [r["pts_time_sec"] for r in selected_all]
    if len(selected_all) != total_target or len(set(indices)) != total_target:
        return {"ok": False, "reason": "ALLOCATION_INVARIANT_FAILED"}
    if any(indices[i] >= indices[i + 1] for i in range(total_target - 1)):
        return {"ok": False, "reason": "NON_MONOTONIC_INDICES"}
    for slot_1, r in enumerate(selected_all, 1):
        r["slot_1based"] = slot_1

    return {
        "ok": True,
        "selected": selected_all,
        "indices": indices,
        "pts": pts_vals,
        "quotas": quotas,
        "available_by_region": caps,
        "redistributed": quotas != {"early": target_early, "dense": target_dense, "late": target_late},
        "dense_start_sec": round(dense_start, 6),
        "dense_end_sec": round(dense_end, 6),
        "anchor_sec": round(anchor_sec, 6),
        "oracle_proxy_note": "Anchor originates from annotated phase midpoint (offline proxy; not deployed trigger).",
    }
