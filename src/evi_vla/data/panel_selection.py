"""Deterministic DEVELOPMENT-only review panel, pilot20, diagnostic12, and matching tables."""
from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from typing import Any


def _window_stats_map(frame_rows: list[dict[str, str]]) -> dict[str, dict[str, Any]]:
    by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in frame_rows:
        by_case[fr["opaque_case_id"]].append(fr)
    out: dict[str, dict[str, Any]] = {}
    for cid, frs in by_case.items():
        frs_s = sorted(frs, key=lambda x: int(x["slot_1based"]))
        brs = [float(r["mean_brightness"]) for r in frs_s if r.get("mean_brightness", "") != ""]
        shs = [float(r["sharpness_lap_var"]) for r in frs_s if r.get("sharpness_lap_var", "") != ""]
        src_idxs = {int(r["source_frame_index"]) for r in frs_s}
        out[cid] = {
            "mean_brightness": round(statistics.mean(brs), 3) if brs else 0.0,
            "mean_sharpness": round(statistics.mean(shs), 3) if shs else 0.0,
            "source_frame_indices": src_idxs,
            "frames": frs_s,
        }
    return out


def _intervals_overlap(s1: float, e1: float, s2: float, e2: float) -> bool:
    return max(s1, s2) < min(e1, e2)


def _describe_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_kv: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_kv[f"{r['scene_kind']}:{r['view_type']}"].append(r)
    out: dict[str, Any] = {}
    for k in sorted(by_kv):
        grp = by_kv[k]
        durs = [float(r["duration_sec"]) for r in grp]
        brs = [float(r["mean_brightness"]) for r in grp]
        shs = [float(r["mean_sharpness"]) for r in grp]
        out[k] = {
            "count": len(grp),
            "duration_median_sec": round(statistics.median(durs), 3),
            "duration_mean_sec": round(statistics.mean(durs), 3),
            "brightness_mean": round(statistics.mean(brs), 2),
            "sharpness_median": round(statistics.median(shs), 2),
        }
    return out


def build_development_panels(
    *,
    dev_scenario_keys: set[str],
    extracted_windows: list[dict[str, str]],
    frame_rows: list[dict[str, str]],
    seed: int = 42,
) -> dict[str, Any]:
    """Build development_48, pilot_20, diagnostic_12, matched_candidates, and swap_candidates.

    Uses ONLY clean technical characteristics (view, phase coverage, duration,
    brightness, sharpness, non-overlapping intervals). Never reads captions,
    VQA answers, or semantic labels.
    """
    rng = random.Random(seed)
    fstats = _window_stats_map(frame_rows)

    dev_wins = [w for w in extracted_windows if w["scenario_key"] in dev_scenario_keys]
    enriched_all: list[dict[str, Any]] = []
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for w in sorted(dev_wins, key=lambda x: x["window_key"]):
        cid = w["opaque_case_id"]
        fs = fstats.get(cid, {"mean_brightness": 0.0, "mean_sharpness": 0.0, "source_frame_indices": set(), "frames": []})
        rec = {
            "opaque_case_id": cid,
            "window_key": w["window_key"],
            "scenario_key": w["scenario_key"],
            "video_key": w["video_key"],
            "split": w["split"],
            "scene_kind": w["scene_kind"],
            "view_type": w["view_type"],
            "camera_id": w["camera_id"],
            "native_phase_id": w["native_phase_id"],
            "native_start_sec": float(w["native_start_sec"]),
            "native_end_sec": float(w["native_end_sec"]),
            "duration_sec": float(w["original_duration_sec"]),
            "mean_brightness": fs["mean_brightness"],
            "mean_sharpness": fs["mean_sharpness"],
            "_src_idxs": fs["source_frame_indices"],
        }
        enriched_all.append(rec)
        by_sc[w["scenario_key"]].append(rec)

    # Pick exactly 2 distinct, non-overlapping intervals per dev scenario (max 2 per scenario).
    # Rotate view preference across scenarios so both overhead_view and vehicle_view get rich coverage,
    # and track staged phase coverage so all 5 native staged phases (0..4) are represented!
    selected_48: list[dict[str, Any]] = []
    dev_scs = sorted(dev_scenario_keys)
    staged_scs = [sk for sk in dev_scs if any(r["scene_kind"] == "staged" for r in by_sc[sk])]
    normal_scs = [sk for sk in dev_scs if sk not in staged_scs]

    # Deterministic alternating view preference per group
    view_pref: dict[str, str] = {}
    for i, sk in enumerate(staged_scs):
        view_pref[sk] = "vehicle_view" if i % 2 == 1 else "overhead_view"
    for i, sk in enumerate(normal_scs):
        view_pref[sk] = "vehicle_view" if i % 2 == 1 else "overhead_view"

    phase_coverage: Counter[str] = Counter()
    used_vid_frames: dict[str, set[int]] = defaultdict(set)

    # Pass 1: select first window per scenario prioritizing preferred view & underrepresented staged phases
    for sk in dev_scs:
        cands = list(by_sc[sk])
        pref = view_pref[sk]
        is_staged = cands[0]["scene_kind"] == "staged"
        if is_staged:
            # Prefer underrepresented phase first, then preferred view, then deterministic tiebreak
            cands.sort(key=lambda r: (
                phase_coverage[r["native_phase_id"]],
                0 if r["view_type"] == pref else 1,
                r["window_key"],
            ))
        else:
            cands.sort(key=lambda r: (0 if r["view_type"] == pref else 1, r["window_key"]))
        pick = cands[0]
        selected_48.append(pick)
        if is_staged:
            phase_coverage[pick["native_phase_id"]] += 1
        used_vid_frames[pick["video_key"]].update(pick["_src_idxs"])

    # Pass 2: select second distinct non-overlapping interval per scenario (1 camera per interval!)
    first_by_sc = {r["scenario_key"]: r for r in selected_48}
    for sk in dev_scs:
        first = first_by_sc[sk]
        cands = [
            r for r in by_sc[sk]
            if r["window_key"] != first["window_key"]
            and r["native_phase_id"] != first["native_phase_id"]
            and not _intervals_overlap(r["native_start_sec"], r["native_end_sec"], first["native_start_sec"], first["native_end_sec"])
            and not (r["video_key"] == first["video_key"] and (r["_src_idxs"] & first["_src_idxs"]))
        ]
        if not cands:
            # Fallback: allow different native phase even if slight boundary overlap (flag clearly)
            cands = [r for r in by_sc[sk] if r["window_key"] != first["window_key"] and r["native_phase_id"] != first["native_phase_id"]]
        if not cands:
            continue
        is_staged = first["scene_kind"] == "staged"
        alt_view = "overhead_view" if first["view_type"] == "vehicle_view" else "vehicle_view"
        if is_staged:
            cands.sort(key=lambda r: (
                phase_coverage[r["native_phase_id"]],
                0 if r["view_type"] == alt_view else 1,
                r["window_key"],
            ))
        else:
            cands.sort(key=lambda r: (0 if r["view_type"] == alt_view else 1, r["window_key"]))
        pick2 = cands[0]
        selected_48.append(pick2)
        if is_staged:
            phase_coverage[pick2["native_phase_id"]] += 1
        used_vid_frames[pick2["video_key"]].update(pick2["_src_idxs"])

    selected_48.sort(key=lambda x: x["opaque_case_id"])

    # Assign neutral panel order indices
    dev48_rows = []
    for idx, r in enumerate(selected_48, 1):
        dev48_rows.append({
            "panel_order": idx,
            "opaque_case_id": r["opaque_case_id"],
            "window_key": r["window_key"],
            "scenario_key": r["scenario_key"],
            "scene_kind": r["scene_kind"],
            "view_type": r["view_type"],
            "camera_id": r["camera_id"],
            "native_phase_id": r["native_phase_id"],
            "duration_sec": round(r["duration_sec"], 3),
            "mean_brightness": r["mean_brightness"],
            "mean_sharpness": r["mean_sharpness"],
            "native_start_sec": r["native_start_sec"],
            "native_end_sec": r["native_end_sec"],
        })

    # Pilot 20: 1 case from each of 20 distinct dev scenarios, balanced across kind & view (seed 42)
    pilot_targets = {
        ("staged", "overhead_view"): 6,
        ("staged", "vehicle_view"): 6,
        ("normal_trimmed", "overhead_view"): 4,
        ("normal_trimmed", "vehicle_view"): 4,
    }
    pilot_rows: list[dict[str, Any]] = []
    pilot_scs_used: set[str] = set()
    for (kind, view), quota in pilot_targets.items():
        pool = [r for r in selected_48 if r["scene_kind"] == kind and r["view_type"] == view and r["scenario_key"] not in pilot_scs_used]
        rng.shuffle(pool)
        # Prefer one per unique scenario
        for r in pool:
            if len([p for p in pilot_rows if p["scene_kind"] == kind and p["view_type"] == view]) >= quota:
                break
            if r["scenario_key"] in pilot_scs_used:
                continue
            pilot_scs_used.add(r["scenario_key"])
            pilot_rows.append(dict(r))
    # Fill any deficit from remaining distinct dev scenarios
    if len(pilot_rows) < 20:
        leftover = [r for r in selected_48 if r["scenario_key"] not in pilot_scs_used]
        rng.shuffle(leftover)
        for r in leftover:
            if len(pilot_rows) >= 20:
                break
            if r["scenario_key"] not in pilot_scs_used:
                pilot_scs_used.add(r["scenario_key"])
                pilot_rows.append(dict(r))
    pilot_rows.sort(key=lambda x: x["opaque_case_id"])
    pilot20_out = [
        {
            "pilot_order": i,
            "opaque_case_id": r["opaque_case_id"],
            "window_key": r["window_key"],
            "scenario_key": r["scenario_key"],
            "scene_kind": r["scene_kind"],
            "view_type": r["view_type"],
            "native_phase_id": r["native_phase_id"],
            "duration_sec": round(r["duration_sec"], 3),
        }
        for i, r in enumerate(pilot_rows, 1)
    ]

    # Diagnostic 12: subset of dev48 covering both views, both kinds, distinct scenarios
    diag_targets = {
        ("staged", "overhead_view"): 3,
        ("staged", "vehicle_view"): 3,
        ("normal_trimmed", "overhead_view"): 3,
        ("normal_trimmed", "vehicle_view"): 3,
    }
    diag_rows: list[dict[str, Any]] = []
    diag_scs_used: set[str] = set()
    for (kind, view), quota in diag_targets.items():
        pool = [r for r in selected_48 if r["scene_kind"] == kind and r["view_type"] == view and r["scenario_key"] not in diag_scs_used]
        rng.shuffle(pool)
        added = 0
        for r in pool:
            if added >= quota:
                break
            if r["scenario_key"] in diag_scs_used:
                continue
            diag_scs_used.add(r["scenario_key"])
            diag_rows.append(dict(r))
            added += 1
    diag_rows.sort(key=lambda x: x["opaque_case_id"])
    diag12_out = [
        {
            "diag_order": i,
            "opaque_case_id": r["opaque_case_id"],
            "window_key": r["window_key"],
            "scenario_key": r["scenario_key"],
            "scene_kind": r["scene_kind"],
            "view_type": r["view_type"],
            "native_phase_id": r["native_phase_id"],
            "duration_sec": round(r["duration_sec"], 3),
        }
        for i, r in enumerate(diag_rows, 1)
    ]

    # Matched candidate subset across staged vs normal_trimmed within the same view
    # Standardized Euclidean distance on (duration, brightness, sharpness)
    d_std = statistics.pstdev([r["duration_sec"] for r in selected_48]) or 1.0
    b_std = statistics.pstdev([r["mean_brightness"] for r in selected_48]) or 1.0
    s_std = statistics.pstdev([r["mean_sharpness"] for r in selected_48]) or 1.0

    def _dist(a: dict[str, Any], b: dict[str, Any]) -> float:
        return math.sqrt(
            ((a["duration_sec"] - b["duration_sec"]) / d_std) ** 2
            + ((a["mean_brightness"] - b["mean_brightness"]) / b_std) ** 2
            + ((a["mean_sharpness"] - b["mean_sharpness"]) / s_std) ** 2
        )

    matched_rows: list[dict[str, Any]] = []
    for view in ("overhead_view", "vehicle_view"):
        norm_pool = [r for r in selected_48 if r["view_type"] == view and r["scene_kind"] == "normal_trimmed"]
        stag_pool = [r for r in selected_48 if r["view_type"] == view and r["scene_kind"] == "staged"]
        used_stag: set[str] = set()
        pairs: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        for nr in norm_pool:
            for sr in stag_pool:
                pairs.append((_dist(nr, sr), nr, sr))
        pairs.sort(key=lambda x: (x[0], x[1]["opaque_case_id"], x[2]["opaque_case_id"]))
        used_norm: set[str] = set()
        for d_val, nr, sr in pairs:
            if nr["opaque_case_id"] in used_norm or sr["opaque_case_id"] in used_stag:
                continue
            used_norm.add(nr["opaque_case_id"])
            used_stag.add(sr["opaque_case_id"])
            matched_rows.append({
                "view_type": view,
                "normal_case_id": nr["opaque_case_id"],
                "staged_case_id": sr["opaque_case_id"],
                "standardized_distance": round(d_val, 4),
                "duration_diff_sec": round(sr["duration_sec"] - nr["duration_sec"], 3),
                "brightness_diff": round(sr["mean_brightness"] - nr["mean_brightness"], 2),
                "sharpness_diff": round(sr["mean_sharpness"] - nr["mean_sharpness"], 2),
                "within_distance_1p5": d_val <= 1.5,
            })

    # P2 swap candidates: for each dev48 case, nearest donor in SAME view & DIFFERENT scenario
    swap_rows: list[dict[str, Any]] = []
    for a in selected_48:
        cands = [
            b for b in selected_48
            if b["view_type"] == a["view_type"] and b["scenario_key"] != a["scenario_key"]
        ]
        cands.sort(key=lambda b: (abs(b["duration_sec"] - a["duration_sec"]), _dist(a, b), b["opaque_case_id"]))
        for rank, b in enumerate(cands[:3], 1):
            swap_rows.append({
                "target_case_id": a["opaque_case_id"],
                "donor_rank": rank,
                "donor_case_id": b["opaque_case_id"],
                "view_type": a["view_type"],
                "duration_diff_sec": round(b["duration_sec"] - a["duration_sec"], 3),
                "standardized_distance": round(_dist(a, b), 4),
                "note": "Technical candidate only; final opposite-stance swap pairing requires adjudicated labels.",
            })

    return {
        "development_48": dev48_rows,
        "pilot_20": pilot20_out,
        "diagnostic_12": diag12_out,
        "matched_candidates": matched_rows,
        "swap_candidates": swap_rows,
        "stats_before_selection": _describe_group(enriched_all),
        "stats_after_dev48": _describe_group(selected_48),
        "staged_phase_coverage_dev48": dict(sorted(phase_coverage.items())),
    }
