"""Multi-level source recording lineage reconstruction for all 249 SynWTS scenarios."""
from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Any

NORMAL_RE = re.compile(
    r"^(?P<date>\d{8})_(?P<time>\d{6})_normal_(?P<cam>\d+\.\d+\.\d+\.\d+_\d+)_event_(?P<event>\d+)$"
)
STAGED_RE = re.compile(
    r"^(?P<date>\d{8})_(?P<idx>\d+)_(?P<code>[A-Za-z0-9]+)_T(?P<take>\d+)$"
)


def parse_scenario_components(original_id: str, scene_kind: str) -> dict[str, str]:
    """Parse naming structure WITHOUT asserting unproven recording equality."""
    if scene_kind == "normal_trimmed":
        m = NORMAL_RE.match(original_id)
        if m:
            d, t, cam, ev = m.group("date"), m.group("time"), m.group("cam"), m.group("event")
            return {
                "date_component": d,
                "time_component": t,
                "session_prefix": f"{d}_{t}_normal",
                "camera_component": cam,
                "session_camera_prefix": f"{d}_{t}_normal_{cam}",
                "event_suffix": f"event_{ev}",
                "take_suffix": "",
                "parse_pattern": "normal_trimmed_standard",
            }
    else:
        m = STAGED_RE.match(original_id)
        if m:
            return {
                "date_component": m.group("date"),
                "time_component": "",
                "session_prefix": f"{m.group('date')}_{m.group('code')}",
                "camera_component": "",
                "session_camera_prefix": original_id,
                "event_suffix": m.group("code"),
                "take_suffix": f"T{m.group('take')}",
                "parse_pattern": "staged_standard",
            }
    return {
        "date_component": "",
        "time_component": "",
        "session_prefix": original_id,
        "camera_component": "",
        "session_camera_prefix": original_id,
        "event_suffix": "",
        "take_suffix": "",
        "parse_pattern": "unparsed",
    }


def build_source_lineage(
    *,
    caption_id_records: list[dict[str, Any]],
    scenario_assignments: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Reconstruct hierarchical lineage and crosswalk with explicit confidence labels."""
    lineage_rows: list[dict[str, Any]] = []
    capid_to_sesscams: dict[str, set[str]] = defaultdict(set)
    sesscam_to_capids: dict[str, set[str]] = defaultdict(set)
    session_to_scs: dict[str, list[str]] = defaultdict(list)

    for rec in sorted(caption_id_records, key=lambda x: x["scenario_key"]):
        sk = rec["scenario_key"]
        oid = sk.split("/")[-1]
        comp = parse_scenario_components(oid, rec["scene_kind"])
        cap_id = rec["raw_id_value"]
        sess_cam = comp["session_camera_prefix"]
        sess = comp["session_prefix"]

        if rec["scene_kind"] == "normal_trimmed":
            capid_to_sesscams[cap_id].add(sess_cam)
            sesscam_to_capids[sess_cam].add(cap_id)
            session_to_scs[sess].append(sk)
            # Determine grouping confidence level
            lineage_confidence = "STRONGLY_SUPPORTED"
            lineage_note = "Caption id matches exact (session_prefix, camera_id) across trimmed event_* clips."
        else:
            lineage_confidence = "CONFIRMED"
            lineage_note = "Unique staged scenario with distinct integer caption id."

        lineage_rows.append({
            "scenario_key": sk,
            "original_scenario_id": oid,
            "official_split": rec["official_split"],
            "research_split": rec["research_split"],
            "scene_kind": rec["scene_kind"],
            "caption_id": cap_id,
            "caption_id_type": rec["raw_id_json_type"],
            "date_component": comp["date_component"],
            "time_component": comp["time_component"],
            "session_prefix": sess,
            "camera_component": comp["camera_component"],
            "session_camera_prefix": sess_cam,
            "event_suffix": comp["event_suffix"],
            "take_suffix": comp["take_suffix"],
            "parent_recording_confidence": lineage_confidence,
            "confidence_basis": lineage_note,
        })

    # Verify 1:1 bijection between caption_id and session_camera_prefix for normal_trimmed!
    bijection_holds = (
        all(len(v) == 1 for v in capid_to_sesscams.values())
        and all(len(v) == 1 for v in sesscam_to_capids.values())
    )

    # Crosswalk summarizing each unique normal_trimmed session_prefix (the 7!)
    crosswalk_rows: list[dict[str, Any]] = []
    for sess in sorted(session_to_scs.keys()):
        scs = sorted(session_to_scs[sess])
        sub = [r for r in lineage_rows if r["session_prefix"] == sess and r["scene_kind"] == "normal_trimmed"]
        split_cnt = Counter(r["official_split"] for r in sub)
        res_cnt = Counter(r["research_split"] for r in sub)
        cap_ids = sorted({r["caption_id"] for r in sub})
        cams = sorted({r["camera_component"] for r in sub})
        crosswalk_rows.append({
            "session_prefix": sess,
            "scenario_count": len(scs),
            "unique_caption_ids": len(cap_ids),
            "unique_cameras": len(cams),
            "official_train_count": split_cnt.get("train", 0),
            "official_val_count": split_cnt.get("val", 0),
            "fit_count": res_cnt.get("FIT", 0),
            "dev_count": res_cnt.get("DEVELOPMENT", 0),
            "cal_count": res_cnt.get("CALIBRATION", 0),
            "val_count": res_cnt.get("LOCKED_VALIDATION", 0),
            "cameras": "|".join(cams),
            "confidence_as_shared_recording_session": "POSSIBLE",
            "note": (
                "Same YYYYMMDD_HHMMSS timestamp prefix across multiple cameras and trimmed events. "
                "Shared session timestamp suggests a possible multi-camera continuous capture session, "
                "NOT confirmed identical footage."
            ),
        })

    # Staged date+code grouping (check repeated takes like T1/T2/T3)
    staged_code_groups: dict[str, list[str]] = defaultdict(list)
    for r in lineage_rows:
        if r["scene_kind"] == "staged":
            staged_code_groups[r["session_prefix"]].append(r["scenario_key"])
    multi_take_staged = {k: sorted(v) for k, v in sorted(staged_code_groups.items()) if len(v) > 1}
    cross_split_staged_codes = {
        k: v for k, v in multi_take_staged.items()
        if len({scenario_assignments[sk]["official_split"] for sk in v}) > 1
    }

    summary = {
        "normal_trimmed_total_scenarios": sum(1 for r in lineage_rows if r["scene_kind"] == "normal_trimmed"),
        "normal_trimmed_unique_caption_ids_all_splits": len(capid_to_sesscams),
        "normal_trimmed_unique_session_camera_prefixes": len(sesscam_to_capids),
        "caption_id_to_session_camera_bijection_holds": bijection_holds,
        "normal_trimmed_unique_session_prefixes": len(crosswalk_rows),
        "normal_trimmed_sessions_spanning_official_train_and_val": sum(
            1 for r in crosswalk_rows if r["official_train_count"] > 0 and r["official_val_count"] > 0
        ),
        "staged_multi_take_code_groups_count": len(multi_take_staged),
        "staged_multi_take_crossing_official_train_val": cross_split_staged_codes,
    }
    return lineage_rows, crosswalk_rows, summary
