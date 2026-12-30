"""Direct raw caption JSON identifier audit & 18-vs-21 discrepancy inspection."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)


def audit_raw_caption_ids(
    *,
    raw_root: Path,
    scenario_assignments: dict[str, dict[str, str]],
    window_counts_by_sc: dict[str, int],
    native_phase_counts_by_sc: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Read raw overhead caption JSONs directly to audit exact ID values & types."""
    records: list[dict[str, Any]] = []
    coercion_checks: list[dict[str, Any]] = []

    for split in ("train", "val"):
        cap_root = raw_root / "annotations" / "caption" / split
        if not cap_root.is_dir():
            continue
        for p in sorted(cap_root.rglob("*_caption.json")):
            if "overhead_view" not in p.parts:
                continue
            rel = p.relative_to(cap_root).as_posix()
            parts = rel.split("/")
            # <parent>/<sc>/overhead_view/file or <sc>/overhead_view/file
            ov_idx = parts.index("overhead_view")
            canon_rel = "/".join(parts[:ov_idx])
            sc_key = f"{split}/{canon_rel}"
            scene_kind = "normal_trimmed" if "normal_trimmed" in parts[:ov_idx] else "staged"

            data = json.loads(p.read_text(encoding="utf-8-sig"))
            raw_id = data.get("id")
            raw_type = type(raw_id).__name__
            str_id = "" if raw_id is None else str(raw_id)
            norm_id = str_id.strip().lower()
            is_uuid = bool(UUID_RE.match(str_id))
            ov_videos = data.get("overhead_videos", [])
            assign = scenario_assignments.get(sc_key, {})
            research_split = assign.get("research_split", "UNKNOWN")

            records.append({
                "scenario_key": sc_key,
                "official_split": split,
                "research_split": research_split,
                "scene_kind": scene_kind,
                "annotation_rel_path": p.relative_to(raw_root).as_posix(),
                "raw_id_value": str_id,
                "raw_id_json_type": raw_type,
                "normalized_id": norm_id,
                "id_format": "uuid_str" if is_uuid else ("int_id" if raw_type == "int" else "other_str"),
                "has_whitespace_diff": str_id != str_id.strip(),
                "has_leading_zero": raw_type == "str" and str_id.isdigit() and str_id.startswith("0") and len(str_id) > 1,
                "overhead_videos": "|".join(str(x) for x in ov_videos),
                "native_phase_count": native_phase_counts_by_sc.get(sc_key, 0),
                "extracted_window_count": window_counts_by_sc.get(sc_key, 0),
            })

    # Detect collisions caused by coercion (str(int) == other type, case, whitespace)
    by_norm: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_exact: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_norm[r["normalized_id"]].append(r)
        by_exact[(r["raw_id_json_type"], r["raw_id_value"])].append(r)

    for norm_id, grp in sorted(by_norm.items()):
        types_seen = {g["raw_id_json_type"] for g in grp}
        raw_vals = {g["raw_id_value"] for g in grp}
        if len(types_seen) > 1 or len(raw_vals) > 1:
            coercion_checks.append({
                "normalized_id": norm_id,
                "types_seen": sorted(types_seen),
                "raw_values": sorted(raw_vals),
                "scenario_keys": [g["scenario_key"] for g in grp],
            })

    # Build shared_caption_ids rows (all IDs appearing in >1 official split OR >1 research split)
    shared_rows: list[dict[str, Any]] = []
    cross_official_ids = 0
    cross_research_ids = 0
    by_pair_counts: Counter[str] = Counter()

    for norm_id, grp in sorted(by_norm.items()):
        off_splits = sorted({g["official_split"] for g in grp})
        res_splits = sorted({g["research_split"] for g in grp})
        if len(off_splits) > 1:
            cross_official_ids += 1
        if len(res_splits) > 1:
            cross_research_ids += 1
            for i, s1 in enumerate(res_splits):
                for s2 in res_splits[i + 1 :]:
                    by_pair_counts[f"{s1}_vs_{s2}"] += 1
        if len(res_splits) > 1 or len(off_splits) > 1:
            for g in grp:
                # Extract session+camera prefix if normal_trimmed
                oid = g["scenario_key"].split("/")[-1]
                sess_cam = oid.split("_event_")[0] if "_event_" in oid else oid
                shared_rows.append({
                    "caption_id": g["raw_id_value"],
                    "raw_id_json_type": g["raw_id_json_type"],
                    "id_format": g["id_format"],
                    "official_split": g["official_split"],
                    "research_split": g["research_split"],
                    "scene_kind": g["scene_kind"],
                    "scenario_key": g["scenario_key"],
                    "session_camera_prefix": sess_cam,
                    "annotation_rel_path": g["annotation_rel_path"],
                    "overhead_videos": g["overhead_videos"],
                    "native_phase_count": g["native_phase_count"],
                    "extracted_window_count": g["extracted_window_count"],
                    "shared_across_official_splits": len(off_splits) > 1,
                    "all_research_splits_for_id": "|".join(res_splits),
                    "total_scenarios_sharing_id": len(grp),
                    "same_session_camera_prefix": len({x["scenario_key"].split("/")[-1].split("_event_")[0] for x in grp}) == 1,
                })

    summary = {
        "total_overhead_caption_files": len(records),
        "unique_caption_ids": len(by_norm),
        "id_type_counts": dict(sorted(Counter(f"{r['scene_kind']}:{r['raw_id_json_type']}" for r in records).items())),
        "id_format_counts": dict(sorted(Counter(f"{r['scene_kind']}:{r['id_format']}" for r in records).items())),
        "coercion_or_case_collisions": coercion_checks,
        "cross_official_train_val_shared_ids": cross_official_ids,
        "cross_research_split_shared_ids": cross_research_ids,
        "shared_ids_by_research_split_pair": dict(sorted(by_pair_counts.items())),
        "all_shared_ids_same_session_camera_prefix": all(r["same_session_camera_prefix"] for r in shared_rows) if shared_rows else True,
        "all_shared_ids_are_normal_trimmed": all(r["scene_kind"] == "normal_trimmed" for r in shared_rows) if shared_rows else True,
        "reporting_defect_18_vs_21": (
            "scripts/prepare_review_panel.py line 223 indexed only "
            "split_integrity['official_train_val_shared_recording_groups'][0]['count'] (=18, FIT vs LOCKED_VALIDATION) "
            "instead of summing across all 3 entries (18 FIT + 1 DEVELOPMENT + 2 CALIBRATION = 21)."
        ),
    }
    return records, shared_rows, summary
