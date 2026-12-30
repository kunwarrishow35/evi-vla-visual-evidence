"""Verified logical annotation overrides leaving raw data and Stage 1A immutable."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .provenance import sha256_file_streaming


def apply_annotation_overrides(
    *,
    bbox_mapping_rows: list[dict[str, str]],
    annotation_rows: list[dict[str, str]],
    overrides_path: Path,
    raw_root: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Verify source SHA-256 & scenario identity and apply logical bbox overrides.

    Returns ``(effective_bbox_rows, correction_log)``. Never modifies raw files
    or Stage 1A manifests.
    """
    cfg = json.loads(overrides_path.read_text(encoding="utf-8"))
    version = str(cfg.get("override_version", "unknown"))
    ann_by_path = {a["rel_path"]: a for a in annotation_rows}

    overrides_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    log_entries: list[dict[str, Any]] = []

    for ov in cfg.get("overrides", []):
        rel_path = ov["original_rel_path"]
        exp_sha = ov["original_sha256"]
        exp_sc = ov["scenario_key"]
        fam = ov["annotation_family"]
        target_vk = ov["corrected_target_video_key"]
        cat = "pedestrian" if fam == "bbox_pedestrian" else "vehicle"

        raw_file = raw_root / rel_path
        disk_sha = sha256_file_streaming(raw_file) if raw_file.is_file() else ""
        ann_row = ann_by_path.get(rel_path)

        reasons_fail: list[str] = []
        if not raw_file.is_file():
            reasons_fail.append("source_file_missing")
        elif disk_sha != exp_sha:
            reasons_fail.append(f"sha256_mismatch(disk={disk_sha[:12]},expected={exp_sha[:12]})")
        if ann_row is None:
            reasons_fail.append("missing_in_stage1a_annotations")
        elif ann_row["scenario_key"] != exp_sc:
            reasons_fail.append(f"scenario_mismatch({ann_row['scenario_key']}!={exp_sc})")
        elif ann_row["sha256"] != exp_sha:
            reasons_fail.append("stage1a_sha256_mismatch")

        applied = len(reasons_fail) == 0
        if applied:
            overrides_by_key[(cat, target_vk)] = ov
            overrides_by_key[(cat, rel_path)] = ov
        log_entries.append({
            "override_id": ov["override_id"],
            "override_version": version,
            "original_rel_path": rel_path,
            "annotation_family": fam,
            "scenario_key": exp_sc,
            "corrected_target_video_key": target_vk,
            "expected_sha256": exp_sha,
            "verified_disk_sha256": disk_sha,
            "applied": applied,
            "applied_status": ov.get("status", "VISUALLY_SUPPORTED_ALIAS") if applied else "RETAINED_AMBIGUOUS",
            "failure_reasons": reasons_fail,
            "review_method": ov.get("review_method", ""),
            "human_signoff": ov.get("human_signoff", "not_recorded"),
            "overlay_evidence": ov.get("overlay_evidence", []),
            "reason": ov.get("reason", ""),
        })

    effective: list[dict[str, Any]] = []
    for row in bbox_mapping_rows:
        out = dict(row)
        out["override_applied"] = False
        out["override_id"] = ""
        out["override_version"] = ""
        out["human_signoff"] = ""
        out["effective_status"] = row["mapping_status"]

        cat = row["category"]
        vk = row.get("video_key", "")
        rel_bp = row.get("rel_bbox_path", "")
        ov = overrides_by_key.get((cat, vk)) or overrides_by_key.get((cat, rel_bp))
        if ov is not None:
            out["effective_status"] = ov.get("status", "VISUALLY_SUPPORTED_ALIAS")
            out["override_applied"] = True
            out["override_id"] = ov["override_id"]
            out["override_version"] = version
            out["human_signoff"] = ov.get("human_signoff", "not_recorded")
            if not out["rel_bbox_path"]:
                out["rel_bbox_path"] = ov["original_rel_path"]
            if not out["video_key"]:
                out["video_key"] = ov["corrected_target_video_key"]
            out["evidence"] = f"{row.get('evidence', '')} | override={ov['override_id']} ({out['effective_status']})"
        effective.append(out)

    log = {
        "override_version": version,
        "total_overrides_defined": len(log_entries),
        "applied_count": sum(1 for e in log_entries if e["applied"]),
        "rejected_count": sum(1 for e in log_entries if not e["applied"]),
        "entries": log_entries,
    }
    return effective, log
