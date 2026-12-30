"""Contract validator for fictional Stage 0 integration fixtures.

Validates JSONL records and their paired sidecar metadata without modifying
input files or converting proposed extensions such as ``unknown``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_RECORD_FIELDS = {
    "incident_id",
    "camera_id",
    "dataset",
    "t_start",
    "t_end",
    "incident_type",
    "observation",
    "stance",
    "objects",
    "confidence",
    "quality",
    "sensor_status",
    "model",
}

REQUIRED_SIDECAR_FIELDS = {
    "incident_id",
    "camera_id",
    "run_id",
    "claim",
    "source",
    "track_source",
    "evidence_frames_1based",
    "confidence_status",
    "quality_status",
    "eligible_for_fusion",
}

ALLOWED_STANCE_TYPES: dict[str, set[str]] = {
    "supports": {"collision", "near_miss", "pedestrian_vehicle_conflict"},
    "contradicts": {"no_incident"},
    "not_visible": {"unknown"},
}

EXPECTED_DEMO_PAIRS = {
    ("supports", "pedestrian_vehicle_conflict"),
    ("contradicts", "no_incident"),
    ("not_visible", "unknown"),
}


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8-sig")
    for idx, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        obj = json.loads(stripped)
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name} line {idx}: expected JSON object")
        rows.append(obj)
    return rows


def validate_demo_fixtures(records_path: Path, sidecar_path: Path) -> dict[str, Any]:
    """Validate fictional demo_records.jsonl and demo_sidecar.jsonl."""
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict[str, bool] = {}

    records_ok = False
    sidecars_ok = False
    records: list[dict[str, Any]] = []
    sidecars: list[dict[str, Any]] = []

    try:
        records = _read_jsonl(records_path)
        records_ok = True
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to parse records JSONL: {exc}")

    try:
        sidecars = _read_jsonl(sidecar_path)
        sidecars_ok = True
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        errors.append(f"Failed to parse sidecar JSONL: {exc}")

    checks["records_parse"] = records_ok and len(records) == 3
    checks["sidecars_parse"] = sidecars_ok and len(sidecars) == 3
    if records_ok and len(records) != 3:
        errors.append(f"Expected 3 fictional records, found {len(records)}")
    if sidecars_ok and len(sidecars) != 3:
        errors.append(f"Expected 3 fictional sidecar rows, found {len(sidecars)}")

    rec_keys: list[tuple[str, str]] = []
    side_keys: list[tuple[str, str]] = []
    observed_pairs: list[list[str]] = []
    unknown_type_present = False
    placeholders_ok = True
    required_rec_ok = True
    required_side_ok = True
    time_ok = True
    objects_ok = True
    types_ok = True
    stance_pair_ok = True
    ineligible_ok = True

    for idx, rec in enumerate(records, 1):
        missing = sorted(REQUIRED_RECORD_FIELDS - set(rec.keys()))
        if missing:
            required_rec_ok = False
            errors.append(f"Record {idx} missing required fields: {missing}")
            continue

        key = (str(rec["incident_id"]), str(rec["camera_id"]))
        rec_keys.append(key)

        t_start = rec["t_start"]
        t_end = rec["t_end"]
        if not (_is_real_number(t_start) and _is_real_number(t_end) and t_start < t_end):
            time_ok = False
            errors.append(f"Record {idx} ({key}): invalid time window {t_start}..{t_end}")

        objects = rec["objects"]
        if not isinstance(objects, list):
            objects_ok = False
            errors.append(f"Record {idx} ({key}): objects must be a list")
        else:
            for j, obj in enumerate(objects):
                if not isinstance(obj, dict):
                    objects_ok = False
                    errors.append(f"Record {idx} ({key}): objects[{j}] must be an object")

        if not _is_real_number(rec["confidence"]):
            types_ok = False
            errors.append(f"Record {idx} ({key}): confidence must be numeric")
        elif float(rec["confidence"]) != 0.0:
            placeholders_ok = False
            warnings.append(f"Record {idx} ({key}): confidence is non-zero ({rec['confidence']}); expected 0.0 placeholder")

        qual = rec["quality"]
        if not isinstance(qual, dict) or not all(_is_real_number(v) for v in qual.values()):
            types_ok = False
            errors.append(f"Record {idx} ({key}): quality must be a dict of numeric values")
        elif not {"blur", "occlusion"}.issubset(qual.keys()):
            types_ok = False
            errors.append(f"Record {idx} ({key}): quality missing blur/occlusion keys")
        elif any(float(v) != 0.0 for v in qual.values()):
            placeholders_ok = False
            warnings.append(f"Record {idx} ({key}): quality contains non-zero values; expected 0.0 placeholders")

        if rec["model"] != "fixture_only":
            placeholders_ok = False
            warnings.append(f"Record {idx} ({key}): model={rec['model']!r} (expected 'fixture_only')")

        stance = str(rec["stance"])
        inc_type = str(rec["incident_type"])
        observed_pairs.append([stance, inc_type])
        if inc_type == "unknown":
            unknown_type_present = True
        allowed = ALLOWED_STANCE_TYPES.get(stance)
        if not allowed or inc_type not in allowed:
            stance_pair_ok = False
            errors.append(f"Record {idx} ({key}): inconsistent pair ({stance!r}, {inc_type!r})")

    for idx, side in enumerate(sidecars, 1):
        missing = sorted(REQUIRED_SIDECAR_FIELDS - set(side.keys()))
        if missing:
            required_side_ok = False
            errors.append(f"Sidecar {idx} missing required fields: {missing}")
            continue

        key = (str(side["incident_id"]), str(side["camera_id"]))
        side_keys.append(key)

        if side["eligible_for_fusion"] is not False:
            ineligible_ok = False
            errors.append(f"Sidecar {idx} ({key}): eligible_for_fusion must be boolean false")

        ev_frames = side["evidence_frames_1based"]
        if not (isinstance(ev_frames, list) and ev_frames and all(isinstance(x, int) and not isinstance(x, bool) and x >= 1 for x in ev_frames)):
            types_ok = False
            errors.append(f"Sidecar {idx} ({key}): evidence_frames_1based must be a non-empty list of 1-based ints")

        if side["source"] != "fictional" or side["confidence_status"] != "unavailable" or side["quality_status"] != "unavailable":
            placeholders_ok = False
            warnings.append(f"Sidecar {idx} ({key}): expected fictional/unavailable placeholder metadata")

    rec_key_set = set(rec_keys)
    side_key_set = set(side_keys)
    no_dup_rec = len(rec_keys) == len(rec_key_set)
    no_dup_side = len(side_keys) == len(side_key_set)
    one_to_one = no_dup_rec and no_dup_side and rec_key_set == side_key_set and len(rec_keys) > 0
    if not no_dup_rec:
        errors.append("Duplicate (incident_id, camera_id) keys found in records")
    if not no_dup_side:
        errors.append("Duplicate (incident_id, camera_id) keys found in sidecar")
    if rec_key_set != side_key_set:
        errors.append(
            f"Record/sidecar key mismatch: only_in_records={sorted(rec_key_set - side_key_set)}, "
            f"only_in_sidecar={sorted(side_key_set - rec_key_set)}"
        )

    expected_pairs_match = {tuple(p) for p in observed_pairs} == EXPECTED_DEMO_PAIRS
    if not expected_pairs_match:
        errors.append(
            f"Observed stance/incident_type pairs {sorted(observed_pairs)} do not match "
            f"expected demo set {sorted(EXPECTED_DEMO_PAIRS)}"
        )

    if unknown_type_present:
        warnings.append(
            "incident_type='unknown' is present as a proposed downstream extension; "
            "it was NOT converted to 'no_incident'. Downstream fusion compatibility is UNVERIFIED."
        )

    checks.update({
        "required_record_fields_present": required_rec_ok,
        "required_sidecar_fields_present": required_side_ok,
        "no_duplicate_incident_camera_keys": no_dup_rec and no_dup_side,
        "one_to_one_record_sidecar_join": one_to_one,
        "start_precedes_end": time_ok,
        "objects_list_valid": objects_ok,
        "numeric_and_metadata_types_valid": types_ok,
        "stance_incident_type_consistent": stance_pair_ok,
        "expected_demo_combinations_present": expected_pairs_match,
        "all_sidecars_ineligible_for_fusion": ineligible_ok,
        "fictional_numeric_placeholders_verified": placeholders_ok,
        "unknown_preserved_without_conversion": unknown_type_present,
    })

    passed = all(checks.values()) and not errors
    return {
        "status": "PASS" if passed else "FAIL",
        "records_count": len(records),
        "sidecars_count": len(sidecars),
        "observed_pairs": observed_pairs,
        "checks": checks,
        "errors": errors,
        "warnings": warnings,
        "downstream_fusion_compatibility": "UNVERIFIED (downstream fusion codebase not tested in Stage 0)",
        "unknown_extension_note": "Proposed extension only; confirm enum/schema handling with fusion owner before rollout.",
    }
