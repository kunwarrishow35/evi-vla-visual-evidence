"""Structured annotation parsing and linking for SynWTS Source Index v1.

Supports both caption schema variants (overhead and vehicle_view), both VQA
schema variants (event_phase[].conversations and environment[]), and both
bounding-box trees (pedestrian and vehicle) without generating semantic labels.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .provenance import sha256_file_streaming, sha256_text
from .temporal_integrity import parse_float_strict

OPTION_KEY_RE = re.compile(r"^[a-z]$")

# Explicit bounding-box mapping status vocabulary
BBOX_PRESENT_NONEMPTY = "PRESENT_NONEMPTY"
BBOX_PRESENT_EMPTY = "PRESENT_EMPTY"
BBOX_MISSING = "MISSING"
BBOX_NOT_APPLICABLE = "NOT_APPLICABLE"
BBOX_AMBIGUOUS = "AMBIGUOUS"
BBOX_ORPHAN = "ORPHAN"
BBOX_VERIFIED_ALIAS = "VERIFIED_ALIAS"


def _load_json_with_sha(path: Path) -> tuple[Any | None, str, str | None]:
    if not path.is_file():
        return None, "", "file_not_found"
    sha = sha256_file_streaming(path)
    if path.stat().st_size == 0:
        return None, sha, "zero_byte_file"
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        return data, sha, None
    except (UnicodeDecodeError, json.JSONDecodeError, OSError) as exc:
        return None, sha, f"json_error:{exc}"


def parse_caption_detailed(path: Path) -> dict[str, Any]:
    """Parse overhead or vehicle_view caption JSON with full provenance."""
    data, sha, err = _load_json_with_sha(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "sha256": sha,
        "file_size_bytes": path.stat().st_size if path.is_file() else 0,
        "schema_variant": "",
        "native_scenario_ref": "",
        "native_video_refs": [],
        "ref_key_name": "",
        "phases": [],
        "repeated_phase_labels": [],
        "warnings": [],
    }
    if err is not None:
        return result
    if not isinstance(data, dict):
        result["ok"] = False
        result["error"] = f"unexpected_top_type:{type(data).__name__}"
        return result

    keys = sorted(data.keys())
    result["schema_variant"] = "dict:" + ",".join(keys)
    if "id" in data:
        result["native_scenario_ref"] = str(data["id"])

    if "overhead_videos" in data:
        result["ref_key_name"] = "overhead_videos"
        val = data["overhead_videos"]
        result["native_video_refs"] = [str(x) for x in val] if isinstance(val, list) else [str(val)]
    elif "vehicle_view" in data:
        result["ref_key_name"] = "vehicle_view"
        val = data["vehicle_view"]
        result["native_video_refs"] = [str(x) for x in val] if isinstance(val, list) else [str(val)]
    else:
        result["warnings"].append("no_video_ref_list_key")

    ep_list = data.get("event_phase")
    if not isinstance(ep_list, list):
        result["ok"] = False
        result["error"] = "missing_or_invalid_event_phase"
        return result

    lbl_counts: Counter[str] = Counter()
    for idx, ep in enumerate(ep_list):
        if not isinstance(ep, dict):
            result["warnings"].append(f"event_phase[{idx}]_not_dict")
            continue
        labels = ep.get("labels", [])
        lbl = ",".join(str(x) for x in labels) if isinstance(labels, list) and labels else ""
        if not lbl:
            result["warnings"].append(f"event_phase[{idx}]_missing_labels")
        lbl_counts[lbl] += 1

        st_raw = ep.get("start_time")
        et_raw = ep.get("end_time")
        st = parse_float_strict(st_raw)
        et = parse_float_strict(et_raw)
        if st is None or et is None:
            result["warnings"].append(f"phase_{lbl}_invalid_timestamp")
        elif st >= et:
            result["warnings"].append(f"phase_{lbl}_nonpositive_duration")

        ped_txt = str(ep.get("caption_pedestrian", ""))
        veh_txt = str(ep.get("caption_vehicle", ""))
        result["phases"].append({
            "phase_index": idx,
            "phase_label": lbl,
            "start_raw": "" if st_raw is None else str(st_raw),
            "end_raw": "" if et_raw is None else str(et_raw),
            "start_sec": st,
            "end_sec": et,
            "json_pointer": f"/event_phase/{idx}",
            "has_caption_pedestrian": bool(ped_txt.strip()),
            "has_caption_vehicle": bool(veh_txt.strip()),
            "caption_text_sha256": sha256_text(ped_txt + "\n---\n" + veh_txt)[:16],
        })

    repeated = sorted(k for k, v in lbl_counts.items() if v > 1)
    if repeated:
        result["repeated_phase_labels"] = repeated
        result["warnings"].append(f"repeated_phase_labels:{repeated}")
    return result


def parse_vqa_detailed(path: Path) -> dict[str, Any]:
    """Parse VQA JSON (both event_phase[].conversations and environment[])."""
    data, sha, err = _load_json_with_sha(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "sha256": sha,
        "file_size_bytes": path.stat().st_size if path.is_file() else 0,
        "schema_variant": "",
        "native_scenario_ref": "",
        "native_video_refs": [],
        "qa_items": [],
        "conversation_count": 0,
        "environment_count": 0,
        "phase_count": 0,
        "invalid_qa_count": 0,
        "warnings": [],
    }
    if err is not None:
        return result

    top_type = type(data).__name__
    entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
    if not entries:
        result["ok"] = False
        result["error"] = f"unexpected_vqa_root:{top_type}"
        return result

    schema_keys_set: set[str] = set()
    for e_idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            result["warnings"].append(f"entry[{e_idx}]_not_dict")
            continue
        schema_keys_set.add(",".join(sorted(entry.keys())))
        if "id" in entry and not result["native_scenario_ref"]:
            result["native_scenario_ref"] = str(entry["id"])

        for ref_key in ("overhead_videos", "vehicle_view"):
            if ref_key in entry:
                val = entry[ref_key]
                if isinstance(val, list):
                    result["native_video_refs"].extend(str(x) for x in val)
                elif isinstance(val, str):
                    result["native_video_refs"].append(val)

        if "event_phase" in entry:
            ep_list = entry["event_phase"]
            if not isinstance(ep_list, list):
                result["warnings"].append(f"entry[{e_idx}].event_phase_not_list")
            else:
                for p_idx, ep in enumerate(ep_list):
                    if not isinstance(ep, dict):
                        result["warnings"].append(f"entry[{e_idx}].event_phase[{p_idx}]_not_dict")
                        continue
                    result["phase_count"] += 1
                    labels = ep.get("labels", [])
                    phase_ref = ",".join(str(x) for x in labels) if isinstance(labels, list) else str(labels)
                    conv = ep.get("conversations", [])
                    if not isinstance(conv, list):
                        result["warnings"].append(f"phase_{phase_ref}_conversations_not_list")
                        continue
                    for q_idx, q_item in enumerate(conv):
                        result["conversation_count"] += 1
                        ptr = f"/{e_idx}/event_phase/{p_idx}/conversations/{q_idx}" if isinstance(data, list) else f"/event_phase/{p_idx}/conversations/{q_idx}"
                        parsed_q = _extract_qa_item(q_item, ptr, "event_phase_conversation", phase_ref, q_idx)
                        if not parsed_q["parse_ok"]:
                            result["invalid_qa_count"] += 1
                        result["qa_items"].append(parsed_q)

        if "environment" in entry:
            env_list = entry["environment"]
            if not isinstance(env_list, list):
                result["warnings"].append(f"entry[{e_idx}].environment_not_list")
            else:
                for q_idx, q_item in enumerate(env_list):
                    result["environment_count"] += 1
                    ptr = f"/{e_idx}/environment/{q_idx}" if isinstance(data, list) else f"/environment/{q_idx}"
                    parsed_q = _extract_qa_item(q_item, ptr, "environment", "", q_idx)
                    if not parsed_q["parse_ok"]:
                        result["invalid_qa_count"] += 1
                    result["qa_items"].append(parsed_q)

        unknown = sorted(set(entry.keys()) - {"id", "overhead_videos", "vehicle_view", "event_phase", "environment"})
        if unknown:
            result["warnings"].append(f"unexpected_vqa_keys:{unknown}")

    result["schema_variant"] = f"{top_type}:" + "|".join(sorted(schema_keys_set))
    return result


def _extract_qa_item(
    item: Any,
    json_pointer: str,
    qa_family: str,
    phase_ref: str,
    record_index: int,
) -> dict[str, Any]:
    if not isinstance(item, dict):
        return {
            "json_pointer": json_pointer,
            "record_index": record_index,
            "qa_family": qa_family,
            "phase_ref": phase_ref,
            "question": "",
            "options": {},
            "correct_key": "",
            "parse_ok": False,
            "parse_error": "qa_item_not_dict",
        }
    question = str(item.get("question", ""))
    options = {k: str(item[k]) for k in sorted(item.keys()) if OPTION_KEY_RE.match(k)}
    correct_raw = item.get("correct")
    correct_key = str(correct_raw).strip().lower() if correct_raw is not None else ""
    errs: list[str] = []
    if not question.strip():
        errs.append("missing_question")
    if not options:
        errs.append("missing_options")
    if not correct_key:
        errs.append("missing_correct_key")
    elif options and correct_key not in options:
        errs.append(f"correct_not_in_options:{correct_key}")
    return {
        "json_pointer": json_pointer,
        "record_index": record_index,
        "qa_family": qa_family,
        "phase_ref": phase_ref,
        "question": question,
        "options": options,
        "correct_key": correct_key,
        "parse_ok": len(errs) == 0,
        "parse_error": ";".join(errs),
    }


def parse_bbox_detailed(path: Path) -> dict[str, Any]:
    """Parse pedestrian or vehicle bounding-box JSON with content diagnostics."""
    data, sha, err = _load_json_with_sha(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "sha256": sha,
        "file_size_bytes": path.stat().st_size if path.is_file() else 0,
        "schema_variant": "",
        "bbox_count": 0,
        "is_empty": False,
        "auto_generated_count": 0,
        "zero_or_invalid_boxes": 0,
        "min_image_id": None,
        "max_image_id": None,
        "phase_counts": {},
        "sample_first_bbox": None,
        "warnings": [],
    }
    if err is not None:
        return result
    if not isinstance(data, dict) or not isinstance(data.get("annotations"), list):
        result["ok"] = False
        result["error"] = "missing_or_invalid_annotations_list"
        return result

    result["schema_variant"] = "dict:" + ",".join(sorted(data.keys()))
    anns = data["annotations"]
    result["bbox_count"] = len(anns)
    result["is_empty"] = len(anns) == 0
    if not anns:
        result["warnings"].append("empty_annotations_list")
        return result

    img_ids: list[int] = []
    phase_counts: Counter[str] = Counter()
    auto_cnt = 0
    bad_cnt = 0
    for idx, entry in enumerate(anns):
        if not isinstance(entry, dict):
            bad_cnt += 1
            continue
        if idx == 0:
            result["sample_first_bbox"] = entry.get("bbox")
        img_id = entry.get("image_id")
        if isinstance(img_id, int) and not isinstance(img_id, bool):
            img_ids.append(img_id)
        if entry.get("auto-generated") is True:
            auto_cnt += 1
        phase_counts[str(entry.get("phase_number", ""))] += 1
        bbox = entry.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
            or bbox[2] <= 0
            or bbox[3] <= 0
        ):
            bad_cnt += 1

    result["auto_generated_count"] = auto_cnt
    result["zero_or_invalid_boxes"] = bad_cnt
    if img_ids:
        result["min_image_id"] = min(img_ids)
        result["max_image_id"] = max(img_ids)
    result["phase_counts"] = dict(sorted(phase_counts.items()))
    if bad_cnt:
        result["warnings"].append(f"zero_or_invalid_bboxes:{bad_cnt}")
    return result
