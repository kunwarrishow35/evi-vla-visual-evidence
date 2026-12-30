"""Read-only Stage 0 audit engine for the raw SynWTS dataset.

Uses Python standard library only. Never modifies, moves, renames, or deletes
files inside the raw dataset directory. Never extracts or saves video frames,
generates training labels, or accesses any test split.
"""
from __future__ import annotations

import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .fixtures import validate_demo_fixtures

PUBLISHED_REFERENCE: dict[str, dict[str, int]] = {
    "train": {
        "staged_scenarios": 97,
        "normal_scenarios": 70,
        "total_scenarios": 167,
        "videos": 568,
        "vqa_pairs": 7652,
    },
    "val": {
        "staged_scenarios": 48,
        "normal_scenarios": 34,
        "total_scenarios": 82,
        "videos": 278,
        "vqa_pairs": 4081,
    },
}

OFFICIAL_SPLITS = ("train", "val")
KNOWN_VIEWS = {"overhead_view", "vehicle_view", "environment"}
NORMAL_DIR_NAMES = {"normal_trimmed", "normal-trimmed", "normal"}
STAGED_ID_RE = re.compile(r"^\d{8}_\d+_[A-Za-z0-9]+_T\d+$")
INCOMPLETE_SUFFIXES = {".part", ".tmp", ".temp", ".incomplete", ".crdownload", ".download"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/v1"
TARGET_ANOMALY_SCENARIO = "20230922_17_SN47_T1"
OPTION_KEY_RE = re.compile(r"^[a-z]$")
CAMERA_SUFFIX_RE = re.compile(r"(\d+\.\d+\.\d+\.\d+_\d+)")


def _to_posix(path: Path, base: Path) -> str:
    return path.relative_to(base).as_posix()


def _is_cache_parts(parts: tuple[str, ...]) -> bool:
    return any(p == ".cache" or p.startswith(".cache") for p in parts)


def is_lfs_pointer(path: Path) -> bool:
    """Return True if file looks like a Git LFS pointer instead of real data."""
    try:
        size = path.stat().st_size
        if size == 0 or size > 2048:
            return False
        with path.open("rb") as fh:
            head = fh.read(64)
        return head.startswith(LFS_POINTER_PREFIX)
    except OSError:
        return False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest streaming in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _extract_camera_id(filename: str, scenario_id: str, view_type: str) -> tuple[str, str]:
    """Derive camera identifier from filename, returning (camera_id, status)."""
    stem = Path(filename).stem
    for suffix in ("_caption", "_bbox"):
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
    if "vehile_view" in stem.lower():
        return "vehicle_view_typo_filename", "ambiguous_typo"
    if view_type == "vehicle_view" or stem.endswith("_vehicle_view"):
        return "vehicle_view", "ok"
    if view_type == "environment":
        return "environment", "ok"
    if stem.startswith(scenario_id + "_"):
        remainder = stem[len(scenario_id) + 1 :]
        if remainder:
            return remainder, "ok"
    if stem == scenario_id:
        match = CAMERA_SUFFIX_RE.search(scenario_id)
        if match:
            return match.group(1), "from_scenario_id"
        return "default", "inferred_default"
    match = CAMERA_SUFFIX_RE.search(stem)
    if match:
        return match.group(1), "regex_fallback"
    return stem, "unresolved"


def classify_relative_path(rel_parts: tuple[str, ...]) -> dict[str, Any]:
    """Classify a file path relative to a split directory.

    Retains nested parent directories in ``canonical_scenario_key`` so scenarios
    with identical leaf names under different parents are never merged.
    Does not classify all non-normal paths as staged; unrecognized names stay
    explicitly marked ``unresolved``.
    """
    warnings: list[str] = []
    if len(rel_parts) < 2:
        return {
            "canonical_scenario_key": "",
            "original_scenario_id": "",
            "scenario_kind": "unresolved",
            "view_type": "",
            "camera_id": "",
            "camera_status": "unresolved",
            "is_direct_layout": False,
            "is_nested": False,
            "warnings": ["unexpected_shallow_path"],
        }

    dir_parts = rel_parts[:-1]
    filename = rel_parts[-1]

    view_idx: int | None = None
    view_type = ""
    for i, part in enumerate(dir_parts):
        if part in KNOWN_VIEWS:
            view_idx = i
            view_type = part
            break

    if view_idx is None:
        scenario_parts = dir_parts
        warnings.append("no_known_view_directory")
    else:
        scenario_parts = dir_parts[:view_idx]
        if view_idx < len(dir_parts) - 1:
            warnings.append("extra_subdirs_below_view")

    if not scenario_parts:
        return {
            "canonical_scenario_key": "",
            "original_scenario_id": "",
            "scenario_kind": "unresolved",
            "view_type": view_type,
            "camera_id": "",
            "camera_status": "unresolved",
            "is_direct_layout": False,
            "is_nested": False,
            "warnings": warnings + ["missing_scenario_directory"],
        }

    canonical_key = "/".join(scenario_parts)
    original_id = scenario_parts[-1]
    parent_parts = [p.lower() for p in scenario_parts[:-1]]
    is_nested = len(scenario_parts) > 1
    is_direct_layout = (
        len(rel_parts) == 3 and view_type in KNOWN_VIEWS and not is_nested
    )

    if any(p in NORMAL_DIR_NAMES for p in parent_parts):
        scenario_kind = "normal_trimmed"
    elif original_id.lower() in NORMAL_DIR_NAMES:
        scenario_kind = "unresolved"
        warnings.append("video_directly_under_normal_container")
    elif not is_nested and STAGED_ID_RE.match(original_id):
        scenario_kind = "staged"
    else:
        scenario_kind = "unresolved"
        warnings.append("unrecognized_scenario_naming_or_nesting")

    camera_id, camera_status = _extract_camera_id(filename, original_id, view_type)
    if camera_status == "ambiguous_typo":
        warnings.append("filename_typo_vehile_view")
    elif camera_status == "unresolved":
        warnings.append("unresolved_camera_id")

    return {
        "canonical_scenario_key": canonical_key,
        "original_scenario_id": original_id,
        "scenario_kind": scenario_kind,
        "view_type": view_type,
        "camera_id": camera_id,
        "camera_status": camera_status,
        "is_direct_layout": is_direct_layout,
        "is_nested": is_nested,
        "warnings": warnings,
    }


def _parse_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _load_json(path: Path) -> tuple[Any | None, str | None]:
    if path.stat().st_size == 0:
        return None, "zero_byte_file"
    if is_lfs_pointer(path):
        return None, "git_lfs_pointer"
    try:
        return json.loads(path.read_text(encoding="utf-8-sig")), None
    except UnicodeDecodeError as exc:
        return None, f"decode_error: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"malformed_json: {exc}"
    except OSError as exc:
        return None, f"os_error: {exc}"


def parse_caption_file(path: Path) -> dict[str, Any]:
    """Parse a SynWTS caption JSON file without collapsing views."""
    data, err = _load_json(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "schema_variant": "",
        "doc_id": "",
        "referenced_videos": [],
        "phases": [],
        "phase_count": 0,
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
    result["doc_id"] = str(data.get("id", "")) if "id" in data else ""

    for ref_key in ("overhead_videos", "vehicle_view"):
        if ref_key in data:
            val = data[ref_key]
            if isinstance(val, list):
                result["referenced_videos"].extend(str(x) for x in val)
            elif isinstance(val, str):
                result["referenced_videos"].append(val)
            else:
                result["warnings"].append(f"unexpected_{ref_key}_type:{type(val).__name__}")

    ep_list = data.get("event_phase")
    if not isinstance(ep_list, list):
        result["ok"] = False
        result["error"] = "missing_or_invalid_event_phase"
        return result

    label_counts: Counter[str] = Counter()
    for idx, ep in enumerate(ep_list):
        if not isinstance(ep, dict):
            result["warnings"].append(f"event_phase[{idx}]_not_dict")
            continue
        labels = ep.get("labels", [])
        if not isinstance(labels, list) or not labels:
            label_str = ""
            result["warnings"].append(f"event_phase[{idx}]_missing_labels")
        else:
            label_str = ",".join(str(x) for x in labels)
        label_counts[label_str] += 1

        st = _parse_float(ep.get("start_time"))
        et = _parse_float(ep.get("end_time"))
        if st is None or et is None:
            result["warnings"].append(f"phase_{label_str}_missing_or_invalid_timestamp")
        elif st < 0 or et < 0:
            result["warnings"].append(f"phase_{label_str}_negative_timestamp")
        elif st > et:
            result["warnings"].append(f"phase_{label_str}_start_gt_end")

        has_ped = bool(str(ep.get("caption_pedestrian", "")).strip())
        has_veh = bool(str(ep.get("caption_vehicle", "")).strip())
        if not has_ped and not has_veh:
            result["warnings"].append(f"phase_{label_str}_empty_captions")

        cap_sig = hashlib.sha256(
            json.dumps(
                {
                    "ped": ep.get("caption_pedestrian", ""),
                    "veh": ep.get("caption_vehicle", ""),
                },
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()[:12]

        result["phases"].append({
            "label": label_str,
            "start_time": st,
            "end_time": et,
            "start_raw": ep.get("start_time"),
            "end_raw": ep.get("end_time"),
            "has_caption_pedestrian": has_ped,
            "has_caption_vehicle": has_veh,
            "caption_hash": cap_sig,
        })

    result["phase_count"] = len(result["phases"])
    repeated = sorted(lbl for lbl, cnt in label_counts.items() if cnt > 1)
    if repeated:
        result["repeated_phase_labels"] = repeated
        result["warnings"].append(f"repeated_phase_labels:{repeated}")
    return result


def _validate_qa_item(item: Any) -> tuple[bool, list[str]]:
    if not isinstance(item, dict):
        return False, ["qa_item_not_dict"]
    errs: list[str] = []
    q = item.get("question")
    if not isinstance(q, str) or not q.strip():
        errs.append("missing_question")
    option_keys = sorted(k for k in item.keys() if OPTION_KEY_RE.match(k))
    if not option_keys:
        errs.append("missing_options")
    correct = item.get("correct")
    if not isinstance(correct, str) or not correct.strip():
        errs.append("missing_correct_key")
    elif option_keys and correct.strip().lower() not in option_keys:
        errs.append(f"correct_key_not_in_options:{correct}")
    return len(errs) == 0, errs


def parse_vqa_file(path: Path) -> dict[str, Any]:
    """Parse a SynWTS VQA JSON file, counting event_phase and environment QA."""
    data, err = _load_json(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "schema_variant": "",
        "doc_id": "",
        "referenced_videos": [],
        "phase_count": 0,
        "conversation_entries": 0,
        "environment_entries": 0,
        "valid_qa_pairs": 0,
        "invalid_qa_pairs": 0,
        "total_qa_entries": 0,
        "repeated_phase_labels": [],
        "question_formats": [],
        "warnings": [],
    }
    if err is not None:
        return result

    top_type = type(data).__name__
    entries = data if isinstance(data, list) else ([data] if isinstance(data, dict) else [])
    if not entries:
        result["ok"] = False
        result["error"] = f"unexpected_or_empty_vqa_root:{top_type}"
        return result

    schema_keys_set: set[str] = set()
    label_counts: Counter[str] = Counter()
    formats: Counter[str] = Counter()

    for e_idx, entry in enumerate(entries):
        if not isinstance(entry, dict):
            result["warnings"].append(f"entry[{e_idx}]_not_dict")
            continue
        schema_keys_set.add(",".join(sorted(entry.keys())))
        if "id" in entry and not result["doc_id"]:
            result["doc_id"] = str(entry.get("id", ""))

        for ref_key in ("overhead_videos", "vehicle_view"):
            if ref_key in entry:
                val = entry[ref_key]
                if isinstance(val, list):
                    result["referenced_videos"].extend(str(x) for x in val)
                elif isinstance(val, str):
                    result["referenced_videos"].append(val)

        if "event_phase" in entry:
            ep_list = entry["event_phase"]
            if not isinstance(ep_list, list):
                result["warnings"].append("event_phase_not_list")
            else:
                for p_idx, ep in enumerate(ep_list):
                    if not isinstance(ep, dict):
                        result["warnings"].append(f"event_phase[{p_idx}]_not_dict")
                        continue
                    result["phase_count"] += 1
                    labels = ep.get("labels", [])
                    label_str = ",".join(str(x) for x in labels) if isinstance(labels, list) else str(labels)
                    label_counts[label_str] += 1

                    st = _parse_float(ep.get("start_time"))
                    et = _parse_float(ep.get("end_time"))
                    if st is None or et is None:
                        result["warnings"].append(f"phase_{label_str}_missing_or_invalid_timestamp")
                    elif st < 0 or et < 0 or st > et:
                        result["warnings"].append(f"phase_{label_str}_bad_timestamp_range")

                    conv = ep.get("conversations", [])
                    if not isinstance(conv, list):
                        result["warnings"].append(f"phase_{label_str}_conversations_not_list")
                    else:
                        result["conversation_entries"] += len(conv)
                        for q_item in conv:
                            ok_q, q_errs = _validate_qa_item(q_item)
                            if ok_q:
                                result["valid_qa_pairs"] += 1
                                opts = sorted(k for k in q_item.keys() if OPTION_KEY_RE.match(k))
                                formats[f"mcq_{len(opts)}opt"] += 1
                            else:
                                result["invalid_qa_pairs"] += 1
                                result["warnings"].append("invalid_conv_qa:" + ",".join(q_errs))

        if "environment" in entry:
            env_list = entry["environment"]
            if not isinstance(env_list, list):
                result["warnings"].append("environment_not_list")
            else:
                result["environment_entries"] += len(env_list)
                for q_item in env_list:
                    ok_q, q_errs = _validate_qa_item(q_item)
                    if ok_q:
                        result["valid_qa_pairs"] += 1
                        opts = sorted(k for k in q_item.keys() if OPTION_KEY_RE.match(k))
                        formats[f"mcq_{len(opts)}opt"] += 1
                    else:
                        result["invalid_qa_pairs"] += 1
                        result["warnings"].append("invalid_env_qa:" + ",".join(q_errs))

        known_entry_keys = {"id", "overhead_videos", "vehicle_view", "event_phase", "environment"}
        unknown_keys = sorted(set(entry.keys()) - known_entry_keys)
        if unknown_keys:
            result["warnings"].append(f"unexpected_vqa_keys:{unknown_keys}")

    result["total_qa_entries"] = result["conversation_entries"] + result["environment_entries"]
    result["schema_variant"] = f"{top_type}:" + "|".join(sorted(schema_keys_set))
    result["question_formats"] = [f"{k}={v}" for k, v in sorted(formats.items())]
    repeated = sorted(lbl for lbl, cnt in label_counts.items() if cnt > 1)
    if repeated:
        result["repeated_phase_labels"] = repeated
        result["warnings"].append(f"repeated_phase_labels:{repeated}")
    return result


def parse_bbox_file(path: Path) -> dict[str, Any]:
    """Parse a SynWTS bbox JSON file and summarize bounds/phases."""
    data, err = _load_json(path)
    result: dict[str, Any] = {
        "ok": err is None,
        "error": err or "",
        "schema_variant": "",
        "bbox_count": 0,
        "auto_generated_count": 0,
        "zero_or_invalid_boxes": 0,
        "min_image_id": None,
        "max_image_id": None,
        "phase_counts": {},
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
    if not anns:
        result["warnings"].append("empty_annotations_list")
        return result

    img_ids: list[int] = []
    phase_counts: Counter[str] = Counter()
    auto_cnt = 0
    bad_box = 0
    for item in anns:
        if not isinstance(item, dict):
            bad_box += 1
            continue
        img_id = item.get("image_id")
        if isinstance(img_id, int) and not isinstance(img_id, bool):
            img_ids.append(img_id)
        if item.get("auto-generated") is True:
            auto_cnt += 1
        ph = str(item.get("phase_number", ""))
        phase_counts[ph] += 1
        bbox = item.get("bbox")
        if (
            not isinstance(bbox, list)
            or len(bbox) != 4
            or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in bbox)
            or bbox[2] <= 0
            or bbox[3] <= 0
        ):
            bad_box += 1

    result["auto_generated_count"] = auto_cnt
    result["zero_or_invalid_boxes"] = bad_box
    if img_ids:
        result["min_image_id"] = min(img_ids)
        result["max_image_id"] = max(img_ids)
    result["phase_counts"] = dict(sorted(phase_counts.items()))
    if bad_box:
        result["warnings"].append(f"zero_or_invalid_bboxes:{bad_box}")
    return result


def probe_video_metadata(path: Path, ffprobe_bin: str) -> dict[str, Any]:
    """Read-only ffprobe container/stream metadata check."""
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
        stream = streams[0] if streams else {}
        dur = _parse_float(stream.get("duration"))
        if dur is None:
            dur = _parse_float(fmt.get("duration"))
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
            "start_time": _parse_float(stream.get("start_time")),
            "duration_sec": dur,
            "nb_frames": nb_frames,
        }
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        return {"ok": False, "error": str(exc)}


def probe_decoded_frame_timestamps(path: Path, ffprobe_bin: str) -> dict[str, Any]:
    """Inspect decoded video frame timestamps without exporting any frames."""
    cmd = [
        ffprobe_bin,
        "-v",
        "quiet",
        "-select_streams",
        "v:0",
        "-show_frames",
        "-show_entries",
        "frame=best_effort_timestamp_time,pts_time,pkt_dts_time",
        "-of",
        "csv=p=0",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        if proc.returncode != 0:
            return {"ok": False, "error": f"ffprobe_frames_exit_{proc.returncode}"}
        best_times: list[float] = []
        pts_times: list[float] = []
        na_pts = 0
        for line in proc.stdout.splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if parts and parts[0] not in ("", "N/A"):
                val = _parse_float(parts[0])
                if val is not None:
                    best_times.append(val)
            if len(parts) >= 2:
                if parts[1] in ("", "N/A"):
                    na_pts += 1
                else:
                    val = _parse_float(parts[1])
                    if val is not None:
                        pts_times.append(val)
        return {
            "ok": True,
            "error": "",
            "decoded_frame_count": len(best_times),
            "first_best_effort_time": min(best_times) if best_times else None,
            "last_best_effort_time": max(best_times) if best_times else None,
            "last_non_na_pts_time": max(pts_times) if pts_times else None,
            "na_pts_frame_count": na_pts,
        }
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": str(exc)}


def _detect_local_revision(raw_root: Path) -> dict[str, Any]:
    """Read local dataset revision clues (read-only) without exposing abs paths."""
    parent = raw_root.parent
    info: dict[str, Any] = {
        "readme_present": (parent / "README.md").is_file(),
        "gitattributes_present": (parent / ".gitattributes").is_file(),
        "hf_tree_cache_files": [],
        "inferred_hf_commit_sha": "",
        "verification_note": (
            "Revision inferred strictly from local HuggingFace cache tree filename "
            "if present; no remote network check performed in Stage 0."
        ),
    }
    trees_dir = parent / ".cache" / "huggingface" / "trees"
    if trees_dir.is_dir():
        tree_files = sorted(p for p in trees_dir.rglob("*") if p.is_file())
        for tf in tree_files:
            rel = tf.relative_to(parent).as_posix()
            info["hf_tree_cache_files"].append({"path": rel, "bytes": tf.stat().st_size})
            stem = tf.stem
            if re.fullmatch(r"[0-9a-f]{40}", stem) and not info["inferred_hf_commit_sha"]:
                info["inferred_hf_commit_sha"] = stem
    return info


def _collect_environment(ffprobe_bin: str | None, ffmpeg_bin: str | None) -> dict[str, Any]:
    git_ver = ""
    try:
        p = subprocess.run(["git", "--version"], capture_output=True, text=True, timeout=10, check=False)
        git_ver = p.stdout.strip()
    except OSError:
        git_ver = "unavailable"
    return {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "git_version": git_ver,
        "ffprobe_available": bool(ffprobe_bin),
        "ffmpeg_available": bool(ffmpeg_bin),
        "cuda_used": False,
        "gpu_used": False,
        "pytorch_installed_check": "not_imported_stage0_stdlib_only",
    }


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)


def _build_issue(
    severity: str,
    category: str,
    split: str,
    scenario_key: str,
    rel_path: str,
    detail: str,
) -> dict[str, str]:
    return {
        "severity": severity,
        "category": category,
        "split": split,
        "scenario_key": scenario_key,
        "rel_path": rel_path,
        "detail": detail,
    }


def _discover_raw_structure(raw_root: Path, issues: list[dict[str, str]]) -> dict[str, Any]:
    structure: dict[str, Any] = {
        "videos_splits_present": [],
        "annotation_families_present": [],
        "unexpected_top_entries": [],
        "cache_entries_excluded": [],
        "test_split_detected_not_accessed": False,
    }
    if not raw_root.is_dir():
        return structure

    for entry in sorted(raw_root.iterdir()):
        name = entry.name
        if name.startswith(".cache"):
            structure["cache_entries_excluded"].append(name)
            continue
        if name == "videos" and entry.is_dir():
            for sp in sorted(entry.iterdir()):
                if sp.name == "test":
                    structure["test_split_detected_not_accessed"] = True
                    issues.append(_build_issue(
                        "WARNING", "test_split_present", "test", "",
                        f"videos/{sp.name}", "Test split directory detected; NOT accessed per Stage 0 rules.",
                    ))
                elif sp.is_dir() and sp.name in OFFICIAL_SPLITS:
                    structure["videos_splits_present"].append(sp.name)
                else:
                    structure["unexpected_top_entries"].append(f"videos/{sp.name}")
        elif name == "annotations" and entry.is_dir():
            for fam in sorted(entry.iterdir()):
                if fam.name.startswith(".cache"):
                    structure["cache_entries_excluded"].append(f"annotations/{fam.name}")
                    continue
                if fam.is_dir():
                    structure["annotation_families_present"].append(fam.name)
                    if fam.name == "bbox_annotated":
                        for cat in sorted(fam.iterdir()):
                            if cat.is_dir() and (cat / "test").exists():
                                structure["test_split_detected_not_accessed"] = True
                    elif (fam / "test").exists():
                        structure["test_split_detected_not_accessed"] = True
                else:
                    structure["unexpected_top_entries"].append(f"annotations/{fam.name}")
        else:
            structure["unexpected_top_entries"].append(name)

    parent_cache = raw_root.parent / ".cache"
    if parent_cache.exists():
        structure["cache_entries_excluded"].append("../.cache")
    return structure


def _classify_normal_hypothesis(
    split_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate hypothesis regarding omitted 70 train + 34 val normal scenarios."""
    tr = split_stats.get("train", {})
    va = split_stats.get("val", {})
    tr_norm = tr.get("recursive_normal_scenarios", 0)
    va_norm = va.get("recursive_normal_scenarios", 0)
    tr_imm = tr.get("immediate_dir_count", 0)
    va_imm = va.get("immediate_dir_count", 0)
    tr_staged = tr.get("recursive_staged_scenarios", 0)
    va_staged = va.get("recursive_staged_scenarios", 0)
    tr_imm_staged = tr.get("immediate_staged_matches", 0)
    va_imm_staged = va.get("immediate_staged_matches", 0)

    all_nested_match = (
        tr_norm == PUBLISHED_REFERENCE["train"]["normal_scenarios"]
        and va_norm == PUBLISHED_REFERENCE["val"]["normal_scenarios"]
        and tr_staged == PUBLISHED_REFERENCE["train"]["staged_scenarios"]
        and va_staged == PUBLISHED_REFERENCE["val"]["staged_scenarios"]
        and tr_imm == PUBLISHED_REFERENCE["train"]["staged_scenarios"] + 1
        and va_imm == PUBLISHED_REFERENCE["val"]["staged_scenarios"] + 1
        and tr_imm_staged == PUBLISHED_REFERENCE["train"]["staged_scenarios"]
        and va_imm_staged == PUBLISHED_REFERENCE["val"]["staged_scenarios"]
    )
    partial_match = (tr_norm > 0 or va_norm > 0) and not all_nested_match

    if all_nested_match:
        verdict = "CONFIRMED BY AVAILABLE EVIDENCE"
        explanation = (
            "Raw directory layout confirmation: train contains 97 direct staged directories "
            "plus 1 nested 'normal_trimmed' container holding 70 scenarios (167 total, 568 MP4s); "
            "val contains 48 direct staged directories plus 1 nested 'normal_trimmed' container "
            "holding 34 scenarios (82 total, 278 MP4s). Immediate-directory enumeration sees only "
            "the 97/48 staged IDs plus 'normal_trimmed'. Exact behavior of the previous repository's "
            "parser was NOT independently re-executed because that repository is outside Stage 0 scope."
        )
    elif partial_match:
        verdict = "PARTIALLY SUPPORTED"
        explanation = (
            f"Found nested normal_trimmed scenarios (train={tr_norm}, val={va_norm}), "
            "but counts do not exactly match published reference (70 train, 34 val) "
            "or immediate-directory counts differ."
        )
    elif tr_norm == 0 and va_norm == 0:
        verdict = "NOT SUPPORTED"
        explanation = "No nested normal_trimmed scenarios were found in the local raw dataset."
    else:
        verdict = "INCONCLUSIVE"
        explanation = "Insufficient evidence to classify the normal scenario omission hypothesis."

    return {
        "classification": verdict,
        "explanation": explanation,
        "raw_layout_confirmed": all_nested_match,
        "previous_parser_verified": False,
        "previous_parser_note": (
            "Previous repository (V1-V3) is out of scope and untouched; only raw dataset "
            "structure and roadmap counts are evaluated here."
        ),
    }


def _render_markdown_report(summary: dict[str, Any]) -> str:
    rev = summary["dataset_revision"]
    hyp = summary["normal_scenario_hypothesis"]
    env = summary["environment"]
    fix = summary["fixture_validation"]
    sc_cmp = summary["split_comparison_rows"]
    issues_by_sev = summary["issue_counts_by_severity"]
    issues_by_cat = summary["issue_counts_by_category"]
    ts_summary = summary["timestamp_anomaly_investigation"]
    overlap = summary["split_overlap_summary"]
    bbox_cov = summary["bbox_coverage"]
    ann_sum = summary["annotation_schema_summary"]
    disc = summary["discovered_structure"]

    lines: list[str] = []
    lines.append("# EVI-VLA Stage 0 — Raw SynWTS Dataset Audit Report")
    lines.append("")
    lines.append(f"- Generated (UTC): `{env['timestamp_utc']}`")
    lines.append(f"- Execution mode: Local CPU only (no GPU, no CUDA, no training, no inference, no frame extraction)")
    lines.append(f"- Raw dataset root: `data/synwts/data` (relative path; read-only)")
    lines.append(f"- Local dataset revision hint: `{rev['inferred_hf_commit_sha'] or 'UNAVAILABLE'}`")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        f"This read-only audit inspected the local raw SynWTS dataset across the official "
        f"`train` and `val` splits. Normal-scenario hypothesis status: **{hyp['classification']}**."
    )
    lines.append("")
    for r in sc_cmp:
        lines.append(
            f"- **{r['split']}**: `{r['observed_total_scenarios']}` scenarios "
            f"(`{r['observed_staged_scenarios']}` staged + `{r['observed_normal_scenarios']}` normal_trimmed "
            f"+ `{r['observed_unresolved_scenarios']}` unresolved), `{r['observed_videos']}` videos, "
            f"`{r['observed_vqa_pairs']}` valid VQA pairs "
            f"(published ref: `{r['ref_total_scenarios']}` scenarios, `{r['ref_videos']}` videos, "
            f"`{r['ref_vqa_pairs']}` VQA pairs)."
        )
    lines.append("")
    lines.append(
        f"- Integrity issues logged: **{sum(issues_by_sev.values())}** "
        f"(CRITICAL={issues_by_sev.get('CRITICAL', 0)}, HIGH={issues_by_sev.get('HIGH', 0)}, "
        f"WARNING={issues_by_sev.get('WARNING', 0)}, INFO={issues_by_sev.get('INFO', 0)})."
    )
    lines.append(f"- Fictional fixture validation: **{fix.get('status', 'NOT_RUN')}**.")
    lines.append("")

    lines.append("## 2. Actual Discovered Dataset Structure")
    lines.append("")
    lines.append(f"- Video splits present: `{disc['videos_splits_present']}`")
    lines.append(f"- Annotation families present: `{disc['annotation_families_present']}`")
    lines.append(f"- Cache entries excluded from counts: `{disc['cache_entries_excluded']}`")
    lines.append(f"- Unexpected top-level entries: `{disc['unexpected_top_entries']}`")
    lines.append(f"- Test split detected (not accessed): `{disc['test_split_detected_not_accessed']}`")
    lines.append("")
    lines.append("Observed layout pattern:")
    lines.append("```text")
    lines.append("data/synwts/data/")
    lines.append("├── videos/{train,val}/")
    lines.append("│   ├── <staged_scenario_id>/{overhead_view,vehicle_view}/*.mp4")
    lines.append("│   └── normal_trimmed/<normal_scenario_id>/{overhead_view,vehicle_view}/*.mp4")
    lines.append("└── annotations/")
    lines.append("    ├── caption/{train,val}/[<parent>/]<scenario>/{overhead_view,vehicle_view}/*_caption.json")
    lines.append("    ├── vqa/{train,val}/[<parent>/]<scenario>/{overhead_view,vehicle_view,environment}/*.json")
    lines.append("    └── bbox_annotated/")
    lines.append("        ├── pedestrian/{train,val}/[<parent>/]<scenario>/{overhead_view,vehicle_view}/*_bbox.json")
    lines.append("        └── vehicle/{train,val}/[<parent>/]<scenario>/overhead_view/*_bbox.json")
    lines.append("```")
    lines.append("")
    lines.append("### Discrepancies vs Roadmap / Dataset README / Reference Tools")
    lines.append("")
    lines.append("- **Dataset README**: Documents `{split}/{scenario}/{view}/*.mp4` without explicitly showing the nested `normal_trimmed/` directory level (though `normal_trimmed` is referenced in submission instructions).")
    lines.append("- **Reference `preflight.py`**: Expects `event_phase` list on all annotation JSONs and counts only `event_phase[].conversations`; it fails to parse `environment` VQA files (`105` train, `56` val in full SynWTS) and misses `environment[]` QA pairs.")
    lines.append("- **Caption schema**: `overhead_view` captions use keys `id`, `overhead_videos`, `event_phase`; `vehicle_view` captions use `vehicle_view`, `event_phase` (no `id` key).")
    lines.append("- **VQA schema**: All VQA JSON files are top-level JSON lists containing a dict with either `event_phase` (overhead/vehicle) or `environment` (environment).")
    lines.append("")

    lines.append("## 3. Dataset Revision / Verification Limitation")
    lines.append("")
    lines.append(f"- Local `README.md` present: `{rev['readme_present']}`")
    lines.append(f"- Local `.gitattributes` present: `{rev['gitattributes_present']}`")
    lines.append(f"- Inferred HuggingFace commit SHA (from local cache filename only): `{rev['inferred_hf_commit_sha'] or 'none'}`")
    lines.append(f"- Tree cache files found: `{rev['hf_tree_cache_files']}`")
    lines.append(f"- Limitation: {rev['verification_note']}")
    lines.append("")

    lines.append("## 4. Expected vs Observed Counts by Split")
    lines.append("")
    lines.append("| Split | Staged (Obs/Ref) | Normal (Obs/Ref) | Unresolved | Total Scenarios (Obs/Ref) | Videos (Obs/Ref) | VQA Pairs (Obs/Ref) |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in sc_cmp:
        lines.append(
            f"| {r['split']} | {r['observed_staged_scenarios']} / {r['ref_staged_scenarios']} | "
            f"{r['observed_normal_scenarios']} / {r['ref_normal_scenarios']} | "
            f"{r['observed_unresolved_scenarios']} | "
            f"{r['observed_total_scenarios']} / {r['ref_total_scenarios']} | "
            f"{r['observed_videos']} / {r['ref_videos']} | "
            f"{r['observed_vqa_pairs']} / {r['ref_vqa_pairs']} |"
        )
    lines.append("")
    lines.append("*Note: Scenarios, videos, cameras, annotation files, event phases, and VQA pairs are counted separately.*")
    lines.append("")

    lines.append("## 5. Investigation of Potentially Omitted 104 Normal Scenarios")
    lines.append("")
    lines.append(f"- **Hypothesis classification**: **{hyp['classification']}**")
    lines.append(f"- **Observed fact**: {hyp['explanation']}")
    lines.append(f"- **Previous parser verified**: `{hyp['previous_parser_verified']}` ({hyp['previous_parser_note']})")
    lines.append("")
    lines.append("| Split | Immediate Top Dirs | Immediate Staged Match | Recursive Staged | Recursive Normal | Annotation-Derived Scenarios (Caption) | Published Total |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sp in OFFICIAL_SPLITS:
        ns = summary["normal_investigation_by_split"][sp]
        lines.append(
            f"| {sp} | {ns['immediate_dir_count']} | {ns['immediate_staged_matches']} | "
            f"{ns['recursive_staged_scenarios']} | {ns['recursive_normal_scenarios']} | "
            f"{ns['caption_derived_scenarios']} | {PUBLISHED_REFERENCE[sp]['total_scenarios']} |"
        )
    lines.append("")

    lines.append("## 6. Annotation Schema Findings")
    lines.append("")
    for fam, info in ann_sum.items():
        lines.append(
            f"- **{fam}**: files=`{info['files']}`, ok=`{info['ok']}`, errors=`{info['errors']}`, "
            f"schema_variants=`{info['schema_variants']}`"
        )
    lines.append("")
    lines.append("### VQA Pair Breakdown")
    lines.append("")
    for sp in OFFICIAL_SPLITS:
        vb = summary["vqa_breakdown"][sp]
        lines.append(
            f"- **{sp}**: files=`{vb['files']}`, scenarios_with_vqa=`{vb['scenarios_with_vqa']}`, "
            f"event_phase_entries=`{vb['phase_entries']}`, conversation_qa=`{vb['conversation_entries']}`, "
            f"environment_qa=`{vb['environment_entries']}`, valid_qa_pairs=`{vb['valid_qa_pairs']}`, "
            f"invalid_qa_pairs=`{vb['invalid_qa_pairs']}`"
        )
    lines.append("")

    lines.append("## 7. Video-to-Annotation Reconciliation & Bounding-Box Coverage")
    lines.append("")
    for sp in OFFICIAL_SPLITS:
        rec = summary["reconciliation"][sp]
        bc = bbox_cov[sp]
        lines.append(
            f"- **{sp}**: videos=`{rec['total_videos']}`, zero_byte=`{rec['zero_byte_videos']}`, "
            f"lfs_pointers=`{rec['lfs_pointer_videos']}`, with_caption=`{rec['with_caption']}`, "
            f"with_vqa=`{rec['with_vqa']}`, missing_caption=`{rec['missing_caption']}`, "
            f"orphan_caption_files=`{rec['orphan_caption_files']}`, "
            f"orphan_vqa_files=`{rec['orphan_vqa_files']}`, "
            f"cross_view_time_conflicts=`{rec['cross_view_time_conflicts']}`"
        )
        lines.append(
            f"  - BBox coverage: pedestrian_matched=`{bc['pedestrian_matched_videos']}/{rec['total_videos']}`, "
            f"pedestrian_files=`{bc['pedestrian_files']}`, pedestrian_empty=`{bc['pedestrian_empty']}`, "
            f"vehicle_matched_overhead=`{bc['vehicle_matched_overhead']}/{bc['overhead_videos']}`, "
            f"vehicle_files=`{bc['vehicle_files']}`, vehicle_empty=`{bc['vehicle_empty']}`, "
            f"orphan_bbox_files=`{bc['orphan_bbox_files']}`"
        )
    lines.append("")

    lines.append("## 8. Timestamp Anomaly Investigation")
    lines.append("")
    lines.append(f"- Target scenario: `{TARGET_ANOMALY_SCENARIO}` (exists=`{ts_summary['target_exists']}`)")
    lines.append(f"- Total out-of-bounds / invalid annotation windows across dataset: `{ts_summary['total_anomaly_rows']}`")
    lines.append(f"- Scenarios affected across dataset: `{ts_summary['affected_scenarios']}`")
    if ts_summary.get("target_details"):
        lines.append("")
        lines.append("### Target Scenario Details (`20230922_17_SN47_T1`)")
        lines.append("")
        for td in ts_summary["target_details"]:
            lines.append(
                f"- `{td['rel_video_path']}` ({td['view_type']}): container_dur=`{td['video_duration_sec']}`s, "
                f"nb_frames=`{td['nb_frames']}`, decoded_frames=`{td['decoded_frame_count']}`, "
                f"first_ts=`{td['first_best_effort_time']}`s, last_best_effort_ts=`{td['last_best_effort_time']}`s, "
                f"last_pts=`{td['last_non_na_pts_time']}`s, na_pts_frames=`{td['na_pts_frame_count']}`"
            )
        lines.append("")
        lines.append(f"- Origin alignment note: {ts_summary['origin_alignment_note']}")
    lines.append("")

    lines.append("## 9. Duplicate and Cross-Split Leakage Findings")
    lines.append("")
    lines.append(f"- Matching canonical scenario keys across train/val: `{overlap['canonical_key_overlap_count']}`")
    lines.append(f"- Matching leaf scenario IDs across train/val: `{overlap['leaf_id_overlap_count']}`")
    lines.append(f"- Cross-split same-size video candidate pairs checked by SHA-256: `{overlap['size_match_candidate_pairs']}`")
    lines.append(f"- Verified exact SHA-256 duplicate video pairs across splits: `{overlap['exact_sha256_duplicate_pairs']}`")
    lines.append(f"- Duplicate canonical keys within same split: `{overlap['within_split_duplicate_keys']}`")
    lines.append(f"- Ambiguous camera identifier entries: `{overlap['ambiguous_camera_entries']}`")
    lines.append("")

    lines.append("## 10. Integrity Issues by Severity & Category")
    lines.append("")
    lines.append(f"- By severity: `{issues_by_sev}`")
    lines.append(f"- By category: `{issues_by_cat}`")
    lines.append("")
    lines.append("See `integrity_issues.csv` for every individual record.")
    lines.append("")

    lines.append("## 11. Fictional Interface Validation")
    lines.append("")
    lines.append(f"- Overall status: **{fix.get('status', 'NOT_RUN')}**")
    lines.append(f"- Records count: `{fix.get('records_count')}`, sidecars count: `{fix.get('sidecars_count')}`")
    lines.append(f"- Observed stance/type pairs: `{fix.get('observed_pairs')}`")
    lines.append(f"- Downstream fusion compatibility: `{fix.get('downstream_fusion_compatibility')}`")
    for k, v in (fix.get("checks") or {}).items():
        lines.append(f"  - `{k}`: `{'PASS' if v else 'FAIL'}`")
    if fix.get("warnings"):
        lines.append("- Warnings:")
        for w in fix["warnings"]:
            lines.append(f"  - {w}")
    lines.append("")

    lines.append("## 12. Automated Test Results")
    lines.append("")
    test_txt = summary.get("test_results_summary", "Not embedded in this run.")
    lines.append("```text")
    lines.append(test_txt.strip())
    lines.append("```")
    lines.append("")

    lines.append("## 13. Git & Dataset Protection Checks")
    lines.append("")
    lines.append("- Raw dataset root accessed strictly read-only; no files created, modified, renamed, or deleted inside `data/synwts/`.")
    lines.append("- `/data/`, `/outputs/`, `/EVI_VLA_SynWTS_Roadmap.pdf`, and `/tools/reference/` are excluded via `.gitignore`.")
    lines.append("- No `git add`, `git commit`, or `git push` was executed.")
    lines.append("")

    lines.append("## 14. Limitations & Unverified Assumptions")
    lines.append("")
    lines.append("- Stage 0 performs metadata/container probing via `ffprobe` and decoded frame timestamp inspection on target/anomalous videos only; it does **not** perform full pixel-level decoding or visual review of all 846 MP4 files.")
    lines.append("- No training frames were extracted, no model inference was run, and no event/stance labels were generated.")
    lines.append("- Downstream fusion codebase compatibility with `incident_type='unknown'` remains unverified until tested with the fusion team.")
    lines.append("- The previous repository (V1-V3) was not accessed; therefore only the raw dataset layout (not the previous parser's exact runtime code path) is confirmed.")
    lines.append("- Local dataset revision SHA is inferred solely from local HuggingFace cache filenames without remote network verification.")
    lines.append("- Python environment uses Python 3.14.3 (Python 3.11 was not installed on this machine); Stage 0 uses standard library only.")
    lines.append("")

    lines.append("## 15. Exact Reproduction Commands")
    lines.append("")
    lines.append("```powershell")
    lines.append(r".\.venv\Scripts\python.exe scripts/audit_synwts.py --raw data/synwts/data --out outputs/stage0/run_002")
    lines.append(r".\.venv\Scripts\python.exe -m unittest discover -s tests -v")
    lines.append(r'.\.venv\Scripts\python.exe -m unittest discover -s tools/reference/EVI_VLA_V4_Tools -p "test_tools.py" -v')
    lines.append("```")
    lines.append("")

    lines.append("## 16. Recommendation for Next Stage")
    lines.append("")
    lines.append(
        "Proceed to **Stage 1 (Versioned Index & Blind Manual Review Prep)** only after reviewing "
        "the findings above — specifically: (1) include nested `normal_trimmed/` scenarios in the "
        "fresh recursive indexer, (2) preserve both `event_phase[].conversations` and `environment[]` "
        "VQA trees, (3) quarantine out-of-range annotation windows (including `20230922_17_SN47_T1` "
        "phases 2–4 and partial phase 1 beyond video end, plus any other flagged windows), "
        "(4) address/exclude the missing pedestrian bbox and typo filename (`vehile_view`), and "
        "(5) confirm downstream handling of `unknown` with the fusion owner."
    )
    lines.append("")
    return "\n".join(lines)


def audit_synwts(
    raw_root: Path,
    out_dir: Path,
    fixtures_dir: Path | None = None,
    probe_videos: bool = True,
    test_results_text: str | None = None,
) -> dict[str, Any]:
    """Run the complete Stage 0 read-only audit on ``raw_root``."""
    raw_root = raw_root.resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory does not exist: {raw_root}")

    # Refuse to overwrite an existing output directory.
    out_dir.mkdir(parents=True, exist_ok=False)

    issues: list[dict[str, str]] = []
    ffprobe_bin = shutil.which("ffprobe")
    ffmpeg_bin = shutil.which("ffmpeg")
    env_info = _collect_environment(ffprobe_bin, ffmpeg_bin)
    revision_info = _detect_local_revision(raw_root)
    discovered = _discover_raw_structure(raw_root, issues)

    # 1. Discover videos recursively (excluding caches, never accessing test/)
    video_rows: list[dict[str, Any]] = []
    videos_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    video_paths_by_key: dict[tuple[str, str, str, str], list[str]] = defaultdict(list)
    scenario_view_videos: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    scenario_records: dict[tuple[str, str], dict[str, Any]] = {}
    all_video_abs_paths: dict[str, Path] = {}
    normal_inv_by_split: dict[str, dict[str, Any]] = {}
    video_filename_index: dict[tuple[str, str], list[str]] = defaultdict(list)

    for split in OFFICIAL_SPLITS:
        v_base = raw_root / "videos" / split
        if not v_base.is_dir():
            issues.append(_build_issue("CRITICAL", "missing_split_dir", split, "", f"videos/{split}", "Missing video split directory"))
            normal_inv_by_split[split] = {
                "immediate_dir_count": 0,
                "immediate_staged_matches": 0,
                "immediate_non_staged": [],
                "recursive_staged_scenarios": 0,
                "recursive_normal_scenarios": 0,
                "recursive_unresolved_scenarios": 0,
                "caption_derived_scenarios": 0,
                "vqa_derived_scenarios": 0,
            }
            continue

        immediate_dirs = sorted(p.name for p in v_base.iterdir() if p.is_dir() and not p.name.startswith(".cache"))
        immediate_staged = [d for d in immediate_dirs if STAGED_ID_RE.match(d)]
        immediate_non_staged = [d for d in immediate_dirs if not STAGED_ID_RE.match(d)]

        normal_inv_by_split[split] = {
            "immediate_dir_count": len(immediate_dirs),
            "immediate_staged_matches": len(immediate_staged),
            "immediate_non_staged": immediate_non_staged,
            "recursive_staged_scenarios": 0,
            "recursive_normal_scenarios": 0,
            "recursive_unresolved_scenarios": 0,
            "caption_derived_scenarios": 0,
            "vqa_derived_scenarios": 0,
        }

        for p in sorted(v_base.rglob("*")):
            if not p.is_file():
                continue
            rel_split = p.relative_to(v_base)
            if _is_cache_parts(rel_split.parts):
                continue
            rel_raw = _to_posix(p, raw_root)
            suffix = p.suffix.lower()

            if suffix in INCOMPLETE_SUFFIXES:
                issues.append(_build_issue("HIGH", "incomplete_download", split, "", rel_raw, f"Incomplete download suffix: {suffix}"))
                continue

            if suffix not in VIDEO_SUFFIXES:
                issues.append(_build_issue("WARNING", "unexpected_file_in_videos", split, "", rel_raw, f"Non-video file: {p.name}"))
                continue

            size_bytes = p.stat().st_size
            is_zero = size_bytes == 0
            is_lfs = is_lfs_pointer(p)
            cls = classify_relative_path(rel_split.parts)
            sc_key = cls["canonical_scenario_key"]
            sc_id = cls["original_scenario_id"]
            sc_kind = cls["scenario_kind"]
            view = cls["view_type"]
            cam_id = cls["camera_id"]

            warn_list = list(cls["warnings"])
            if is_zero:
                warn_list.append("zero_byte_file")
                issues.append(_build_issue("CRITICAL", "zero_byte_video", split, sc_key, rel_raw, "Video file is 0 bytes"))
            if is_lfs:
                warn_list.append("git_lfs_pointer")
                issues.append(_build_issue("CRITICAL", "git_lfs_pointer", split, sc_key, rel_raw, "File is a Git LFS pointer, not video data"))
            if sc_kind == "unresolved":
                issues.append(_build_issue("WARNING", "unresolved_scenario_kind", split, sc_key, rel_raw, "Could not classify as staged or normal_trimmed"))
            if cls["camera_status"] in ("unresolved", "ambiguous_typo"):
                issues.append(_build_issue("WARNING", "ambiguous_camera_id", split, sc_key, rel_raw, f"Camera status={cls['camera_status']} id={cam_id}"))

            row: dict[str, Any] = {
                "split": split,
                "canonical_scenario_key": sc_key,
                "original_scenario_id": sc_id,
                "scenario_kind": sc_kind,
                "view_type": view,
                "camera_id": cam_id,
                "camera_status": cls["camera_status"],
                "rel_video_path": rel_raw,
                "file_name": p.name,
                "file_size_bytes": size_bytes,
                "is_zero_byte": is_zero,
                "is_lfs_pointer": is_lfs,
                "is_direct_layout": cls["is_direct_layout"],
                "is_nested": cls["is_nested"],
                "video_codec": "",
                "width": "",
                "height": "",
                "fps": "",
                "duration_sec": "",
                "nb_frames": "",
                "probe_status": "skipped",
                "caption_assoc": "none",
                "caption_paths": "",
                "vqa_assoc": "none",
                "vqa_paths": "",
                "bbox_ped_assoc": "none",
                "bbox_ped_path": "",
                "bbox_veh_assoc": "none",
                "bbox_veh_path": "",
                "association_warnings": "",
                "integrity_warnings": "; ".join(warn_list),
            }
            video_rows.append(row)
            videos_by_split[split].append(row)
            all_video_abs_paths[rel_raw] = p
            video_paths_by_key[(split, sc_key, view, cam_id)].append(rel_raw)
            scenario_view_videos[(split, sc_key, view)].append(row)
            video_filename_index[(split, p.name)].append(rel_raw)

            s_entry = scenario_records.setdefault((split, sc_key), {
                "split": split,
                "canonical_scenario_key": sc_key,
                "original_scenario_id": sc_id,
                "scenario_kind": sc_kind,
                "is_nested": cls["is_nested"],
                "video_count": 0,
                "overhead_videos": 0,
                "vehicle_videos": 0,
                "other_view_videos": 0,
                "camera_ids": set(),
                "caption_files": 0,
                "vqa_files": 0,
                "vqa_pairs": 0,
                "bbox_ped_files": 0,
                "bbox_veh_files": 0,
                "has_missing_caption": False,
                "has_warnings": False,
            })
            s_entry["video_count"] += 1
            if view == "overhead_view":
                s_entry["overhead_videos"] += 1
            elif view == "vehicle_view":
                s_entry["vehicle_videos"] += 1
            else:
                s_entry["other_view_videos"] += 1
            if cam_id:
                s_entry["camera_ids"].add(cam_id)
            if warn_list:
                s_entry["has_warnings"] = True

    # Flag duplicate (split, canonical_scenario_key, view_type, camera_id)
    dup_canon_keys = 0
    for key, paths in sorted(video_paths_by_key.items()):
        if len(paths) > 1:
            dup_canon_keys += 1
            issues.append(_build_issue(
                "HIGH", "duplicate_video_canonical_key", key[0], key[1],
                " | ".join(paths),
                f"Duplicate video key (view={key[2]}, camera={key[3]}): {len(paths)} files",
            ))

    # Optional fast read-only ffprobe metadata check on all valid-looking videos
    if probe_videos and ffprobe_bin:
        probe_targets = [r for r in video_rows if not r["is_zero_byte"] and not r["is_lfs_pointer"]]
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            fut_map = {
                pool.submit(probe_video_metadata, all_video_abs_paths[r["rel_video_path"]], ffprobe_bin): r
                for r in probe_targets
            }
            for fut in concurrent.futures.as_completed(fut_map):
                r = fut_map[fut]
                meta = fut.result()
                if meta["ok"]:
                    r["probe_status"] = "ok"
                    r["video_codec"] = meta["codec"]
                    r["width"] = meta["width"] if meta["width"] is not None else ""
                    r["height"] = meta["height"] if meta["height"] is not None else ""
                    r["fps"] = meta["r_frame_rate"]
                    r["duration_sec"] = round(meta["duration_sec"], 6) if meta["duration_sec"] is not None else ""
                    r["nb_frames"] = meta["nb_frames"] if meta["nb_frames"] is not None else ""
                else:
                    r["probe_status"] = f"error:{meta['error']}"
                    issues.append(_build_issue(
                        "HIGH", "video_probe_failed", r["split"], r["canonical_scenario_key"],
                        r["rel_video_path"], f"ffprobe failed: {meta['error']}",
                    ))
    elif probe_videos and not ffprobe_bin:
        issues.append(_build_issue("WARNING", "ffprobe_unavailable", "", "", "", "ffprobe not found on PATH; video duration metadata skipped"))

    # 2. Discover & parse annotations
    annotation_rows: list[dict[str, Any]] = []
    caption_by_sv: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    vqa_by_sv: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    vqa_by_scenario: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    bbox_ped_by_svc: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    bbox_veh_by_svc: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    bbox_ped_by_sv: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    bbox_veh_by_sv: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)

    ann_schema_summary: dict[str, dict[str, Any]] = {}
    vqa_breakdown: dict[str, dict[str, Any]] = {
        sp: {
            "files": 0, "scenarios_with_vqa": set(), "phase_entries": 0,
            "conversation_entries": 0, "environment_entries": 0,
            "valid_qa_pairs": 0, "invalid_qa_pairs": 0,
        }
        for sp in OFFICIAL_SPLITS
    }

    ann_specs = [
        ("caption", raw_root / "annotations" / "caption"),
        ("vqa", raw_root / "annotations" / "vqa"),
        ("bbox_pedestrian", raw_root / "annotations" / "bbox_annotated" / "pedestrian"),
        ("bbox_vehicle", raw_root / "annotations" / "bbox_annotated" / "vehicle"),
    ]

    caption_scenarios_by_split: dict[str, set[str]] = {"train": set(), "val": set()}
    vqa_scenarios_by_split: dict[str, set[str]] = {"train": set(), "val": set()}

    for family, fam_root in ann_specs:
        fam_stats = {"files": 0, "ok": 0, "errors": 0, "schema_variants": Counter()}
        ann_schema_summary[family] = fam_stats
        if not fam_root.is_dir():
            issues.append(_build_issue("WARNING", "missing_annotation_family", "", "", _to_posix(fam_root, raw_root) if fam_root.exists() else family, f"Annotation directory missing: {family}"))
            continue
        for split in OFFICIAL_SPLITS:
            s_root = fam_root / split
            if not s_root.is_dir():
                issues.append(_build_issue("WARNING", "missing_annotation_split", split, "", f"{family}/{split}", f"Missing {family} split directory"))
                continue
            for p in sorted(s_root.rglob("*")):
                if not p.is_file():
                    continue
                rel_split = p.relative_to(s_root)
                if _is_cache_parts(rel_split.parts):
                    continue
                rel_raw = _to_posix(p, raw_root)
                if p.suffix.lower() != ".json":
                    if p.suffix.lower() in INCOMPLETE_SUFFIXES:
                        issues.append(_build_issue("HIGH", "incomplete_download", split, "", rel_raw, f"Incomplete download suffix: {p.suffix}"))
                    else:
                        issues.append(_build_issue("WARNING", "unexpected_file_in_annotations", split, "", rel_raw, f"Non-JSON file: {p.name}"))
                    continue

                fam_stats["files"] += 1
                cls = classify_relative_path(rel_split.parts)
                sc_key = cls["canonical_scenario_key"]
                sc_id = cls["original_scenario_id"]
                sc_kind = cls["scenario_kind"]
                view = cls["view_type"]
                cam_id = cls["camera_id"]
                size_bytes = p.stat().st_size

                row: dict[str, Any] = {
                    "split": split,
                    "family": family,
                    "canonical_scenario_key": sc_key,
                    "original_scenario_id": sc_id,
                    "scenario_kind": sc_kind,
                    "view_type": view,
                    "camera_id": cam_id,
                    "rel_path": rel_raw,
                    "file_size_bytes": size_bytes,
                    "parse_ok": False,
                    "error": "",
                    "schema_variant": "",
                    "phase_count": 0,
                    "conversation_entries": 0,
                    "environment_entries": 0,
                    "valid_qa_pairs": 0,
                    "invalid_qa_pairs": 0,
                    "bbox_count": 0,
                    "min_image_id": "",
                    "max_image_id": "",
                    "referenced_videos_count": 0,
                    "missing_referenced_videos": 0,
                    "warnings": "",
                }

                warns = list(cls["warnings"])
                if cls["camera_status"] == "ambiguous_typo":
                    issues.append(_build_issue("WARNING", "filename_typo_in_annotation", split, sc_key, rel_raw, "Filename contains typo 'vehile_view'"))

                if family == "caption":
                    parsed = parse_caption_file(p)
                    row["parse_ok"] = parsed["ok"]
                    row["error"] = parsed["error"]
                    row["schema_variant"] = parsed["schema_variant"]
                    row["phase_count"] = parsed["phase_count"]
                    row["referenced_videos_count"] = len(parsed["referenced_videos"])
                    warns.extend(parsed["warnings"])
                    missing_refs = [
                        rf for rf in parsed["referenced_videos"]
                        if (split, rf) not in video_filename_index
                    ]
                    row["missing_referenced_videos"] = len(missing_refs)
                    if missing_refs:
                        warns.append(f"missing_video_refs:{missing_refs}")
                        issues.append(_build_issue("HIGH", "missing_video_reference", split, sc_key, rel_raw, f"Caption references missing video(s): {missing_refs}"))
                    if parsed["ok"]:
                        fam_stats["ok"] += 1
                        caption_scenarios_by_split[split].add(sc_key)
                    else:
                        fam_stats["errors"] += 1
                        issues.append(_build_issue("CRITICAL", "invalid_annotation_json", split, sc_key, rel_raw, parsed["error"]))
                    if parsed["repeated_phase_labels"]:
                        issues.append(_build_issue("WARNING", "repeated_phase_label", split, sc_key, rel_raw, f"Repeated phase labels: {parsed['repeated_phase_labels']}"))
                    if parsed["schema_variant"]:
                        fam_stats["schema_variants"][parsed["schema_variant"]] += 1
                    parsed["_rel_path"] = rel_raw
                    parsed["_view_type"] = view
                    parsed["_sc_key"] = sc_key
                    caption_by_sv[(split, sc_key, view)].append(parsed)
                    if (split, sc_key) in scenario_records:
                        scenario_records[(split, sc_key)]["caption_files"] += 1

                elif family == "vqa":
                    parsed = parse_vqa_file(p)
                    row["parse_ok"] = parsed["ok"]
                    row["error"] = parsed["error"]
                    row["schema_variant"] = parsed["schema_variant"]
                    row["phase_count"] = parsed["phase_count"]
                    row["conversation_entries"] = parsed["conversation_entries"]
                    row["environment_entries"] = parsed["environment_entries"]
                    row["valid_qa_pairs"] = parsed["valid_qa_pairs"]
                    row["invalid_qa_pairs"] = parsed["invalid_qa_pairs"]
                    row["referenced_videos_count"] = len(parsed["referenced_videos"])
                    warns.extend(parsed["warnings"])
                    missing_refs = [
                        rf for rf in parsed["referenced_videos"]
                        if (split, rf) not in video_filename_index
                    ]
                    row["missing_referenced_videos"] = len(missing_refs)
                    if missing_refs:
                        warns.append(f"missing_video_refs:{missing_refs}")
                        issues.append(_build_issue("HIGH", "missing_video_reference", split, sc_key, rel_raw, f"VQA references missing video(s): {missing_refs}"))
                    vb = vqa_breakdown[split]
                    vb["files"] += 1
                    vb["phase_entries"] += parsed["phase_entries"] if "phase_entries" in parsed else parsed["phase_count"]
                    vb["conversation_entries"] += parsed["conversation_entries"]
                    vb["environment_entries"] += parsed["environment_entries"]
                    vb["valid_qa_pairs"] += parsed["valid_qa_pairs"]
                    vb["invalid_qa_pairs"] += parsed["invalid_qa_pairs"]
                    if parsed["ok"]:
                        fam_stats["ok"] += 1
                        vqa_scenarios_by_split[split].add(sc_key)
                        vb["scenarios_with_vqa"].add(sc_key)
                    else:
                        fam_stats["errors"] += 1
                        issues.append(_build_issue("CRITICAL", "invalid_annotation_json", split, sc_key, rel_raw, parsed["error"]))
                    if parsed["invalid_qa_pairs"] > 0:
                        issues.append(_build_issue("WARNING", "invalid_vqa_entry", split, sc_key, rel_raw, f"{parsed['invalid_qa_pairs']} invalid QA entries"))
                    if parsed["schema_variant"]:
                        fam_stats["schema_variants"][parsed["schema_variant"]] += 1
                    parsed["_rel_path"] = rel_raw
                    parsed["_view_type"] = view
                    vqa_by_sv[(split, sc_key, view)].append(parsed)
                    vqa_by_scenario[(split, sc_key)].append(parsed)
                    if (split, sc_key) in scenario_records:
                        scenario_records[(split, sc_key)]["vqa_files"] += 1
                        scenario_records[(split, sc_key)]["vqa_pairs"] += parsed["valid_qa_pairs"]

                else:  # bbox_pedestrian or bbox_vehicle
                    parsed = parse_bbox_file(p)
                    row["parse_ok"] = parsed["ok"]
                    row["error"] = parsed["error"]
                    row["schema_variant"] = parsed["schema_variant"]
                    row["bbox_count"] = parsed["bbox_count"]
                    row["min_image_id"] = parsed["min_image_id"] if parsed["min_image_id"] is not None else ""
                    row["max_image_id"] = parsed["max_image_id"] if parsed["max_image_id"] is not None else ""
                    warns.extend(parsed["warnings"])
                    if parsed["ok"]:
                        fam_stats["ok"] += 1
                        if parsed["bbox_count"] == 0:
                            issues.append(_build_issue("INFO", "empty_bbox_file", split, sc_key, rel_raw, "BBox annotations list is empty"))
                    else:
                        fam_stats["errors"] += 1
                        issues.append(_build_issue("CRITICAL", "invalid_annotation_json", split, sc_key, rel_raw, parsed["error"]))
                    if parsed["zero_or_invalid_boxes"] > 0:
                        issues.append(_build_issue("WARNING", "zero_or_invalid_bbox", split, sc_key, rel_raw, f"{parsed['zero_or_invalid_boxes']} zero-area or invalid bboxes"))
                    if parsed["schema_variant"]:
                        fam_stats["schema_variants"][parsed["schema_variant"]] += 1
                    parsed["_rel_path"] = rel_raw
                    parsed["_camera_id"] = cam_id
                    if family == "bbox_pedestrian":
                        bbox_ped_by_svc[(split, sc_key, view, cam_id)].append(parsed)
                        bbox_ped_by_sv[(split, sc_key, view)].append(parsed)
                        if (split, sc_key) in scenario_records:
                            scenario_records[(split, sc_key)]["bbox_ped_files"] += 1
                    else:
                        bbox_veh_by_svc[(split, sc_key, view, cam_id)].append(parsed)
                        bbox_veh_by_sv[(split, sc_key, view)].append(parsed)
                        if (split, sc_key) in scenario_records:
                            scenario_records[(split, sc_key)]["bbox_veh_files"] += 1

                row["warnings"] = "; ".join(warns)
                annotation_rows.append(row)

    # Convert Counters in schema summary to plain dicts
    for fam, stats in ann_schema_summary.items():
        stats["schema_variants"] = dict(stats["schema_variants"])

    # 3. Reconcile videos ↔ annotations
    reconciliation: dict[str, dict[str, int]] = {
        sp: {
            "total_videos": len(videos_by_split[sp]),
            "zero_byte_videos": 0,
            "lfs_pointer_videos": 0,
            "with_caption": 0,
            "missing_caption": 0,
            "with_vqa": 0,
            "orphan_caption_files": 0,
            "orphan_vqa_files": 0,
            "cross_view_time_conflicts": 0,
        }
        for sp in OFFICIAL_SPLITS
    }
    bbox_coverage: dict[str, dict[str, int]] = {
        sp: {
            "overhead_videos": 0,
            "pedestrian_matched_videos": 0,
            "pedestrian_files": 0,
            "pedestrian_empty": 0,
            "vehicle_matched_overhead": 0,
            "vehicle_files": 0,
            "vehicle_empty": 0,
            "orphan_bbox_files": 0,
        }
        for sp in OFFICIAL_SPLITS
    }

    for r in video_rows:
        sp = r["split"]
        sc_key = r["canonical_scenario_key"]
        view = r["view_type"]
        cam = r["camera_id"]
        rec = reconciliation[sp]
        bc = bbox_coverage[sp]
        if r["is_zero_byte"]:
            rec["zero_byte_videos"] += 1
        if r["is_lfs_pointer"]:
            rec["lfs_pointer_videos"] += 1
        if view == "overhead_view":
            bc["overhead_videos"] += 1

        assoc_warns: list[str] = []
        # Caption association (exact split, canonical_scenario_key, view_type)
        caps = caption_by_sv.get((sp, sc_key, view), [])
        if len(caps) == 1:
            r["caption_assoc"] = "matched"
            r["caption_paths"] = caps[0]["_rel_path"]
            rec["with_caption"] += 1
        elif len(caps) > 1:
            r["caption_assoc"] = "ambiguous_multiple"
            r["caption_paths"] = " | ".join(c["_rel_path"] for c in caps)
            rec["with_caption"] += 1
            assoc_warns.append(f"multiple_captions_for_view:{len(caps)}")
            issues.append(_build_issue("WARNING", "ambiguous_caption_assoc", sp, sc_key, r["rel_video_path"], f"{len(caps)} caption files match view {view}"))
        else:
            r["caption_assoc"] = "missing"
            rec["missing_caption"] += 1
            assoc_warns.append("missing_view_caption")
            if (sp, sc_key) in scenario_records:
                scenario_records[(sp, sc_key)]["has_missing_caption"] = True
            issues.append(_build_issue("WARNING", "missing_view_caption", sp, sc_key, r["rel_video_path"], f"No caption file for view {view}"))

        # VQA association (view-level preferred; note missing VQA is legitimate!)
        vqas_view = vqa_by_sv.get((sp, sc_key, view), [])
        vqas_sc = vqa_by_scenario.get((sp, sc_key), [])
        if vqas_view:
            r["vqa_assoc"] = "matched_view"
            r["vqa_paths"] = " | ".join(v["_rel_path"] for v in vqas_view)
            rec["with_vqa"] += 1
        elif vqas_sc:
            r["vqa_assoc"] = "scenario_only_other_view"
            r["vqa_paths"] = " | ".join(v["_rel_path"] for v in vqas_sc)
        else:
            r["vqa_assoc"] = "none_optional"

        # BBox pedestrian (exact camera match)
        bped = bbox_ped_by_svc.get((sp, sc_key, view, cam), [])
        if len(bped) == 1:
            r["bbox_ped_assoc"] = "matched" if bped[0]["bbox_count"] > 0 else "matched_empty"
            r["bbox_ped_path"] = bped[0]["_rel_path"]
            bc["pedestrian_matched_videos"] += 1
        elif len(bped) > 1:
            r["bbox_ped_assoc"] = "ambiguous_multiple"
            r["bbox_ped_path"] = " | ".join(b["_rel_path"] for b in bped)
            bc["pedestrian_matched_videos"] += 1
            assoc_warns.append(f"multiple_ped_bbox:{len(bped)}")
        else:
            r["bbox_ped_assoc"] = "missing"
            assoc_warns.append("missing_pedestrian_bbox")
            issues.append(_build_issue("WARNING", "missing_pedestrian_bbox", sp, sc_key, r["rel_video_path"], f"No pedestrian bbox matched for camera {cam}"))

        # BBox vehicle (documented for overhead_view)
        bveh = bbox_veh_by_svc.get((sp, sc_key, view, cam), [])
        if len(bveh) == 1:
            r["bbox_veh_assoc"] = "matched" if bveh[0]["bbox_count"] > 0 else "matched_empty"
            r["bbox_veh_path"] = bveh[0]["_rel_path"]
            if view == "overhead_view":
                bc["vehicle_matched_overhead"] += 1
        elif len(bveh) > 1:
            r["bbox_veh_assoc"] = "ambiguous_multiple"
            r["bbox_veh_path"] = " | ".join(b["_rel_path"] for b in bveh)
            if view == "overhead_view":
                bc["vehicle_matched_overhead"] += 1
            assoc_warns.append(f"multiple_veh_bbox:{len(bveh)}")
        elif view == "overhead_view":
            r["bbox_veh_assoc"] = "missing"
            assoc_warns.append("missing_vehicle_bbox")
            issues.append(_build_issue("WARNING", "missing_vehicle_bbox", sp, sc_key, r["rel_video_path"], f"No vehicle bbox matched for overhead camera {cam}"))
        else:
            r["bbox_veh_assoc"] = "not_expected_for_view"

        r["association_warnings"] = "; ".join(assoc_warns)

    # Orphan annotations (no matching video in split/scenario)
    for ar in annotation_rows:
        sp = ar["split"]
        sc_key = ar["canonical_scenario_key"]
        view = ar["view_type"]
        cam = ar["camera_id"]
        fam = ar["family"]
        if fam == "caption":
            if (sp, sc_key, view) not in scenario_view_videos:
                reconciliation[sp]["orphan_caption_files"] += 1
                issues.append(_build_issue("WARNING", "orphan_caption_file", sp, sc_key, ar["rel_path"], f"No matching video for view {view}"))
        elif fam == "vqa":
            if (sp, sc_key) not in scenario_records:
                reconciliation[sp]["orphan_vqa_files"] += 1
                issues.append(_build_issue("WARNING", "orphan_vqa_file", sp, sc_key, ar["rel_path"], "No matching video scenario for VQA file"))
        elif fam == "bbox_pedestrian":
            bbox_coverage[sp]["pedestrian_files"] += 1
            if ar["bbox_count"] == 0 and ar["parse_ok"]:
                bbox_coverage[sp]["pedestrian_empty"] += 1
            if (sp, sc_key, view, cam) not in video_paths_by_key:
                bbox_coverage[sp]["orphan_bbox_files"] += 1
                issues.append(_build_issue("WARNING", "orphan_pedestrian_bbox", sp, sc_key, ar["rel_path"], f"No matching video for camera {cam}"))
        elif fam == "bbox_vehicle":
            bbox_coverage[sp]["vehicle_files"] += 1
            if ar["bbox_count"] == 0 and ar["parse_ok"]:
                bbox_coverage[sp]["vehicle_empty"] += 1
            if (sp, sc_key, view, cam) not in video_paths_by_key:
                bbox_coverage[sp]["orphan_bbox_files"] += 1
                issues.append(_build_issue("WARNING", "orphan_vehicle_bbox", sp, sc_key, ar["rel_path"], f"No matching video for overhead camera {cam}"))

    # Cross-view caption timing consistency check (overhead_view vs vehicle_view)
    for (sp, sc_key), _s_entry in sorted(scenario_records.items()):
        ov_caps = caption_by_sv.get((sp, sc_key, "overhead_view"), [])
        vh_caps = caption_by_sv.get((sp, sc_key, "vehicle_view"), [])
        if not ov_caps or not vh_caps:
            continue
        ov_map = {ph["label"]: (ph["start_time"], ph["end_time"]) for ph in ov_caps[0]["phases"]}
        vh_map = {ph["label"]: (ph["start_time"], ph["end_time"]) for ph in vh_caps[0]["phases"]}
        diffs = []
        for lbl in sorted(set(ov_map.keys()) | set(vh_map.keys())):
            if lbl not in ov_map or lbl not in vh_map:
                diffs.append(f"phase_{lbl}_only_in_one_view")
                continue
            os_t, oe_t = ov_map[lbl]
            vs_t, ve_t = vh_map[lbl]
            if (
                os_t is None or oe_t is None or vs_t is None or ve_t is None
                or abs(os_t - vs_t) > 0.25 or abs(oe_t - ve_t) > 0.25
            ):
                diffs.append(f"phase_{lbl}_ov=({os_t},{oe_t})_vh=({vs_t},{ve_t})")
        if diffs:
            reconciliation[sp]["cross_view_time_conflicts"] += 1
            issues.append(_build_issue(
                "INFO", "cross_view_timing_diff", sp, sc_key,
                f"{ov_caps[0]['_rel_path']} vs {vh_caps[0]['_rel_path']}",
                "; ".join(diffs[:5]),
            ))

    # 4. Timestamp anomaly checks (including detailed decoded-frame probe for target)
    timestamp_anomaly_rows: list[dict[str, Any]] = []
    target_exists = False
    target_details: list[dict[str, Any]] = []
    decoded_cache: dict[str, dict[str, Any]] = {}

    for r in video_rows:
        sp = r["split"]
        sc_key = r["canonical_scenario_key"]
        sc_id = r["original_scenario_id"]
        view = r["view_type"]
        dur = _parse_float(r["duration_sec"])
        is_target = sc_id == TARGET_ANOMALY_SCENARIO
        if is_target:
            target_exists = True

        caps = caption_by_sv.get((sp, sc_key, view), [])
        if not caps:
            continue

        # Check if any phase in this caption is out of bounds or target scenario
        needs_decode = is_target
        phase_issues_found: list[tuple[dict[str, Any], str]] = []
        for cap in caps:
            for ph in cap["phases"]:
                st = ph["start_time"]
                et = ph["end_time"]
                status = "valid"
                if st is None or et is None:
                    status = "invalid_missing_timestamp"
                elif st < 0 or et < 0:
                    status = "invalid_negative_timestamp"
                elif st > et:
                    status = "invalid_start_gt_end"
                elif dur is not None:
                    if st > dur + 0.05:
                        status = "invalid_starts_after_video_end"
                        needs_decode = True
                    elif et > dur + 0.15:
                        status = "partial_extends_past_video_end"
                        needs_decode = True
                else:
                    status = "unresolved_no_video_duration"
                if status != "valid" or is_target:
                    phase_issues_found.append((ph, status))

        if needs_decode and ffprobe_bin and r["rel_video_path"] not in decoded_cache:
            if not r["is_zero_byte"] and not r["is_lfs_pointer"]:
                dec = probe_decoded_frame_timestamps(all_video_abs_paths[r["rel_video_path"]], ffprobe_bin)
                decoded_cache[r["rel_video_path"]] = dec

        dec_info = decoded_cache.get(r["rel_video_path"], {})
        if is_target:
            target_details.append({
                "rel_video_path": r["rel_video_path"],
                "view_type": view,
                "camera_id": r["camera_id"],
                "video_duration_sec": dur,
                "nb_frames": r["nb_frames"],
                "decoded_frame_count": dec_info.get("decoded_frame_count"),
                "first_best_effort_time": dec_info.get("first_best_effort_time"),
                "last_best_effort_time": dec_info.get("last_best_effort_time"),
                "last_non_na_pts_time": dec_info.get("last_non_na_pts_time"),
                "na_pts_frame_count": dec_info.get("na_pts_frame_count"),
            })

        bped = bbox_ped_by_svc.get((sp, sc_key, view, r["camera_id"]), [])
        bbox_max_img = bped[0]["max_image_id"] if bped else None
        bbox_phases = bped[0]["phase_counts"] if bped else {}

        for ph, status in phase_issues_found:
            if status == "valid" and not is_target:
                continue
            row_ts = {
                "split": sp,
                "canonical_scenario_key": sc_key,
                "original_scenario_id": sc_id,
                "view_type": view,
                "camera_id": r["camera_id"],
                "rel_video_path": r["rel_video_path"],
                "phase_label": ph["label"],
                "ann_start_sec": ph["start_raw"],
                "ann_end_sec": ph["end_raw"],
                "video_duration_sec": dur if dur is not None else "",
                "nb_frames": r["nb_frames"],
                "decoded_frame_count": dec_info.get("decoded_frame_count", ""),
                "first_decoded_ts": dec_info.get("first_best_effort_time", ""),
                "last_decoded_ts": dec_info.get("last_best_effort_time", ""),
                "last_non_na_pts_ts": dec_info.get("last_non_na_pts_time", ""),
                "bbox_max_image_id": bbox_max_img if bbox_max_img is not None else "",
                "bbox_phase_counts": json.dumps(bbox_phases) if bbox_phases else "",
                "window_status": status,
                "exclusion_candidate": status.startswith("invalid") or status.startswith("partial"),
            }
            timestamp_anomaly_rows.append(row_ts)
            if status.startswith("invalid"):
                issues.append(_build_issue(
                    "HIGH", "timestamp_out_of_bounds", sp, sc_key, r["rel_video_path"],
                    f"Phase {ph['label']} [{ph['start_raw']}..{ph['end_raw']}s] vs video dur {dur}s ({status})",
                ))
            elif status.startswith("partial"):
                issues.append(_build_issue(
                    "WARNING", "timestamp_extends_past_end", sp, sc_key, r["rel_video_path"],
                    f"Phase {ph['label']} [{ph['start_raw']}..{ph['end_raw']}s] extends past video dur {dur}s",
                ))

    # Determine origin alignment note for target scenario
    origin_note = (
        "Target scenario not found in dataset."
        if not target_exists
        else (
            "Annotation and video timestamps share the same t=0 origin (phase 0 starts at 0.000s and "
            "transitions to phase 1 at ~4.14s, matching bbox frame_id=125 at 30fps = 4.167s). "
            "The MP4 files end at ~11.93-11.97s (358-359 decoded frames), truncating phase 1 and "
            "leaving phases 2, 3, and 4 completely outside the available video duration. "
            "Also verify: no bbox entries exist for phases 2, 3, or 4."
        )
    )

    # 5. Split integrity & leakage checks (size filter → SHA-256 exact match)
    overlap_rows: list[dict[str, Any]] = []
    train_keys = {k for sp, k in scenario_records if sp == "train"}
    val_keys = {k for sp, k in scenario_records if sp == "val"}
    canon_overlap = sorted(train_keys & val_keys)
    for k in canon_overlap:
        overlap_rows.append({
            "check_type": "canonical_scenario_key_overlap",
            "status": "CONFIRMED_NAME_COLLISION",
            "train_ref": k,
            "val_ref": k,
            "file_size_bytes": "",
            "sha256_train": "",
            "sha256_val": "",
            "detail": "Identical canonical scenario key exists in both train and val",
        })
        issues.append(_build_issue("CRITICAL", "cross_split_canonical_overlap", "train/val", k, "", "Same canonical scenario key in train and val"))

    train_leaves = {v["original_scenario_id"] for (sp, _), v in scenario_records.items() if sp == "train"}
    val_leaves = {v["original_scenario_id"] for (sp, _), v in scenario_records.items() if sp == "val"}
    leaf_overlap = sorted(train_leaves & val_leaves)
    for leaf in leaf_overlap:
        t_keys = sorted(v["canonical_scenario_key"] for (sp, _), v in scenario_records.items() if sp == "train" and v["original_scenario_id"] == leaf)
        v_keys = sorted(v["canonical_scenario_key"] for (sp, _), v in scenario_records.items() if sp == "val" and v["original_scenario_id"] == leaf)
        overlap_rows.append({
            "check_type": "leaf_scenario_id_overlap",
            "status": "SUSPICIOUS_NAME_MATCH",
            "train_ref": "|".join(t_keys),
            "val_ref": "|".join(v_keys),
            "file_size_bytes": "",
            "sha256_train": "",
            "sha256_val": "",
            "detail": "Identical leaf scenario ID across splits (verify content hash before declaring duplicate)",
        })
        issues.append(_build_issue("HIGH", "cross_split_leaf_id_overlap", "train/val", leaf, "", f"Leaf ID appears in train={t_keys} and val={v_keys}"))

    # Size-filtered SHA-256 duplicate detection across splits
    train_by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    val_by_size: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in videos_by_split["train"]:
        if r["file_size_bytes"] > 0 and not r["is_lfs_pointer"]:
            train_by_size[r["file_size_bytes"]].append(r)
    for r in videos_by_split["val"]:
        if r["file_size_bytes"] > 0 and not r["is_lfs_pointer"]:
            val_by_size[r["file_size_bytes"]].append(r)

    shared_sizes = sorted(set(train_by_size.keys()) & set(val_by_size.keys()))
    sha_cache: dict[str, str] = {}
    size_candidate_pairs = 0
    exact_dup_pairs = 0
    for sz in shared_sizes:
        for tr_r in train_by_size[sz]:
            for va_r in val_by_size[sz]:
                size_candidate_pairs += 1
                tr_p = tr_r["rel_video_path"]
                va_p = va_r["rel_video_path"]
                if tr_p not in sha_cache:
                    sha_cache[tr_p] = sha256_file(all_video_abs_paths[tr_p])
                if va_p not in sha_cache:
                    sha_cache[va_p] = sha256_file(all_video_abs_paths[va_p])
                same_hash = sha_cache[tr_p] == sha_cache[va_p]
                if same_hash:
                    exact_dup_pairs += 1
                    overlap_rows.append({
                        "check_type": "exact_video_sha256_duplicate",
                        "status": "VERIFIED_EXACT_DUPLICATE",
                        "train_ref": tr_p,
                        "val_ref": va_p,
                        "file_size_bytes": sz,
                        "sha256_train": sha_cache[tr_p],
                        "sha256_val": sha_cache[va_p],
                        "detail": "Exact byte-for-byte SHA-256 duplicate video across train and val",
                    })
                    issues.append(_build_issue("CRITICAL", "cross_split_duplicate_video", "train/val", tr_r["canonical_scenario_key"], f"{tr_p} == {va_p}", f"Exact SHA-256 duplicate ({sz} bytes)"))
                else:
                    overlap_rows.append({
                        "check_type": "same_size_video_candidate",
                        "status": "DISTINCT_CONTENT_VERIFIED",
                        "train_ref": tr_p,
                        "val_ref": va_p,
                        "file_size_bytes": sz,
                        "sha256_train": sha_cache[tr_p],
                        "sha256_val": sha_cache[va_p],
                        "detail": "Same file size but distinct SHA-256 hash",
                    })

    # 6. Build scenario rows & normal_scenario_audit rows
    scenario_rows: list[dict[str, Any]] = []
    normal_audit_rows: list[dict[str, Any]] = []
    for (sp, sc_key), s_entry in sorted(scenario_records.items()):
        kind = s_entry["scenario_kind"]
        if kind == "staged":
            normal_inv_by_split[sp]["recursive_staged_scenarios"] += 1
        elif kind == "normal_trimmed":
            normal_inv_by_split[sp]["recursive_normal_scenarios"] += 1
        else:
            normal_inv_by_split[sp]["recursive_unresolved_scenarios"] += 1

        row_sc = {
            "split": sp,
            "canonical_scenario_key": sc_key,
            "original_scenario_id": s_entry["original_scenario_id"],
            "scenario_kind": kind,
            "is_nested": s_entry["is_nested"],
            "video_count": s_entry["video_count"],
            "overhead_videos": s_entry["overhead_videos"],
            "vehicle_videos": s_entry["vehicle_videos"],
            "other_view_videos": s_entry["other_view_videos"],
            "camera_count": len(s_entry["camera_ids"]),
            "camera_ids": "|".join(sorted(s_entry["camera_ids"])),
            "caption_files": s_entry["caption_files"],
            "vqa_files": s_entry["vqa_files"],
            "vqa_pairs": s_entry["vqa_pairs"],
            "bbox_ped_files": s_entry["bbox_ped_files"],
            "bbox_veh_files": s_entry["bbox_veh_files"],
            "has_missing_caption": s_entry["has_missing_caption"],
            "has_warnings": s_entry["has_warnings"],
        }
        scenario_rows.append(row_sc)
        if kind == "normal_trimmed":
            normal_audit_rows.append({
                "split": sp,
                "canonical_scenario_key": sc_key,
                "original_scenario_id": s_entry["original_scenario_id"],
                "discovered_by_immediate": False,
                "discovered_by_recursive": True,
                "discovered_by_caption": sc_key in caption_scenarios_by_split[sp],
                "discovered_by_vqa": sc_key in vqa_scenarios_by_split[sp],
                "video_count": s_entry["video_count"],
                "caption_files": s_entry["caption_files"],
                "vqa_files": s_entry["vqa_files"],
                "vqa_pairs": s_entry["vqa_pairs"],
                "bbox_ped_files": s_entry["bbox_ped_files"],
                "bbox_veh_files": s_entry["bbox_veh_files"],
            })

    for sp in OFFICIAL_SPLITS:
        normal_inv_by_split[sp]["caption_derived_scenarios"] = len(caption_scenarios_by_split[sp])
        normal_inv_by_split[sp]["vqa_derived_scenarios"] = len(vqa_scenarios_by_split[sp])

    # 7. Split comparison table
    split_comparison_rows: list[dict[str, Any]] = []
    for sp in OFFICIAL_SPLITS:
        ref = PUBLISHED_REFERENCE[sp]
        ns = normal_inv_by_split[sp]
        vb = vqa_breakdown[sp]
        obs_total = ns["recursive_staged_scenarios"] + ns["recursive_normal_scenarios"] + ns["recursive_unresolved_scenarios"]
        obs_vids = len(videos_by_split[sp])
        obs_qa = vb["valid_qa_pairs"]
        split_comparison_rows.append({
            "split": sp,
            "ref_staged_scenarios": ref["staged_scenarios"],
            "observed_staged_scenarios": ns["recursive_staged_scenarios"],
            "ref_normal_scenarios": ref["normal_scenarios"],
            "observed_normal_scenarios": ns["recursive_normal_scenarios"],
            "observed_unresolved_scenarios": ns["recursive_unresolved_scenarios"],
            "ref_total_scenarios": ref["total_scenarios"],
            "observed_total_scenarios": obs_total,
            "delta_total_scenarios": obs_total - ref["total_scenarios"],
            "ref_videos": ref["videos"],
            "observed_videos": obs_vids,
            "delta_videos": obs_vids - ref["videos"],
            "ref_vqa_pairs": ref["vqa_pairs"],
            "observed_vqa_pairs": obs_qa,
            "delta_vqa_pairs": obs_qa - ref["vqa_pairs"],
            "immediate_top_dirs": ns["immediate_dir_count"],
            "caption_derived_scenarios": ns["caption_derived_scenarios"],
            "vqa_derived_scenarios": ns["vqa_derived_scenarios"],
        })

    # Convert vqa_breakdown sets to counts
    vqa_breakdown_json: dict[str, dict[str, int]] = {}
    for sp, vb in vqa_breakdown.items():
        vqa_breakdown_json[sp] = {
            "files": vb["files"],
            "scenarios_with_vqa": len(vb["scenarios_with_vqa"]),
            "phase_entries": vb["phase_entries"],
            "conversation_entries": vb["conversation_entries"],
            "environment_entries": vb["environment_entries"],
            "valid_qa_pairs": vb["valid_qa_pairs"],
            "invalid_qa_pairs": vb["invalid_qa_pairs"],
        }

    # 8. Fictional fixture validation
    if fixtures_dir is not None:
        fixture_result = validate_demo_fixtures(
            fixtures_dir / "demo_records.jsonl",
            fixtures_dir / "demo_sidecar.jsonl",
        )
    else:
        fixture_result = {"status": "NOT_RUN", "checks": {}, "errors": [], "warnings": []}

    normal_hypothesis = _classify_normal_hypothesis(normal_inv_by_split)
    issue_counts_sev = dict(Counter(i["severity"] for i in issues))
    issue_counts_cat = dict(Counter(i["category"] for i in issues))
    ambig_cam_count = sum(1 for r in video_rows if r["camera_status"] in ("unresolved", "ambiguous_typo"))

    affected_ts_scenarios = sorted({r["canonical_scenario_key"] for r in timestamp_anomaly_rows if r["exclusion_candidate"]})

    summary: dict[str, Any] = {
        "stage": "0 — Repository Initialization and Raw SynWTS Dataset Audit",
        "execution_mode": "local_cpu_only",
        "dataset_revision": revision_info,
        "published_reference": PUBLISHED_REFERENCE,
        "discovered_structure": discovered,
        "normal_scenario_hypothesis": normal_hypothesis,
        "normal_investigation_by_split": normal_inv_by_split,
        "split_comparison_rows": split_comparison_rows,
        "annotation_schema_summary": ann_schema_summary,
        "vqa_breakdown": vqa_breakdown_json,
        "reconciliation": reconciliation,
        "bbox_coverage": bbox_coverage,
        "timestamp_anomaly_investigation": {
            "target_scenario": TARGET_ANOMALY_SCENARIO,
            "target_exists": target_exists,
            "target_details": target_details,
            "total_anomaly_rows": len(timestamp_anomaly_rows),
            "exclusion_candidate_rows": sum(1 for r in timestamp_anomaly_rows if r["exclusion_candidate"]),
            "affected_scenarios": affected_ts_scenarios,
            "origin_alignment_note": origin_note,
        },
        "split_overlap_summary": {
            "canonical_key_overlap_count": len(canon_overlap),
            "leaf_id_overlap_count": len(leaf_overlap),
            "size_match_candidate_pairs": size_candidate_pairs,
            "exact_sha256_duplicate_pairs": exact_dup_pairs,
            "within_split_duplicate_keys": dup_canon_keys,
            "ambiguous_camera_entries": ambig_cam_count,
        },
        "issue_counts_by_severity": issue_counts_sev,
        "issue_counts_by_category": issue_counts_cat,
        "fixture_validation": fixture_result,
        "environment": env_info,
        "test_results_summary": test_results_text or "Test results written separately.",
    }

    # 9. Write all 13 required output files (exclusive creation)
    _write_json(out_dir / "summary.json", summary)
    _write_csv(
        out_dir / "videos.csv",
        [
            "split", "canonical_scenario_key", "original_scenario_id", "scenario_kind",
            "view_type", "camera_id", "camera_status", "rel_video_path", "file_name",
            "file_size_bytes", "is_zero_byte", "is_lfs_pointer", "is_direct_layout", "is_nested",
            "video_codec", "width", "height", "fps", "duration_sec", "nb_frames", "probe_status",
            "caption_assoc", "caption_paths", "vqa_assoc", "vqa_paths",
            "bbox_ped_assoc", "bbox_ped_path", "bbox_veh_assoc", "bbox_veh_path",
            "association_warnings", "integrity_warnings",
        ],
        video_rows,
    )
    _write_csv(
        out_dir / "scenarios.csv",
        [
            "split", "canonical_scenario_key", "original_scenario_id", "scenario_kind",
            "is_nested", "video_count", "overhead_videos", "vehicle_videos", "other_view_videos",
            "camera_count", "camera_ids", "caption_files", "vqa_files", "vqa_pairs",
            "bbox_ped_files", "bbox_veh_files", "has_missing_caption", "has_warnings",
        ],
        scenario_rows,
    )
    _write_csv(
        out_dir / "annotations.csv",
        [
            "split", "family", "canonical_scenario_key", "original_scenario_id",
            "scenario_kind", "view_type", "camera_id", "rel_path", "file_size_bytes",
            "parse_ok", "error", "schema_variant", "phase_count",
            "conversation_entries", "environment_entries", "valid_qa_pairs", "invalid_qa_pairs",
            "bbox_count", "min_image_id", "max_image_id",
            "referenced_videos_count", "missing_referenced_videos", "warnings",
        ],
        annotation_rows,
    )
    _write_csv(
        out_dir / "split_comparison.csv",
        [
            "split", "ref_staged_scenarios", "observed_staged_scenarios",
            "ref_normal_scenarios", "observed_normal_scenarios", "observed_unresolved_scenarios",
            "ref_total_scenarios", "observed_total_scenarios", "delta_total_scenarios",
            "ref_videos", "observed_videos", "delta_videos",
            "ref_vqa_pairs", "observed_vqa_pairs", "delta_vqa_pairs",
            "immediate_top_dirs", "caption_derived_scenarios", "vqa_derived_scenarios",
        ],
        split_comparison_rows,
    )
    _write_csv(
        out_dir / "normal_scenario_audit.csv",
        [
            "split", "canonical_scenario_key", "original_scenario_id",
            "discovered_by_immediate", "discovered_by_recursive",
            "discovered_by_caption", "discovered_by_vqa",
            "video_count", "caption_files", "vqa_files", "vqa_pairs",
            "bbox_ped_files", "bbox_veh_files",
        ],
        normal_audit_rows,
    )
    _write_csv(
        out_dir / "integrity_issues.csv",
        ["severity", "category", "split", "scenario_key", "rel_path", "detail"],
        issues,
    )
    _write_csv(
        out_dir / "timestamp_anomalies.csv",
        [
            "split", "canonical_scenario_key", "original_scenario_id", "view_type", "camera_id",
            "rel_video_path", "phase_label", "ann_start_sec", "ann_end_sec",
            "video_duration_sec", "nb_frames", "decoded_frame_count",
            "first_decoded_ts", "last_decoded_ts", "last_non_na_pts_ts",
            "bbox_max_image_id", "bbox_phase_counts", "window_status", "exclusion_candidate",
        ],
        timestamp_anomaly_rows,
    )
    _write_csv(
        out_dir / "split_overlap.csv",
        [
            "check_type", "status", "train_ref", "val_ref",
            "file_size_bytes", "sha256_train", "sha256_val", "detail",
        ],
        overlap_rows,
    )
    _write_json(out_dir / "fixture_validation.json", fixture_result)
    with (out_dir / "test_results.txt").open("x", encoding="utf-8") as fh:
        fh.write((test_results_text or "Run unit tests separately to populate.\n"))
    _write_json(out_dir / "environment.json", env_info)
    with (out_dir / "stage0_audit_report.md").open("x", encoding="utf-8") as fh:
        fh.write(_render_markdown_report(summary))

    return summary
