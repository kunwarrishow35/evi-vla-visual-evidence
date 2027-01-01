"""Build the 48-item blind DEVELOPMENT evaluation panel (T6 FULL_VIDEO_16_HIGH).

Composition:
- 24 existing Stage 3E v2 run_002 T6 items (reused verbatim; already have frozen Qwen3 predictions).
- 24 newly extracted opposite-camera T6 items from the same 24 DEVELOPMENT scenarios
  (deterministic sha256 selection with seed=42; NEVER uses predictions, confidence, or stance).

Total: 48 review items, 24 distinct scenarios (2 per scenario), 48 distinct camera recordings
(24 overhead_view + 24 vehicle_view; 28 staged + 20 normal_trimmed).
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evi_vla.data.frame_extraction import decode_selected_frames_rgb
from evi_vla.data.frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg
from evi_vla.data.frame_sampling import BASELINE_JPEG_QUALITY
from evi_vla.model_inputs.temporal_windows import probe_decoded_frame_pts
from evi_vla.temporal_optimization.intervals import (
    compute_temporal_metadata,
    parse_fps_rational,
    select_uniform_frames,
)

HIGH_SIZE = (896, 504)
NUM_FRAMES = 16
EXPECTED_FROZEN_PRED_SHA256 = "8d98dd6b42ad9bb24e4fc9fe040e4d0128a342818a3b18f0532bc1290dc6834a"


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage4a::{prefix}::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _read_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _select_opposite_video(
    *,
    scenario_key: str,
    primary_view: str,
    scenario_videos: list[dict[str, str]],
    eligible_video_keys: set[str],
    seed: int = 42,
) -> dict[str, str]:
    target_view = "vehicle_view" if primary_view == "overhead_view" else "overhead_view"
    candidates = [
        v for v in scenario_videos
        if v["view_type"] == target_view and v["video_key"] in eligible_video_keys
    ]
    if not candidates:
        candidates = [v for v in scenario_videos if v["view_type"] == target_view]
    if not candidates:
        raise RuntimeError(f"No {target_view} video available for {scenario_key}")
    # Deterministic selection independent of model outputs, answers, or filenames heuristics
    candidates.sort(
        key=lambda v: hashlib.sha256(f"{seed}::opp::{scenario_key}::{v['video_key']}".encode("utf-8")).hexdigest()
    )
    return candidates[0]


def build_eval_panel_48(
    *,
    repo_root: Path,
    out_dir: Path,
    active_cfg: dict[str, Any],
    v2_run_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    seed: int = 42,
) -> dict[str, Any]:
    """Create the 48-item blind DEV review manifest, reuse 24 T6, extract 24 opposite-camera T6."""
    raw_root: Path = active_cfg["paths"]["raw_dataset_root"]
    src_idx_dir: Path = active_cfg["paths"]["source_index_dir"]
    dev_keys = {r["scenario_key"] for r in _read_csv(active_cfg["paths"]["development_manifest"])}
    assert len(dev_keys) == 24, f"Expected 24 DEV scenarios, got {len(dev_keys)}"

    videos_all = _read_csv(src_idx_dir / "videos.csv")
    videos_by_key = {r["video_key"]: r for r in videos_all}
    dev_videos_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for v in videos_all:
        if v["scenario_key"] in dev_keys:
            dev_videos_by_sc[v["scenario_key"]].append(v)

    wm_rows = _read_csv(active_cfg["paths"]["window_manifest"])
    eligible_dev_vkeys = {
        r["video_key"] for r in wm_rows
        if r["scenario_key"] in dev_keys and r["extraction_status"] == "EXTRACTED"
    }

    # Load verified Stage 3E v2 run_002 T6 public + private lineage
    t6_pub = [
        json.loads(ln)
        for ln in (v2_run_dir / "inputs/t6.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    v2_prompts = json.loads((v2_run_dir / "inputs/prompts.json").read_text(encoding="utf-8"))
    p1_sys = v2_prompts["primary_prompt"]["system_prompt"]
    p1_usr = v2_prompts["primary_prompt"]["user_prompt"]
    lin_t6 = [r for r in _read_csv(v2_run_dir / "private/lineage_t1_t7.csv") if r["config_id"] == "T6"]
    flin_t6: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in _read_csv(v2_run_dir / "private/frame_lineage.csv"):
        if fr["config_id"] == "T6":
            flin_t6[fr["sample_id"]].append(fr)
    for k in flin_t6:
        flin_t6[k].sort(key=lambda r: int(r["slot_1based"]))
    lin_by_iid = {r["input_id"]: r for r in lin_t6}
    assert len(t6_pub) == 24

    frames_root = out_dir / "evaluation/frames"
    frames_root.mkdir(parents=True, exist_ok=True)

    review_items_public: list[dict[str, Any]] = []
    private_lineage_rows: list[dict[str, Any]] = []
    delta_inference_rows: list[dict[str, Any]] = []
    durations: list[float] = []
    seen_video_keys: set[str] = set()

    # 1. Reuse all 24 existing Stage 3E v2 T6 cases (no re-extraction!)
    for pub_r in sorted(t6_pub, key=lambda r: r["case_opaque_id"]):
        lr = lin_by_iid[pub_r["input_id"]]
        sc_key = lr["scenario_key"]
        assert sc_key in dev_keys, f"Non-DEV scenario leaked into T6: {sc_key}"
        vkey = lr["video_key"]
        vinfo = videos_by_key[vkey]
        sid = lr["sample_id"]
        frows = flin_t6[sid]
        abs_pts = [float(fr["pts_time_sec"]) for fr in frows]
        t0 = abs_pts[0]
        rel_pts = [round(t - t0, 6) for t in abs_pts]

        rid = _opaque_id("ev", f"existing_t6::{pub_r['input_id']}")
        dst_dir = frames_root / rid
        dst_dir.mkdir(parents=True, exist_ok=True)
        rel_frames: list[str] = []
        for idx, fr in enumerate(frows, 1):
            src_fp = v2_run_dir / fr["rel_frame_path"]
            dst_fp = dst_dir / f"frame_{idx:02d}.jpg"
            shutil.copy2(src_fp, dst_fp)
            rel_frames.append(dst_fp.relative_to(out_dir).as_posix())

        dur_sec = round(float(lr["window_duration_sec"]), 6)
        durations.append(dur_sec)
        seen_video_keys.add(vkey)

        review_items_public.append({
            "review_id": rid,
            "num_frames": NUM_FRAMES,
            "resolution": list(HIGH_SIZE),
            "frames": rel_frames,
            "frame_pts_sec": rel_pts,
            "duration_sec": dur_sec,
            "hypothesis_text": "This camera shows a pedestrian and vehicle in conflict during the supplied interval.",
        })
        private_lineage_rows.append({
            "review_id": rid,
            "input_id": pub_r["input_id"],
            "case_opaque_id": pub_r["case_opaque_id"],
            "scenario_key": sc_key,
            "camera_pair_group": _opaque_id("sg", sc_key),
            "video_key": vkey,
            "rel_video_path": vinfo["rel_video_path"],
            "view_type": vinfo["view_type"],
            "scene_kind": lr["scene_kind"],
            "exposure_subset": lr["exposure_subset"],
            "relationship_type": "existing_t6_primary",
            "representation": "T6_FULL_VIDEO_16_HIGH",
            "has_frozen_qwen3_pred": True,
            "expected_pred_sha256": EXPECTED_FROZEN_PRED_SHA256,
            "duration_sec": dur_sec,
            "sampling_start_sec": float(lr["sampling_start_sec"]),
            "sampling_end_sec": float(lr["sampling_end_sec"]),
            "source_frame_indices_json": json.dumps([int(fr["source_frame_index"]) for fr in frows]),
        })

        # 2. Extract matching opposite-camera T6 from the exact same DEV scenario
        opp_v = _select_opposite_video(
            scenario_key=sc_key,
            primary_view=vinfo["view_type"],
            scenario_videos=dev_videos_by_sc[sc_key],
            eligible_video_keys=eligible_dev_vkeys,
            seed=seed,
        )
        opp_vkey = opp_v["video_key"]
        assert opp_vkey not in seen_video_keys
        seen_video_keys.add(opp_vkey)
        opp_mp4 = raw_root / opp_v["rel_video_path"]
        src_w, src_h = int(opp_v["width"]), int(opp_v["height"])
        src_fps = parse_fps_rational(opp_v.get("avg_frame_rate") or opp_v.get("r_frame_rate"))
        pts_list = probe_decoded_frame_pts(opp_mp4, ffprobe_bin=ffprobe_bin)
        if len(pts_list) < NUM_FRAMES:
            raise RuntimeError(f"Opposite video {opp_vkey} has fewer than {NUM_FRAMES} frames: {len(pts_list)}")
        src_start = float(pts_list[0])
        # Use verified display end from videos.csv when valid, else last pts + median frame interval
        med_iv = float(opp_v.get("median_frame_interval_sec") or (1.0 / src_fps))
        src_end = float(opp_v.get("estimated_display_end_ts") or (pts_list[-1] + med_iv))
        if src_end <= pts_list[-1]:
            src_end = pts_list[-1] + med_iv

        sel = select_uniform_frames(
            frame_timestamps=pts_list,
            window_start=src_start,
            window_end=src_end,
            num_frames=NUM_FRAMES,
        )
        if not sel["ok"]:
            raise RuntimeError(f"Uniform T6 sampling failed for {opp_vkey}: {sel.get('reason')}")
        opp_indices = [int(s["source_frame_index"]) for s in sel["selected"]]
        opp_pts = [float(s["pts_time_sec"]) for s in sel["selected"]]
        opp_t0 = opp_pts[0]
        opp_rel_pts = [round(t - opp_t0, 6) for t in opp_pts]
        opp_dur = round(src_end - src_start, 6)
        durations.append(opp_dur)

        decoded = decode_selected_frames_rgb(opp_mp4, opp_indices, src_w, src_h, ffmpeg_bin=ffmpeg_bin)
        opp_rid = _opaque_id("ev", f"opp_t6::{sc_key}::{opp_vkey}")
        opp_iid = _opaque_id("tq4", f"T6_OPP::{opp_vkey}")
        opp_case_oid = _opaque_id("ec4", opp_vkey)
        opp_dir = frames_root / opp_rid
        opp_dir.mkdir(parents=True, exist_ok=True)
        opp_rel_frames: list[str] = []
        for slot_1, sidx in enumerate(opp_indices, 1):
            dst_fp = opp_dir / f"frame_{slot_1:02d}.jpg"
            save_clean_rgb_jpeg(decoded[sidx], dst_fp, HIGH_SIZE[0], HIGH_SIZE[1], BASELINE_JPEG_QUALITY)
            ver = compute_image_stats_and_verify(dst_fp, HIGH_SIZE[0], HIGH_SIZE[1])
            if not ver["ok"] or ver.get("has_exif_metadata") or ver.get("has_comment_metadata"):
                raise RuntimeError(f"Frame integrity failed for {dst_fp}: {ver}")
            opp_rel_frames.append(dst_fp.relative_to(out_dir).as_posix())
        decoded.clear()

        tmeta = compute_temporal_metadata(
            selected_indices=opp_indices,
            selected_pts=opp_pts,
            window_start=src_start,
            window_end=src_end,
            source_start=src_start,
            source_end=src_end,
            source_fps=src_fps,
        )
        tmeta["frame_pts_sec"] = opp_rel_pts

        review_items_public.append({
            "review_id": opp_rid,
            "num_frames": NUM_FRAMES,
            "resolution": list(HIGH_SIZE),
            "frames": opp_rel_frames,
            "frame_pts_sec": opp_rel_pts,
            "duration_sec": opp_dur,
            "hypothesis_text": "This camera shows a pedestrian and vehicle in conflict during the supplied interval.",
        })
        private_lineage_rows.append({
            "review_id": opp_rid,
            "input_id": opp_iid,
            "case_opaque_id": opp_case_oid,
            "scenario_key": sc_key,
            "camera_pair_group": _opaque_id("sg", sc_key),
            "video_key": opp_vkey,
            "rel_video_path": opp_v["rel_video_path"],
            "view_type": opp_v["view_type"],
            "scene_kind": lr["scene_kind"],
            "exposure_subset": "new_opposite_camera_24",
            "relationship_type": "opposite_camera_same_scenario",
            "representation": "T6_FULL_VIDEO_16_HIGH",
            "has_frozen_qwen3_pred": False,
            "expected_pred_sha256": "",
            "duration_sec": opp_dur,
            "sampling_start_sec": round(src_start, 6),
            "sampling_end_sec": round(src_end, 6),
            "source_frame_indices_json": json.dumps(opp_indices),
        })
        delta_inference_rows.append({
            "input_id": opp_iid,
            "case_opaque_id": opp_case_oid,
            "config_id": "T6",
            "num_frames": NUM_FRAMES,
            "resolution": list(HIGH_SIZE),
            "frames": opp_rel_frames,
            "temporal_metadata": tmeta,
            "hypothesis_id": "pedestrian_vehicle_conflict",
            "prompt_version": "P1_concise",
            "system_prompt": p1_sys,
            "user_prompt": p1_usr,
            "allowed_choices": ["A", "B", "C"],
            "answer_mapping": {"A": "supports", "B": "contradicts", "C": "not_visible"},
            "is_smoke": False,
        })

    # Write blind public manifest (ZERO private fields, ZERO predictions, ZERO scenario names!)
    eval_manifest = {
        "panel_id": "stage4a_dev_eval_48_t6",
        "representation": "T6_FULL_VIDEO_16_HIGH",
        "active_split_version": "v2.1",
        "role": "DEVELOPMENT",
        "total_items": len(review_items_public),
        "double_review_first_n": 20,
        "seed": seed,
        "items": review_items_public,
    }
    eval_dir = out_dir / "evaluation"
    priv_dir = out_dir / "private"
    eval_dir.mkdir(parents=True, exist_ok=True)
    priv_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "review_manifest_48.json").write_bytes(
        (json.dumps(eval_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    (eval_dir / "inference_delta_24.jsonl").write_bytes(
        ("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in delta_inference_rows)).encode("utf-8")
    )
    (eval_dir / "imported_predictions").mkdir(parents=True, exist_ok=True)
    (eval_dir / "imported_predictions/README.txt").write_text(
        "Place frozen Qwen3 predictions.jsonl from Colab Drive here:\n"
        "  outputs/stage4a_supervision/run_001/evaluation/imported_predictions/predictions.jsonl\n"
        f"Expected SHA-256: {EXPECTED_FROZEN_PRED_SHA256}\n",
        encoding="utf-8",
    )

    with (priv_dir / "eval_panel_lineage_48.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(private_lineage_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(private_lineage_rows)

    summary = {
        "total_items": len(review_items_public),
        "distinct_scenarios": len({r["scenario_key"] for r in private_lineage_rows}),
        "distinct_cameras": len({r["video_key"] for r in private_lineage_rows}),
        "by_view": dict(Counter(r["view_type"] for r in private_lineage_rows)),
        "by_scene_kind": dict(Counter(r["scene_kind"] for r in private_lineage_rows)),
        "by_relationship": dict(Counter(r["relationship_type"] for r in private_lineage_rows)),
        "with_frozen_qwen3_pred": sum(1 for r in private_lineage_rows if r["has_frozen_qwen3_pred"]),
        "additional_t6_calls_needed": len(delta_inference_rows),
        "duration_min_sec": round(min(durations), 3),
        "duration_mean_sec": round(sum(durations) / len(durations), 3),
        "duration_max_sec": round(max(durations), 3),
        "roadmap_p6_discrepancy": (
            "Roadmap p.6 describes 48 single-camera windows covering individual phases (up to 2 per DEV group). "
            "This panel uses T6 FULL_VIDEO_16_HIGH (full camera duration covering all phases) paired as "
            "2 distinct camera recordings per scenario (24 overhead + 24 vehicle across 24 scenarios). "
            "These are NOT 48 independent scenarios; evaluation weights each scenario equally."
        ),
    }
    return summary
