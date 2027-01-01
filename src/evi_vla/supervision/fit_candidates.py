"""FIT-only supervision inventory (categories A–E), 128-item candidate pool, and 12-item AI pilot."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from evi_vla.data.frame_extraction import decode_selected_frames_rgb
from evi_vla.data.frame_integrity import save_clean_rgb_jpeg
from evi_vla.data.frame_sampling import BASELINE_JPEG_QUALITY
from evi_vla.model_inputs.temporal_windows import probe_decoded_frame_pts
from evi_vla.temporal_optimization.intervals import parse_fps_rational, select_uniform_frames

HIGH_SIZE = (896, 504)
EXPLICIT_CONFLICT_ACTIONS = frozenset({
    "Collided with the pedestrian",
    "Avoided by emergency braking",
    "Avoiding with emergency braking",
    "Almost Collided with the pedestrian",
})


def _read_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage4a_fit::{prefix}::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _build_contact_sheet(images: list[Image.Image], pts_rel: list[float], out_path: Path) -> None:
    """Create a crisp 4x4 labeled contact sheet for visual inspection (never fed to VLM!)."""
    tw, th = 448, 252
    sheet = Image.new("RGB", (tw * 4, th * 4), (16, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (im, t) in enumerate(zip(images, pts_rel)):
        r, c = divmod(i, 4)
        tile = im.resize((tw, th), Image.Resampling.BICUBIC)
        sheet.paste(tile, (c * tw, r * th))
        draw.rectangle([c * tw + 4, r * th + 4, c * tw + 116, r * th + 24], fill=(0, 0, 0))
        draw.text((c * tw + 8, r * th + 7), f"F{i+1:02d}  {t:4.1f}s", fill=(255, 255, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="JPEG", quality=92)


def prepare_fit_supervision(
    *,
    repo_root: Path,
    out_dir: Path,
    active_cfg: dict[str, Any],
    s2b_run_dir: Path,
    target_candidates: int = 128,
    ai_pilot_count: int = 12,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    seed: int = 42,
) -> dict[str, Any]:
    """Audit FIT supervision into A–E categories and build 128 candidate + 12 AI pilot manifests."""
    raw_root: Path = active_cfg["paths"]["raw_dataset_root"]
    src_idx_dir: Path = active_cfg["paths"]["source_index_dir"]
    fit_rows = _read_csv(active_cfg["paths"]["fit_manifest"])
    fit_keys = {r["scenario_key"] for r in fit_rows}
    assert len(fit_keys) == 120, f"Expected 120 FIT scenarios, got {len(fit_keys)}"

    wm_rows = _read_csv(active_cfg["paths"]["window_manifest"])
    fit_wm = [r for r in wm_rows if r["scenario_key"] in fit_keys and r["extraction_status"] == "EXTRACTED"]
    assert len(fit_wm) == 2064, f"Expected 2064 FIT extracted windows, got {len(fit_wm)}"
    videos_all = _read_csv(src_idx_dir / "videos.csv")
    fit_videos = [v for v in videos_all if v["scenario_key"] in fit_keys]
    videos_by_key = {v["video_key"]: v for v in fit_videos}
    anns = [r for r in _read_csv(src_idx_dir / "annotations.csv") if r["scenario_key"] in fit_keys]

    # Load Stage 2B FIT-only VQA (never touch DEV/CAL/VAL!)
    fit_refs = {
        r["sample_id"]: r
        for r in (json.loads(ln) for ln in (s2b_run_dir / "private/fit/references.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    fit_inps = {
        r["sample_id"]: r
        for r in (json.loads(ln) for ln in (s2b_run_dir / "native_vqa/fit/inputs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip())
    }
    fit_lin = [r for r in _read_csv(s2b_run_dir / "private/lineage.csv") if r["role"] == "FIT"]

    # Map native FIT camera-window VQA cues by video_key + window_key
    vk_by_wk = {r["window_key"]: r["video_key"] for r in fit_wm}
    fov_by_win: dict[str, str] = {}
    act_by_win: dict[str, str] = {}
    fov_by_vid: dict[str, list[str]] = defaultdict(list)
    act_by_vid: dict[str, list[str]] = defaultdict(list)
    for lr in fit_lin:
        sid = lr["sample_id"]
        if sid not in fit_inps or sid not in fit_refs:
            continue
        q = fit_inps[sid]["question"].lower()
        ans = fit_refs[sid]["normalized_answer_text"]
        wk = lr["window_key"]
        vk = vk_by_wk.get(wk, "")
        if not vk:
            continue
        if "field of view" in q:
            fov_by_win[wk] = ans
            fov_by_vid[vk].append(ans)
        elif "action taken by vehicle" in q:
            act_by_win[wk] = ans
            act_by_vid[vk].append(ans)

    # Weak camera-specific cue counts (window-level)
    weak_conflict_wins = [
        wk for wk, act in act_by_win.items()
        if act in EXPLICIT_CONFLICT_ACTIONS and fov_by_win.get(wk) == "Pedestrian is visible"
    ]
    weak_not_vis_wins = [wk for wk, fov in fov_by_win.items() if fov == "Pedestrian is not visible"]
    ordinary_vis_wins = [
        wk for wk, act in act_by_win.items()
        if act not in EXPLICIT_CONFLICT_ACTIONS and fov_by_win.get(wk) == "Pedestrian is visible"
    ]

    # Stage 2B disposition counts for FIT
    qa_disp = [r for r in _read_csv(s2b_run_dir / "private/qa_dispositions.csv") if r.get("role") == "FIT"]
    disp_counts = dict(Counter(r["disposition"] for r in qa_disp))

    # Build supervision inventory A–E
    bbox_ped_nonempty = sum(1 for r in anns if r["family"] == "bbox_pedestrian" and r["mapping_status"] == "PRESENT_NONEMPTY")
    bbox_veh_nonempty = sum(1 for r in anns if r["family"] == "bbox_vehicle" and r["mapping_status"] == "PRESENT_NONEMPTY")
    inv_summary = {
        "fit_scenarios": len(fit_keys),
        "fit_extracted_windows": len(fit_wm),
        "fit_videos": len(fit_videos),
        "fit_views": dict(Counter(v["view_type"] for v in fit_videos)),
        "fit_scene_kinds": dict(Counter(r["scene_kind"] for r in fit_rows)),
        "category_A_directly_verified_camera_stance": {
            "count": 0,
            "note": "No human-verified camera-level stance labels exist on FIT yet.",
        },
        "category_B_auxiliary_visual_supervision": {
            "ready_native_vqa_pairs": len(fit_inps),
            "ready_native_vqa_scenarios": len({r["scenario_key"] for r in fit_lin if r["sample_id"] in fit_inps}),
            "ready_native_vqa_views": dict(Counter(r["view_type"] for r in fit_lin if r["sample_id"] in fit_inps)),
            "bbox_pedestrian_nonempty_files": bbox_ped_nonempty,
            "bbox_vehicle_nonempty_files": bbox_veh_nonempty,
            "note": "Useful for auxiliary actor visibility, relative position, distance, and vehicle action tasks — not direct stance labels.",
        },
        "category_C_defensible_weak_cues": {
            "vehicle_view_explicit_conflict_and_ped_visible_windows": len(weak_conflict_wins),
            "vehicle_view_ped_not_visible_windows": len(weak_not_vis_wins),
            "vehicle_view_ordinary_action_and_ped_visible_windows": len(ordinary_vis_wins),
            "note": "Weak camera-specific cues only (human_confirmed=false). Never substitute automatically for verified ground truth.",
        },
        "category_D_ai_assisted_provisional": {
            "pilot_budget": ai_pilot_count,
            "note": "Stored separately under ai_provisional/ with human_confirmed=false. Never merged into reviewer_A/reviewer_B.",
        },
        "category_E_unusable_or_ambiguous": {
            "fit_vqa_dispositions": disp_counts,
            "note": "Shared multi-camera overhead VQA/captions, nonvisual/future QA, unresolved offsets, quarantined windows, staged/normal folder names alone, and bbox overlap alone.",
        },
    }

    # Build deterministic, diverse 128-item FIT training candidate pool (video-level full_video_16_high + short-window link)
    # Prioritize: 1) vehicle_view explicit conflict cues, 2) vehicle_view ped-not-visible cues,
    # 3) vehicle_view ordinary action cues, 4) normal_trimmed both views, 5) overhead_view staged (requiring visual verification).
    fit_vids_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for v in fit_videos:
        fit_vids_by_sc[v["scenario_key"]].append(v)

    wm_by_vk: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in fit_wm:
        wm_by_vk[r["video_key"]].append(r)

    def _vid_cue(vk: str, sk: str) -> tuple[str, str, str]:
        acts = act_by_vid.get(vk, [])
        fovs = fov_by_vid.get(vk, [])
        kind = videos_by_key[vk]["scene_kind"]
        if any(a in EXPLICIT_CONFLICT_ACTIONS for a in acts) and ("Pedestrian is visible" in fovs):
            return ("C_weak_conflict_cue", "supports_candidate_needs_confirm", next(a for a in acts if a in EXPLICIT_CONFLICT_ACTIONS))
        if fovs and all(f == "Pedestrian is not visible" for f in fovs):
            return ("C_weak_not_visible_cue", "not_visible_candidate_needs_confirm", "all_windows_ped_not_visible")
        if kind == "normal_trimmed":
            return ("unlabeled_normal_trimmed", "needs_human_review", "normal_trimmed_never_auto_contradicts")
        if any(a not in EXPLICIT_CONFLICT_ACTIONS for a in acts) and ("Pedestrian is visible" in fovs):
            return ("B_ordinary_action_needs_review", "needs_human_review", acts[0])
        return ("E_shared_overhead_needs_review", "needs_human_review", "no_camera_specific_conflict_vqa")

    all_fit_candidates: list[dict[str, Any]] = []
    for vk, v in sorted(videos_by_key.items()):
        if vk not in wm_by_vk:
            continue
        sk = v["scenario_key"]
        cue_cat, provisional_bucket, cue_detail = _vid_cue(vk, sk)
        all_fit_candidates.append({
            "candidate_id": _opaque_id("fc", vk),
            "scenario_key": sk,
            "video_key": vk,
            "rel_video_path": v["rel_video_path"],
            "view_type": v["view_type"],
            "scene_kind": v["scene_kind"],
            "duration_sec": round(float(v.get("container_duration_sec") or 0.0), 3),
            "eligible_native_windows": len(wm_by_vk[vk]),
            "mixed_duration_modes": "full_video_16_high|context_4s_8_high",
            "supervision_category": cue_cat,
            "provisional_bucket": provisional_bucket,
            "cue_detail": cue_detail,
            "verified_stance": "",
            "human_confirmed": False,
            "requires_human_verification": True,
        })

    # Balanced deterministic pick up to 128 across distinct FIT scenarios (no forced class balance!)
    def _sort_key(c: dict[str, Any]) -> str:
        return hashlib.sha256(f"{seed}::fit_cand::{c['video_key']}".encode("utf-8")).hexdigest()

    buckets = {
        "vv_conflict": sorted([c for c in all_fit_candidates if c["view_type"] == "vehicle_view" and c["supervision_category"] == "C_weak_conflict_cue"], key=_sort_key),
        "vv_not_vis": sorted([c for c in all_fit_candidates if c["view_type"] == "vehicle_view" and c["supervision_category"] == "C_weak_not_visible_cue"], key=_sort_key),
        "vv_normal": sorted([c for c in all_fit_candidates if c["view_type"] == "vehicle_view" and c["scene_kind"] == "normal_trimmed"], key=_sort_key),
        "vv_ordinary": sorted([c for c in all_fit_candidates if c["view_type"] == "vehicle_view" and c["supervision_category"] == "B_ordinary_action_needs_review"], key=_sort_key),
        "ov_normal": sorted([c for c in all_fit_candidates if c["view_type"] == "overhead_view" and c["scene_kind"] == "normal_trimmed"], key=_sort_key),
        "ov_staged": sorted([c for c in all_fit_candidates if c["view_type"] == "overhead_view" and c["scene_kind"] == "staged"], key=_sort_key),
    }
    selected: list[dict[str, Any]] = []
    seen_vks: set[str] = set()
    # First pick one camera per bucket quota prioritizing distinct scenarios
    plan_order = [
        ("vv_conflict", 30),
        ("vv_not_vis", 12),
        ("vv_normal", 22),
        ("ov_normal", 22),
        ("ov_staged", 32),
        ("vv_ordinary", 10),
    ]
    used_sc_per_view: set[tuple[str, str]] = set()
    for bname, limit in plan_order:
        taken = 0
        for c in buckets[bname]:
            if c["video_key"] in seen_vks:
                continue
            key_sv = (c["scenario_key"], c["view_type"])
            if key_sv in used_sc_per_view:
                continue
            selected.append(c)
            seen_vks.add(c["video_key"])
            used_sc_per_view.add(key_sv)
            taken += 1
            if taken >= limit or len(selected) >= target_candidates:
                break
    # Top up remaining slots deterministically if below target_candidates
    if len(selected) < target_candidates:
        for c in sorted(all_fit_candidates, key=_sort_key):
            if c["video_key"] in seen_vks:
                continue
            if (c["scenario_key"], c["view_type"]) in used_sc_per_view:
                continue
            selected.append(c)
            seen_vks.add(c["video_key"])
            used_sc_per_view.add((c["scenario_key"], c["view_type"]))
            if len(selected) >= target_candidates:
                break

    tc_dir = out_dir / "training_candidates"
    tc_dir.mkdir(parents=True, exist_ok=True)
    with (tc_dir / "fit_candidates_128.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(selected[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(selected)
    (tc_dir / "fit_supervision_inventory.json").write_bytes(
        (json.dumps(inv_summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    # Pick 12 representative FIT examples for the AI-assisted pilot (6 vv + 6 ov, distinct scenarios!)
    pilot_pool: list[dict[str, Any]] = []
    pilot_sc_used: set[str] = set()
    for bname, want in (
        ("vv_conflict", 2),
        ("vv_not_vis", 1),
        ("vv_normal", 2),
        ("vv_ordinary", 1),
        ("ov_normal", 3),
        ("ov_staged", 3),
    ):
        taken = 0
        for c in buckets[bname]:
            if c["scenario_key"] in pilot_sc_used:
                continue
            pilot_pool.append(c)
            pilot_sc_used.add(c["scenario_key"])
            taken += 1
            if taken >= want:
                break

    # Extract 16-frame HIGH contact sheets for the 12 FIT AI-assisted pilot examples!
    ai_dir = out_dir / "ai_provisional"
    sheets_dir = ai_dir / "contact_sheets"
    sheets_dir.mkdir(parents=True, exist_ok=True)
    pilot_manifest: list[dict[str, Any]] = []
    for c in pilot_pool[:ai_pilot_count]:
        vinfo = videos_by_key[c["video_key"]]
        mp4 = raw_root / vinfo["rel_video_path"]
        src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
        src_fps = parse_fps_rational(vinfo.get("avg_frame_rate") or vinfo.get("r_frame_rate"))
        pts_list = probe_decoded_frame_pts(mp4, ffprobe_bin=ffprobe_bin)
        med_iv = float(vinfo.get("median_frame_interval_sec") or (1.0 / src_fps))
        s0, s1 = float(pts_list[0]), float(vinfo.get("estimated_display_end_ts") or (pts_list[-1] + med_iv))
        if s1 <= pts_list[-1]:
            s1 = pts_list[-1] + med_iv
        sel = select_uniform_frames(pts_list, s0, s1, 16)
        if not sel["ok"]:
            continue
        sel_indices = [int(s["source_frame_index"]) for s in sel["selected"]]
        sel_pts = [float(s["pts_time_sec"]) for s in sel["selected"]]
        decoded = decode_selected_frames_rgb(mp4, sel_indices, src_w, src_h, ffmpeg_bin=ffmpeg_bin)
        imgs = [decoded[i] for i in sel_indices]
        t0 = sel_pts[0]
        rel_pts = [round(t - t0, 3) for t in sel_pts]
        sheet_p = sheets_dir / f"{c['candidate_id']}.jpg"
        _build_contact_sheet(imgs, rel_pts, sheet_p)
        # Also save 16 frames only for inspection? Contact sheet suffices — keeps disk tiny!
        decoded.clear()
        pilot_manifest.append({
            "candidate_id": c["candidate_id"],
            "representation": "T6_FULL_VIDEO_16_HIGH",
            "duration_sec": round(s1 - s0, 3),
            "view_type_private": c["view_type"],
            "scene_kind_private": c["scene_kind"],
            "weak_cue_private": c["cue_detail"],
            "source_frame_indices": sel_indices,
            "frame_pts_sec": rel_pts,
            "contact_sheet": sheet_p.relative_to(out_dir).as_posix(),
        })

    (ai_dir / "pilot_12_manifest.json").write_bytes(
        (json.dumps(pilot_manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    )
    return {
        "inventory": inv_summary,
        "selected_candidates": len(selected),
        "selected_distinct_scenarios": len({c["scenario_key"] for c in selected}),
        "selected_by_view": dict(Counter(c["view_type"] for c in selected)),
        "selected_by_kind": dict(Counter(c["scene_kind"] for c in selected)),
        "selected_by_supervision_category": dict(Counter(c["supervision_category"] for c in selected)),
        "ai_pilot_prepared": len(pilot_manifest),
    }
