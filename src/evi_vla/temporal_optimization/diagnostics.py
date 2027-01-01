"""Label-independent temporal, motion, spatial, actor-size, and annotation diagnostics."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _gray_bt601(arr_rgb: np.ndarray) -> np.ndarray:
    return (
        0.299 * arr_rgb[:, :, 0].astype(np.float32)
        + 0.587 * arr_rgb[:, :, 1].astype(np.float32)
        + 0.114 * arr_rgb[:, :, 2].astype(np.float32)
    )


def _laplacian_var(gray: np.ndarray) -> float:
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    return float(lap.var())


def estimate_block_flow_pair(
    g0: np.ndarray,
    g1: np.ndarray,
    *,
    block_size: int = 16,
    search_radius: int = 4,
    stride: int = 16,
) -> dict[str, Any]:
    """Deterministic vectorized NumPy block-matching flow + global median compensation.

    Used cleanly without requiring OpenCV in the minimal `.venv`. Reports both raw
    flow magnitude and residual magnitude after subtracting global median camera shift.
    """
    if g0.shape != g1.shape or g0.ndim != 2:
        raise ValueError(f"Incompatible grayscale shapes for flow: {g0.shape} vs {g1.shape}")
    h, w = g0.shape
    ys = list(range(search_radius, h - block_size - search_radius + 1, stride))
    xs = list(range(search_radius, w - block_size - search_radius + 1, stride))
    if not ys or not xs:
        return {"ok": False, "reason": "frame_too_small"}

    # Downscale to 224x126 equivalent if larger so flow is strictly common-scale & fast!
    dxs: list[np.ndarray] = []
    dys: list[np.ndarray] = []
    # Collect patches in vectorized stacks
    ref_patches = np.stack([g0[y:y + block_size, x:x + block_size] for y in ys for x in xs], axis=0)
    n_blocks = ref_patches.shape[0]
    best_sad = np.full((n_blocks,), np.inf, dtype=np.float32)
    best_dx = np.zeros((n_blocks,), dtype=np.float32)
    best_dy = np.zeros((n_blocks,), dtype=np.float32)

    for dy in range(-search_radius, search_radius + 1):
        for dx in range(-search_radius, search_radius + 1):
            cand = np.stack(
                [g1[y + dy:y + dy + block_size, x + dx:x + dx + block_size] for y in ys for x in xs],
                axis=0,
            )
            sad = np.mean(np.abs(ref_patches - cand), axis=(1, 2))
            better = sad < best_sad
            best_sad[better] = sad[better]
            best_dx[better] = float(dx)
            best_dy[better] = float(dy)

    raw_mag = np.sqrt(best_dx ** 2 + best_dy ** 2)
    med_dx = float(np.median(best_dx))
    med_dy = float(np.median(best_dy))
    res_dx = best_dx - med_dx
    res_dy = best_dy - med_dy
    res_mag = np.sqrt(res_dx ** 2 + res_dy ** 2)

    # Inlier fraction within 1.5 px of global median shift (camera-motion stability diagnostic)
    inlier_frac = float(np.mean(res_mag <= 1.5))
    return {
        "ok": True,
        "raw_flow_mean": float(np.mean(raw_mag)),
        "raw_flow_p90": float(np.percentile(raw_mag, 90)),
        "global_shift_mag": float(math.hypot(med_dx, med_dy)),
        "residual_flow_mean": float(np.mean(res_mag)),
        "residual_flow_p90": float(np.percentile(res_mag, 90)),
        "compensation_inlier_frac": inlier_frac,
        "compensation_reliable": bool(inlier_frac >= 0.50),
    }


def compute_sequence_visual_diagnostics(
    frame_paths: list[Path],
    *,
    common_scale: tuple[int, int] = (224, 126),
) -> dict[str, Any]:
    """Compute spatial, duplicate, pixel-diff, and common-scale motion diagnostics for one sequence."""
    if not frame_paths:
        return {"ok": False, "reason": "empty_frame_list"}
    raw_sizes: set[str] = set()
    pixel_hashes: list[str] = []
    brightness_vals: list[float] = []
    contrast_vals: list[float] = []
    raw_sharp_vals: list[float] = []
    common_sharp_vals: list[float] = []
    common_grays: list[np.ndarray] = []

    for fp in frame_paths:
        try:
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                raw_sizes.add(f"{rgb.size[0]}x{rgb.size[1]}")
                arr = np.asarray(rgb, dtype=np.uint8)
                pixel_hashes.append(hashlib.sha256(arr.tobytes()).hexdigest())
                g_raw = _gray_bt601(arr)
                brightness_vals.append(float(g_raw.mean()))
                contrast_vals.append(float(g_raw.std()))
                raw_sharp_vals.append(_laplacian_var(g_raw))

                # Common-scale comparison (448x252 -> 224x126, 896x504 -> 224x126) for fair metrics
                rgb_sm = rgb.resize(common_scale, Image.Resampling.BILINEAR)
                g_sm = _gray_bt601(np.asarray(rgb_sm, dtype=np.uint8))
                common_sharp_vals.append(_laplacian_var(g_sm))
                common_grays.append(g_sm)
        except Exception as exc:
            return {"ok": False, "reason": f"frame_load_error:{fp.name}:{exc}"}

    n = len(frame_paths)
    exact_dup_count = n - len(set(pixel_hashes))
    frame_diffs: list[float] = []
    near_dups = 0
    raw_flows: list[float] = []
    res_flows: list[float] = []
    global_shifts: list[float] = []
    unreliable_comp = 0

    for i in range(n - 1):
        diff = float(np.mean(np.abs(common_grays[i + 1] - common_grays[i])))
        frame_diffs.append(diff)
        if diff < 1.0:
            near_dups += 1
        fl = estimate_block_flow_pair(common_grays[i], common_grays[i + 1])
        if fl.get("ok"):
            raw_flows.append(fl["raw_flow_mean"])
            res_flows.append(fl["residual_flow_mean"])
            global_shifts.append(fl["global_shift_mag"])
            if not fl["compensation_reliable"]:
                unreliable_comp += 1

    # Spatial detail retained beyond LOW resolution: high-freq energy on 448x252 vs native
    return {
        "ok": True,
        "frame_count": n,
        "raw_sizes": sorted(raw_sizes),
        "unique_pixel_frames": len(set(pixel_hashes)),
        "exact_pixel_dup_count": exact_dup_count,
        "exact_pixel_dup_rate": round(exact_dup_count / n, 6),
        "near_dup_pair_count": near_dups,
        "near_dup_pair_rate": round(near_dups / max(1, n - 1), 6),
        "mean_brightness": round(float(statistics.fmean(brightness_vals)), 3),
        "mean_contrast_std": round(float(statistics.fmean(contrast_vals)), 3),
        "raw_sharpness_lap_var": round(float(statistics.fmean(raw_sharp_vals)), 3),
        "common_scale_sharpness_lap_var": round(float(statistics.fmean(common_sharp_vals)), 3),
        "mean_frame_diff_l1": round(float(statistics.fmean(frame_diffs)), 4) if frame_diffs else 0.0,
        "raw_flow_mean_px": round(float(statistics.fmean(raw_flows)), 4) if raw_flows else 0.0,
        "raw_flow_std_px": round(float(statistics.pstdev(raw_flows)), 4) if len(raw_flows) >= 2 else 0.0,
        "residual_flow_mean_px": round(float(statistics.fmean(res_flows)), 4) if res_flows else 0.0,
        "global_shift_mean_px": round(float(statistics.fmean(global_shifts)), 4) if global_shifts else 0.0,
        "unreliable_camera_comp_pairs": unreliable_comp,
    }


def compute_actor_size_diagnostics(
    *,
    raw_root: Path,
    bbox_mappings_csv: Path,
    correspondence_rows: list[dict[str, Any]],
    low_size: tuple[int, int] = (448, 252),
    high_size: tuple[int, int] = (896, 504),
    src_default_size: tuple[int, int] = (1920, 1080),
) -> dict[str, Any]:
    """Privately quantify pedestrian & vehicle bbox sizes at LOW vs HIGH (NEVER exposed to VLM)."""
    with bbox_mappings_csv.open("r", encoding="utf-8", newline="") as fh:
        bm_rows = list(csv.DictReader(fh))
    bbox_by_vkey_cat: dict[tuple[str, str], Path] = {}
    for r in bm_rows:
        if r.get("split") != "train":
            continue
        p = raw_root / r["rel_bbox_path"]
        if p.is_file():
            bbox_by_vkey_cat[(r["video_key"], r["category"])] = p

    # Load JSONs lazily per (video_key, category)
    loaded_cache: dict[tuple[str, str], dict[int, list[list[float]]]] = {}

    def _get_boxes(vkey: str, cat: str) -> dict[int, list[list[float]]] | None:
        key = (vkey, cat)
        if key in loaded_cache:
            return loaded_cache[key]
        fp = bbox_by_vkey_cat.get(key)
        if fp is None:
            return None
        raw = json.loads(fp.read_text(encoding="utf-8"))
        by_img: dict[int, list[list[float]]] = defaultdict(list)
        for ann in raw.get("annotations", []):
            iid = ann.get("image_id")
            bb = ann.get("bbox")
            if isinstance(iid, int) and isinstance(bb, list) and len(bb) == 4:
                by_img[iid].append([float(x) for x in bb])
        loaded_cache[key] = by_img
        return by_img

    stats: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: {"low_h": [], "low_w": [], "high_h": [], "high_w": [], "area_pct": []})
    )
    frame_hits: dict[str, int] = Counter()
    frame_total: dict[str, int] = Counter()

    sw, sh = src_default_size
    lx, ly = low_size[0] / sw, low_size[1] / sh
    hx, hy = high_size[0] / sw, high_size[1] / sh

    for cr in correspondence_rows:
        vkey = cr["video_key"]
        vt = cr["view_type"]
        idx = int(cr["source_frame_index"])
        frame_total[vt] += 1
        for cat in ("pedestrian", "vehicle"):
            bmap = _get_boxes(vkey, cat)
            if not bmap or idx not in bmap:
                continue
            frame_hits[f"{vt}:{cat}"] += 1
            for _, _, bw, bh in bmap[idx]:
                if bw <= 0 or bh <= 0:
                    continue
                b = stats[vt][cat]
                b["low_w"].append(bw * lx)
                b["low_h"].append(bh * ly)
                b["high_w"].append(bw * hx)
                b["high_h"].append(bh * hy)
                b["area_pct"].append(100.0 * (bw * bh) / (sw * sh))

    summary: dict[str, Any] = {}
    for vt in sorted(frame_total.keys()):
        summary[vt] = {"frames_checked": frame_total[vt], "categories": {}}
        for cat in ("pedestrian", "vehicle"):
            b = stats[vt][cat]
            if not b["low_h"]:
                summary[vt]["categories"][cat] = {"frames_with_bbox": 0, "boxes_count": 0}
                continue
            summary[vt]["categories"][cat] = {
                "frames_with_bbox": frame_hits[f"{vt}:{cat}"],
                "boxes_count": len(b["low_h"]),
                "low_height_px": {"median": round(float(statistics.median(b["low_h"])), 2), "min": round(min(b["low_h"]), 2), "max": round(max(b["low_h"]), 2)},
                "high_height_px": {"median": round(float(statistics.median(b["high_h"])), 2), "min": round(min(b["high_h"]), 2), "max": round(max(b["high_h"]), 2)},
                "low_width_px": {"median": round(float(statistics.median(b["low_w"])), 2)},
                "high_width_px": {"median": round(float(statistics.median(b["high_w"])), 2)},
                "area_pct_of_frame": {"median": round(float(statistics.median(b["area_pct"])), 4), "min": round(min(b["area_pct"]), 4)},
            }
    return {
        "private_only": True,
        "note": "Computed strictly offline from legitimate SynWTS DEVELOPMENT bboxes; NEVER exposed to the VLM.",
        "by_view": summary,
    }


def analyze_annotation_compatibility(
    *,
    annotations_csv: Path,
    track_b_scenarios: set[str],
    stage2b_template_catalog_csv: Path | None = None,
) -> dict[str, Any]:
    """Classify existing SynWTS annotation assets for the 24 DEVELOPMENT scenarios."""
    with annotations_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("scenario_key") in track_b_scenarios and r.get("split") == "train"]

    fam_counts: Counter[str] = Counter()
    sc_has_fam: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        fam_counts[r["family"]] += 1
        sc_has_fam[r["scenario_key"]].add(r["family"])

    classifications = {
        "directly_compatible_supervision": [
            "Verified single-camera visual native VQA templates (vehicle_view: FOV, relative distance, relative position, vehicle action)",
        ],
        "potential_auxiliary_task_supervision": [
            "Pedestrian & vehicle bbox_annotated JSONs (offline spatial-visibility / actor-size diagnostics & auxiliary detection checks — never VLM input)",
            "Overhead-view single-camera descriptive VQA items (subject to resolving the known +30.0s offset on normal_trimmed overhead items)",
        ],
        "weak_supervision_candidates": [
            "Narrative captions (describe visible pedestrian/vehicle scene events; require human verification before stance conversion)",
            "Phase boundary annotations (useful for temporal anchor proxies; NOT direct camera stance labels)",
        ],
        "incompatible_scenario_level_metadata": [
            "staged vs normal_trimmed folder membership (cannot be equated to SUPPORTS/CONTRADICTS)",
            "Nonvisual environment VQA (age, height, obstacle dimensions, glasses, cane)",
            "Shared group overhead VQA lacking single-camera visibility guarantees",
        ],
        "potential_target_leakage_risks": [
            "Phase numbers, filenames, camera IDs, scenario names, future-phase outcomes, bbox coordinates, and caption text if exposed to VLM",
        ],
    }

    return {
        "development_scenarios_checked": len(track_b_scenarios),
        "annotation_files_found": len(rows),
        "files_by_family": dict(sorted(fam_counts.items())),
        "scenarios_with_family": {
            fam: sum(1 for sk in track_b_scenarios if fam in sc_has_fam[sk])
            for fam in sorted(fam_counts.keys())
        },
        "classifications": classifications,
        "note": "No sealed CALIBRATION or LOCKED_VALIDATION annotations accessed. No annotations converted to stance ground truth.",
    }
