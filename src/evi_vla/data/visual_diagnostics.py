"""Diagnostic bbox overlays and neutral training-only contact sheets.

All images created by this module are saved strictly under diagnostics/ and
never enter the clean model-facing frames/ pack.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .frame_extraction import decode_selected_frames_rgb


def _draw_boxes(
    im: Image.Image,
    boxes: list[dict[str, Any]],
    color: tuple[int, int, int],
    label_prefix: str,
) -> Image.Image:
    out = im.copy()
    draw = ImageDraw.Draw(out)
    for b in boxes:
        bbox = b.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        x, y, w, h = (float(v) for v in bbox)
        if w <= 0 or h <= 0:
            continue
        draw.rectangle([x, y, x + w, y + h], outline=color, width=3)
        draw.text((x + 4, max(0, y - 14)), label_prefix, fill=color)
    return out


def generate_bbox_overlays(
    *,
    raw_root: Path,
    overlays_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
) -> list[dict[str, Any]]:
    """Generate original-resolution diagnostic bbox alignment overlays on train examples."""
    overlays_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def _load_by_img(bbox_path: Path) -> dict[int, list[dict[str, Any]]]:
        data = json.loads(bbox_path.read_text(encoding="utf-8-sig"))
        by_id: dict[int, list[dict[str, Any]]] = {}
        for a in data.get("annotations", []):
            iid = a.get("image_id")
            if isinstance(iid, int):
                by_id.setdefault(iid, []).append(a)
        return by_id

    # 1. Representative staged + normal examples (train only!)
    cases = [
        {
            "name": "staged_overhead_ped_veh",
            "video": "videos/train/20230707_12_SN17_T1/overhead_view/20230707_12_SN17_T1_192.168.0.11_1.mp4",
            "ped": "annotations/bbox_annotated/pedestrian/train/20230707_12_SN17_T1/overhead_view/20230707_12_SN17_T1_192.168.0.11_1_bbox.json",
            "veh": "annotations/bbox_annotated/vehicle/train/20230707_12_SN17_T1/overhead_view/20230707_12_SN17_T1_192.168.0.11_1_bbox.json",
            "frame_indices": [100, 250],
        },
        {
            "name": "staged_vehicle_view_ped",
            "video": "videos/train/20230707_12_SN17_T1/vehicle_view/20230707_12_SN17_T1_vehicle_view.mp4",
            "ped": "annotations/bbox_annotated/pedestrian/train/20230707_12_SN17_T1/vehicle_view/20230707_12_SN17_T1_vehicle_view_bbox.json",
            "veh": None,
            "frame_indices": [100, 250],
        },
        {
            "name": "normal_overhead_ped_veh",
            "video": "videos/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/overhead_view/20231013_101813_normal_192.168.0.11_1_event_1.mp4",
            "ped": "annotations/bbox_annotated/pedestrian/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/overhead_view/20231013_101813_normal_192.168.0.11_1_event_1_bbox.json",
            "veh": "annotations/bbox_annotated/vehicle/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/overhead_view/20231013_101813_normal_192.168.0.11_1_event_1_bbox.json",
            "frame_indices": [60, 180],
        },
        {
            "name": "normal_vehicle_view_ped",
            "video": "videos/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/vehicle_view/20231013_101813_normal_192.168.0.11_1_event_1_vehicle_view.mp4",
            "ped": "annotations/bbox_annotated/pedestrian/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/vehicle_view/20231013_101813_normal_192.168.0.11_1_event_1_vehicle_view_bbox.json",
            "veh": None,
            "frame_indices": [60, 180],
        },
        {
            "name": "empty_bbox_example_overhead",
            "video": "videos/train/20230707_17_CY23_T1/overhead_view/20230707_17_CY23_T1_192.168.0.28_2.mp4",
            "ped": "annotations/bbox_annotated/pedestrian/train/20230707_17_CY23_T1/overhead_view/20230707_17_CY23_T1_192.168.0.28_2_bbox.json",
            "veh": None,
            "frame_indices": [60],
        },
    ]

    for c in cases:
        vp = raw_root / c["video"]
        if not vp.is_file():
            continue
        ped_map = _load_by_img(raw_root / c["ped"]) if c["ped"] and (raw_root / c["ped"]).is_file() else {}
        veh_map = _load_by_img(raw_root / c["veh"]) if c["veh"] and (raw_root / c["veh"]).is_file() else {}
        decoded = decode_selected_frames_rgb(vp, c["frame_indices"], 1920, 1080, ffmpeg_bin)
        for fi in c["frame_indices"]:
            im = decoded[fi]
            p_boxes = ped_map.get(fi, [])
            v_boxes = veh_map.get(fi, [])
            im = _draw_boxes(im, p_boxes, (255, 50, 50), "ped")
            im = _draw_boxes(im, v_boxes, (50, 220, 255), "veh")
            out_name = f"{c['name']}_f{fi:04d}.jpg"
            im.save(overlays_dir / out_name, format="JPEG", quality=92)
            results.append({
                "overlay_file": f"diagnostics/bbox_overlays/{out_name}",
                "case_name": c["name"],
                "frame_index": fi,
                "ped_boxes_drawn": len(p_boxes),
                "veh_boxes_drawn": len(v_boxes),
                "resolution": "1920x1080",
            })

    # 2. Ambiguous vehile_view_bbox.json comparison overlays (both candidate cameras!)
    sc_base = "normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2"
    ped_typo = raw_root / f"annotations/bbox_annotated/pedestrian/train/{sc_base}/overhead_view/20231013_114328_normal_192.168.0.28_2_event_2_vehile_view_bbox.json"
    veh_typo = raw_root / f"annotations/bbox_annotated/vehicle/train/{sc_base}/overhead_view/20231013_114328_normal_192.168.0.28_2_event_2_vehile_view_bbox.json"
    cand_videos = [
        ("overhead_cam", raw_root / f"videos/train/{sc_base}/overhead_view/20231013_114328_normal_192.168.0.28_2_event_2.mp4"),
        ("vehicle_cam", raw_root / f"videos/train/{sc_base}/vehicle_view/20231013_114328_normal_192.168.0.28_2_event_2_vehicle_view.mp4"),
    ]
    if ped_typo.is_file() and veh_typo.is_file():
        p_map = _load_by_img(ped_typo)
        v_map = _load_by_img(veh_typo)
        for cand_name, vp in cand_videos:
            if not vp.is_file():
                continue
            decoded = decode_selected_frames_rgb(vp, [0, 12, 26, 80], 1920, 1080, ffmpeg_bin)
            for fi in (0, 12, 26, 80):
                im = decoded[fi]
                p_b = p_map.get(fi, [])
                v_b = v_map.get(fi, [])
                im = _draw_boxes(im, p_b, (255, 50, 50), "typo_ped")
                im = _draw_boxes(im, v_b, (50, 220, 255), "typo_veh")
                out_name = f"ambiguous_vehile_view_on_{cand_name}_f{fi:04d}.jpg"
                im.save(overlays_dir / out_name, format="JPEG", quality=92)
                results.append({
                    "overlay_file": f"diagnostics/bbox_overlays/{out_name}",
                    "case_name": f"ambiguous_vehile_view_on_{cand_name}",
                    "frame_index": fi,
                    "ped_boxes_drawn": len(p_b),
                    "veh_boxes_drawn": len(v_b),
                    "resolution": "1920x1080",
                })
    return results


def generate_contact_sheets(
    *,
    window_manifest_rows: list[dict[str, Any]],
    frame_records_by_case: dict[str, list[dict[str, Any]]],
    outputs_root: Path,
    sheets_dir: Path,
    seed: int = 42,
    per_category: int = 3,
) -> list[str]:
    """Generate deterministic training-only neutral contact sheets (no semantic labels/IDs)."""
    sheets_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    categories = [
        ("staged", "overhead_view"),
        ("staged", "vehicle_view"),
        ("normal_trimmed", "overhead_view"),
        ("normal_trimmed", "vehicle_view"),
    ]
    created: list[str] = []
    for cat_idx, (kind, view) in enumerate(categories, 1):
        pool = [
            w for w in window_manifest_rows
            if w["split"] == "train"
            and w["extraction_status"] == "EXTRACTED"
            and w["scene_kind"] == kind
            and w["view_type"] == view
        ]
        pool.sort(key=lambda w: w["opaque_case_id"])
        if not pool:
            continue
        chosen = rng.sample(pool, min(per_category, len(pool)))
        tile_w, tile_h = 448, 252
        header_h = 28
        cols = 4
        rows_per_case = 2
        row_h = header_h + rows_per_case * tile_h + 12
        sheet = Image.new("RGB", (cols * tile_w, len(chosen) * row_h), (24, 24, 24))
        draw = ImageDraw.Draw(sheet)

        for ci, w in enumerate(chosen):
            cid = w["opaque_case_id"]
            y0 = ci * row_h
            # Neutral opaque case ID only — NO scenario name, phase, caption, category, or answer!
            draw.text((8, y0 + 7), f"case: {cid}", fill=(235, 235, 235))
            frecs = sorted(frame_records_by_case.get(cid, []), key=lambda x: x["slot_1based"])
            for k, fr in enumerate(frecs[:8]):
                fp = outputs_root / fr["rel_frame_path"]
                if not fp.is_file():
                    continue
                with Image.open(fp) as im:
                    tile = im.convert("RGB").resize((tile_w, tile_h))
                cx = (k % cols) * tile_w
                cy = y0 + header_h + (k // cols) * tile_h
                sheet.paste(tile, (cx, cy))
                draw.rectangle([cx + 4, cy + 4, cx + 104, cy + 22], fill=(0, 0, 0))
                draw.text((cx + 8, cy + 7), f"f{k+1:02d} +{fr['relative_time_sec']:.2f}s", fill=(255, 255, 255))

        sheet_name = f"contact_sheet_{cat_idx:02d}.jpg"
        sheet.save(sheets_dir / sheet_name, format="JPEG", quality=90)
        created.append(f"diagnostics/contact_sheets/{sheet_name}")
    return created
