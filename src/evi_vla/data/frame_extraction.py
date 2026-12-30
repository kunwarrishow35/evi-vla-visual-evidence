"""Single-pass per-video FFmpeg frame decoding & clean JPEG pack writer."""
from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from .frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg
from .frame_sampling import BASELINE_HEIGHT, BASELINE_JPEG_QUALITY, BASELINE_WIDTH


def decode_selected_frames_rgb(
    video_path: Path,
    frame_indices: list[int],
    width: int,
    height: int,
    ffmpeg_bin: str = "ffmpeg",
) -> dict[int, Image.Image]:
    """Decode only the requested 0-based source frame indices in ONE FFmpeg pass.

    Streams raw RGB24 frames directly through stdout pipe — zero intermediate
    files written to disk, bounded memory (only requested frames kept).
    """
    unique_sorted = sorted(set(frame_indices))
    if not unique_sorted:
        return {}

    select_expr = "+".join(f"eq(n\\,{idx})" for idx in unique_sorted)
    cmd = [
        ffmpeg_bin,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select={select_expr}",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, timeout=180, check=False)
    if proc.returncode != 0:
        err_msg = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed ({proc.returncode}): {err_msg[:300]}")

    frame_byte_size = width * height * 3
    buf = proc.stdout
    expected_bytes = frame_byte_size * len(unique_sorted)
    if len(buf) != expected_bytes:
        raise RuntimeError(
            f"ffmpeg rawvideo byte mismatch for {video_path.name}: "
            f"got {len(buf)} bytes, expected {expected_bytes} ({len(unique_sorted)} frames of {width}x{height})"
        )

    decoded: dict[int, Image.Image] = {}
    for pos, src_idx in enumerate(unique_sorted):
        start = pos * frame_byte_size
        end = start + frame_byte_size
        im = Image.frombytes("RGB", (width, height), buf[start:end])
        decoded[src_idx] = im
    return decoded


def extract_windows_for_video(
    *,
    video_path: Path,
    src_width: int,
    src_height: int,
    window_plans: list[dict[str, Any]],
    frames_root: Path,
    ffmpeg_bin: str = "ffmpeg",
    dst_width: int = BASELINE_WIDTH,
    dst_height: int = BASELINE_HEIGHT,
    jpeg_quality: int = BASELINE_JPEG_QUALITY,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Extract, save, and verify all planned windows for ONE physical source video."""
    needed_indices = [
        sel["source_frame_index"]
        for wp in window_plans
        for sel in wp["selected"]
    ]
    decoded_map = decode_selected_frames_rgb(video_path, needed_indices, src_width, src_height, ffmpeg_bin)

    frame_records: list[dict[str, Any]] = []
    window_results: list[dict[str, Any]] = []

    for wp in window_plans:
        case_id = wp["opaque_case_id"]
        case_dir = frames_root / case_id
        win_ok = True
        win_err = ""
        saved_paths: list[str] = []
        per_win_records: list[dict[str, Any]] = []

        for sel in wp["selected"]:
            slot = sel["slot_1based"]
            src_idx = sel["source_frame_index"]
            fname = f"frame_{slot:02d}.jpg"
            dest = case_dir / fname
            rel_dest = f"frames/{case_id}/{fname}"
            tf = save_clean_rgb_jpeg(decoded_map[src_idx], dest, dst_width, dst_height, jpeg_quality)
            ver = compute_image_stats_and_verify(dest, dst_width, dst_height)
            if not ver["ok"]:
                win_ok = False
                win_err = f"slot_{slot}:{ver['error']}"
            saved_paths.append(rel_dest)
            per_win_records.append({
                "opaque_case_id": case_id,
                "window_key": wp["window_key"],
                "video_key": wp["video_key"],
                "scenario_key": wp["scenario_key"],
                "split": wp["split"],
                "scene_kind": wp["scene_kind"],
                "view_type": wp["view_type"],
                "camera_id": wp["camera_id"],
                "slot_1based": slot,
                "rel_frame_path": rel_dest,
                "source_frame_index": src_idx,
                "pts_time_sec": sel["pts_time_sec"],
                "relative_time_sec": sel["relative_time_sec"],
                "target_time_sec": sel["target_time_sec"],
                "sampling_error_sec": sel["sampling_error_sec"],
                "src_width": tf["src_width"],
                "src_height": tf["src_height"],
                "dst_width": tf["dst_width"],
                "dst_height": tf["dst_height"],
                "scale_x": tf["scale_x"],
                "scale_y": tf["scale_y"],
                "pad_left": tf["pad_left"],
                "pad_top": tf["pad_top"],
                "pad_right": tf["pad_right"],
                "pad_bottom": tf["pad_bottom"],
                "has_padding": tf["has_padding"],
                "jpeg_quality": jpeg_quality,
                "decode_ok": ver["ok"],
                "decode_error": ver["error"],
                "file_size_bytes": ver.get("file_size_bytes", 0),
                "file_sha256": ver.get("file_sha256", ""),
                "pixel_sha256": ver.get("pixel_sha256", ""),
                "mean_brightness": ver.get("mean_brightness", ""),
                "std_brightness": ver.get("std_brightness", ""),
                "sharpness_lap_var": ver.get("sharpness_lap_var", ""),
                "has_exif_metadata": ver.get("has_exif_metadata", False),
                "has_comment_metadata": ver.get("has_comment_metadata", False),
            })

        frame_records.extend(per_win_records)
        distinct_src = len({r["source_frame_index"] for r in per_win_records})
        distinct_px = len({r["pixel_sha256"] for r in per_win_records if r["pixel_sha256"]})
        window_results.append({
            "window_key": wp["window_key"],
            "opaque_case_id": case_id,
            "extraction_ok": win_ok and len(per_win_records) == 8 and distinct_src == 8,
            "extraction_error": win_err,
            "extracted_frame_count": len(per_win_records),
            "distinct_source_frames": distinct_src,
            "distinct_pixel_frames": distinct_px,
            "frame_paths": saved_paths,
        })

    # Release decoded full-res images promptly
    decoded_map.clear()
    return frame_records, window_results
