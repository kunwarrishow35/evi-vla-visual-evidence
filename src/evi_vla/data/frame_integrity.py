"""JPEG decode verification, metadata stripping check, and duplication diagnostics."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def compute_image_stats_and_verify(
    jpeg_path: Path,
    expected_width: int = 448,
    expected_height: int = 252,
) -> dict[str, Any]:
    """Reopen and fully decode a saved JPEG; check RGB, dimensions, metadata, pixels."""
    if not jpeg_path.is_file():
        return {"ok": False, "error": "file_missing"}
    size_bytes = jpeg_path.stat().st_size
    if size_bytes == 0:
        return {"ok": False, "error": "zero_byte_jpeg"}

    raw_bytes = jpeg_path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()

    # Check for EXIF / JPEG comment segments (APP1=FFE1, COM=FFFE)
    has_exif = b"Exif\x00\x00" in raw_bytes[:4096]
    has_comment = b"\xff\xfe" in raw_bytes[:4096]

    try:
        with Image.open(jpeg_path) as im:
            im.load()
            mode = im.mode
            w, h = im.size
            exif_len = len(im.getexif())
            info_keys = sorted(k for k in im.info.keys() if k not in ("jfif", "jfif_version", "jfif_unit", "jfif_density", "progressive", "progression"))
            if mode != "RGB":
                return {"ok": False, "error": f"unexpected_mode:{mode}"}
            if w != expected_width or h != expected_height:
                return {"ok": False, "error": f"unexpected_size:{w}x{h}"}
            arr = np.asarray(im, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"decode_error:{exc}"}

    pixel_sha = hashlib.sha256(arr.tobytes()).hexdigest()
    # Luminance (BT.601)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    mean_brightness = float(gray.mean())
    std_brightness = float(gray.std())
    # Fast discrete Laplacian variance for sharpness diagnostic (no extra dependency)
    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness_lap_var = float(lap.var())

    return {
        "ok": True,
        "error": "",
        "file_size_bytes": size_bytes,
        "file_sha256": file_sha,
        "pixel_sha256": pixel_sha,
        "width": w,
        "height": h,
        "mode": mode,
        "mean_brightness": round(mean_brightness, 3),
        "std_brightness": round(std_brightness, 3),
        "sharpness_lap_var": round(sharpness_lap_var, 3),
        "has_exif_metadata": bool(has_exif or exif_len > 0),
        "has_comment_metadata": bool(has_comment),
        "extra_info_keys": info_keys,
    }


def save_clean_rgb_jpeg(
    im: Image.Image,
    dest_path: Path,
    dst_width: int = 448,
    dst_height: int = 252,
    quality: int = 95,
) -> dict[str, Any]:
    """Resize preserving aspect ratio with black padding and save metadata-free RGB JPEG."""
    from .frame_sampling import compute_letterbox_transform

    rgb = im.convert("RGB")
    src_w, src_h = rgb.size
    tf = compute_letterbox_transform(src_w, src_h, dst_width, dst_height)

    if tf["has_padding"]:
        resized = rgb.resize((tf["resized_width"], tf["resized_height"]), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (dst_width, dst_height), (0, 0, 0))
        canvas.paste(resized, (tf["pad_left"], tf["pad_top"]))
        out_im = canvas
    else:
        out_im = rgb.resize((dst_width, dst_height), Image.Resampling.LANCZOS) if (src_w, src_h) != (dst_width, dst_height) else rgb

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    # No exif, no icc_profile, no comment -> clean minimal JPEG
    out_im.save(dest_path, format="JPEG", quality=quality, subsampling=0)
    return tf
