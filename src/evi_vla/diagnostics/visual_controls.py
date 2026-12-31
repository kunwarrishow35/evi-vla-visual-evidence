"""Deterministic visual and temporal controls for Stage 3C Experiments D5 and D6."""
from __future__ import annotations

import hashlib
import random
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

EXPECTED_NUM_FRAMES = 8
EXPECTED_FRAME_SIZE = (448, 252)


def build_donor_mapping(pair_metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build deterministic camera-matched cross-scenario donor mapping (no self-pair).

    With identical prompts across all 12 CONTEXT_4S_8 cases, every donor maps to an
    existing baseline ``E`` record, enabling zero redundant GPU calls.
    """
    if not pair_metadata:
        raise ValueError("pair_metadata must not be empty")
    by_view: dict[str, list[dict[str, Any]]] = {}
    for row in pair_metadata:
        vt = row.get("view_type", "unknown")
        by_view.setdefault(vt, []).append(row)

    mappings: list[dict[str, Any]] = []
    for vt in sorted(by_view.keys()):
        group = sorted(by_view[vt], key=lambda r: (r["pair_id"], r["sample_id_context4s8"]))
        if len(group) < 2:
            raise ValueError(f"View type {vt!r} has fewer than 2 cases; cannot form cross-scenario donors")
        n = len(group)
        for i, src in enumerate(group):
            donor = group[(i + 1) % n]
            if donor["pair_id"] == src["pair_id"] or donor["sample_id_context4s8"] == src["sample_id_context4s8"]:
                raise ValueError(f"Self-pair donor detected for {src['pair_id']}")
            mappings.append({
                "pair_id": src["pair_id"],
                "sample_id_context4s8": src["sample_id_context4s8"],
                "donor_pair_id": donor["pair_id"],
                "donor_sample_id_context4s8": donor["sample_id_context4s8"],
                "view_type": vt,
                "donor_view_type": donor["view_type"],
                "reuses_baseline_E": True,
            })

    mappings.sort(key=lambda m: (m["pair_id"], m["sample_id_context4s8"]))
    src_ids = [m["sample_id_context4s8"] for m in mappings]
    donor_ids = [m["donor_sample_id_context4s8"] for m in mappings]
    if len(set(src_ids)) != len(pair_metadata) or set(src_ids) != set(donor_ids):
        raise ValueError("Donor mapping is not a valid derangement over all pairs")
    return mappings


def build_repeated_frame_indices(num_frames: int = EXPECTED_NUM_FRAMES, repeat_index: int = 3) -> list[int]:
    """Return fixed zero-based repeated-frame index list (default: frame 3 repeated 8 times)."""
    if not (0 <= repeat_index < num_frames):
        raise ValueError(f"repeat_index {repeat_index} out of bounds for num_frames={num_frames}")
    return [int(repeat_index)] * num_frames


def build_deterministic_shuffle_permutation(
    sample_id: str,
    *,
    num_frames: int = EXPECTED_NUM_FRAMES,
    seed: int = 42,
) -> list[int]:
    """Generate a deterministic non-identity permutation of ``range(num_frames)``."""
    identity = list(range(num_frames))
    rng = random.Random(f"stage3c_d6:{int(seed)}:{sample_id}")
    perm = list(identity)
    for _ in range(100):
        rng.shuffle(perm)
        if perm != identity:
            validate_frame_permutation(perm, num_frames=num_frames)
            return perm
    raise RuntimeError(f"Failed to produce non-identity permutation for {sample_id}")


def validate_frame_permutation(perm: list[int], *, num_frames: int = EXPECTED_NUM_FRAMES) -> None:
    if len(perm) != num_frames:
        raise ValueError(f"Permutation length {len(perm)} != {num_frames}")
    if sorted(perm) != list(range(num_frames)):
        raise ValueError(f"Permutation is not a bijection over 0..{num_frames - 1}: {perm}")
    if perm == list(range(num_frames)):
        raise ValueError(f"Identity permutation rejected: {perm}")


def load_control_video_array_rgb(
    pack_dir: Path | str,
    frame_rel_paths: tuple[str, ...] | list[str],
    *,
    control_mode: str = "chronological",
    repeat_index: int = 3,
    frame_permutation: list[int] | None = None,
) -> dict[str, Any]:
    """Load 8 RGB frames under an explicit control mode without mutating source JPEGs.

    Allowed ``control_mode`` values:
    - ``chronological``: original ordered frames ``[0,1,2,3,4,5,6,7]``
    - ``repeated_middle``: single fixed zero-based frame repeated 8 times
    - ``shuffled``: deterministic non-identity permutation of all 8 original frames
    """
    root = Path(pack_dir)
    if len(frame_rel_paths) != EXPECTED_NUM_FRAMES:
        raise ValueError(f"Expected {EXPECTED_NUM_FRAMES} source frames, got {len(frame_rel_paths)}")

    if control_mode == "chronological":
        indices = list(range(EXPECTED_NUM_FRAMES))
    elif control_mode == "repeated_middle":
        indices = build_repeated_frame_indices(EXPECTED_NUM_FRAMES, repeat_index=repeat_index)
    elif control_mode == "shuffled":
        if frame_permutation is None:
            raise ValueError("shuffled control_mode requires explicit frame_permutation")
        validate_frame_permutation(frame_permutation, num_frames=EXPECTED_NUM_FRAMES)
        indices = list(frame_permutation)
    else:
        raise ValueError(f"Unsupported control_mode: {control_mode!r}")

    # Load each referenced original JPEG once (preserving original JPEG bytes untouched)
    loaded_arrays: dict[int, np.ndarray] = {}
    loaded_hashes: dict[int, str] = {}
    for idx in sorted(set(indices)):
        rel = frame_rel_paths[idx]
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frame image: {fp}")
        loaded_hashes[idx] = hashlib.sha256(fp.read_bytes()).hexdigest()
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            if rgb.size != EXPECTED_FRAME_SIZE:
                raise ValueError(f"Unexpected frame size for {rel}: {rgb.size}")
            loaded_arrays[idx] = np.asarray(rgb, dtype=np.uint8)

    ordered_arrays = [loaded_arrays[i] for i in indices]
    ordered_hashes = [loaded_hashes[i] for i in indices]
    video = np.stack(ordered_arrays, axis=0)
    if video.shape != (EXPECTED_NUM_FRAMES, EXPECTED_FRAME_SIZE[1], EXPECTED_FRAME_SIZE[0], 3):
        raise ValueError(f"Unexpected control video shape: {video.shape}")

    return {
        "video": video,
        "control_mode": control_mode,
        "frame_indices_used": indices,
        "frame_jpeg_sha256": ordered_hashes,
        "video_source_sha256": hashlib.sha256("".join(ordered_hashes).encode("utf-8")).hexdigest(),
    }
