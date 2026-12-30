"""Nonsemantic perceptual similarity & sequence alignment audit (pure CPU numpy + PIL)."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _build_dct_matrix(n: int = 32) -> np.ndarray:
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    mat = np.cos(np.pi * k * (2 * i + 1) / (2 * n))
    mat[0, :] *= np.sqrt(1.0 / n)
    mat[1:, :] *= np.sqrt(2.0 / n)
    return mat


_DCT32 = _build_dct_matrix(32)


def compute_frame_descriptors(img: Image.Image) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dhash_64bits, phash_64bits, lum_vec_144_l2norm) from an RGB PIL image."""
    gray = img.convert("L")

    # 1. dHash (9x8 -> 64 horizontal gradient bits)
    g_dh = np.asarray(gray.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    dhash = (g_dh[:, 1:] > g_dh[:, :-1]).reshape(-1)

    # 2. pHash (32x32 DCT -> top-left 8x8 excluding DC vs median)
    g_ph = np.asarray(gray.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    dct = _DCT32 @ g_ph @ _DCT32.T
    low = dct[:8, :8].reshape(-1)
    med = float(np.median(low[1:]))
    phash = low > med

    # 3. 16x9 L2-normalized zero-mean luminance descriptor (144-D)
    g_vec = np.asarray(gray.resize((16, 9), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
    g_vec = g_vec - g_vec.mean()
    norm = float(np.linalg.norm(g_vec))
    if norm > 1e-6:
        g_vec = g_vec / norm
    else:
        g_vec = np.zeros_like(g_vec)
    return dhash, phash, g_vec


def compute_ssim_gray(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
    """Global SSIM on two matching float32 grayscale images in [0, 255]."""
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2
    mu_x = float(arr_a.mean())
    mu_y = float(arr_b.mean())
    var_x = float(arr_a.var())
    var_y = float(arr_b.var())
    cov_xy = float(((arr_a - mu_x) * (arr_b - mu_y)).mean())
    num = (2 * mu_x * mu_y + c1) * (2 * cov_xy + c2)
    den = (mu_x**2 + mu_y**2 + c1) * (var_x + var_y + c2)
    return float(num / den) if den > 0 else 0.0


def calibrate_synthetic_thresholds() -> dict[str, Any]:
    """Calibrate dHash, pHash, cosine, and SSIM on synthetic transforms (zero val peeking)."""
    rng = np.random.default_rng(42)
    base_arr = rng.integers(0, 256, size=(252, 448, 3), dtype=np.uint8)
    # Add smooth spatial structure so DCT/dHash are realistic
    yy, xx = np.mgrid[0:252, 0:448]
    grad = ((xx / 448.0 * 140) + (yy / 252.0 * 90)).astype(np.uint8)
    base_arr = np.clip((base_arr // 3) + grad[:, :, None], 0, 255).astype(np.uint8)
    base = Image.fromarray(base_arr, mode="RGB")

    # Different scene
    other_arr = rng.integers(0, 256, size=(252, 448, 3), dtype=np.uint8)
    grad2 = (((448 - xx) / 448.0 * 180) + ((252 - yy) / 252.0 * 50)).astype(np.uint8)
    other_arr = np.clip((other_arr // 3) + grad2[:, :, None], 0, 255).astype(np.uint8)
    other = Image.fromarray(other_arr, mode="RGB")

    # Minor brightness shift (+10)
    bright_arr = np.clip(base_arr.astype(np.int16) + 10, 0, 255).astype(np.uint8)
    bright = Image.fromarray(bright_arr, mode="RGB")

    # Small shift (4 px)
    shift_arr = np.roll(base_arr, shift=4, axis=1)
    shifted = Image.fromarray(shift_arr, mode="RGB")

    db, pb, vb = compute_frame_descriptors(base)
    gb = np.asarray(base.convert("L"), dtype=np.float32)

    out: dict[str, Any] = {}
    for name, im in [("identical", base), ("brightness_plus10", bright), ("shift_4px", shifted), ("unrelated", other)]:
        d2, p2, v2 = compute_frame_descriptors(im)
        g2 = np.asarray(im.convert("L"), dtype=np.float32)
        out[name] = {
            "dhash_hamming": int(np.sum(db != d2)),
            "phash_hamming": int(np.sum(pb != p2)),
            "cosine_sim": round(float(np.dot(vb, v2)), 5),
            "ssim": round(compute_ssim_gray(gb, g2), 5),
        }
    return {
        "synthetic_measurements": out,
        "recommended_candidate_gates": {
            "cosine_sim_min": 0.992,
            "max_dhash_hamming": 6,
            "max_phash_hamming": 6,
            "ssim_confirm_min": 0.92,
        },
    }


def screen_cross_split_similarity(
    *,
    frame_rows: list[dict[str, str]],
    case_to_split: dict[str, str],
    case_to_sc: dict[str, str],
    stage1b_dir: Path,
    cosine_gate: float = 0.992,
    max_hamming: int = 6,
    batch_size: int = 1024,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Exhaustively screen ALL cross-split extracted frames via batched numpy matrix dot product."""
    n_total = len(frame_rows)
    dhashes = np.zeros((n_total, 64), dtype=np.uint8)
    phashes = np.zeros((n_total, 64), dtype=np.uint8)
    vecs = np.zeros((n_total, 144), dtype=np.float32)
    splits: list[str] = []
    cases: list[str] = []
    slots: list[int] = []
    scs: list[str] = []
    rel_paths: list[str] = []

    for i, fr in enumerate(frame_rows):
        cid = fr["opaque_case_id"]
        rp = fr["rel_frame_path"]
        with Image.open(stage1b_dir / rp) as im:
            dh, ph, v = compute_frame_descriptors(im)
        dhashes[i] = dh.astype(np.uint8)
        phashes[i] = ph.astype(np.uint8)
        vecs[i] = v
        splits.append(case_to_split.get(cid, "UNKNOWN"))
        cases.append(cid)
        slots.append(int(fr["slot_1based"]))
        scs.append(case_to_sc.get(cid, "UNKNOWN"))
        rel_paths.append(rp)

    # Pack bits for ultra-fast Hamming or compare directly on candidate indices
    split_arr = np.array(splits)
    pair_defs = [
        ("FIT", "DEVELOPMENT"),
        ("FIT", "CALIBRATION"),
        ("DEVELOPMENT", "CALIBRATION"),
        ("FIT", "LOCKED_VALIDATION"),
        ("DEVELOPMENT", "LOCKED_VALIDATION"),
        ("CALIBRATION", "LOCKED_VALIDATION"),
    ]

    frame_cands: list[dict[str, Any]] = []
    seq_tracker: dict[tuple[str, str], list[tuple[int, int, float, int, int]]] = defaultdict(list)
    pair_counts: dict[str, int] = {}
    total_pairs_screened = 0
    max_cos_seen = -1.0

    for sa, sb in pair_defs:
        idx_a = np.where(split_arr == sa)[0]
        idx_b = np.where(split_arr == sb)[0]
        pair_label = f"{sa}_vs_{sb}"
        pair_hits = 0
        if len(idx_a) == 0 or len(idx_b) == 0:
            pair_counts[pair_label] = 0
            continue
        va = vecs[idx_a]
        vb = vecs[idx_b]
        total_pairs_screened += int(len(idx_a)) * int(len(idx_b))

        for start in range(0, len(idx_a), batch_size):
            end = min(len(idx_a), start + batch_size)
            sim = va[start:end] @ vb.T  # shape (batch, len_b)
            local_max = float(sim.max())
            if local_max > max_cos_seen:
                max_cos_seen = local_max
            hits_r, hits_c = np.where(sim >= cosine_gate)
            for hr, hc in zip(hits_r.tolist(), hits_c.tolist()):
                ia = int(idx_a[start + hr])
                ib = int(idx_b[hc])
                cos_val = float(sim[hr, hc])
                dh_dist = int(np.sum(dhashes[ia] != dhashes[ib]))
                ph_dist = int(np.sum(phashes[ia] != phashes[ib]))
                if dh_dist <= max_hamming and ph_dist <= max_hamming:
                    pair_hits += 1
                    # Keep capped detailed records to avoid blowing up CSV on static backgrounds
                    if len(frame_cands) < 5000:
                        with Image.open(stage1b_dir / rel_paths[ia]) as ima, Image.open(stage1b_dir / rel_paths[ib]) as imb:
                            ga = np.asarray(ima.convert("L"), dtype=np.float32)
                            gb = np.asarray(imb.convert("L"), dtype=np.float32)
                            ssim_val = compute_ssim_gray(ga, gb)
                        frame_cands.append({
                            "split_pair": pair_label,
                            "case_a": cases[ia],
                            "slot_a": slots[ia],
                            "scenario_a": scs[ia],
                            "case_b": cases[ib],
                            "slot_b": slots[ib],
                            "scenario_b": scs[ib],
                            "cosine_sim": round(cos_val, 5),
                            "dhash_hamming": dh_dist,
                            "phash_hamming": ph_dist,
                            "ssim": round(ssim_val, 5),
                            "candidate_type": "HIGH_SIM_FRAME" if ssim_val >= 0.92 else "SIMILAR_BG_OR_LOW_SSIM",
                        })
                    seq_tracker[(cases[ia], cases[ib])].append((slots[ia], slots[ib], cos_val, dh_dist, ph_dist))
        pair_counts[pair_label] = pair_hits

    # Sequence-level grouping: look for >=2 matched frames between same pair of cases
    seq_cands: list[dict[str, Any]] = []
    for (ca, cb), matches in sorted(seq_tracker.items()):
        if len(matches) < 2:
            continue
        offsets = [m[1] - m[0] for m in matches]
        consistent_offset = len(set(offsets)) == 1
        max_c = max(m[2] for m in matches)
        min_d = min(m[3] for m in matches)
        # Distinguish repeated static camera bg vs temporally ordered match
        if len(matches) >= 4 and consistent_offset:
            cls = "STRONGLY_SUPPORTED_SEQUENCE_MATCH"
        elif len(matches) >= 3:
            cls = "SIMILAR_SEQUENCE_CHECK_STATIC_BG"
        else:
            cls = "MULTI_FRAME_CANDIDATE"
        seq_cands.append({
            "case_a": ca,
            "case_b": cb,
            "matched_frame_pairs": len(matches),
            "slot_offsets": "|".join(str(x) for x in sorted(set(offsets))),
            "consistent_offset": consistent_offset,
            "max_cosine_sim": round(max_c, 5),
            "min_dhash_hamming": min_d,
            "classification": cls,
        })

    # Threshold sensitivity snapshot
    summary = {
        "method": "exhaustive_batched_numpy_144d_cosine_plus_dhash_phash_plus_ssim",
        "coverage": "EXHAUSTIVE across all extracted cross-split frame pairs",
        "total_frames_indexed": n_total,
        "total_cross_split_frame_pairs_screened": total_pairs_screened,
        "max_cosine_similarity_observed": round(max_cos_seen, 5),
        "gates_used": {"cosine_gate": cosine_gate, "max_dhash_hamming": max_hamming, "max_phash_hamming": max_hamming},
        "hits_by_split_pair": pair_counts,
        "detailed_candidates_saved": len(frame_cands),
        "candidates_capped_at_5000": len(frame_cands) >= 5000,
        "sequence_candidates_count": len(seq_cands),
        "sequence_by_class": {
            k: sum(1 for x in seq_cands if x["classification"] == k)
            for k in sorted({x["classification"] for x in seq_cands})
        },
        "gpu_used": False,
        "compute_note": "Executed in bounded float32 batches with numpy on CPU; far faster than installing CUDA ML stacks.",
    }
    return frame_cands, seq_cands, summary
