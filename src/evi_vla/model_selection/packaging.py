"""Deterministic Colab packaging for Stage 3D MODEL_SELECTION_DEV_v1."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from evi_vla.packaging.colab_pack import (
    sha256_bytes,
    verify_and_safe_extract_zip,
    write_deterministic_zip,
)

from .review_app import export_reviews_and_disagreements

INFERENCE_ZIP_NAME = "EVI_VLA_MODEL_SELECTION_DEV_v1.zip"
PRIVATE_ZIP_NAME = "EVI_VLA_MODEL_SELECTION_PRIVATE_v1.zip"
SUMS_NAME = "SHA256SUMS.txt"

STANDALONE_MS_RUNTIME_PY = '''"""Standalone portable loader for EVI-VLA MODEL_SELECTION_DEV_v1."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ALLOWED_KEYS_A = frozenset({
    "sample_id", "task_type", "system_prompt", "user_prompt_visual",
    "user_prompt_text_only", "question", "choices", "allowed_choices",
    "frames_low", "frames_high",
})
ALLOWED_KEYS_B = frozenset({
    "sample_id", "task_type", "hypothesis_id", "allowed_choices",
    "answer_mapping", "prompts", "frames_low", "frames_high",
})


def load_track_a(pack_root: Path | str) -> list[dict[str, Any]]:
    p = Path(pack_root) / "inputs/track_a_native_vqa_48.jsonl"
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows:
        extra = set(r) - ALLOWED_KEYS_A
        if extra:
            raise ValueError(f"Forbidden keys in Track A record: {sorted(extra)}")
    return rows


def load_track_b(pack_root: Path | str) -> list[dict[str, Any]]:
    p = Path(pack_root) / "inputs/track_b_verification_24.jsonl"
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for r in rows:
        extra = set(r) - ALLOWED_KEYS_B
        if extra:
            raise ValueError(f"Forbidden keys in Track B record: {sorted(extra)}")
    return rows
'''


def _with_internal_checksums(entries: dict[str, bytes]) -> dict[str, bytes]:
    chk_lines = [f"{sha256_bytes(entries[k])}  {k}" for k in sorted(entries.keys())]
    out = dict(entries)
    out["metadata/checksums.sha256"] = ("\n".join(chk_lines) + "\n").encode("utf-8")
    return out


def build_inference_archive(run_dir: Path, release_dir: Path) -> dict[str, Any]:
    """Build answer-free, deduplicated ``EVI_VLA_MODEL_SELECTION_DEV_v1.zip``."""
    entries: dict[str, bytes] = {}
    ta_p = run_dir / "inputs/track_a_native_vqa_48.jsonl"
    tb_p = run_dir / "inputs/track_b_verification_24.jsonl"
    pr_p = run_dir / "inputs/verification_prompts.json"

    ta_rows = [json.loads(ln) for ln in ta_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tb_rows = [json.loads(ln) for ln in tb_p.read_text(encoding="utf-8").splitlines() if ln.strip()]

    entries["inputs/track_a_native_vqa_48.jsonl"] = ta_p.read_bytes()
    entries["inputs/track_b_verification_24.jsonl"] = tb_p.read_bytes()
    entries["inputs/verification_prompts.json"] = pr_p.read_bytes()
    entries["runtime/__init__.py"] = b""
    entries["runtime/ms_runtime.py"] = STANDALONE_MS_RUNTIME_PY.encode("utf-8")

    # Store every referenced LOW & HIGH image exactly once
    unique_frames: set[str] = set()
    for r in ta_rows + tb_rows:
        for rel in r["frames_low"] + r["frames_high"]:
            if rel in unique_frames:
                continue
            unique_frames.add(rel)
            fp = run_dir / rel
            if not fp.is_file():
                raise FileNotFoundError(f"Missing referenced frame: {fp}")
            entries[rel] = fp.read_bytes()

    low_count = sum(1 for r in unique_frames if r.startswith("frames/low/"))
    high_count = sum(1 for r in unique_frames if r.startswith("frames/high/"))
    manifest = {
        "pack_name": "EVI_VLA_MODEL_SELECTION_DEV_v1",
        "split_role": "DEVELOPMENT",
        "active_split_version": "v2.1",
        "contains_private_references": False,
        "contains_stance_labels": False,
        "counts": {
            "track_a_native_vqa": len(ta_rows),
            "track_b_verification": len(tb_rows),
            "unique_low_images": low_count,
            "unique_high_images": high_count,
        },
        "verification_prompts": ["V0_original", "P1_concise"],
    }
    entries["metadata/pack_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    entries["README.md"] = (
        "# EVI-VLA MODEL_SELECTION_DEV_v1\n\n"
        "Answer-free multi-resolution (448x252 LOW & 896x504 HIGH) DEVELOPMENT evaluation pack.\n"
        "No ground-truth answers, human labels, or scenario metadata are included.\n"
    ).encode("utf-8")

    entries = _with_internal_checksums(entries)
    dest = release_dir / INFERENCE_ZIP_NAME
    digest = write_deterministic_zip(dest, entries)

    # Independent round-trip verification
    with tempfile.TemporaryDirectory() as td:
        ver = verify_and_safe_extract_zip(dest, Path(td) / "verify_inf", expected_sha256=digest, verify_internal_checksums=True)
    return {"zip_path": str(dest), "sha256": digest, "size_bytes": dest.stat().st_size, "entries": len(entries), "verified": ver}


def build_private_archive(run_dir: Path, release_dir: Path) -> dict[str, Any]:
    """Build or rebuild ``EVI_VLA_MODEL_SELECTION_PRIVATE_v1.zip`` independently of frames."""
    priv_dir = run_dir / "private"
    entries: dict[str, bytes] = {}
    for fn in (
        "track_a_references.jsonl",
        "track_a_lineage.csv",
        "track_b_lineage.csv",
        "frame_correspondence.csv",
        "fit_template_majority_model.json",
        "selection_summary.json",
    ):
        fp = priv_dir / fn
        if not fp.is_file():
            raise FileNotFoundError(f"Missing private file: {fp}")
        entries[fn] = fp.read_bytes()

    review_export = export_reviews_and_disagreements(
        run_dir / "review/review_manifest.json",
        run_dir / "review/submissions",
    )
    entries["human_verification_labels.json"] = (json.dumps(review_export, indent=2, sort_keys=True) + "\n").encode("utf-8")
    manifest = {
        "pack_name": "EVI_VLA_MODEL_SELECTION_PRIVATE_v1",
        "human_review_status": review_export["status"],
        "human_labels_count": len(review_export["labels"]),
        "disagreements_count": len(review_export["disagreement_case_keys"]),
        "note": "Do NOT mount or open inside model inference cells.",
    }
    entries["metadata/scoring_manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    entries = _with_internal_checksums(entries)

    dest = release_dir / PRIVATE_ZIP_NAME
    digest = write_deterministic_zip(dest, entries)

    with tempfile.TemporaryDirectory() as td:
        ver = verify_and_safe_extract_zip(dest, Path(td) / "verify_priv", expected_sha256=digest, verify_internal_checksums=True)
    return {
        "zip_path": str(dest),
        "sha256": digest,
        "size_bytes": dest.stat().st_size,
        "entries": len(entries),
        "human_review_status": review_export["status"],
        "verified": ver,
    }


def write_sha256sums(release_dir: Path) -> Path:
    lines: list[str] = []
    for name in (INFERENCE_ZIP_NAME, PRIVATE_ZIP_NAME):
        fp = release_dir / name
        if fp.is_file():
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            lines.append(f"{h}  {name}")
    sums_p = release_dir / SUMS_NAME
    sums_p.write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    return sums_p
