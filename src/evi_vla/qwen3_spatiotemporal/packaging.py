"""Deterministic portable Colab v2 packaging for T1–T7 (Qwen3-VL-4B)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from evi_vla.packaging.colab_pack import (
    sha256_bytes,
    verify_and_safe_extract_zip,
    write_deterministic_zip,
)

INFERENCE_ZIP_NAME = "EVI_VLA_TEMPORAL_DEV_v2.zip"
PRIVATE_ZIP_NAME = "EVI_VLA_TEMPORAL_PRIVATE_v2.zip"
SUMS_NAME = "SHA256SUMS.txt"


def _with_checksums(entries: dict[str, bytes]) -> dict[str, bytes]:
    chk_lines = [f"{sha256_bytes(entries[k])}  {k}" for k in sorted(entries.keys())]
    out = dict(entries)
    out["metadata/checksums.sha256"] = ("\n".join(chk_lines) + "\n").encode("utf-8")
    return out


def build_v2_release_archives(run_dir: Path, release_dir: Path, runtime_py_path: Path) -> dict[str, Any]:
    """Build and verify ``EVI_VLA_TEMPORAL_DEV_v2.zip`` & ``PRIVATE_v2.zip`` + ``SHA256SUMS.txt``."""
    release_dir.mkdir(parents=True, exist_ok=True)
    pub_entries: dict[str, bytes] = {}
    unique_frames: set[str] = set()
    total_visual = 0

    for cid in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        rel_j = f"inputs/{cid.lower()}.jsonl"
        jp = run_dir / rel_j
        pub_entries[rel_j] = jp.read_bytes()
        rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        total_visual += len(rows)
        for r in rows:
            for frel in r["frames"]:
                if frel not in unique_frames:
                    unique_frames.add(frel)
                    fp = run_dir / frel
                    if not fp.is_file():
                        raise FileNotFoundError(f"Missing frame asset: {fp}")
                    pub_entries[frel] = fp.read_bytes()

    for rel_extra in ("inputs/text_only_control.json", "inputs/prompts.json", "inputs/experiment_plan.json"):
        pub_entries[rel_extra] = (run_dir / rel_extra).read_bytes()

    pub_entries["runtime/__init__.py"] = b""
    pub_entries["runtime/qwen3_runtime.py"] = runtime_py_path.read_bytes()

    pub_manifest = {
        "pack_name": "EVI_VLA_TEMPORAL_DEV_v2",
        "model_target": "Qwen/Qwen3-VL-4B-Instruct",
        "split_role": "DEVELOPMENT",
        "active_split_version": "v2.1",
        "total_visual_calls": total_visual,
        "text_only_control_calls": 1,
        "unique_frame_files": len(unique_frames),
        "contains_private_lineage": False,
        "contains_human_reviews": False,
        "contains_stance_labels": False,
    }
    pub_entries["metadata/pack_manifest.json"] = (json.dumps(pub_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    pub_entries["README.md"] = (
        "# EVI-VLA TEMPORAL_DEV_v2\n\n"
        "Answer-free T1–T7 spatiotemporal DEVELOPMENT pack for Qwen/Qwen3-VL-4B-Instruct.\n"
        "Includes standalone runtime/qwen3_runtime.py. Zero private lineage, reviews, or labels.\n"
    ).encode("utf-8")
    pub_entries = _with_checksums(pub_entries)

    inf_zip = release_dir / INFERENCE_ZIP_NAME
    inf_sha = write_deterministic_zip(inf_zip, pub_entries)

    # Round-trip extraction & standalone import check (zero repo dependency!)
    with tempfile.TemporaryDirectory() as td:
        ext_pub = Path(td) / "ext_pub"
        inf_ver = verify_and_safe_extract_zip(inf_zip, ext_pub, expected_sha256=inf_sha, verify_internal_checksums=True)
        ns: dict[str, Any] = {}
        exec((ext_pub / "runtime/qwen3_runtime.py").read_text(encoding="utf-8"), ns)
        loaded = ns["load_public_pack"](ext_pub)
        if loaded["total_visual_calls"] != total_visual:
            raise RuntimeError(f"Standalone pack loader count mismatch: {loaded['total_visual_calls']} != {total_visual}")

    # Private archive (lineage, correspondence, t7 allocations, donor mapping — NO human reviews/labels!)
    priv_entries: dict[str, bytes] = {}
    for fp in sorted((run_dir / "private").rglob("*")):
        if fp.is_file():
            priv_entries[fp.relative_to(run_dir).as_posix()] = fp.read_bytes()
    priv_entries["metadata/private_manifest.json"] = (json.dumps({
        "pack_name": "EVI_VLA_TEMPORAL_PRIVATE_v2",
        "contains_human_reviews": False,
        "contains_fabricated_labels": False,
        "note": "Do NOT mount or open inside model inference cells.",
    }, indent=2, sort_keys=True) + "\n").encode("utf-8")
    priv_entries = _with_checksums(priv_entries)

    priv_zip = release_dir / PRIVATE_ZIP_NAME
    priv_sha = write_deterministic_zip(priv_zip, priv_entries)
    with tempfile.TemporaryDirectory() as td:
        priv_ver = verify_and_safe_extract_zip(priv_zip, Path(td) / "ext_priv", expected_sha256=priv_sha, verify_internal_checksums=True)

    sums_p = release_dir / SUMS_NAME
    sums_p.write_bytes(f"{inf_sha}  {INFERENCE_ZIP_NAME}\n{priv_sha}  {PRIVATE_ZIP_NAME}\n".encode("utf-8"))

    return {
        "inference_zip": {
            "path": str(inf_zip),
            "sha256": inf_sha,
            "size_bytes": inf_zip.stat().st_size,
            "entries": len(pub_entries),
            "unique_frame_files": len(unique_frames),
            "verified": inf_ver,
        },
        "private_zip": {
            "path": str(priv_zip),
            "sha256": priv_sha,
            "size_bytes": priv_zip.stat().st_size,
            "entries": len(priv_entries),
            "verified": priv_ver,
        },
        "sums_file": str(sums_p),
    }
