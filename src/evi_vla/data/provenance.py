"""Deterministic identifiers, streaming checksums, and provenance utilities."""
from __future__ import annotations

import datetime as dt
import hashlib
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

INDEX_VERSION = "v1"


def sha256_file_streaming(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 digest of a file using bounded-memory streaming reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_scenario_key(split: str, canonical_rel_scenario: str) -> str:
    """Stable scenario key preserving split and nested parent directories."""
    norm = canonical_rel_scenario.replace("\\", "/").strip("/")
    return f"{split}/{norm}"


def make_video_key(scenario_key: str, view_type: str, camera_id: str) -> str:
    return f"vid::{scenario_key}/{view_type or 'unknown_view'}/{camera_id or 'unknown_cam'}"


def make_annotation_key(family: str, rel_path: str) -> str:
    norm = rel_path.replace("\\", "/").strip("/")
    return f"ann::{family}::{norm}"


def make_window_key(
    video_key: str,
    phase_label: str,
    phase_index: int,
    annotation_source: str,
) -> str:
    src_tag = sha256_text(annotation_source)[:8]
    lbl = phase_label if phase_label != "" else "unlabeled"
    return f"win::{video_key[5:]}::p{lbl}::i{phase_index}::{src_tag}"


def make_qa_key(
    scenario_key: str,
    scope: str,
    qa_family: str,
    json_pointer: str,
) -> str:
    ptr_hash = sha256_text(json_pointer)[:10]
    clean_ptr = json_pointer.strip("/").replace("/", "_")
    return f"qa::{scenario_key}/{scope}::{qa_family}::{clean_ptr}::{ptr_hash}"


def make_bbox_key(
    category: str,
    scenario_key: str,
    view_type: str,
    camera_id: str,
    rel_path: str = "",
) -> str:
    base = f"bbox::{category}::{scenario_key}/{view_type or 'unknown_view'}/{camera_id or 'unknown_cam'}"
    if rel_path:
        return f"{base}::{sha256_text(rel_path.replace(chr(92), '/'))[:8]}"
    return base


def _get_cmd_first_line(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        out = (proc.stdout or proc.stderr).strip()
        return out.splitlines()[0] if out else "unavailable"
    except (OSError, subprocess.TimeoutExpired):
        return "unavailable"


def collect_provenance(
    *,
    raw_root: Path,
    audit_dir: Path | None,
    out_dir: Path,
    command_str: str,
    source_files: list[Path],
    audit_input_files: list[Path],
    output_files: list[str],
    dataset_revision_hint: str,
    dataset_revision_note: str,
    execution_duration_sec: float,
    decode_mode: str,
) -> dict[str, Any]:
    """Build non-deterministic execution provenance kept outside data tables."""
    code_hashes: dict[str, str] = {}
    repo_root = Path(__file__).resolve().parents[3]
    for sf in sorted(source_files, key=lambda p: str(p)):
        if sf.is_file():
            try:
                rel = sf.resolve().relative_to(repo_root).as_posix()
            except ValueError:
                rel = sf.name
            code_hashes[rel] = sha256_file_streaming(sf)

    audit_hashes: dict[str, str] = {}
    for af in sorted(audit_input_files, key=lambda p: str(p)):
        if af.is_file():
            audit_hashes[af.name] = sha256_file_streaming(af)

    output_hashes: dict[str, str] = {}
    for name in sorted(output_files):
        op = out_dir / name
        if op.is_file():
            output_hashes[name] = sha256_file_streaming(op)

    return {
        "index_version": INDEX_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "ffmpeg_version": _get_cmd_first_line(["ffmpeg", "-version"]),
        "ffprobe_version": _get_cmd_first_line(["ffprobe", "-version"]),
        "cuda_used": False,
        "gpu_used": False,
        "decode_mode": decode_mode,
        "raw_root_rel_hint": raw_root.name,
        "audit_dir_rel_hint": audit_dir.name if audit_dir else "",
        "dataset_revision_hint": dataset_revision_hint,
        "dataset_revision_verification": dataset_revision_note,
        "generation_command": command_str,
        "execution_duration_sec": round(execution_duration_sec, 3),
        "source_code_sha256": code_hashes,
        "input_audit_sha256": audit_hashes,
        "output_file_sha256": output_hashes,
    }


def write_checksums_sha256(out_dir: Path, filenames: list[str]) -> Path:
    """Write deterministic SHA-256 manifest sorted by filename."""
    lines: list[str] = []
    for name in sorted(filenames):
        fp = out_dir / name
        if fp.is_file():
            lines.append(f"{sha256_file_streaming(fp)}  {name}")
    dest = out_dir / "checksums.sha256"
    with dest.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + ("\n" if lines else ""))
    return dest
