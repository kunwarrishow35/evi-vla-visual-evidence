"""Deterministic ZIP packaging, standalone runtime code, and safe archive verification."""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path
from typing import Any

from PIL import Image

FIXED_ZIP_DATE = (2026, 12, 30, 0, 0, 0)

STANDALONE_RUNTIME_PY = '''"""Standalone portable loader & pure prompt renderer for EVI-VLA DEV v1 pack."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from PIL import Image

ALLOWED_KEYS = frozenset({
    "sample_id", "task_type", "prompt_version", "system_prompt",
    "user_prompt", "frames", "allowed_choices", "hypothesis_id", "choices",
})

TEXT_ONLY_VERIFICATION_USER = (
    "No visual frames are supplied.\\n\\n"
    "Candidate hypothesis:\\n"
    "This camera shows a pedestrian and vehicle in conflict\\n"
    "during the supplied interval.\\n\\n"
    "Choose exactly one answer:\\n\\n"
    "A — The visible evidence supports the hypothesis.\\n\\n"
    "B — The relevant interaction is sufficiently visible\\n"
    "and the evidence contradicts the hypothesis.\\n\\n"
    "C — The available visual evidence is insufficient to\\n"
    "determine whether the hypothesis is true.\\n\\n"
    "Return only A, B, or C."
)

FORBIDDEN_PROMPT_TOKENS = (
    "correct_answer", "ground_truth", "staged", "normal_trimmed",
    "phase_", "20230707", "20230728", "20230922", "20230929", "20231006", "20231013",
    "192.168.", "frame_01.jpg", "outputs/", "caption", "bbox", "track_id",
)


def load_pack_inputs(jsonl_path: Path | str) -> list[dict[str, Any]]:
    p = Path(jsonl_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing input manifest: {p}")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        extra = set(obj.keys()) - ALLOWED_KEYS
        if extra:
            raise ValueError(f"Line {i}: forbidden keys {sorted(extra)}")
        sid = obj.get("sample_id", "")
        if not sid or sid in seen:
            raise ValueError(f"Line {i}: invalid/duplicate sample_id {sid!r}")
        seen.add(sid)
        frames = obj.get("frames")
        if not isinstance(frames, list) or len(frames) != 8:
            raise ValueError(f"Line {i}: expected exactly 8 frames")
        rows.append(obj)
    return rows


def render_prompt(record: dict[str, Any], *, include_frames: bool = True) -> dict[str, Any]:
    extra = set(record.keys()) - ALLOWED_KEYS
    if extra:
        raise ValueError(f"Forbidden keys in record: {sorted(extra)}")
    user = record["user_prompt"]
    if not include_frames:
        if record.get("task_type") == "hypothesis_verification":
            user = TEXT_ONLY_VERIFICATION_USER
        else:
            lines = user.splitlines()
            if lines and lines[0].lower().startswith("watch "):
                user = "\\n".join(lines[1:]).lstrip()
    full_txt = (record["system_prompt"] + "\\n" + user).lower()
    for tok in FORBIDDEN_PROMPT_TOKENS:
        if tok in full_txt:
            raise ValueError(f"Leakage token {tok!r} found in rendered prompt")
    if record.get("sample_id", "") and record["sample_id"] in (record["system_prompt"] + "\\n" + user):
        raise ValueError("sample_id leaked into rendered prompt")
    return {
        "system": record["system_prompt"],
        "user": user,
        "frames": list(record["frames"]) if include_frames else [],
        "allowed_choices": list(record["allowed_choices"]),
    }


def validate_pack_frames(records: list[dict[str, Any]], pack_root: Path) -> dict[str, Any]:
    unique_paths: set[str] = set()
    missing: list[str] = []
    invalid: list[str] = []
    refs = 0
    for rec in records:
        for rel in rec["frames"]:
            refs += 1
            unique_paths.add(rel)
            fp = pack_root / rel
            if not fp.is_file():
                missing.append(rel)
                continue
            try:
                with Image.open(fp) as im:
                    if im.mode != "RGB" or im.size != (448, 252):
                        invalid.append(f"{rel}:{im.mode}:{im.size}")
                    im.verify()
            except Exception as exc:
                invalid.append(f"{rel}:{exc}")
    return {
        "frame_references": refs,
        "unique_images": len(unique_paths),
        "missing": sorted(set(missing)),
        "invalid": sorted(set(invalid)),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
'''


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file_stream(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_deterministic_zip(dest: Path, entries: dict[str, bytes]) -> str:
    """Write a bit-for-bit reproducible ZIP archive from ``{posix_path: bytes}``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Validate all entry names strictly
    seen: set[str] = set()
    for name in entries:
        if "\\" in name or name.startswith("/") or ":" in name or ".." in name.split("/"):
            raise ValueError(f"Unsafe ZIP entry path: {name!r}")
        if name in seen:
            raise ValueError(f"Duplicate ZIP entry path: {name!r}")
        seen.add(name)

    with zipfile.ZipFile(dest, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for name in sorted(entries.keys()):
            zi = zipfile.ZipInfo(filename=name, date_time=FIXED_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.create_system = 3  # Unix
            zi.external_attr = 0o100644 << 16
            zf.writestr(zi, entries[name])
    return sha256_file_stream(dest)


def verify_and_safe_extract_zip(
    zip_path: Path,
    dest_dir: Path,
    *,
    expected_sha256: str | None = None,
    verify_internal_checksums: bool = True,
) -> dict[str, Any]:
    """Validate ZIP SHA-256, reject traversal/duplicates/corruption, and safely extract."""
    if not zip_path.is_file():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    actual_sha = sha256_file_stream(zip_path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {zip_path.name}: expected={expected_sha256}, actual={actual_sha}")

    dest_res = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP entry detected: {bad}")
        names = zf.namelist()
        if len(names) != len(set(names)):
            raise ValueError("Duplicate entries detected in ZIP archive")
        for n in names:
            if "\\" in n or n.startswith("/") or ":" in n or ".." in n.split("/"):
                raise ValueError(f"Unsafe archive entry path: {n!r}")
            target = (dest_res / n).resolve()
            try:
                target.relative_to(dest_res)
            except ValueError as exc:
                raise ValueError(f"Archive entry escapes target dir: {n!r}") from exc

        dest_res.mkdir(parents=True, exist_ok=True)
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest_res / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(info.filename))

    chk_ok = 0
    if verify_internal_checksums:
        chk_p = dest_res / "metadata/checksums.sha256"
        if not chk_p.is_file():
            raise ValueError("Missing internal metadata/checksums.sha256")
        for ln in chk_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            exp, rel = ln.split("  ", 1)
            fp = dest_res / rel
            if not fp.is_file() or sha256_file_stream(fp) != exp:
                raise ValueError(f"Extracted payload checksum failed for {rel}")
            chk_ok += 1

    return {"zip_sha256": actual_sha, "entries_extracted": len(names), "internal_checksums_ok": chk_ok}
