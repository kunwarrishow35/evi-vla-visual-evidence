"""Safe archive verification, extraction, and inference-pack loading for Stage 3A."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shutil
import stat
import tempfile
import zipfile
from pathlib import Path
from typing import Any

PINNED_INFERENCE_ZIP_SHA256 = "14e5045e35fa9778ea97ff2700c5c75f2da3a7ad6e796470ecda9fcb14471af7"
PINNED_SCORING_ZIP_SHA256 = "02db68d14c5f8a54846b66955b78d685ab189590fcf338ab4c6e4e4aa4a6c385"

INFERENCE_ZIP_NAME = "EVI_VLA_DEV_Inference_v1.zip"
SCORING_ZIP_NAME = "EVI_VLA_DEV_Scoring_Private_v1.zip"

EXPECTED_INFERENCE_ENTRIES = 284
EXPECTED_INTERNAL_CHECKSUMS = 283
EXPECTED_PRIMARY_INPUTS = 36
EXPECTED_PER_TASK = 12
EXPECTED_FRAME_REFS = 288
EXPECTED_UNIQUE_FRAME_PATHS = 272
EXPECTED_UNIQUE_FRAME_SHA256 = 266

ALLOWED_INFERENCE_NONFRAME_MEMBERS = frozenset({
    "README.md",
    "inputs/native_vqa_12.jsonl",
    "inputs/verification_context4s8_12.jsonl",
    "inputs/verification_phase8_12.jsonl",
    "metadata/checksums.sha256",
    "metadata/display_pairs.json",
    "metadata/experiment_plan.json",
    "metadata/pack_manifest.json",
    "prompts/native_vqa_prompt.txt",
    "prompts/verification_prompt_v1.txt",
    "runtime/__init__.py",
    "runtime/pack_runtime.py",
})

_FRAME_ENTRY_RE = re.compile(r"^frames/[a-z0-9_]+/frame_0[1-8]\.jpg$")

ALLOWED_SCORING_MEMBERS = frozenset({
    "fit_template_baseline_summary.json",
    "metadata/checksums.sha256",
    "metadata/scoring_manifest.json",
    "native_vqa_references.jsonl",
    "selected_lineage.csv",
    "temporal_pair_mapping.csv",
})


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(sums_path: Path | str) -> dict[str, str]:
    """Parse standard ``<sha256>  <filename>`` lines; reject malformed or duplicate entries."""
    p = Path(sums_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing SHA256SUMS file: {p}")
    mapping: dict[str, str] = {}
    for line_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        parts = line.split(maxsplit=1)
        if len(parts) != 2:
            raise ValueError(f"Malformed SHA256SUMS line {line_no}: {raw!r}")
        digest, name = parts[0].strip().lower(), parts[1].strip().lstrip("*")
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"Invalid SHA-256 digest on line {line_no}: {digest!r}")
        if name in mapping:
            raise ValueError(f"Duplicate SHA256SUMS entry for {name!r}")
        mapping[name] = digest
    return mapping


def verify_archive_hash(
    zip_path: Path | str,
    *,
    sums_path: Path | str | None = None,
    expected_sums_name: str | None = None,
    pinned_sha256: str | None = None,
) -> dict[str, Any]:
    """Verify an archive against its exact SUMS entry (when provided) and pinned SHA-256."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Archive not found: {zp}")
    actual = sha256_file(zp).lower()
    sums_digest: str | None = None
    if sums_path is not None:
        sums_map = parse_sha256sums(sums_path)
        key = expected_sums_name or zp.name
        if key not in sums_map:
            raise ValueError(f"Exact entry {key!r} not found in {sums_path}")
        sums_digest = sums_map[key]
        if actual != sums_digest:
            raise ValueError(
                f"SHA-256 mismatch vs SHA256SUMS.txt for {key}: expected={sums_digest}, actual={actual}"
            )
    if pinned_sha256 is not None:
        pin = pinned_sha256.lower()
        if actual != pin:
            raise ValueError(
                f"SHA-256 mismatch vs pinned digest for {zp.name}: expected={pin}, actual={actual}"
            )
    return {
        "zip_path": str(zp),
        "zip_name": zp.name,
        "size_bytes": zp.stat().st_size,
        "actual_sha256": actual,
        "sums_sha256": sums_digest,
        "pinned_sha256": pinned_sha256.lower() if pinned_sha256 else None,
    }


def safe_copy_archive_to_local(
    src_zip: Path | str,
    local_zip: Path | str,
    *,
    expected_sha256: str,
) -> dict[str, Any]:
    """Copy archive atomically to local runtime storage and verify SHA-256 before reuse."""
    src = Path(src_zip)
    dst = Path(local_zip)
    if not src.is_file():
        raise FileNotFoundError(f"Source archive missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected = expected_sha256.lower()

    if dst.is_file():
        existing_sha = sha256_file(dst).lower()
        if existing_sha == expected:
            return {"local_zip": str(dst), "sha256": existing_sha, "copied": False}

    fd, tmp_name = tempfile.mkstemp(prefix=".copy_", suffix=".zip.tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        copied_sha = sha256_file(tmp_path).lower()
        if copied_sha != expected:
            raise ValueError(
                f"Copied archive SHA-256 mismatch: expected={expected}, actual={copied_sha}"
            )
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
    return {"local_zip": str(dst), "sha256": copied_sha, "copied": True}


def is_symlink_zipinfo(info: zipfile.ZipInfo) -> bool:
    """Return True if a ZIP entry encodes a POSIX symlink."""
    mode = info.external_attr >> 16
    return stat.S_ISLNK(mode)


def _validate_zip_member_name(name: str) -> None:
    if not name or "\x00" in name:
        raise ValueError(f"Empty or NUL-containing ZIP entry: {name!r}")
    if "\\" in name or name.startswith("/") or ":" in name:
        raise ValueError(f"Unsafe ZIP entry path: {name!r}")
    parts = name.split("/")
    if any(p in ("", ".", "..") for p in parts if p != "" or not name.endswith("/")):
        if ".." in parts or "." in parts:
            raise ValueError(f"Unsafe traversal segment in ZIP entry: {name!r}")
        if "//" in name:
            raise ValueError(f"Double slash in ZIP entry: {name!r}")


def validate_zip_safety(
    zf: zipfile.ZipFile,
    *,
    exact_allowlist: frozenset[str] | None = None,
    allow_inference_frames: bool = False,
) -> list[zipfile.ZipInfo]:
    """Check archive corruption, symlinks, unsafe paths, duplicates, collisions, and allowlist."""
    bad = zf.testzip()
    if bad is not None:
        raise ValueError(f"Corrupt ZIP member detected: {bad!r}")

    infos = zf.infolist()
    seen_exact: set[str] = set()
    seen_lower: set[str] = set()
    file_infos: list[zipfile.ZipInfo] = []

    for info in infos:
        if is_symlink_zipinfo(info):
            raise ValueError(f"Symlink ZIP entry rejected: {info.filename!r}")
        _validate_zip_member_name(info.filename)
        if info.filename in seen_exact:
            raise ValueError(f"Duplicate ZIP entry rejected: {info.filename!r}")
        lower = info.filename.lower()
        if lower in seen_lower:
            raise ValueError(f"Case-colliding ZIP entry rejected: {info.filename!r}")
        seen_exact.add(info.filename)
        seen_lower.add(lower)
        if not info.is_dir():
            file_infos.append(info)

    file_names = {i.filename for i in file_infos}
    if exact_allowlist is not None:
        if allow_inference_frames:
            non_frame = {n for n in file_names if not n.startswith("frames/")}
            frames = {n for n in file_names if n.startswith("frames/")}
            if non_frame != exact_allowlist:
                extra = sorted(non_frame - exact_allowlist)
                missing = sorted(exact_allowlist - non_frame)
                raise ValueError(f"Inference pack non-frame allowlist mismatch: extra={extra}, missing={missing}")
            bad_frames = sorted(n for n in frames if not _FRAME_ENTRY_RE.match(n))
            if bad_frames:
                raise ValueError(f"Unexpected frame entries in inference pack: {bad_frames[:5]}")
        else:
            if file_names != exact_allowlist:
                extra = sorted(file_names - exact_allowlist)
                missing = sorted(exact_allowlist - file_names)
                raise ValueError(f"Archive allowlist mismatch: extra={extra}, missing={missing}")

    return file_infos


def verify_internal_checksums(
    root_dir: Path | str,
    *,
    expected_count: int | None = None,
    require_exact_payload_files: bool = True,
) -> int:
    """Verify every digest inside ``metadata/checksums.sha256``."""
    root = Path(root_dir).resolve()
    chk_path = root / "metadata/checksums.sha256"
    if not chk_path.is_file():
        raise ValueError(f"Missing internal checksum manifest: {chk_path}")
    verified_rels: set[str] = set()
    for line_no, raw in enumerate(chk_path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if "  " not in line:
            raise ValueError(f"Malformed internal checksum line {line_no}: {raw!r}")
        exp, rel = line.split("  ", 1)
        _validate_zip_member_name(rel)
        if rel in verified_rels:
            raise ValueError(f"Duplicate internal checksum entry: {rel!r}")
        fp = (root / rel).resolve()
        try:
            fp.relative_to(root)
        except ValueError as exc:
            raise ValueError(f"Internal checksum path escapes root: {rel!r}") from exc
        if not fp.is_file():
            raise ValueError(f"Missing checksummed payload file: {rel!r}")
        actual = sha256_file(fp).lower()
        if actual != exp.lower():
            raise ValueError(f"Internal checksum mismatch for {rel}: expected={exp}, actual={actual}")
        verified_rels.add(rel)

    if expected_count is not None and len(verified_rels) != expected_count:
        raise ValueError(
            f"Internal checksum count mismatch: expected={expected_count}, actual={len(verified_rels)}"
        )

    if require_exact_payload_files:
        actual_rels = {
            p.relative_to(root).as_posix()
            for p in root.rglob("*")
            if p.is_file() and p.relative_to(root).as_posix() != "metadata/checksums.sha256"
        }
        # Ignore Python bytecode cache inside runtime/ created on import
        actual_rels = {
            r for r in actual_rels if "__pycache__/" not in r and not r.endswith((".pyc", ".pyo"))
        }
        if actual_rels != verified_rels:
            extra = sorted(actual_rels - verified_rels)
            missing = sorted(verified_rels - actual_rels)
            raise ValueError(f"Extracted payload file mismatch: extra={extra[:5]}, missing={missing[:5]}")

    return len(verified_rels)


def _remove_owned_dir(path: Path) -> None:
    """Safely remove only a dedicated extraction leaf directory."""
    if path.exists() or path.is_symlink():
        if path.is_symlink() or path.is_file():
            path.unlink()
        else:
            shutil.rmtree(path)


def extract_verified_zip(
    zip_path: Path | str,
    dest_dir: Path | str,
    *,
    expected_sha256: str,
    exact_allowlist: frozenset[str] | None = None,
    allow_inference_frames: bool = False,
    expected_internal_checksums: int | None = None,
    expected_file_count: int | None = None,
    allow_reuse: bool = True,
) -> dict[str, Any]:
    """Verify ZIP completely and extract atomically into dedicated ``dest_dir``."""
    zp = Path(zip_path)
    dest = Path(dest_dir).resolve()
    actual_sha = verify_archive_hash(zp, pinned_sha256=expected_sha256)["actual_sha256"]

    if allow_reuse and dest.is_dir():
        try:
            chk_ok = verify_internal_checksums(
                dest,
                expected_count=expected_internal_checksums,
                require_exact_payload_files=True,
            )
            return {
                "zip_sha256": actual_sha,
                "dest_dir": str(dest),
                "reused": True,
                "internal_checksums_ok": chk_ok,
                "entries_count": chk_ok + 1,
            }
        except Exception:
            # Stale or corrupted local extraction dir; rebuild from verified ZIP
            pass

    dest.parent.mkdir(parents=True, exist_ok=True)
    stage_dir = Path(tempfile.mkdtemp(prefix=f".extract_{dest.name}_", dir=str(dest.parent))).resolve()
    backup_dir: Path | None = None
    try:
        with zipfile.ZipFile(zp, "r") as zf:
            file_infos = validate_zip_safety(
                zf,
                exact_allowlist=exact_allowlist,
                allow_inference_frames=allow_inference_frames,
            )
            if expected_file_count is not None and len(file_infos) != expected_file_count:
                raise ValueError(
                    f"Archive entry count mismatch: expected={expected_file_count}, actual={len(file_infos)}"
                )
            for info in file_infos:
                target = (stage_dir / info.filename).resolve()
                try:
                    target.relative_to(stage_dir)
                except ValueError as exc:
                    raise ValueError(f"ZIP entry escapes staging dir: {info.filename!r}") from exc
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, target.open("wb") as out_fh:
                    shutil.copyfileobj(src_fh, out_fh, length=1 << 20)

        chk_ok = verify_internal_checksums(
            stage_dir,
            expected_count=expected_internal_checksums,
            require_exact_payload_files=True,
        )

        # Swap dedicated leaf directory only (never touch parent dirs)
        if dest.exists():
            backup_dir = dest.parent / f".old_{dest.name}_{os.getpid()}"
            _remove_owned_dir(backup_dir)
            dest.rename(backup_dir)
        stage_dir.rename(dest)
        if backup_dir is not None and backup_dir.exists():
            _remove_owned_dir(backup_dir)
        return {
            "zip_sha256": actual_sha,
            "dest_dir": str(dest),
            "reused": False,
            "internal_checksums_ok": chk_ok,
            "entries_count": len(file_infos),
        }
    except Exception:
        if stage_dir.exists():
            _remove_owned_dir(stage_dir)
        if backup_dir is not None and backup_dir.exists() and not dest.exists():
            backup_dir.rename(dest)
        raise


def load_isolated_pack_runtime(pack_dir: Path | str) -> Any:
    """Import ``runtime/pack_runtime.py`` freshly from verified extracted pack (no stale imports)."""
    rt_path = Path(pack_dir).resolve() / "runtime/pack_runtime.py"
    if not rt_path.is_file():
        raise FileNotFoundError(f"Missing packaged runtime module: {rt_path}")
    mod_name = f"_evi_vla_verified_pack_runtime_{sha256_file(rt_path)[:12]}"
    spec = importlib.util.spec_from_file_location(mod_name, str(rt_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {rt_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_and_validate_inference_pack(pack_dir: Path | str) -> dict[str, Any]:
    """Load and validate all 36 inputs, 288 refs, 272 paths, 266 hashes, and 12 display pairs."""
    root = Path(pack_dir).resolve()
    rt = load_isolated_pack_runtime(root)

    native_recs = rt.load_pack_inputs(root / "inputs/native_vqa_12.jsonl")
    phase8_recs = rt.load_pack_inputs(root / "inputs/verification_phase8_12.jsonl")
    ctx4s8_recs = rt.load_pack_inputs(root / "inputs/verification_context4s8_12.jsonl")

    if len(native_recs) != EXPECTED_PER_TASK:
        raise ValueError(f"Expected {EXPECTED_PER_TASK} native VQA records, got {len(native_recs)}")
    if len(phase8_recs) != EXPECTED_PER_TASK:
        raise ValueError(f"Expected {EXPECTED_PER_TASK} PHASE_8 records, got {len(phase8_recs)}")
    if len(ctx4s8_recs) != EXPECTED_PER_TASK:
        raise ValueError(f"Expected {EXPECTED_PER_TASK} CONTEXT_4S_8 records, got {len(ctx4s8_recs)}")

    # Ensure disjoint IDs across tasks and 12 distinct IDs per task
    native_ids = {r["sample_id"] for r in native_recs}
    phase8_ids = {r["sample_id"] for r in phase8_recs}
    ctx4s8_ids = {r["sample_id"] for r in ctx4s8_recs}
    if len(native_ids) != EXPECTED_PER_TASK or len(phase8_ids) != EXPECTED_PER_TASK or len(ctx4s8_ids) != EXPECTED_PER_TASK:
        raise ValueError("Duplicate sample_id within a task manifest")
    if (native_ids & phase8_ids) or (native_ids & ctx4s8_ids) or (phase8_ids & ctx4s8_ids):
        raise ValueError("Overlapping sample_id across task manifests")

    all_recs = native_recs + phase8_recs + ctx4s8_recs
    if len(all_recs) != EXPECTED_PRIMARY_INPUTS:
        raise ValueError(f"Expected {EXPECTED_PRIMARY_INPUTS} total primary inputs, got {len(all_recs)}")

    # Validate frame properties via packaged runtime helper
    frame_status = rt.validate_pack_frames(all_recs, root)
    if frame_status["frame_references"] != EXPECTED_FRAME_REFS:
        raise ValueError(f"Expected {EXPECTED_FRAME_REFS} frame references, got {frame_status['frame_references']}")
    if frame_status["unique_images"] != EXPECTED_UNIQUE_FRAME_PATHS:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_FRAME_PATHS} unique frame paths, got {frame_status['unique_images']}"
        )
    if frame_status["missing"] or frame_status["invalid"]:
        raise ValueError(
            f"Invalid/missing frames: missing={frame_status['missing'][:5]}, invalid={frame_status['invalid'][:5]}"
        )

    # Verify unique JPEG hashes & safe relative frame paths
    unique_paths: set[str] = set()
    unique_hashes: set[str] = set()
    path_to_sha256: dict[str, str] = {}
    for rec in all_recs:
        for rel in rec["frames"]:
            _validate_zip_member_name(rel)
            if rel not in unique_paths:
                unique_paths.add(rel)
                digest = sha256_file(root / rel)
                path_to_sha256[rel] = digest
                unique_hashes.add(digest)
    if len(unique_hashes) != EXPECTED_UNIQUE_FRAME_SHA256:
        raise ValueError(
            f"Expected {EXPECTED_UNIQUE_FRAME_SHA256} unique JPEG SHA-256 hashes, got {len(unique_hashes)}"
        )

    # Validate display_pairs.json (exact 12 pairings, never inferred by row order)
    display_pairs = json.loads((root / "metadata/display_pairs.json").read_text(encoding="utf-8"))
    if not isinstance(display_pairs, list) or len(display_pairs) != EXPECTED_PER_TASK:
        raise ValueError(f"Expected {EXPECTED_PER_TASK} display_pairs, got {type(display_pairs).__name__}")
    pair_p8: list[str] = []
    pair_c4: list[str] = []
    for p in display_pairs:
        if not isinstance(p, dict):
            raise ValueError(f"Malformed display pair entry: {p!r}")
        p8 = p.get("sample_id_phase8")
        c4 = p.get("sample_id_context4s8")
        if not p8 or not c4:
            raise ValueError(f"Incomplete display pair entry: {p!r}")
        pair_p8.append(p8)
        pair_c4.append(c4)
    if set(pair_p8) != phase8_ids or len(set(pair_p8)) != EXPECTED_PER_TASK:
        raise ValueError("display_pairs.json phase8 IDs do not exactly match verification_phase8_12.jsonl")
    if set(pair_c4) != ctx4s8_ids or len(set(pair_c4)) != EXPECTED_PER_TASK:
        raise ValueError("display_pairs.json context4s8 IDs do not exactly match verification_context4s8_12.jsonl")

    pack_manifest = json.loads((root / "metadata/pack_manifest.json").read_text(encoding="utf-8"))
    experiment_plan = json.loads((root / "metadata/experiment_plan.json").read_text(encoding="utf-8"))
    prompt_hashes = {
        "native_vqa_prompt.txt": sha256_file(root / "prompts/native_vqa_prompt.txt"),
        "verification_prompt_v1.txt": sha256_file(root / "prompts/verification_prompt_v1.txt"),
    }
    renderer_sha = sha256_file(root / "runtime/pack_runtime.py")

    return {
        "pack_dir": root,
        "runtime": rt,
        "native_vqa_records": native_recs,
        "phase8_records": phase8_recs,
        "context4s8_records": ctx4s8_recs,
        "display_pairs": display_pairs,
        "pack_manifest": pack_manifest,
        "experiment_plan": experiment_plan,
        "frame_status": {
            **frame_status,
            "unique_frame_sha256": len(unique_hashes),
        },
        "frame_path_sha256": path_to_sha256,
        "prompt_hashes": prompt_hashes,
        "renderer_code_sha256": renderer_sha,
    }
