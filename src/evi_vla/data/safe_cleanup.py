"""Safe guarded conditional deletion & forensic inventory verification helpers."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

from .provenance import sha256_file_streaming

FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

PROTECTED_PREFIXES = (
    "data/",
    "outputs/stage0/",
    "outputs/stage1a/",
    "outputs/stage1b/",
    "outputs/stage2a1_leakage_audit/",
    "outputs/stage2a/run_001/reviews/",
    "outputs/stage2a/run_001/reports/",
    "outputs/stage2a/run_001/private/annotation_correction_log.json",
    "outputs/stage2a/run_001/private/effective_bbox_mappings.csv",
    "outputs/stage2a/run_001/splits/split_integrity.json",
    "outputs/stage2a2_grouped_splits/run_001/evidence/",
    "outputs/stage2a2_grouped_splits/run_001/reports/",
    "outputs/stage2a2_grouped_splits/run_001/checksums.sha256",
    "outputs/stage2a2_grouped_splits/run_001/provenance.json",
    "configs/",
    "src/",
    "scripts/",
    "tests/",
    "tools/",
    "docs/",
)

PROTECTED_EXACT = frozenset({
    "README.md",
    ".gitignore",
    "EVI_VLA_SynWTS_Roadmap.pdf",
    "EVI_VLA_V4_Tools.zip",
})


class UnsafeCleanupError(RuntimeError):
    """Raised when a cleanup candidate violates safety guards."""


def validate_deletion_candidate(
    *,
    repo_root: Path,
    rel_path: str,
    expected_sha256: str,
    allowlist: frozenset[str] | set[str],
    check_nlink: bool = True,
) -> Path:
    """Strictly verify a single regular file deletion candidate before removal."""
    norm = rel_path.replace("\\", "/")
    if norm.startswith(("/", "\\")) or ":" in norm or ".." in norm.split("/"):
        raise UnsafeCleanupError(f"Path traversal or non-relative path rejected: {rel_path!r}")
    if norm not in allowlist:
        raise UnsafeCleanupError(f"Path not in explicit deletion allowlist: {norm!r}")
    if norm in PROTECTED_EXACT or any(norm.startswith(p) for p in PROTECTED_PREFIXES):
        raise UnsafeCleanupError(f"Protected file deletion strictly blocked: {norm!r}")

    root_res = repo_root.resolve()
    target = root_res / norm
    # Check every parent component for symlinks / Windows reparse points
    cur = root_res
    for part in Path(norm).parts:
        cur = cur / part
        st_part = os.lstat(cur)
        if stat.S_ISLNK(st_part.st_mode) or (getattr(st_part, "st_file_attributes", 0) & FILE_ATTRIBUTE_REPARSE_POINT):
            raise UnsafeCleanupError(f"Symlink or reparse point rejected at {cur}")

    resolved = target.resolve()
    try:
        resolved.relative_to(root_res)
    except ValueError as exc:
        raise UnsafeCleanupError(f"Resolved path escapes repo root: {norm!r}") from exc

    st = os.lstat(resolved)
    if not stat.S_ISREG(st.st_mode):
        raise UnsafeCleanupError(f"Candidate is not a regular file: {norm!r}")
    if check_nlink and st.st_nlink > 1:
        raise UnsafeCleanupError(f"Candidate has unexpected hard links (nlink={st.st_nlink}): {norm!r}")

    actual_sha = sha256_file_streaming(resolved)
    if actual_sha != expected_sha256:
        raise UnsafeCleanupError(f"SHA-256 changed since pre-op inventory for {norm!r}: expected={expected_sha256}, actual={actual_sha}")
    return resolved


def diff_inventories(
    *,
    before_hashes: dict[str, str],
    after_hashes: dict[str, str],
    approved_deletions: set[str],
    approved_modifications: set[str],
    approved_additions: set[str] | None = None,
) -> dict[str, list[str]]:
    """Compute exact before-vs-after forensic differences."""
    bp = set(before_hashes.keys())
    ap = set(after_hashes.keys())
    actual_del = sorted(bp - ap)
    actual_add = sorted(ap - bp)
    actual_mod = sorted(p for p in (bp & ap) if before_hashes[p] != after_hashes[p])
    unauth_del = sorted(set(actual_del) - approved_deletions)
    unexp_mod = sorted(set(actual_mod) - approved_modifications)
    unexp_add = sorted(set(actual_add) - approved_additions) if approved_additions is not None else []
    return {
        "actual_deletions": actual_del,
        "actual_additions": actual_add,
        "actual_modifications": actual_mod,
        "unauthorized_deletions": unauth_del,
        "unexpected_modifications": unexp_mod,
        "unexpected_additions": unexp_add,
    }


def reconcile_historical_checksums(
    *,
    checksum_manifest: Path,
    base_dir: Path,
    repo_root: Path,
    retired_hashes: dict[str, str],
) -> dict[str, Any]:
    """Distinguish authorized retirements from unexpected missing or corrupted files."""
    ok = 0
    retired_ok = 0
    unexpected_missing: list[str] = []
    unexpected_mismatch: list[str] = []
    base_rel = base_dir.resolve().relative_to(repo_root.resolve()).as_posix()

    for ln in checksum_manifest.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp, rel = ln.split("  ", 1)
        fp = base_dir / rel
        repo_rel = f"{base_rel}/{rel}"
        if not fp.is_file():
            if retired_hashes.get(repo_rel) == exp:
                retired_ok += 1
            else:
                unexpected_missing.append(repo_rel)
        else:
            actual = sha256_file_streaming(fp)
            if actual == exp:
                ok += 1
            else:
                unexpected_mismatch.append(repo_rel)
    return {
        "retained_verified_ok": ok,
        "authorized_retired_accounted": retired_ok,
        "unexpected_missing": unexpected_missing,
        "unexpected_mismatch": unexpected_mismatch,
        "clean": (not unexpected_missing and not unexpected_mismatch),
    }
