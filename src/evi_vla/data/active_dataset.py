"""Authoritative active dataset configuration loader and integrity guard.

Reads ``configs/active_dataset.json``, verifies the active split version,
validates SHA-256 digests of every required manifest and policy, validates
scenario/window lineage consistency, and strictly rejects obsolete split
versions, stale review panels, missing manifests, or checksum mismatches.
Never falls back silently to retired v1 or v2 assignments.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .provenance import sha256_file_streaming

EXPECTED_ACTIVE_SPLIT_VERSION = "v2.1"
OBSOLETE_SPLIT_VERSIONS = frozenset({"v1", "v2"})
RETIRED_PANEL_FILENAMES = frozenset({
    "development_48.csv",
    "pilot_20.csv",
    "diagnostic_12.csv",
    "matched_candidates.csv",
    "swap_candidates.csv",
})


class ActiveDatasetError(RuntimeError):
    """Raised when active dataset validation fails."""


def _resolve_repo_rel(repo_root: Path, rel_path: str) -> Path:
    if not rel_path or rel_path.startswith(("/", "\\")) or ":" in rel_path:
        raise ActiveDatasetError(f"Non-relative path disallowed in active config: {rel_path!r}")
    resolved = (repo_root / rel_path).resolve()
    root_resolved = repo_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ActiveDatasetError(f"Path escapes repository root: {rel_path!r}") from exc
    return resolved


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def load_active_dataset(
    config_path: Path | str = Path("configs/active_dataset.json"),
    *,
    repo_root: Path | None = None,
    verify_hashes: bool = True,
    verify_lineage: bool = True,
) -> dict[str, Any]:
    """Load and rigorously verify the active SynWTS research dataset configuration."""
    cfg_p = Path(config_path)
    if repo_root is None:
        if cfg_p.is_absolute():
            repo_root = cfg_p.parent.parent
        else:
            repo_root = Path.cwd()
    cfg_abs = cfg_p if cfg_p.is_absolute() else (repo_root / cfg_p)
    if not cfg_abs.is_file():
        raise ActiveDatasetError(f"Active dataset config not found: {cfg_abs}")

    try:
        cfg = json.loads(cfg_abs.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ActiveDatasetError(f"Invalid JSON in active dataset config: {exc}") from exc

    version = cfg.get("active_split_version")
    if version in OBSOLETE_SPLIT_VERSIONS or version != EXPECTED_ACTIVE_SPLIT_VERSION:
        raise ActiveDatasetError(
            f"Rejected split version {version!r}; expected {EXPECTED_ACTIVE_SPLIT_VERSION!r}. "
            "No fallback to obsolete v1/v2 assignments is permitted."
        )

    required_paths = cfg.get("paths", {})
    required_keys = [
        "raw_dataset_root",
        "source_index_dir",
        "frame_pack_dir",
        "frame_manifest",
        "window_manifest",
        "scenario_assignments",
        "window_assignments",
        "fit_manifest",
        "development_manifest",
        "calibration_manifest",
        "locked_validation_manifest",
        "validation_reporting_masks",
        "grouping_policy",
        "asset_assignment_links",
        "quarantine_manifest",
        "annotation_overrides",
    ]
    resolved_paths: dict[str, Path] = {}
    for k in required_keys:
        rel = required_paths.get(k)
        if not rel:
            raise ActiveDatasetError(f"Missing required path key in active_dataset.json: {k!r}")
        rp = _resolve_repo_rel(repo_root, rel)
        if not rp.exists():
            raise ActiveDatasetError(f"Missing required active dataset artifact for {k!r}: {rel}")
        resolved_paths[k] = rp

    # Verify SHA-256 checksums for every pinned file
    digests = cfg.get("sha256", {})
    if verify_hashes:
        pinned_keys = [
            "scenario_assignments",
            "window_assignments",
            "fit_manifest",
            "development_manifest",
            "calibration_manifest",
            "locked_validation_manifest",
            "validation_reporting_masks",
            "grouping_policy",
            "asset_assignment_links",
            "frame_manifest",
            "window_manifest",
            "quarantine_manifest",
            "annotation_overrides",
        ]
        for k in pinned_keys:
            exp = digests.get(k)
            if not exp:
                raise ActiveDatasetError(f"Missing required SHA-256 digest in active_dataset.json for {k!r}")
            actual = sha256_file_streaming(resolved_paths[k])
            if actual != exp:
                raise ActiveDatasetError(f"SHA-256 mismatch for {k!r}: expected={exp}, actual={actual}")

    scenarios = _read_csv(resolved_paths["scenario_assignments"])
    windows = _read_csv(resolved_paths["window_assignments"])

    if verify_lineage:
        # Reject obsolete version tags inside the CSV itself
        bad_sc_vers = {r.get("assignment_version") for r in scenarios if r.get("assignment_version") != EXPECTED_ACTIVE_SPLIT_VERSION}
        if bad_sc_vers:
            raise ActiveDatasetError(f"Scenario manifest contains non-active assignment_version(s): {sorted(str(x) for x in bad_sc_vers)}")
        bad_win_vers = {r.get("assignment_version") for r in windows if r.get("assignment_version") != EXPECTED_ACTIVE_SPLIT_VERSION}
        if bad_win_vers:
            raise ActiveDatasetError(f"Window manifest contains non-active assignment_version(s): {sorted(str(x) for x in bad_win_vers)}")

        sc_map = {r["scenario_key"]: r for r in scenarios}
        if len(sc_map) != len(scenarios):
            raise ActiveDatasetError("Duplicate scenario_key entries in active scenario assignments.")

        # Validate every window links to a known scenario and matches role & official split
        for w in windows:
            sk = w["scenario_key"]
            if sk not in sc_map:
                raise ActiveDatasetError(f"Window {w.get('window_key')} references unknown scenario_key {sk!r}")
            sr = sc_map[sk]
            if w["research_split"] != sr["research_split"]:
                raise ActiveDatasetError(
                    f"Window {w.get('window_key')} research_split {w['research_split']!r} != scenario {sr['research_split']!r}"
                )
            if w["official_split"] != sr["official_split"]:
                raise ActiveDatasetError(
                    f"Window {w.get('window_key')} official_split {w['official_split']!r} != scenario {sr['official_split']!r}"
                )

        # Ensure official val is strictly LOCKED_VALIDATION and train never enters LOCKED_VALIDATION
        for r in scenarios:
            if r["official_split"] == "val" and r["research_split"] != "LOCKED_VALIDATION":
                raise ActiveDatasetError(f"Official val scenario leaked out of LOCKED_VALIDATION: {r['scenario_key']}")
            if r["official_split"] == "train" and r["research_split"] == "LOCKED_VALIDATION":
                raise ActiveDatasetError(f"Official train scenario placed in LOCKED_VALIDATION: {r['scenario_key']}")

        # Verify role split CSVs match master scenario_assignments
        for role, pkey in [
            ("FIT", "fit_manifest"),
            ("DEVELOPMENT", "development_manifest"),
            ("CALIBRATION", "calibration_manifest"),
            ("LOCKED_VALIDATION", "locked_validation_manifest"),
        ]:
            role_rows = _read_csv(resolved_paths[pkey])
            role_keys = {r["scenario_key"] for r in role_rows}
            expected_keys = {r["scenario_key"] for r in scenarios if r["research_split"] == role}
            if role_keys != expected_keys:
                raise ActiveDatasetError(f"Role manifest {pkey!r} disagrees with master scenario_assignments for {role!r}.")

    return {
        "config": cfg,
        "repo_root": repo_root,
        "paths": resolved_paths,
        "scenarios": scenarios,
        "windows": windows,
    }


def validate_active_panel(
    panel_csv: Path,
    *,
    active: dict[str, Any] | None = None,
    config_path: Path | str = Path("configs/active_dataset.json"),
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Reject stale/retired review panels or any panel whose cases fall outside active v2.1 DEVELOPMENT."""
    p = Path(panel_csv)
    if p.name in RETIRED_PANEL_FILENAMES and "stage2a" in p.as_posix() and "run_001" in p.as_posix():
        raise ActiveDatasetError(f"Refusing to load retired Stage 2A v1 panel: {p}")
    if not p.is_file():
        raise ActiveDatasetError(f"Panel CSV not found: {p}")

    if active is None:
        active = load_active_dataset(config_path, repo_root=repo_root)

    expected_sha = active["config"]["sha256"]["scenario_assignments"]
    rows = _read_csv(p)
    if not rows:
        raise ActiveDatasetError(f"Panel CSV is empty: {p}")

    # Require explicit matching active_split_version / assignments digest metadata if present
    for r in rows:
        sv = r.get("assignment_version") or r.get("split_version")
        if sv and sv != EXPECTED_ACTIVE_SPLIT_VERSION:
            raise ActiveDatasetError(
                f"Panel {p.name} declares obsolete split version {sv!r}; expected {EXPECTED_ACTIVE_SPLIT_VERSION!r}."
            )
        ds = r.get("assignments_sha256")
        if ds and ds != expected_sha:
            raise ActiveDatasetError(
                f"Panel {p.name} assignments_sha256 mismatch: panel={ds}, active={expected_sha}."
            )

    # Every case must belong to active v2.1 DEVELOPMENT
    dev_scs = {r["scenario_key"] for r in active["scenarios"] if r["research_split"] == "DEVELOPMENT"}
    case_to_sc = {w["opaque_case_id"]: w["scenario_key"] for w in active["windows"] if w.get("opaque_case_id")}
    outside_dev: list[str] = []
    unknown_cases: list[str] = []
    for r in rows:
        sc = r.get("scenario_key") or case_to_sc.get(r.get("opaque_case_id", ""), "")
        if not sc:
            unknown_cases.append(r.get("opaque_case_id", "<missing>"))
        elif sc not in dev_scs:
            outside_dev.append(sc)
    if unknown_cases or outside_dev:
        raise ActiveDatasetError(
            f"Panel {p.name} is incompatible with active {EXPECTED_ACTIVE_SPLIT_VERSION} DEVELOPMENT "
            f"(outside_dev={sorted(set(outside_dev))[:5]}, unknown={unknown_cases[:5]})."
        )
    return {
        "compatible": True,
        "panel_rows": len(rows),
        "active_split_version": EXPECTED_ACTIVE_SPLIT_VERSION,
        "scenario_assignments_sha256": expected_sha,
    }
