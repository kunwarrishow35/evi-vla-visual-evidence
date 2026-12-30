"""Stage 2A CLI — Annotation overrides, frozen scenario splits, and blind review panels."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.annotation_overrides import apply_annotation_overrides  # noqa: E402
from evi_vla.data.panel_selection import build_development_panels  # noqa: E402
from evi_vla.data.provenance import sha256_file_streaming  # noqa: E402
from evi_vla.data.splits import ASSIGNMENT_VERSION, build_scenario_splits  # noqa: E402
from evi_vla.review.schema import EVIDENCE_FIELDS, FIXED_CLAIM, RUBRIC_VERSION  # noqa: E402


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _verify_manifest_checksums(checksums_file: Path, base_dir: Path) -> tuple[int, int]:
    chk = 0
    bad = 0
    for ln in checksums_file.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp, rel = ln.split("  ", 1)
        fp = base_dir / rel
        if not fp.is_file() or sha256_file_streaming(fp) != exp:
            bad += 1
        chk += 1
    return chk, bad


def prepare_stage2a(
    *,
    raw_root: Path,
    stage1a_dir: Path,
    stage1b_dir: Path,
    overrides_path: Path,
    out_dir: Path,
    seed: int = 42,
    test_results_text: str | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # Verify accepted Stage 1A and Stage 1B checksums
    c1a_n, c1a_bad = _verify_manifest_checksums(stage1a_dir / "checksums.sha256", stage1a_dir)
    c1b_n, c1b_bad = _verify_manifest_checksums(stage1b_dir / "manifests" / "checksums.sha256", stage1b_dir)
    if c1a_bad or c1b_bad:
        raise RuntimeError(f"Input checksum mismatch: stage1a_bad={c1a_bad}, stage1b_bad={c1b_bad}")

    scenarios = _read_csv(stage1a_dir / "scenarios.csv")
    annotations = _read_csv(stage1a_dir / "annotations.csv")
    videos = _read_csv(stage1a_dir / "videos.csv")
    bbox_maps = _read_csv(stage1a_dir / "bbox_mappings.csv")
    win_manifest = _read_csv(stage1b_dir / "manifests" / "window_manifest.csv")
    frames = _read_csv(stage1b_dir / "manifests" / "frame_manifest.csv")
    extracted_windows = [w for w in win_manifest if w["extraction_status"] == "EXTRACTED"]

    # Create directory tree
    for sub in (
        "splits", "panels", "private",
        "reviews/reviewer_A", "reviews/reviewer_B", "reviews/adjudication",
        "reports",
    ):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    # 1. Apply verified logical annotation overrides (leaving raw & Stage 1A untouched!)
    effective_bbox, override_log = apply_annotation_overrides(
        bbox_mapping_rows=bbox_maps,
        annotation_rows=annotations,
        overrides_path=overrides_path,
        raw_root=raw_root.resolve(),
    )

    # 2. Deterministic group-aware scenario splits
    assignments, split_integrity = build_scenario_splits(
        scenario_rows=scenarios,
        annotation_rows=annotations,
        extracted_windows=extracted_windows,
        video_rows=videos,
        frame_rows=frames,
        seed=seed,
    )

    # 3. Development-only review panels
    dev_scs = {a["scenario_key"] for a in assignments if a["research_split"] == "DEVELOPMENT"}
    panels = build_development_panels(
        dev_scenario_keys=dev_scs,
        extracted_windows=extracted_windows,
        frame_rows=frames,
        seed=seed,
    )

    # Write splits/
    assign_cols = [
        "scenario_key", "original_scenario_id", "official_split", "research_split",
        "scene_kind", "source_group_id", "eligible_window_count", "camera_coverage",
        "assignment_seed", "assignment_version",
    ]
    _write_csv(out_dir / "splits/scenario_assignments.csv", assign_cols, assignments)
    for sp_name, fname in [
        ("FIT", "fit_scenarios.csv"),
        ("DEVELOPMENT", "development_scenarios.csv"),
        ("CALIBRATION", "calibration_scenarios.csv"),
        ("LOCKED_VALIDATION", "locked_validation_scenarios.csv"),
    ]:
        _write_csv(out_dir / "splits" / fname, assign_cols, [a for a in assignments if a["research_split"] == sp_name])
    _write_json(out_dir / "splits/split_integrity.json", split_integrity)

    # Write panels/
    _write_csv(
        out_dir / "panels/development_48.csv",
        ["panel_order", "opaque_case_id", "window_key", "scenario_key", "scene_kind", "view_type", "camera_id", "native_phase_id", "duration_sec", "mean_brightness", "mean_sharpness", "native_start_sec", "native_end_sec"],
        panels["development_48"],
    )
    _write_csv(
        out_dir / "panels/pilot_20.csv",
        ["pilot_order", "opaque_case_id", "window_key", "scenario_key", "scene_kind", "view_type", "native_phase_id", "duration_sec"],
        panels["pilot_20"],
    )
    _write_csv(
        out_dir / "panels/diagnostic_12.csv",
        ["diag_order", "opaque_case_id", "window_key", "scenario_key", "scene_kind", "view_type", "native_phase_id", "duration_sec"],
        panels["diagnostic_12"],
    )
    _write_csv(
        out_dir / "panels/matched_candidates.csv",
        ["view_type", "normal_case_id", "staged_case_id", "standardized_distance", "duration_diff_sec", "brightness_diff", "sharpness_diff", "within_distance_1p5"],
        panels["matched_candidates"],
    )
    _write_csv(
        out_dir / "panels/swap_candidates.csv",
        ["target_case_id", "donor_rank", "donor_case_id", "view_type", "duration_diff_sec", "standardized_distance", "note"],
        panels["swap_candidates"],
    )

    # Write private/
    win_by_case = {w["opaque_case_id"]: w for w in extracted_windows}
    priv_rows = []
    for r in panels["development_48"]:
        cid = r["opaque_case_id"]
        wm = win_by_case[cid]
        priv_rows.append({
            "opaque_case_id": cid,
            "window_key": r["window_key"],
            "scenario_key": r["scenario_key"],
            "video_key": wm["video_key"],
            "split": wm["split"],
            "scene_kind": r["scene_kind"],
            "view_type": r["view_type"],
            "camera_id": r["camera_id"],
            "native_phase_id": r["native_phase_id"],
            "native_start_sec": r["native_start_sec"],
            "native_end_sec": r["native_end_sec"],
        })
    _write_csv(
        out_dir / "private/case_mapping.csv",
        ["opaque_case_id", "window_key", "scenario_key", "video_key", "split", "scene_kind", "view_type", "camera_id", "native_phase_id", "native_start_sec", "native_end_sec"],
        priv_rows,
    )
    eff_cols = list(bbox_maps[0].keys()) + ["effective_status", "override_applied", "override_id", "override_version", "human_signoff"]
    _write_csv(out_dir / "private/effective_bbox_mappings.csv", eff_cols, effective_bbox)
    _write_json(out_dir / "private/annotation_correction_log.json", override_log)

    # Write reports/
    _write_text(
        out_dir / "reports/split_summary.md",
        "\n".join([
            "# Stage 2A — Scenario Split Summary",
            "",
            f"- Assignment version: `{ASSIGNMENT_VERSION}` | Seed: `{seed}`",
            f"- Subtype stratification performed: `{split_integrity['subtype_stratification_performed']}` ({split_integrity['subtype_stratification_note']})",
            f"- Exact quotas achieved: **`{split_integrity['quotas_exact_match']}`**",
            "",
            "## Counts by Research Split and Scene Kind",
            "",
            f"`{split_integrity['counts_by_split_and_kind']}`",
            "",
            "## Extracted Windows by Research Split",
            "",
            f"`{split_integrity['extracted_windows_by_split']}`",
            "",
            "## Leakage Verification",
            "",
            f"- Within-train recording-group overlaps (FIT/DEV/CAL): `{split_integrity['within_train_recording_group_overlaps']}`",
            f"- Official train vs val shared recording groups (observed in upstream SynWTS, official splits preserved untouched): `{len(split_integrity['official_train_val_shared_recording_groups'])}` entry (`{split_integrity['official_train_val_shared_recording_groups'][0]['count'] if split_integrity['official_train_val_shared_recording_groups'] else 0}` shared caption IDs across `normal_trimmed`)",
            f"- Cross-split source-video SHA-256 overlaps: `{split_integrity['cross_split_video_sha256_overlaps']}`",
            f"- Cross-split extracted-frame SHA-256 overlaps: `{split_integrity['cross_split_frame_sha256_overlaps']}`",
            f"- Unassigned extracted windows: `{split_integrity['unassigned_extracted_windows']}`",
            "",
        ]),
    )

    def _kv_counts(rows: list[dict[str, Any]]) -> dict[str, int]:
        return dict(sorted(Counter(r["scene_kind"] + ":" + r["view_type"] for r in rows).items()))

    d48 = panels["development_48"]
    p20 = panels["pilot_20"]
    d12 = panels["diagnostic_12"]
    _write_text(
        out_dir / "reports/panel_distribution_report.md",
        "\n".join([
            "# Stage 2A — Review Panel Distribution Report",
            "",
            f"- `development_48`: **{len(d48)}** cases across `{len({r['scenario_key'] for r in d48})}` development scenarios",
            f"  - By kind/view: `{_kv_counts(d48)}`",
            f"  - Staged phase coverage: `{panels['staged_phase_coverage_dev48']}`",
            f"- `pilot_20`: **{len(p20)}** cases across `{len({r['scenario_key'] for r in p20})}` distinct scenarios",
            f"  - By kind/view: `{_kv_counts(p20)}`",
            f"- `diagnostic_12`: **{len(d12)}** cases across `{len({r['scenario_key'] for r in d12})}` distinct scenarios",
            f"  - By kind/view: `{_kv_counts(d12)}`",
            f"- `matched_candidates`: **{len(panels['matched_candidates'])}** pairs (`{sum(1 for m in panels['matched_candidates'] if m['within_distance_1p5'])}` within distance `<= 1.5`)",
            f"- `swap_candidates`: **{len(panels['swap_candidates'])}** P2 donor candidate rows",
            "",
        ]),
    )

    def _stats_table(title: str, stats: dict[str, Any]) -> list[str]:
        out = [f"## {title}", "", "| Group | Count | Dur Median (s) | Dur Mean (s) | Brightness Mean | Sharpness Median |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for k, v in stats.items():
            out.append(f"| `{k}` | {v['count']} | {v['duration_median_sec']} | {v['duration_mean_sec']} | {v['brightness_mean']} | {v['sharpness_median']} |")
        out.append("")
        return out

    _write_text(
        out_dir / "reports/shortcut_control_report.md",
        "\n".join([
            "# Stage 2A — Shortcut Control & Distribution Report",
            "",
            *_stats_table("Before Selection (All Eligible Development Windows)", panels["stats_before_selection"]),
            *_stats_table("After Selection (development_48)", panels["stats_after_dev48"]),
            "## Remaining Shortcut Risks",
            "",
            "- Duration and lighting differences between `staged` and `normal_trimmed` are inherent to the raw dataset; images were NOT altered.",
            "- Use `matched_candidates.csv` for matched-control diagnostics alongside the full `development_48` panel.",
            "- Never report shortcut risk as eliminated without running Stage 2B visual-swap (P2) and no-pixel (P0) controls.",
            "",
        ]),
    )

    _write_text(
        out_dir / "reports/annotation_guide.md",
        "\n".join([
            "# EVI-VLA Single-Camera Blind Annotation Guide",
            "",
            f"- Rubric version: `{RUBRIC_VERSION}`",
            f"- Fixed claim: **\"{FIXED_CLAIM}\"**",
            "",
            "## Evidence Fields (`yes`, `no`, `unclear`, `NA`)",
            "",
            *[f"- `{f}`" for f in EVIDENCE_FIELDS],
            "",
            "## Allowed `(stance, incident_type)` Pairs",
            "",
            "- `supports` + `collision`: clear trajectory conflict and visible physical contact.",
            "- `supports` + `near_miss`: converging path, close encounter, and visible separation without contact.",
            "- `supports` + `pedestrian_vehicle_conflict`: conflict visible, outcome obscured/truncated/unclear.",
            "- `contradicts` + `no_incident`: area clearly visible; routine movement / safe passage / no conflict.",
            "- `not_visible` + `unknown`: blocked, tiny actors, off-camera, or insufficient visual evidence (proposed downstream extension; never convert to `no_incident`).",
            "",
            "## Rules",
            "",
            "- Judge ONLY the 8 displayed clean frames from this single camera.",
            "- Provide a concise reason for every final submission.",
            "- Cite >=1 frame for any affirmative evidence decision, and >=2 distinct frames for `closing=yes` or `avoidance=yes`.",
            "- Mark ambiguous cases `needs_adjudication` or `unresolved` rather than guessing.",
            "",
        ]),
    )

    _write_text(
        out_dir / "reports/review_interface_guide.md",
        "\n".join([
            "# Local Blind Review Interface Guide",
            "",
            "## Reviewer A (Pilot 20)",
            "```powershell",
            r".\.venv\Scripts\python.exe scripts/run_review.py --run outputs/stage2a/run_001 --reviewer A --panel pilot20 --port 8765",
            "```",
            "",
            "## Reviewer B (Pilot 20)",
            "```powershell",
            r".\.venv\Scripts\python.exe scripts/run_review.py --run outputs/stage2a/run_001 --reviewer B --panel pilot20 --port 8766",
            "```",
            "",
            "## Compare Reviews (after both reviewers submit)",
            "```powershell",
            r".\.venv\Scripts\python.exe scripts/compare_reviews.py --run outputs/stage2a/run_001 --panel pilot20",
            "```",
            "",
            "- Server binds strictly to `127.0.0.1` (offline, zero telemetry/uploads).",
            "- Reviewers see ONLY anonymous `c_<16hex>` case IDs, 8 clean frames, and relative timing.",
            "- Drafts save atomically; submitted snapshots are immutable (`_v001.json`, `_v002.json`, ...).",
            "",
        ]),
    )

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Run unit tests separately to populate.\n")

    _write_text(
        out_dir / "reports/stage2a_review_preparation_report.md",
        "\n".join([
            "# EVI-VLA Stage 2A — Scenario Splitting & Blind Review Prep Report",
            "",
            f"- Stage 1A checksums verified: `{c1a_n}/{c1a_n}` (`{c1a_bad}` mismatches)",
            f"- Stage 1B checksums verified: `{c1b_n}/{c1b_n}` (`{c1b_bad}` mismatches)",
            f"- Annotation overrides applied: `{override_log['applied_count']}/{override_log['total_overrides_defined']}` (`VISUALLY_SUPPORTED_ALIAS`, human sign-off: `not_recorded`)",
            f"- Scenario split counts (seed `{seed}`, exact quotas `{split_integrity['quotas_exact_match']}`): `{split_integrity['counts_by_split_and_kind']}`",
            f"- Extracted windows assigned: `{sum(split_integrity['extracted_windows_by_split'].values())}` (unassigned: `{split_integrity['unassigned_extracted_windows']}`)",
            f"- Within-train recording-group overlaps: `{len(split_integrity['within_train_recording_group_overlaps'])}`",
            f"- Official train/val shared recording groups (upstream SynWTS finding): `{split_integrity['official_train_val_shared_recording_groups'][0]['count'] if split_integrity['official_train_val_shared_recording_groups'] else 0}` caption IDs",
            f"- Panels built: `development_48={len(d48)}`, `pilot_20={len(p20)}`, `diagnostic_12={len(d12)}`",
            f"- Staged phase coverage in `development_48`: `{panels['staged_phase_coverage_dev48']}`",
            "- No semantic labels, no reviewer answers, no model inference, and no training occurred.",
            "",
        ]),
    )

    # Checksums of splits, panels, private files
    chk_targets = [
        "splits/fit_scenarios.csv",
        "splits/development_scenarios.csv",
        "splits/calibration_scenarios.csv",
        "splits/locked_validation_scenarios.csv",
        "splits/scenario_assignments.csv",
        "splits/split_integrity.json",
        "panels/development_48.csv",
        "panels/pilot_20.csv",
        "panels/diagnostic_12.csv",
        "panels/matched_candidates.csv",
        "panels/swap_candidates.csv",
        "private/case_mapping.csv",
        "private/effective_bbox_mappings.csv",
        "private/annotation_correction_log.json",
    ]
    chk_lines = [f"{sha256_file_streaming(out_dir / t)}  {t}" for t in sorted(chk_targets)]
    _write_text(out_dir / "reports/checksums.sha256", "\n".join(chk_lines) + "\n")

    elapsed = time.perf_counter() - t0
    _write_json(
        out_dir / "reports/provenance.json",
        {
            "stage": "2A",
            "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "os": platform.platform(),
            "python_version": sys.version.split()[0],
            "seed": seed,
            "assignment_version": ASSIGNMENT_VERSION,
            "rubric_version": RUBRIC_VERSION,
            "stage1a_checksums_checked": c1a_n,
            "stage1b_checksums_checked": c1b_n,
            "generation_command": command_str,
            "execution_duration_sec": round(elapsed, 2),
        },
    )

    return {
        "override_log": override_log,
        "split_integrity": split_integrity,
        "panels_summary": {
            "development_48": len(d48),
            "pilot_20": len(p20),
            "diagnostic_12": len(d12),
            "staged_phase_coverage_dev48": panels["staged_phase_coverage_dev48"],
            "stats_before_selection": panels["stats_before_selection"],
            "stats_after_dev48": panels["stats_after_dev48"],
            "matched_pairs": len(panels["matched_candidates"]),
            "swap_rows": len(panels["swap_candidates"]),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage 2A scenario splits and blind review panel prep.")
    parser.add_argument("--raw", type=Path, default=Path("data/synwts/data"))
    parser.add_argument("--stage1a", type=Path, default=Path("outputs/stage1a/run_002"))
    parser.add_argument("--stage1b", type=Path, default=Path("outputs/stage1b/run_001"))
    parser.add_argument("--overrides", type=Path, default=Path("configs/annotation_overrides_v1.json"))
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2a/run_001"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    res = prepare_stage2a(
        raw_root=args.raw,
        stage1a_dir=args.stage1a,
        stage1b_dir=args.stage1b,
        overrides_path=args.overrides,
        out_dir=args.out,
        seed=args.seed,
        test_results_text=t_text,
        command_str=" ".join(sys.argv),
    )
    si = res["split_integrity"]
    ps = res["panels_summary"]
    print(f"Stage 2A complete: {args.out}")
    print(f"Overrides applied: {res['override_log']['applied_count']}/{res['override_log']['total_overrides_defined']}")
    print(f"Quotas exact match: {si['quotas_exact_match']}")
    print(f"Split counts: {si['counts_by_split_and_kind']}")
    print(f"Extracted windows by split: {si['extracted_windows_by_split']}")
    print(f"Within-train group overlaps: {len(si['within_train_recording_group_overlaps'])}, video SHA overlaps: {len(si['cross_split_video_sha256_overlaps'])}, frame SHA overlaps: {len(si['cross_split_frame_sha256_overlaps'])}")
    print(f"Panels: dev48={ps['development_48']}, pilot20={ps['pilot_20']}, diag12={ps['diagnostic_12']}, phases={ps['staged_phase_coverage_dev48']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
