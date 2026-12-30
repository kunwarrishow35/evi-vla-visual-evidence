"""Versioned Source Index v1 builder for the raw SynWTS dataset (Stage 1A).

Builds separate, deterministically sorted, foreign-key-linked tables for
scenarios, physical source videos, annotation files, annotation-to-video links,
native temporal windows, native VQA pairs, bounding-box mappings, temporal
integrity diagnostics, and logical quarantine records.

Never extracts/saves frames, generates semantic labels, accesses test splits,
or modifies the raw dataset or Stage 0 outputs.
"""
from __future__ import annotations

import concurrent.futures
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .annotation_mapping import (
    BBOX_AMBIGUOUS,
    BBOX_MISSING,
    BBOX_NOT_APPLICABLE,
    BBOX_ORPHAN,
    BBOX_PRESENT_EMPTY,
    BBOX_PRESENT_NONEMPTY,
    parse_bbox_detailed,
    parse_caption_detailed,
    parse_vqa_detailed,
)
from .inventory import (
    INCOMPLETE_SUFFIXES,
    OFFICIAL_SPLITS,
    PUBLISHED_REFERENCE,
    TARGET_ANOMALY_SCENARIO,
    VIDEO_SUFFIXES,
    _is_cache_parts,
    classify_relative_path,
    is_lfs_pointer,
)
from .provenance import (
    INDEX_VERSION,
    collect_provenance,
    make_annotation_key,
    make_bbox_key,
    make_qa_key,
    make_scenario_key,
    make_video_key,
    make_window_key,
    sha256_file_streaming,
    write_checksums_sha256,
)
from .temporal_integrity import (
    STATUS_DECODE_FAILURE,
    STATUS_INVALID_AFTER_END,
    STATUS_INVALID_BEFORE_START,
    STATUS_INVALID_NONPOSITIVE,
    STATUS_MISSING_TEMPORAL,
    STATUS_PARTIAL_BOTH,
    STATUS_PARTIAL_END,
    STATUS_PARTIAL_START,
    STATUS_UNRESOLVED_ORIGIN,
    STATUS_UNVERIFIED,
    STATUS_VALID,
    classify_temporal_window,
    decode_frame_timestamps,
    probe_video_stream_detailed,
)

STAGE0_REGRESSION_TOTALS = {
    "train": {
        "staged_scenarios": 97,
        "normal_scenarios": 70,
        "total_scenarios": 167,
        "videos": 568,
        "event_phase_vqa": 6225,
        "environment_vqa": 1427,
        "total_vqa": 7652,
    },
    "val": {
        "staged_scenarios": 48,
        "normal_scenarios": 34,
        "total_scenarios": 82,
        "videos": 278,
        "event_phase_vqa": 3335,
        "environment_vqa": 746,
        "total_vqa": 4081,
    },
    "combined": {
        "total_scenarios": 249,
        "videos": 846,
        "caption_files": 493,
        "vqa_files": 473,
        "bbox_ped_files": 845,
        "bbox_veh_files": 598,
        "total_ann_files": 2409,
        "total_vqa": 11733,
    },
}

DECODE_MODES = ("none", "suspect_and_target", "all")

DETERMINISTIC_OUTPUT_FILES = [
    "scenarios.csv",
    "videos.csv",
    "annotations.csv",
    "annotation_video_links.csv",
    "windows.csv",
    "vqa_pairs.jsonl",
    "bbox_mappings.csv",
    "quarantine.csv",
    "temporal_integrity.csv",
    "discrepancy_reconciliation.md",
    "split_integrity.json",
    "source_index_summary.json",
]


def _write_csv(path: Path, columns: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("x", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _write_text(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _read_local_revision_info(raw_root: Path) -> tuple[str, str, Path | None]:
    parent = raw_root.parent
    trees_dir = parent / ".cache" / "huggingface" / "trees"
    if trees_dir.is_dir():
        files = sorted(p for p in trees_dir.rglob("*.json") if p.is_file())
        if files:
            sha = files[0].stem
            note = (
                "Inferred strictly from local HuggingFace cache tree filename; "
                "no remote network check performed."
            )
            return sha, note, files[0]
    return "", "No local revision cache found; unverified.", None


def _reconcile_stage0_discrepancies(
    raw_root: Path,
    audit_dir: Path | None,
    hf_tree_path: Path | None,
    target_video_rows: list[dict[str, Any]],
    target_window_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Reconcile the 3 specific Stage 0 questions against observed raw files."""
    recon: dict[str, Any] = {
        "timestamp_69_vs_67": {},
        "target_scenario_sn47": {
            "scenario_key": f"train/{TARGET_ANOMALY_SCENARIO}",
            "videos": [],
            "windows": [],
        },
        "missing_ref_cy6": {
            "scenario_key": "train/20230707_32_CY6_T1",
            "missing_filename": "20230707_32_CY6_T1_Camera4_1.mp4",
            "classification": "UNRESOLVED_MISSING_FILE",
            "present_in_local_hf_tree_cache": None,
            "evidence": "",
        },
    }

    if audit_dir and (audit_dir / "timestamp_anomalies.csv").is_file() and (audit_dir / "integrity_issues.csv").is_file():
        with (audit_dir / "timestamp_anomalies.csv").open("r", encoding="utf-8", newline="") as fh:
            ts_rows = list(csv.DictReader(fh))
        with (audit_dir / "integrity_issues.csv").open("r", encoding="utf-8", newline="") as fh:
            iss_rows = list(csv.DictReader(fh))
        status_cnt = dict(sorted(Counter(r["window_status"] for r in ts_rows).items()))
        excl_cnt = dict(sorted(Counter(r["exclusion_candidate"] for r in ts_rows).items()))
        distinct_keys = len({
            (r["split"], r["canonical_scenario_key"], r["camera_id"], r["phase_label"])
            for r in ts_rows
        })
        valid_rows = [
            {
                "split": r["split"],
                "canonical_scenario_key": r["canonical_scenario_key"],
                "camera_id": r["camera_id"],
                "phase_label": r["phase_label"],
                "ann_start_sec": r["ann_start_sec"],
                "ann_end_sec": r["ann_end_sec"],
            }
            for r in ts_rows
            if r["window_status"] == "valid"
        ]
        iss_ts_cnt = dict(sorted(Counter(r["category"] for r in iss_rows if "timestamp" in r["category"]).items()))
        recon["timestamp_69_vs_67"] = {
            "total_diagnostic_rows": len(ts_rows),
            "distinct_camera_window_keys": distinct_keys,
            "duplicate_diagnostic_entries": len(ts_rows) - distinct_keys,
            "by_window_status": status_cnt,
            "by_exclusion_candidate": excl_cnt,
            "integrity_issue_timestamp_counts": iss_ts_cnt,
            "integrity_issue_timestamp_total": sum(iss_ts_cnt.values()),
            "valid_diagnostic_rows": valid_rows,
            "explanation": (
                "Stage 0 wrote all 5 phases for the target scenario 20230922_17_SN47_T1 "
                "on both overhead views (2 x 5 = 10 rows), including its 2 valid phase-0 rows. "
                "integrity_issues.csv logged only the 67 exclusion-candidate rows "
                "(61 timestamp_extends_past_end + 6 timestamp_out_of_bounds). "
                "61 + 6 + 2 = 69 with zero duplicates and zero dropped rows."
            ),
        }

    for vr in sorted(target_video_rows, key=lambda x: x["video_key"]):
        recon["target_scenario_sn47"]["videos"].append({
            "video_key": vr["video_key"],
            "camera_id": vr["camera_id"],
            "view_type": vr["view_type"],
            "rel_video_path": vr["rel_video_path"],
            "decode_verification_status": vr["decode_verification_status"],
            "verified_decoded_frame_count": vr["verified_decoded_frame_count"],
            "first_verified_frame_ts": vr["first_verified_frame_ts"],
            "last_verified_frame_ts": vr["last_verified_frame_ts"],
            "estimated_display_end_ts": vr["estimated_display_end_ts"],
            "caption_mapping_status": vr["caption_mapping_status"],
            "bbox_ped_status": vr["bbox_ped_status"],
            "bbox_veh_status": vr["bbox_veh_status"],
            "native_window_count": vr["native_window_count"],
        })
    for wr in sorted(target_window_rows, key=lambda x: x["window_key"]):
        recon["target_scenario_sn47"]["windows"].append({
            "window_key": wr["window_key"],
            "camera_id": wr["camera_id"],
            "view_type": wr["view_type"],
            "native_phase_id": wr["native_phase_id"],
            "native_start_sec": wr["native_start_sec"],
            "native_end_sec": wr["native_end_sec"],
            "temporal_status": wr["temporal_status"],
            "technical_eligibility": wr["technical_eligibility"],
        })

    # Missing ref 20230707_32_CY6_T1_Camera4_1.mp4
    cy6_dir = raw_root / "videos" / "train" / "20230707_32_CY6_T1"
    cy6_vids = sorted(p.name for p in cy6_dir.rglob("*.mp4")) if cy6_dir.is_dir() else []
    in_tree: bool | None = None
    if hf_tree_path and hf_tree_path.is_file():
        blob = hf_tree_path.read_text(encoding="utf-8", errors="ignore")
        in_tree = "20230707_32_CY6_T1_Camera4_1.mp4" in blob
    if in_tree is False:
        cls = "GENUINELY_MISSING_IN_UPSTREAM_REVISION"
        ev = (
            f"Absent from local directory (present MP4s: {cy6_vids}) and absent from local "
            f"HuggingFace tree cache ({hf_tree_path.name if hf_tree_path else 'none'}). "
            "No Camera4_1 bbox file exists either. Original annotation reference preserved verbatim; no substitution made."
        )
    else:
        cls = "GENUINELY_MISSING_LOCALLY_UNVERIFIED_UPSTREAM"
        ev = (
            f"Absent from local directory (present MP4s: {cy6_vids}). "
            "No Camera4_1 bbox file exists. Original annotation reference preserved verbatim; no substitution made."
        )
    recon["missing_ref_cy6"].update({
        "present_videos_in_scenario": cy6_vids,
        "present_in_local_hf_tree_cache": in_tree,
        "classification": cls,
        "evidence": ev,
    })
    return recon


def _render_discrepancy_md(recon: dict[str, Any]) -> str:
    lines = ["# Stage 1A — Stage 0 Discrepancy Reconciliation", ""]
    t = recon["timestamp_69_vs_67"]
    lines.append("## 1. Timestamp Accounting: 69 Diagnostic Rows vs 67 Integrity Issues")
    lines.append("")
    if t:
        lines.append(f"- Total diagnostic rows in Stage 0 `timestamp_anomalies.csv`: **{t['total_diagnostic_rows']}**")
        lines.append(f"- Distinct `(split, canonical_scenario_key, camera_id, phase_label)` keys: **{t['distinct_camera_window_keys']}**")
        lines.append(f"- Duplicate diagnostic entries: **{t['duplicate_diagnostic_entries']}**")
        lines.append(f"- Breakdown by `window_status`: `{t['by_window_status']}`")
        lines.append(f"- Breakdown by `exclusion_candidate`: `{t['by_exclusion_candidate']}`")
        lines.append(f"- `integrity_issues.csv` timestamp categories: `{t['integrity_issue_timestamp_counts']}` (sum = **{t['integrity_issue_timestamp_total']}**)")
        lines.append(f"- Reconciliation: {t['explanation']}")
        lines.append("")
        lines.append("Valid diagnostic rows:")
        for vr in t["valid_diagnostic_rows"]:
            lines.append(
                f"- `{vr['split']}/{vr['canonical_scenario_key']}` cam `{vr['camera_id']}` "
                f"phase `{vr['phase_label']}` (`{vr['ann_start_sec']}–{vr['ann_end_sec']}s`)"
            )
    else:
        lines.append("- Stage 0 audit directory was not supplied; skipped CSV comparison.")
    lines.append("")

    sn = recon["target_scenario_sn47"]
    lines.append(f"## 2. Target Scenario Reconciliation: `{sn['scenario_key']}`")
    lines.append("")
    lines.append("All physical source videos (vehicle_view is NOT assigned overhead captions/timestamps):")
    lines.append("")
    lines.append("| Camera ID | View | Decode Status | Decoded Frames | First TS | Last TS | Est. Display End | Caption | Ped BBox | Veh BBox | Native Windows |")
    lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- | ---: |")
    for v in sn["videos"]:
        lines.append(
            f"| `{v['camera_id']}` | `{v['view_type']}` | `{v['decode_verification_status']}` | "
            f"{v['verified_decoded_frame_count']} | {v['first_verified_frame_ts']} | "
            f"{v['last_verified_frame_ts']} | {v['estimated_display_end_ts']} | "
            f"`{v['caption_mapping_status']}` | `{v['bbox_ped_status']}` | `{v['bbox_veh_status']}` | {v['native_window_count']} |"
        )
    lines.append("")
    if sn["windows"]:
        lines.append("Native phase windows (overhead cameras only; vehicle_view has no caption JSON):")
        lines.append("")
        lines.append("| Camera | Phase | Native Start | Native End | Temporal Status | Technical Eligibility |")
        lines.append("| --- | --- | ---: | ---: | --- | --- |")
        for w in sn["windows"]:
            lines.append(
                f"| `{w['camera_id']}` | `{w['native_phase_id']}` | {w['native_start_sec']} | {w['native_end_sec']} | "
                f"`{w['temporal_status']}` | `{w['technical_eligibility']}` |"
            )
    lines.append("")

    cy = recon["missing_ref_cy6"]
    lines.append(f"## 3. Missing Source Video Reference: `{cy['scenario_key']}`")
    lines.append("")
    lines.append(f"- Missing referenced filename: `{cy['missing_filename']}`")
    lines.append(f"- Classification: **{cy['classification']}**")
    lines.append(f"- Present in local HuggingFace tree cache: `{cy['present_in_local_hf_tree_cache']}`")
    lines.append(f"- Evidence: {cy['evidence']}")
    lines.append("")
    return "\n".join(lines)


def _render_stage1a_report(
    summary: dict[str, Any],
    split_integrity: dict[str, Any],
    recon: dict[str, Any],
    test_results_text: str,
    command_str: str,
) -> str:
    cnts = summary["counts"]
    reg = summary["regression_checks"]
    w_by_sk = summary["windows_by_split_and_kind"]
    t_cnt = summary["temporal_status_counts"]
    ov_dist = summary["overrun_bucket_counts"]
    q_cnt = summary["quarantine_counts_by_code"]
    q_sev = summary["quarantine_counts_by_severity"]
    bb_cnt = summary["bbox_status_counts"]
    ann_map = summary["annotation_mapping_summary"]
    dec_cnt = summary["decode_status_counts"]

    lines: list[str] = []
    lines.append("# EVI-VLA Stage 1A — Versioned Source Index (v1) Report")
    lines.append("")
    lines.append(f"- Index version: `{INDEX_VERSION}`")
    lines.append(f"- Execution mode: Local CPU only (no GPU, no training, no inference, no frame extraction, no semantic labeling)")
    lines.append(f"- Raw dataset revision hint: `{summary['dataset_revision_hint'] or 'UNAVAILABLE'}`")
    lines.append(f"- Decode mode: `{summary['decode_mode']}`")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append(
        f"Source Index `v1` links **{cnts['combined']['total_scenarios']}** scenarios "
        f"(`{cnts['train']['staged_scenarios']}+{cnts['val']['staged_scenarios']}` staged, "
        f"`{cnts['train']['normal_scenarios']}+{cnts['val']['normal_scenarios']}` normal_trimmed), "
        f"**{cnts['combined']['videos']}** physical source videos, "
        f"**{cnts['combined']['total_ann_files']}** annotation JSON files, "
        f"**{cnts['combined']['total_windows']}** native annotation windows, and "
        f"**{cnts['combined']['total_vqa']}** native VQA pairs. "
        f"All Stage 0 regression counts passed: **{reg['all_passed']}**. "
        f"Foreign-key errors: **{split_integrity['foreign_key_error_count']}**. "
        f"Duplicate keys: **{split_integrity['duplicate_key_total']}**. "
        f"Cross-split SHA-256 duplicates: **{split_integrity['cross_split_exact_sha256_duplicates']}**."
    )
    lines.append("")
    lines.append("*Note: Technically `ELIGIBLE` windows are **not** verified semantic training examples; no stance or incident-type labels exist in Stage 1A.*")
    lines.append("")

    lines.append("## 2. Implementation Structure")
    lines.append("")
    lines.append("- `src/evi_vla/data/provenance.py` — deterministic identifiers, streaming SHA-256, provenance manifest.")
    lines.append("- `src/evi_vla/data/temporal_integrity.py` — ffprobe metadata/decoded-timestamp analysis, VFR detection, display-interval & overrun classification.")
    lines.append("- `src/evi_vla/data/annotation_mapping.py` — schema-aware parsing for both caption trees, both VQA trees, and both bbox trees.")
    lines.append("- `src/evi_vla/data/source_index.py` — linked-table index builder, FK/leakage checks, quarantine ledger, report renderer.")
    lines.append("- `scripts/build_source_index.py` — reproducible CLI entry point (refuses to overwrite existing output directory).")
    lines.append("")

    lines.append("## 3. Stage 0 Discrepancy Reconciliation")
    lines.append("")
    t69 = recon["timestamp_69_vs_67"]
    if t69:
        lines.append(f"- **69 vs 67**: {t69['explanation']}")
    lines.append(f"- **`train/20230922_17_SN47_T1`**: `{len(recon['target_scenario_sn47']['videos'])}` physical videos reconciled independently (see Section 10 & `discrepancy_reconciliation.md`).")
    lines.append(f"- **`train/20230707_32_CY6_T1_Camera4_1.mp4`**: **{recon['missing_ref_cy6']['classification']}** — {recon['missing_ref_cy6']['evidence']}")
    lines.append("")

    lines.append("## 4. Linked Index Schema")
    lines.append("")
    lines.append("- `scenarios.csv` (1 row per unique scenario; key = `scenario_key`)")
    lines.append("- `videos.csv` (1 row per physical video; key = `video_key`, FK → `scenario_key`)")
    lines.append("- `annotations.csv` (1 row per annotation JSON file; key = `annotation_key`, FK → `scenario_key`)")
    lines.append("- `annotation_video_links.csv` (explicit group-level and camera-level links; FK → `annotation_key`, nullable FK → `video_key`)")
    lines.append("- `windows.csv` (1 row per native camera-phase window from caption annotations; key = `window_key`, FK → `video_key`, `scenario_key`, `annotation_key`)")
    lines.append("- `vqa_pairs.jsonl` (1 row per native QA pair; key = `qa_key`, FK → `scenario_key`, `annotation_key`)")
    lines.append("- `bbox_mappings.csv` (explicit pedestrian & vehicle bbox mapping records with status vocabulary)")
    lines.append("- `temporal_integrity.csv` (per-window temporal diagnostics & overrun metrics)")
    lines.append("- `quarantine.csv` (logical quarantine ledger preserving full discoverability)")
    lines.append("")

    lines.append("## 5. Reference vs Indexed Dataset Counts")
    lines.append("")
    lines.append("| Split | Staged | Normal | Total Scenarios | Videos | Event-Phase VQA | Env VQA | Total VQA | Native Windows |")
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sp in ("train", "val"):
        c = cnts[sp]
        r = STAGE0_REGRESSION_TOTALS[sp]
        lines.append(
            f"| {sp} | {c['staged_scenarios']} / {r['staged_scenarios']} | "
            f"{c['normal_scenarios']} / {r['normal_scenarios']} | "
            f"{c['total_scenarios']} / {r['total_scenarios']} | "
            f"{c['videos']} / {r['videos']} | "
            f"{c['event_phase_vqa']} / {r['event_phase_vqa']} | "
            f"{c['environment_vqa']} / {r['environment_vqa']} | "
            f"{c['total_vqa']} / {r['total_vqa']} | {c['windows']} |"
        )
    cb = cnts["combined"]
    rcb = STAGE0_REGRESSION_TOTALS["combined"]
    lines.append(
        f"| combined | {cnts['train']['staged_scenarios']+cnts['val']['staged_scenarios']} | "
        f"{cnts['train']['normal_scenarios']+cnts['val']['normal_scenarios']} | "
        f"{cb['total_scenarios']} / {rcb['total_scenarios']} | "
        f"{cb['videos']} / {rcb['videos']} | "
        f"{cb['event_phase_vqa']} | {cb['environment_vqa']} | "
        f"{cb['total_vqa']} / {rcb['total_vqa']} | {cb['total_windows']} |"
    )
    lines.append("")
    lines.append(
        f"Annotation JSON counts: caption=`{cb['caption_files']}/{rcb['caption_files']}`, "
        f"vqa=`{cb['vqa_files']}/{rcb['vqa_files']}`, "
        f"bbox_pedestrian=`{cb['bbox_ped_files']}/{rcb['bbox_ped_files']}`, "
        f"bbox_vehicle=`{cb['bbox_veh_files']}/{rcb['bbox_veh_files']}`, "
        f"total=`{cb['total_ann_files']}/{rcb['total_ann_files']}`."
    )
    lines.append("")

    lines.append("## 6. Native Windows by Split & Scenario Kind")
    lines.append("")
    lines.append(f"`{w_by_sk}`")
    lines.append("")

    lines.append("## 7. Camera, View & Annotation Mapping Coverage")
    lines.append("")
    lines.append(f"- View distribution (videos): `{summary['videos_by_split_and_view']}`")
    lines.append(f"- Annotation mapping summary: `{ann_map}`")
    lines.append(f"- Bounding-box status distribution: `{bb_cnt}`")
    lines.append("")

    lines.append("## 8. Decode Coverage & Limitations")
    lines.append("")
    lines.append(f"- Decode verification status counts (videos): `{dec_cnt}`")
    lines.append(f"- VFR detected videos (among decoded-timestamp verified videos): `{summary['vfr_detected_videos']}`")
    lines.append(
        "- Limitation: In default `suspect_and_target` mode, full frame-timestamp decoding (`ffprobe -show_frames`, no pixels written) "
        "runs on the target scenario (`20230922_17_SN47_T1`) plus every video with any phase near or beyond container duration "
        "or failed metadata probe; interior clean videos are marked `METADATA_ONLY_PROBED` (never falsely claimed fully decoded)."
    )
    lines.append("")

    lines.append("## 9. Temporal Integrity & Partial-Window Overrun Distribution")
    lines.append("")
    lines.append(f"- Temporal status counts: `{t_cnt}`")
    lines.append(f"- Overrun diagnostic buckets: `{ov_dist}`")
    lines.append("- *No automatic tolerance threshold was applied; every partial/invalid window remains `QUARANTINED` pending review.*")
    lines.append("")

    lines.append("## 10. Detailed Target Scenario (`train/20230922_17_SN47_T1`)")
    lines.append("")
    for v in recon["target_scenario_sn47"]["videos"]:
        lines.append(
            f"- `{v['camera_id']}` (`{v['view_type']}`): decode=`{v['decode_verification_status']}`, "
            f"frames=`{v['verified_decoded_frame_count']}`, ts=`{v['first_verified_frame_ts']}..{v['last_verified_frame_ts']}s`, "
            f"est_display_end=`{v['estimated_display_end_ts']}s`, caption=`{v['caption_mapping_status']}`, "
            f"bbox_ped=`{v['bbox_ped_status']}`, bbox_veh=`{v['bbox_veh_status']}`, windows=`{v['native_window_count']}`"
        )
    lines.append("")

    lines.append("## 11. Quarantine Breakdown")
    lines.append("")
    lines.append(f"- By severity: `{q_sev}`")
    lines.append(f"- By issue code: `{q_cnt}`")
    lines.append("- *Quarantine is logical only; every underlying video and annotation remains discoverable in the index.*")
    lines.append("")

    lines.append("## 12. Split Integrity, Duplicate & Leakage Checks")
    lines.append("")
    lines.append(f"- Foreign-key errors: `{split_integrity['foreign_key_error_count']}`")
    lines.append(f"- Duplicate key counts: `{split_integrity['duplicate_key_counts']}`")
    lines.append(f"- Cross-split canonical key overlaps: `{split_integrity['cross_split_canonical_key_overlaps']}`")
    lines.append(f"- Cross-split leaf scenario ID overlaps: `{split_integrity['cross_split_leaf_id_overlaps']}`")
    lines.append(f"- Cross-split exact SHA-256 video duplicates: `{split_integrity['cross_split_exact_sha256_duplicates']}`")
    lines.append(f"- Unresolved camera IDs: `{split_integrity['unresolved_camera_ids']}`")
    lines.append("")

    lines.append("## 13. Determinism & Protection Verification")
    lines.append("")
    lines.append("- Deterministic sorting, relative POSIX paths, stable SHA-256/canonical IDs (zero `hash()` usage), UTF-8 encoding.")
    lines.append("- Run timestamps, duration, and machine metadata are isolated in `provenance.json`.")
    lines.append("- Raw dataset (`data/synwts/data`) and Stage 0 outputs (`outputs/stage0/run_001`) are strictly read-only.")
    lines.append("- No Git staging, commit, or push performed.")
    lines.append("")

    lines.append("## 14. Automated Test Results")
    lines.append("")
    lines.append("```text")
    lines.append((test_results_text or "Not embedded.").strip())
    lines.append("```")
    lines.append("")

    lines.append("## 15. Remaining Decisions & Recommendation for Stage 1B")
    lines.append("")
    lines.append("- Confirm disposition of partial end-overrun windows (within 1-frame rounding vs >1-frame truncation vs substantial >2s truncation) during Stage 1B review setup.")
    lines.append("- Decide whether to visually inspect the two `vehile_view_bbox.json` files in `train/normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2/overhead_view/` before assigning them as verified aliases.")
    lines.append("- Confirm `incident_type='unknown'` downstream enum support with the fusion owner.")
    lines.append("- Proceed to **Stage 1B** (scenario-grouped fit/dev/calibration splits, normal-window sampling rules, and blind manual review setup) only after approval.")
    lines.append("")

    lines.append("## 16. Reproduction Command")
    lines.append("")
    lines.append("```powershell")
    lines.append(command_str)
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def build_source_index(
    *,
    raw_root: Path,
    out_dir: Path,
    audit_dir: Path | None = None,
    decode_mode: str = "suspect_and_target",
    probe_videos: bool = True,
    max_workers: int = 4,
    test_results_text: str | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    """Build deterministic versioned Source Index v1 into a new ``out_dir``."""
    t_start = time.perf_counter()
    if decode_mode not in DECODE_MODES:
        raise ValueError(f"Unsupported decode_mode={decode_mode!r}; expected one of {DECODE_MODES}")

    raw_root = raw_root.resolve()
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_root}")

    # Refuse to overwrite an existing output directory.
    out_dir.mkdir(parents=True, exist_ok=False)

    import shutil
    ffprobe_bin = shutil.which("ffprobe")
    rev_sha, rev_note, hf_tree_path = _read_local_revision_info(raw_root)

    # 1. Discover physical source videos
    video_rows: list[dict[str, Any]] = []
    video_abs_by_key: dict[str, Path] = {}
    video_by_key: dict[str, dict[str, Any]] = {}
    videos_by_filename: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    videos_by_sv: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    videos_by_svc: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    scenarios_map: dict[str, dict[str, Any]] = {}
    quarantine_rows: list[dict[str, Any]] = []
    dup_key_counts: Counter[str] = Counter()

    def _ensure_scenario(split: str, rel_sc: str, orig_id: str, kind: str, is_nested: bool) -> dict[str, Any]:
        sk = make_scenario_key(split, rel_sc)
        if sk not in scenarios_map:
            scenarios_map[sk] = {
                "scenario_key": sk,
                "split": split,
                "original_scenario_id": orig_id,
                "rel_scenario_path": f"videos/{split}/{rel_sc}",
                "canonical_rel_scenario": rel_sc,
                "scene_kind": kind,
                "is_nested": is_nested,
                "video_count": 0,
                "camera_count": 0,
                "camera_ids": set(),
                "views": set(),
                "has_overhead_video": False,
                "has_vehicle_video": False,
                "caption_file_count": 0,
                "vqa_file_count": 0,
                "vqa_pair_count": 0,
                "bbox_ped_file_count": 0,
                "bbox_veh_file_count": 0,
                "native_window_count": 0,
                "quarantined_window_count": 0,
                "integrity_status": "OK",
            }
        return scenarios_map[sk]

    for split in OFFICIAL_SPLITS:
        v_base = raw_root / "videos" / split
        if not v_base.is_dir():
            continue
        for p in sorted(v_base.rglob("*")):
            if not p.is_file():
                continue
            rel_split = p.relative_to(v_base)
            if _is_cache_parts(rel_split.parts):
                continue
            if p.suffix.lower() in INCOMPLETE_SUFFIXES or p.suffix.lower() not in VIDEO_SUFFIXES:
                continue

            cls = classify_relative_path(rel_split.parts)
            rel_sc = cls["canonical_scenario_key"]
            orig_id = cls["original_scenario_id"]
            kind = cls["scenario_kind"]
            view = cls["view_type"]
            cam_id = cls["camera_id"]
            rel_vid_path = p.relative_to(raw_root).as_posix()
            sk = make_scenario_key(split, rel_sc)
            vk = make_video_key(sk, view, cam_id)

            if vk in video_by_key:
                dup_key_counts["video_key"] += 1
                # Keep discoverable using unique suffix
                from .provenance import sha256_text
                vk = f"{vk}::{sha256_text(rel_vid_path)[:8]}"

            size_bytes = p.stat().st_size
            is_zero = size_bytes == 0
            is_lfs = is_lfs_pointer(p)
            sha = sha256_file_streaming(p)

            sc = _ensure_scenario(split, rel_sc, orig_id, kind, cls["is_nested"])
            sc["video_count"] += 1
            sc["camera_ids"].add(cam_id)
            sc["views"].add(view)
            if view == "overhead_view":
                sc["has_overhead_video"] = True
            elif view == "vehicle_view":
                sc["has_vehicle_video"] = True

            vr: dict[str, Any] = {
                "video_key": vk,
                "scenario_key": sk,
                "split": split,
                "scene_kind": kind,
                "camera_id": cam_id,
                "camera_status": cls["camera_status"],
                "view_type": view,
                "rel_video_path": rel_vid_path,
                "file_name": p.name,
                "file_size_bytes": size_bytes,
                "sha256": sha,
                "source_availability": "ZERO_BYTE" if is_zero else ("LFS_POINTER" if is_lfs else "PRESENT"),
                "codec": "",
                "width": "",
                "height": "",
                "r_frame_rate": "",
                "avg_frame_rate": "",
                "time_base": "",
                "container_duration_sec": "",
                "stream_duration_sec": "",
                "stream_start_time_sec": "",
                "reported_frame_count": "",
                "verified_decoded_frame_count": "",
                "first_verified_frame_ts": "",
                "last_verified_frame_ts": "",
                "last_non_na_pts_ts": "",
                "na_pts_frame_count": "",
                "median_frame_interval_sec": "",
                "last_frame_duration_sec": "",
                "last_frame_duration_source": "",
                "estimated_display_end_ts": "",
                "is_vfr_detected": "",
                "decode_verification_status": "SKIPPED_INVALID_FILE" if (is_zero or is_lfs) else "NOT_PROBED",
                "caption_mapping_status": "MISSING",
                "bbox_ped_status": BBOX_MISSING,
                "bbox_veh_status": BBOX_MISSING if view == "overhead_view" else BBOX_NOT_APPLICABLE,
                "native_window_count": 0,
                "frame_extraction_eligible": not (is_zero or is_lfs),
                "manual_review_eligible": not (is_zero or is_lfs),
                "integrity_status": "INVALID_FILE" if (is_zero or is_lfs) else "OK",
            }
            if is_zero or is_lfs:
                quarantine_rows.append({
                    "entity_key": vk,
                    "entity_type": "video",
                    "split": split,
                    "scenario_key": sk,
                    "issue_code": "ZERO_BYTE_VIDEO" if is_zero else "GIT_LFS_POINTER",
                    "severity": "CRITICAL",
                    "affected_operation": "decode,frame_extraction,manual_review",
                    "evidence": f"size_bytes={size_bytes}, path={rel_vid_path}",
                    "reason": "Physical video payload is empty or an unhydrated LFS pointer.",
                    "manual_review_required": False,
                    "potentially_recoverable": True,
                })
            video_rows.append(vr)
            video_by_key[vk] = vr
            video_abs_by_key[vk] = p
            videos_by_filename[(split, p.name)].append(vr)
            videos_by_sv[(sk, view)].append(vr)
            videos_by_svc[(sk, view, cam_id)].append(vr)

    # 2. Fast container/stream metadata probe for all valid physical videos
    if probe_videos and ffprobe_bin:
        meta_targets = [vr for vr in video_rows if vr["source_availability"] == "PRESENT"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(probe_video_stream_detailed, video_abs_by_key[vr["video_key"]], ffprobe_bin): vr for vr in meta_targets}
            for fut in concurrent.futures.as_completed(futs):
                vr = futs[fut]
                meta = fut.result()
                if meta["ok"]:
                    vr["codec"] = meta["codec"]
                    vr["width"] = meta["width"] if meta["width"] is not None else ""
                    vr["height"] = meta["height"] if meta["height"] is not None else ""
                    vr["r_frame_rate"] = meta["r_frame_rate"]
                    vr["avg_frame_rate"] = meta["avg_frame_rate"]
                    vr["time_base"] = meta["time_base"]
                    vr["container_duration_sec"] = meta["container_duration_sec"] if meta["container_duration_sec"] is not None else ""
                    vr["stream_duration_sec"] = meta["stream_duration_sec"] if meta["stream_duration_sec"] is not None else ""
                    vr["stream_start_time_sec"] = meta["stream_start_time_sec"] if meta["stream_start_time_sec"] is not None else ""
                    vr["reported_frame_count"] = meta["nb_frames"] if meta["nb_frames"] is not None else ""
                    vr["decode_verification_status"] = "METADATA_ONLY_PROBED"
                else:
                    vr["decode_verification_status"] = "DECODE_FAILURE"
                    vr["integrity_status"] = "DECODE_FAILURE"
                    vr["frame_extraction_eligible"] = False
                    vr["manual_review_eligible"] = False
                    quarantine_rows.append({
                        "entity_key": vr["video_key"],
                        "entity_type": "video",
                        "split": vr["split"],
                        "scenario_key": vr["scenario_key"],
                        "issue_code": "METADATA_PROBE_FAILED",
                        "severity": "HIGH",
                        "affected_operation": "decode,frame_extraction,manual_review",
                        "evidence": f"error={meta['error']}",
                        "reason": "ffprobe could not read stream metadata.",
                        "manual_review_required": True,
                        "potentially_recoverable": False,
                    })

    # 3. Parse all 4 annotation families
    annotation_rows: list[dict[str, Any]] = []
    annotation_keys: set[str] = set()
    link_rows: list[dict[str, Any]] = []
    vqa_rows: list[dict[str, Any]] = []
    qa_keys_seen: set[str] = set()
    captions_parsed: list[dict[str, Any]] = []
    bboxes_parsed_by_cat: dict[str, list[dict[str, Any]]] = {"pedestrian": [], "vehicle": []}

    ann_specs = [
        ("caption", raw_root / "annotations" / "caption"),
        ("vqa", raw_root / "annotations" / "vqa"),
        ("bbox_pedestrian", raw_root / "annotations" / "bbox_annotated" / "pedestrian"),
        ("bbox_vehicle", raw_root / "annotations" / "bbox_annotated" / "vehicle"),
    ]

    for family, fam_root in ann_specs:
        if not fam_root.is_dir():
            continue
        for split in OFFICIAL_SPLITS:
            s_root = fam_root / split
            if not s_root.is_dir():
                continue
            for p in sorted(s_root.rglob("*.json")):
                if not p.is_file():
                    continue
                rel_split = p.relative_to(s_root)
                if _is_cache_parts(rel_split.parts):
                    continue
                cls = classify_relative_path(rel_split.parts)
                rel_sc = cls["canonical_scenario_key"]
                sk = make_scenario_key(split, rel_sc)
                view = cls["view_type"]
                cam_id = cls["camera_id"]
                rel_path = p.relative_to(raw_root).as_posix()
                ak = make_annotation_key(family, rel_path)
                if ak in annotation_keys:
                    dup_key_counts["annotation_key"] += 1
                annotation_keys.add(ak)

                if sk not in scenarios_map:
                    _ensure_scenario(split, rel_sc, cls["original_scenario_id"], cls["scenario_kind"], cls["is_nested"])
                sc = scenarios_map[sk]

                if family == "caption":
                    parsed = parse_caption_detailed(p)
                    sc["caption_file_count"] += 1
                    mapping_status = "MAPPED"
                    mapping_evidence = ""
                    matched_vids: list[dict[str, Any]] = []
                    if view == "overhead_view":
                        # Group-level link via native overhead_videos list (dedupe repeated raw entries)
                        seen_vks: set[str] = set()
                        dup_refs: list[str] = []
                        for ref_name in parsed["native_video_refs"]:
                            hits = videos_by_filename.get((split, ref_name), [])
                            if hits:
                                for h in hits:
                                    if h["video_key"] in seen_vks:
                                        dup_refs.append(ref_name)
                                        link_rows.append({
                                            "annotation_key": ak,
                                            "family": family,
                                            "link_scope": "GROUP_OVERHEAD",
                                            "video_key": h["video_key"],
                                            "scenario_key": sk,
                                            "native_video_ref": ref_name,
                                            "link_status": "DUPLICATE_NATIVE_REF",
                                            "evidence": "repeated_entry_in_overhead_videos_deduplicated_for_windows",
                                        })
                                        quarantine_rows.append({
                                            "entity_key": f"{ak}::dup::{ref_name}",
                                            "entity_type": "annotation_link",
                                            "split": split,
                                            "scenario_key": sk,
                                            "issue_code": "DUPLICATE_NATIVE_VIDEO_REF",
                                            "severity": "WARNING",
                                            "affected_operation": "window_construction",
                                            "evidence": f"annotation={rel_path}, duplicate_ref={ref_name}",
                                            "reason": "Raw overhead_videos list repeats the same video filename; deduplicated when building windows.",
                                            "manual_review_required": False,
                                            "potentially_recoverable": True,
                                        })
                                        continue
                                    seen_vks.add(h["video_key"])
                                    matched_vids.append(h)
                                    link_rows.append({
                                        "annotation_key": ak,
                                        "family": family,
                                        "link_scope": "GROUP_OVERHEAD",
                                        "video_key": h["video_key"],
                                        "scenario_key": sk,
                                        "native_video_ref": ref_name,
                                        "link_status": "MATCHED",
                                        "evidence": "exact_filename_match_in_overhead_videos",
                                    })
                            else:
                                mapping_status = "PARTIAL_MISSING_VIDEO_REF"
                                link_rows.append({
                                    "annotation_key": ak,
                                    "family": family,
                                    "link_scope": "GROUP_OVERHEAD",
                                    "video_key": "",
                                    "scenario_key": sk,
                                    "native_video_ref": ref_name,
                                    "link_status": "MISSING_VIDEO_REF",
                                    "evidence": "referenced_in_caption_overhead_videos_but_absent_on_disk",
                                })
                                quarantine_rows.append({
                                    "entity_key": f"{ak}::ref::{ref_name}",
                                    "entity_type": "video_reference",
                                    "split": split,
                                    "scenario_key": sk,
                                    "issue_code": "MISSING_REFERENCED_VIDEO",
                                    "severity": "HIGH",
                                    "affected_operation": "video_linking,frame_extraction",
                                    "evidence": f"annotation={rel_path}, missing_ref={ref_name}",
                                    "reason": "Annotation references a video file that does not exist on disk.",
                                    "manual_review_required": False,
                                    "potentially_recoverable": False,
                                })
                        mapping_evidence = f"overhead_group_refs={len(parsed['native_video_refs'])},unique_matched={len(matched_vids)},dup_refs={len(dup_refs)}"
                        if dup_refs:
                            parsed["warnings"].append(f"duplicate_native_video_refs:{dup_refs}")
                    else:
                        # Camera-specific vehicle_view caption
                        hits = videos_by_sv.get((sk, view), [])
                        if len(hits) == 1:
                            matched_vids = hits
                            ref_name = parsed["native_video_refs"][0] if parsed["native_video_refs"] else hits[0]["file_name"]
                            link_rows.append({
                                "annotation_key": ak,
                                "family": family,
                                "link_scope": "CAMERA_SPECIFIC",
                                "video_key": hits[0]["video_key"],
                                "scenario_key": sk,
                                "native_video_ref": ref_name,
                                "link_status": "MATCHED",
                                "evidence": "scenario_view_match_vehicle_view",
                            })
                            mapping_evidence = "matched_single_vehicle_view_video"
                        elif len(hits) > 1:
                            mapping_status = "AMBIGUOUS"
                            mapping_evidence = f"multiple_videos_for_view={len(hits)}"
                        else:
                            mapping_status = "ORPHAN"
                            mapping_evidence = "no_matching_video_for_view"

                    for h in matched_vids:
                        h["caption_mapping_status"] = "MAPPED" if mapping_status == "MAPPED" else mapping_status
                    captions_parsed.append({
                        "annotation_key": ak,
                        "scenario_key": sk,
                        "split": split,
                        "view_type": view,
                        "rel_path": rel_path,
                        "parsed": parsed,
                        "matched_videos": matched_vids,
                    })
                    annotation_rows.append({
                        "annotation_key": ak,
                        "family": family,
                        "split": split,
                        "scenario_key": sk,
                        "view_group": view,
                        "camera_id": cam_id if view != "overhead_view" else "GROUP",
                        "rel_path": rel_path,
                        "file_size_bytes": parsed["file_size_bytes"],
                        "sha256": parsed["sha256"],
                        "schema_variant": parsed["schema_variant"],
                        "native_scenario_ref": parsed["native_scenario_ref"],
                        "native_video_refs": "|".join(parsed["native_video_refs"]),
                        "parse_ok": parsed["ok"],
                        "record_count": len(parsed["phases"]),
                        "mapping_status": mapping_status,
                        "mapping_evidence": mapping_evidence,
                        "warnings": "; ".join(cls["warnings"] + parsed["warnings"]),
                    })

                elif family == "vqa":
                    parsed = parse_vqa_detailed(p)
                    sc["vqa_file_count"] += 1
                    sc["vqa_pair_count"] += len(parsed["qa_items"])
                    mapping_status = "MAPPED"
                    missing_refs = 0
                    if view == "environment":
                        link_rows.append({
                            "annotation_key": ak,
                            "family": family,
                            "link_scope": "SCENARIO_ENVIRONMENT",
                            "video_key": "",
                            "scenario_key": sk,
                            "native_video_ref": "|".join(parsed["native_video_refs"]),
                            "link_status": "MATCHED_SCENARIO_SCOPE",
                            "evidence": "environment_vqa_scoped_to_scenario_not_replicated_per_camera",
                        })
                    else:
                        if parsed["native_video_refs"]:
                            seen_vqa_vks: set[str] = set()
                            for ref_name in parsed["native_video_refs"]:
                                hits = videos_by_filename.get((split, ref_name), [])
                                if hits:
                                    for h in hits:
                                        if h["video_key"] in seen_vqa_vks:
                                            link_rows.append({
                                                "annotation_key": ak,
                                                "family": family,
                                                "link_scope": "GROUP_OVERHEAD" if view == "overhead_view" else "CAMERA_SPECIFIC",
                                                "video_key": h["video_key"],
                                                "scenario_key": sk,
                                                "native_video_ref": ref_name,
                                                "link_status": "DUPLICATE_NATIVE_REF",
                                                "evidence": "repeated_entry_in_vqa_video_refs",
                                            })
                                            quarantine_rows.append({
                                                "entity_key": f"{ak}::dup::{ref_name}",
                                                "entity_type": "annotation_link",
                                                "split": split,
                                                "scenario_key": sk,
                                                "issue_code": "DUPLICATE_NATIVE_VIDEO_REF",
                                                "severity": "WARNING",
                                                "affected_operation": "annotation_linking",
                                                "evidence": f"annotation={rel_path}, duplicate_ref={ref_name}",
                                                "reason": "Raw VQA video list repeats the same video filename.",
                                                "manual_review_required": False,
                                                "potentially_recoverable": True,
                                            })
                                            continue
                                        seen_vqa_vks.add(h["video_key"])
                                        link_rows.append({
                                            "annotation_key": ak,
                                            "family": family,
                                            "link_scope": "GROUP_OVERHEAD" if view == "overhead_view" else "CAMERA_SPECIFIC",
                                            "video_key": h["video_key"],
                                            "scenario_key": sk,
                                            "native_video_ref": ref_name,
                                            "link_status": "MATCHED",
                                            "evidence": "exact_filename_match_in_vqa_refs",
                                        })
                                else:
                                    missing_refs += 1
                                    mapping_status = "PARTIAL_MISSING_VIDEO_REF"
                                    link_rows.append({
                                        "annotation_key": ak,
                                        "family": family,
                                        "link_scope": "GROUP_OVERHEAD" if view == "overhead_view" else "CAMERA_SPECIFIC",
                                        "video_key": "",
                                        "scenario_key": sk,
                                        "native_video_ref": ref_name,
                                        "link_status": "MISSING_VIDEO_REF",
                                        "evidence": "referenced_in_vqa_but_absent_on_disk",
                                    })
                        else:
                            hits = videos_by_sv.get((sk, view), [])
                            for h in hits:
                                link_rows.append({
                                    "annotation_key": ak,
                                    "family": family,
                                    "link_scope": "CAMERA_SPECIFIC" if view == "vehicle_view" else "GROUP_OVERHEAD",
                                    "video_key": h["video_key"],
                                    "scenario_key": sk,
                                    "native_video_ref": h["file_name"],
                                    "link_status": "MATCHED",
                                    "evidence": "scenario_view_match",
                                })
                    for q_item in parsed["qa_items"]:
                        qk = make_qa_key(sk, view or "unknown", q_item["qa_family"], q_item["json_pointer"])
                        if qk in qa_keys_seen:
                            dup_key_counts["qa_key"] += 1
                        qa_keys_seen.add(qk)
                        vqa_rows.append({
                            "qa_key": qk,
                            "scenario_key": sk,
                            "annotation_key": ak,
                            "split": split,
                            "rel_annotation_path": rel_path,
                            "record_index": q_item["record_index"],
                            "json_pointer": q_item["json_pointer"],
                            "qa_family": q_item["qa_family"],
                            "scope": view,
                            "phase_ref": q_item["phase_ref"],
                            "question": q_item["question"],
                            "options": q_item["options"],
                            "correct_key": q_item["correct_key"],
                            "parse_ok": q_item["parse_ok"],
                            "parse_error": q_item["parse_error"],
                            "mapping_status": mapping_status,
                        })
                    annotation_rows.append({
                        "annotation_key": ak,
                        "family": family,
                        "split": split,
                        "scenario_key": sk,
                        "view_group": view,
                        "camera_id": "ENV" if view == "environment" else ("GROUP" if view == "overhead_view" else cam_id),
                        "rel_path": rel_path,
                        "file_size_bytes": parsed["file_size_bytes"],
                        "sha256": parsed["sha256"],
                        "schema_variant": parsed["schema_variant"],
                        "native_scenario_ref": parsed["native_scenario_ref"],
                        "native_video_refs": "|".join(parsed["native_video_refs"]),
                        "parse_ok": parsed["ok"],
                        "record_count": len(parsed["qa_items"]),
                        "mapping_status": mapping_status,
                        "mapping_evidence": f"conv={parsed['conversation_count']},env={parsed['environment_count']},missing_refs={missing_refs}",
                        "warnings": "; ".join(cls["warnings"] + parsed["warnings"]),
                    })

                else:  # bbox_pedestrian or bbox_vehicle
                    cat = "pedestrian" if family == "bbox_pedestrian" else "vehicle"
                    parsed = parse_bbox_detailed(p)
                    if cat == "pedestrian":
                        sc["bbox_ped_file_count"] += 1
                    else:
                        sc["bbox_veh_file_count"] += 1
                    hits = videos_by_svc.get((sk, view, cam_id), [])
                    is_typo = cls["camera_status"] == "ambiguous_typo"
                    if is_typo:
                        m_status = BBOX_AMBIGUOUS
                        m_ev = (
                            f"filename_typo_vehile_view_in_{view}_dir; distinct_sha256={parsed['sha256'][:12]}; "
                            f"n={parsed['bbox_count']}; img_ids={parsed['min_image_id']}..{parsed['max_image_id']}; "
                            f"sample_first_bbox={parsed['sample_first_bbox']}"
                        )
                    elif len(hits) == 1:
                        m_status = BBOX_PRESENT_EMPTY if parsed["is_empty"] else BBOX_PRESENT_NONEMPTY
                        m_ev = "exact_scenario_view_camera_match"
                        link_rows.append({
                            "annotation_key": ak,
                            "family": family,
                            "link_scope": "CAMERA_SPECIFIC",
                            "video_key": hits[0]["video_key"],
                            "scenario_key": sk,
                            "native_video_ref": hits[0]["file_name"],
                            "link_status": "MATCHED",
                            "evidence": m_ev,
                        })
                    elif len(hits) > 1:
                        m_status = BBOX_AMBIGUOUS
                        m_ev = f"multiple_videos_matched={len(hits)}"
                    else:
                        m_status = BBOX_ORPHAN
                        m_ev = "no_matching_video_for_scenario_view_camera"

                    bboxes_parsed_by_cat[cat].append({
                        "annotation_key": ak,
                        "scenario_key": sk,
                        "split": split,
                        "view_type": view,
                        "camera_id": cam_id,
                        "rel_path": rel_path,
                        "parsed": parsed,
                        "mapping_status": m_status,
                        "mapping_evidence": m_ev,
                        "matched_videos": hits if (len(hits) == 1 and not is_typo) else [],
                        "is_typo": is_typo,
                    })
                    annotation_rows.append({
                        "annotation_key": ak,
                        "family": family,
                        "split": split,
                        "scenario_key": sk,
                        "view_group": view,
                        "camera_id": cam_id,
                        "rel_path": rel_path,
                        "file_size_bytes": parsed["file_size_bytes"],
                        "sha256": parsed["sha256"],
                        "schema_variant": parsed["schema_variant"],
                        "native_scenario_ref": "",
                        "native_video_refs": "",
                        "parse_ok": parsed["ok"],
                        "record_count": parsed["bbox_count"],
                        "mapping_status": m_status,
                        "mapping_evidence": m_ev,
                        "warnings": "; ".join(cls["warnings"] + parsed["warnings"]),
                    })

    # 4. Build bbox_mappings.csv (video-level expected slots + orphan/ambiguous files)
    bbox_mapping_rows: list[dict[str, Any]] = []
    bbox_keys_seen: set[str] = set()
    bbox_lookup: dict[tuple[str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    typo_candidates_by_sc_cat: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for cat in ("pedestrian", "vehicle"):
        for bp in bboxes_parsed_by_cat[cat]:
            if bp["is_typo"]:
                typo_candidates_by_sc_cat[(bp["scenario_key"], cat)].append(bp)
            elif bp["matched_videos"]:
                for mv in bp["matched_videos"]:
                    bbox_lookup[(cat, mv["video_key"], "", "")].append(bp)

    for vr in sorted(video_rows, key=lambda x: x["video_key"]):
        vk = vr["video_key"]
        sk = vr["scenario_key"]
        for cat in ("pedestrian", "vehicle"):
            hits = bbox_lookup.get((cat, vk, "", ""), [])
            bk = make_bbox_key(cat, sk, vr["view_type"], vr["camera_id"])
            if bk in bbox_keys_seen:
                dup_key_counts["bbox_key"] += 1
            bbox_keys_seen.add(bk)
            typo_cands = typo_candidates_by_sc_cat.get((sk, cat), []) if vr["view_type"] == "vehicle_view" else []
            if len(hits) == 1:
                bp = hits[0]
                status = bp["mapping_status"]
                if cat == "pedestrian":
                    vr["bbox_ped_status"] = status
                else:
                    vr["bbox_veh_status"] = status
                bbox_mapping_rows.append({
                    "bbox_mapping_key": bk,
                    "category": cat,
                    "scenario_key": sk,
                    "split": vr["split"],
                    "video_key": vk,
                    "view_type": vr["view_type"],
                    "camera_id": vr["camera_id"],
                    "annotation_key": bp["annotation_key"],
                    "rel_bbox_path": bp["rel_path"],
                    "bbox_count": bp["parsed"]["bbox_count"],
                    "min_image_id": bp["parsed"]["min_image_id"] if bp["parsed"]["min_image_id"] is not None else "",
                    "max_image_id": bp["parsed"]["max_image_id"] if bp["parsed"]["max_image_id"] is not None else "",
                    "mapping_status": status,
                    "evidence": bp["mapping_evidence"],
                    "candidate_alias_path": "",
                })
            elif cat == "vehicle" and vr["view_type"] != "overhead_view":
                status = BBOX_AMBIGUOUS if typo_cands else BBOX_NOT_APPLICABLE
                vr["bbox_veh_status"] = status
                bbox_mapping_rows.append({
                    "bbox_mapping_key": bk,
                    "category": cat,
                    "scenario_key": sk,
                    "split": vr["split"],
                    "video_key": vk,
                    "view_type": vr["view_type"],
                    "camera_id": vr["camera_id"],
                    "annotation_key": typo_cands[0]["annotation_key"] if typo_cands else "",
                    "rel_bbox_path": "",
                    "bbox_count": typo_cands[0]["parsed"]["bbox_count"] if typo_cands else 0,
                    "min_image_id": "",
                    "max_image_id": "",
                    "mapping_status": status,
                    "evidence": (
                        "vehicle_bbox_not_documented_for_vehicle_view; misplaced_typo_file_exists_in_overhead_dir_unverified_visual_alignment"
                        if typo_cands
                        else "vehicle_bbox_not_expected_for_ego_vehicle_view"
                    ),
                    "candidate_alias_path": typo_cands[0]["rel_path"] if typo_cands else "",
                })
            else:
                status = BBOX_AMBIGUOUS if typo_cands else BBOX_MISSING
                if cat == "pedestrian":
                    vr["bbox_ped_status"] = status
                else:
                    vr["bbox_veh_status"] = status
                bbox_mapping_rows.append({
                    "bbox_mapping_key": bk,
                    "category": cat,
                    "scenario_key": sk,
                    "split": vr["split"],
                    "video_key": vk,
                    "view_type": vr["view_type"],
                    "camera_id": vr["camera_id"],
                    "annotation_key": typo_cands[0]["annotation_key"] if typo_cands else "",
                    "rel_bbox_path": "",
                    "bbox_count": typo_cands[0]["parsed"]["bbox_count"] if typo_cands else 0,
                    "min_image_id": "",
                    "max_image_id": "",
                    "mapping_status": status,
                    "evidence": (
                        "missing_expected_bbox_file; candidate_typo_file_in_overhead_dir_pending_visual_review"
                        if typo_cands
                        else "no_matching_bbox_file_on_disk"
                    ),
                    "candidate_alias_path": typo_cands[0]["rel_path"] if typo_cands else "",
                })
                quarantine_rows.append({
                    "entity_key": bk,
                    "entity_type": "bbox_mapping",
                    "split": vr["split"],
                    "scenario_key": sk,
                    "issue_code": "AMBIGUOUS_TYPO_BBOX" if typo_cands else "MISSING_BBOX",
                    "severity": "WARNING",
                    "affected_operation": "bbox_crop,grounding",
                    "evidence": f"video={vk}, candidate={typo_cands[0]['rel_path'] if typo_cands else 'none'}",
                    "reason": (
                        "Candidate typo filename (vehile_view_bbox.json) misplaced under overhead_view/; visual alignment unverified."
                        if typo_cands
                        else "Expected bbox annotation file is missing."
                    ),
                    "manual_review_required": bool(typo_cands),
                    "potentially_recoverable": bool(typo_cands),
                })

    # Add explicit rows for orphan / misplaced typo bbox files
    for cat in ("pedestrian", "vehicle"):
        for bp in bboxes_parsed_by_cat[cat]:
            if bp["is_typo"] or not bp["matched_videos"]:
                bk = make_bbox_key(cat, bp["scenario_key"], bp["view_type"], bp["camera_id"], bp["rel_path"])
                bbox_mapping_rows.append({
                    "bbox_mapping_key": bk,
                    "category": cat,
                    "scenario_key": bp["scenario_key"],
                    "split": bp["split"],
                    "video_key": "",
                    "view_type": bp["view_type"],
                    "camera_id": bp["camera_id"],
                    "annotation_key": bp["annotation_key"],
                    "rel_bbox_path": bp["rel_path"],
                    "bbox_count": bp["parsed"]["bbox_count"],
                    "min_image_id": bp["parsed"]["min_image_id"] if bp["parsed"]["min_image_id"] is not None else "",
                    "max_image_id": bp["parsed"]["max_image_id"] if bp["parsed"]["max_image_id"] is not None else "",
                    "mapping_status": bp["mapping_status"],
                    "evidence": bp["mapping_evidence"],
                    "candidate_alias_path": "",
                })

    # 5. Decide which videos need full read-only decoded timestamp inspection
    suspect_video_keys: set[str] = set()
    for vr in video_rows:
        if f"/{TARGET_ANOMALY_SCENARIO}/" in vr["video_key"]:
            suspect_video_keys.add(vr["video_key"])

    if decode_mode == "all":
        suspect_video_keys = {vr["video_key"] for vr in video_rows if vr["source_availability"] == "PRESENT"}
    elif decode_mode == "suspect_and_target":
        for cp in captions_parsed:
            phases = cp["parsed"]["phases"]
            for mv in cp["matched_videos"]:
                dur = mv["container_duration_sec"]
                if dur == "" or mv["decode_verification_status"] == "DECODE_FAILURE":
                    suspect_video_keys.add(mv["video_key"])
                    continue
                dur_f = float(dur)
                for ph in phases:
                    st = ph["start_sec"]
                    et = ph["end_sec"]
                    if st is None or et is None or st < 0 or et <= st or et > dur_f - 0.25:
                        suspect_video_keys.add(mv["video_key"])
                        break

    if probe_videos and ffprobe_bin and decode_mode != "none" and suspect_video_keys:
        dec_targets = [video_by_key[vk] for vk in sorted(suspect_video_keys) if video_by_key[vk]["source_availability"] == "PRESENT"]
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(decode_frame_timestamps, video_abs_by_key[vr["video_key"]], ffprobe_bin, vr["r_frame_rate"]): vr
                for vr in dec_targets
            }
            for fut in concurrent.futures.as_completed(futs):
                vr = futs[fut]
                dec = fut.result()
                if dec["ok"]:
                    vr["verified_decoded_frame_count"] = dec["decoded_frame_count"]
                    vr["first_verified_frame_ts"] = dec["first_frame_ts"]
                    vr["last_verified_frame_ts"] = dec["last_frame_ts"]
                    vr["last_non_na_pts_ts"] = dec["last_non_na_pts_ts"] if dec["last_non_na_pts_ts"] is not None else ""
                    vr["na_pts_frame_count"] = dec["na_pts_frame_count"]
                    vr["median_frame_interval_sec"] = dec["median_frame_interval_sec"] if dec["median_frame_interval_sec"] is not None else ""
                    vr["last_frame_duration_sec"] = dec["last_frame_duration_sec"] if dec["last_frame_duration_sec"] is not None else ""
                    vr["last_frame_duration_source"] = dec["last_frame_duration_source"]
                    vr["estimated_display_end_ts"] = dec["estimated_display_end_ts"] if dec["estimated_display_end_ts"] is not None else ""
                    vr["is_vfr_detected"] = dec["is_vfr_detected"]
                    vr["decode_verification_status"] = "VERIFIED_DECODED_TIMESTAMPS"
                else:
                    vr["decode_verification_status"] = "DECODE_FAILURE"
                    vr["integrity_status"] = "DECODE_FAILURE"

    # 6. Build native windows.csv and temporal_integrity.csv
    window_rows: list[dict[str, Any]] = []
    temporal_rows: list[dict[str, Any]] = []
    window_keys_seen: set[str] = set()

    for cp in sorted(captions_parsed, key=lambda x: x["annotation_key"]):
        ak = cp["annotation_key"]
        phases = cp["parsed"]["phases"]
        for mv in sorted(cp["matched_videos"], key=lambda x: x["video_key"]):
            vk = mv["video_key"]
            sk = mv["scenario_key"]
            # Prefer verified decoded bounds; fall back to container metadata honestly marked
            if mv["decode_verification_status"] == "VERIFIED_DECODED_TIMESTAMPS":
                v_start = float(mv["first_verified_frame_ts"]) if mv["first_verified_frame_ts"] != "" else None
                v_end = float(mv["estimated_display_end_ts"]) if mv["estimated_display_end_ts"] != "" else None
                last_ts = float(mv["last_verified_frame_ts"]) if mv["last_verified_frame_ts"] != "" else None
                fi = float(mv["median_frame_interval_sec"]) if mv["median_frame_interval_sec"] != "" else None
                bound_src = "verified_decoded_frame_timestamps"
                dec_st = "ok"
                is_vfr = bool(mv["is_vfr_detected"])
            elif mv["decode_verification_status"] == "METADATA_ONLY_PROBED":
                v_start = float(mv["stream_start_time_sec"]) if mv["stream_start_time_sec"] != "" else 0.0
                v_end = float(mv["container_duration_sec"]) if mv["container_duration_sec"] != "" else None
                last_ts = None
                fi = None
                bound_src = "container_metadata_only"
                dec_st = "metadata_only"
                is_vfr = False
            elif mv["decode_verification_status"] == "DECODE_FAILURE":
                v_start = v_end = last_ts = fi = None
                bound_src = "decode_failure"
                dec_st = "failed"
                is_vfr = False
            else:
                v_start = v_end = last_ts = fi = None
                bound_src = "unverified"
                dec_st = "unverified"
                is_vfr = False

            for ph in phases:
                wk = make_window_key(vk, ph["phase_label"], ph["phase_index"], ak)
                if wk in window_keys_seen:
                    dup_key_counts["window_key"] += 1
                window_keys_seen.add(wk)

                t_res = classify_temporal_window(
                    ann_start=ph["start_sec"],
                    ann_end=ph["end_sec"],
                    video_start=v_start,
                    video_display_end=v_end,
                    last_frame_ts=last_ts,
                    frame_interval_sec=fi,
                    decode_status=dec_st,
                    origin_resolved=True,
                    is_vfr=is_vfr,
                )
                status = t_res["temporal_status"]
                tech_elig = t_res["technical_eligibility"]
                q_reason = "" if tech_elig == "ELIGIBLE" else f"{status} ({t_res['overrun_bucket']})"

                mv["native_window_count"] += 1
                scenarios_map[sk]["native_window_count"] += 1
                if tech_elig != "ELIGIBLE":
                    scenarios_map[sk]["quarantined_window_count"] += 1
                    sev = "HIGH" if status in (STATUS_INVALID_AFTER_END, STATUS_INVALID_BEFORE_START, STATUS_DECODE_FAILURE) else "WARNING"
                    quarantine_rows.append({
                        "entity_key": wk,
                        "entity_type": "window",
                        "split": mv["split"],
                        "scenario_key": sk,
                        "issue_code": status,
                        "severity": sev,
                        "affected_operation": "frame_extraction,manual_review",
                        "evidence": (
                            f"video={vk}, phase={ph['phase_label']}, ann={ph['start_raw']}..{ph['end_raw']}s, "
                            f"video_bounds={v_start}..{v_end}s ({bound_src}), end_overrun={t_res['end_overrun_sec']}s"
                        ),
                        "reason": q_reason,
                        "manual_review_required": status in (STATUS_PARTIAL_START, STATUS_PARTIAL_END, STATUS_PARTIAL_BOTH, STATUS_UNRESOLVED_ORIGIN),
                        "potentially_recoverable": status in (STATUS_PARTIAL_START, STATUS_PARTIAL_END, STATUS_PARTIAL_BOTH),
                    })

                window_rows.append({
                    "window_key": wk,
                    "scenario_key": sk,
                    "video_key": vk,
                    "annotation_key": ak,
                    "split": mv["split"],
                    "scene_kind": mv["scene_kind"],
                    "camera_id": mv["camera_id"],
                    "view_type": mv["view_type"],
                    "native_phase_id": ph["phase_label"],
                    "phase_index": ph["phase_index"],
                    "annotation_source": cp["rel_path"],
                    "native_start_sec": ph["start_raw"],
                    "native_end_sec": ph["end_raw"],
                    "original_duration_sec": t_res["original_duration_sec"] if t_res["original_duration_sec"] is not None else "",
                    "video_time_range_sec": f"{v_start}..{v_end}" if (v_start is not None and v_end is not None) else "",
                    "bounds_source": bound_src,
                    "available_overlap_sec": t_res["available_overlap_sec"] if t_res["available_overlap_sec"] is not None else "",
                    "start_underrun_sec": t_res["start_underrun_sec"] if t_res["start_underrun_sec"] is not None else "",
                    "end_overrun_sec": t_res["end_overrun_sec"] if t_res["end_overrun_sec"] is not None else "",
                    "temporal_status": status,
                    "mapping_evidence": "overhead_group_caption_ref" if mv["view_type"] == "overhead_view" else "vehicle_view_caption",
                    "technical_eligibility": tech_elig,
                    "quarantine_reason": q_reason,
                })
                temporal_rows.append({
                    "window_key": wk,
                    "video_key": vk,
                    "scenario_key": sk,
                    "split": mv["split"],
                    "view_type": mv["view_type"],
                    "camera_id": mv["camera_id"],
                    "native_phase_id": ph["phase_label"],
                    "bounds_source": bound_src,
                    "original_duration_sec": t_res["original_duration_sec"] if t_res["original_duration_sec"] is not None else "",
                    "available_duration_sec": t_res["available_overlap_sec"] if t_res["available_overlap_sec"] is not None else "",
                    "missing_duration_sec": t_res["missing_duration_sec"] if t_res["missing_duration_sec"] is not None else "",
                    "available_fraction": t_res["available_fraction"] if t_res["available_fraction"] is not None else "",
                    "end_overrun_sec": t_res["end_overrun_sec"] if t_res["end_overrun_sec"] is not None else "",
                    "end_overrun_past_last_pts_sec": t_res["end_overrun_past_last_pts_sec"] if t_res["end_overrun_past_last_pts_sec"] is not None else "",
                    "approx_missing_frames": t_res["approx_missing_frames"] if t_res["approx_missing_frames"] is not None else "",
                    "overrun_vs_frame_interval": t_res["overrun_vs_frame_interval"] if t_res["overrun_vs_frame_interval"] is not None else "",
                    "is_vfr_detected": is_vfr,
                    "temporal_status": status,
                    "overrun_bucket": t_res["overrun_bucket"],
                })

    # Log missing caption videos in quarantine (without disqualifying vision-only review!)
    for vr in video_rows:
        if vr["caption_mapping_status"] == "MISSING":
            quarantine_rows.append({
                "entity_key": vr["video_key"],
                "entity_type": "video",
                "split": vr["split"],
                "scenario_key": vr["scenario_key"],
                "issue_code": "MISSING_TEMPORAL_ANNOTATION",
                "severity": "WARNING",
                "affected_operation": "native_window_construction",
                "evidence": f"video={vr['rel_video_path']}, view={vr['view_type']}",
                "reason": "No caption JSON exists for this view; native temporal windows not manufactured.",
                "manual_review_required": True,
                "potentially_recoverable": True,
            })

    # Finalize scenario rows
    scenario_rows: list[dict[str, Any]] = []
    for sk in sorted(scenarios_map.keys()):
        sc = scenarios_map[sk]
        status = "HAS_QUARANTINED_WINDOWS" if sc["quarantined_window_count"] > 0 else "OK"
        scenario_rows.append({
            "scenario_key": sk,
            "split": sc["split"],
            "original_scenario_id": sc["original_scenario_id"],
            "canonical_rel_scenario": sc["canonical_rel_scenario"],
            "rel_scenario_path": sc["rel_scenario_path"],
            "scene_kind": sc["scene_kind"],
            "is_nested": sc["is_nested"],
            "video_count": sc["video_count"],
            "camera_count": len(sc["camera_ids"]),
            "views": "|".join(sorted(sc["views"])),
            "caption_available": sc["caption_file_count"] > 0,
            "caption_file_count": sc["caption_file_count"],
            "vqa_available": sc["vqa_file_count"] > 0,
            "vqa_file_count": sc["vqa_file_count"],
            "vqa_pair_count": sc["vqa_pair_count"],
            "bbox_ped_file_count": sc["bbox_ped_file_count"],
            "bbox_veh_file_count": sc["bbox_veh_file_count"],
            "native_window_count": sc["native_window_count"],
            "quarantined_window_count": sc["quarantined_window_count"],
            "integrity_status": status,
        })

    # 7. Deterministic sorting across all tables
    video_rows.sort(key=lambda x: x["video_key"])
    annotation_rows.sort(key=lambda x: x["annotation_key"])
    link_rows.sort(key=lambda x: (x["annotation_key"], x["video_key"], x["native_video_ref"], x["link_status"]))
    window_rows.sort(key=lambda x: x["window_key"])
    temporal_rows.sort(key=lambda x: x["window_key"])
    vqa_rows.sort(key=lambda x: x["qa_key"])
    bbox_mapping_rows.sort(key=lambda x: x["bbox_mapping_key"])
    quarantine_rows.sort(key=lambda x: (x["severity"], x["issue_code"], x["entity_key"]))

    # 8. Foreign-key & split integrity verification
    fk_errors: list[str] = []
    sc_key_set = set(scenarios_map.keys())
    vid_key_set = set(video_by_key.keys())
    for vr in video_rows:
        if vr["scenario_key"] not in sc_key_set:
            fk_errors.append(f"video {vr['video_key']} -> missing scenario {vr['scenario_key']}")
    for ar in annotation_rows:
        if ar["scenario_key"] not in sc_key_set:
            fk_errors.append(f"annotation {ar['annotation_key']} -> missing scenario {ar['scenario_key']}")
    for lr in link_rows:
        if lr["annotation_key"] not in annotation_keys:
            fk_errors.append(f"link -> missing annotation {lr['annotation_key']}")
        if lr["video_key"] and lr["video_key"] not in vid_key_set:
            fk_errors.append(f"link -> missing video {lr['video_key']}")
    for wr in window_rows:
        if wr["scenario_key"] not in sc_key_set:
            fk_errors.append(f"window {wr['window_key']} -> missing scenario {wr['scenario_key']}")
        if wr["video_key"] not in vid_key_set:
            fk_errors.append(f"window {wr['window_key']} -> missing video {wr['video_key']}")
        if wr["annotation_key"] not in annotation_keys:
            fk_errors.append(f"window {wr['window_key']} -> missing annotation {wr['annotation_key']}")
    for qr in vqa_rows:
        if qr["scenario_key"] not in sc_key_set:
            fk_errors.append(f"qa {qr['qa_key']} -> missing scenario {qr['scenario_key']}")
        if qr["annotation_key"] not in annotation_keys:
            fk_errors.append(f"qa {qr['qa_key']} -> missing annotation {qr['annotation_key']}")
    for br in bbox_mapping_rows:
        if br["scenario_key"] not in sc_key_set:
            fk_errors.append(f"bbox {br['bbox_mapping_key']} -> missing scenario {br['scenario_key']}")
        if br["video_key"] and br["video_key"] not in vid_key_set:
            fk_errors.append(f"bbox {br['bbox_mapping_key']} -> missing video {br['video_key']}")

    train_canon = {s["canonical_rel_scenario"] for s in scenario_rows if s["split"] == "train"}
    val_canon = {s["canonical_rel_scenario"] for s in scenario_rows if s["split"] == "val"}
    train_leaves = {s["original_scenario_id"] for s in scenario_rows if s["split"] == "train"}
    val_leaves = {s["original_scenario_id"] for s in scenario_rows if s["split"] == "val"}
    train_shas = defaultdict(list)
    val_shas = defaultdict(list)
    for vr in video_rows:
        if vr["source_availability"] == "PRESENT":
            if vr["split"] == "train":
                train_shas[vr["sha256"]].append(vr["rel_video_path"])
            else:
                val_shas[vr["sha256"]].append(vr["rel_video_path"])
    exact_sha_dups = sorted(set(train_shas.keys()) & set(val_shas.keys()))
    unresolved_cams = sum(1 for vr in video_rows if vr["camera_status"] in ("unresolved", "ambiguous_typo"))

    split_integrity = {
        "index_version": INDEX_VERSION,
        "foreign_key_error_count": len(fk_errors),
        "foreign_key_errors_sample": fk_errors[:25],
        "duplicate_key_counts": dict(sorted(dup_key_counts.items())),
        "duplicate_key_total": sum(dup_key_counts.values()),
        "cross_split_canonical_key_overlaps": sorted(train_canon & val_canon),
        "cross_split_leaf_id_overlaps": sorted(train_leaves & val_leaves),
        "cross_split_exact_sha256_duplicates": [
            {"sha256": h, "train": train_shas[h], "val": val_shas[h]}
            for h in exact_sha_dups
        ],
        "unresolved_camera_ids": unresolved_cams,
    }

    # 9. Summary statistics & regression checks
    counts: dict[str, Any] = {}
    for sp in ("train", "val"):
        sp_sc = [s for s in scenario_rows if s["split"] == sp]
        sp_vid = [v for v in video_rows if v["split"] == sp]
        sp_qa = [q for q in vqa_rows if q["split"] == sp]
        sp_win = [w for w in window_rows if w["split"] == sp]
        counts[sp] = {
            "staged_scenarios": sum(1 for s in sp_sc if s["scene_kind"] == "staged"),
            "normal_scenarios": sum(1 for s in sp_sc if s["scene_kind"] == "normal_trimmed"),
            "unresolved_scenarios": sum(1 for s in sp_sc if s["scene_kind"] == "unresolved"),
            "total_scenarios": len(sp_sc),
            "videos": len(sp_vid),
            "event_phase_vqa": sum(1 for q in sp_qa if q["qa_family"] == "event_phase_conversation"),
            "environment_vqa": sum(1 for q in sp_qa if q["qa_family"] == "environment"),
            "total_vqa": len(sp_qa),
            "windows": len(sp_win),
        }
    counts["combined"] = {
        "total_scenarios": len(scenario_rows),
        "videos": len(video_rows),
        "caption_files": sum(1 for a in annotation_rows if a["family"] == "caption"),
        "vqa_files": sum(1 for a in annotation_rows if a["family"] == "vqa"),
        "bbox_ped_files": sum(1 for a in annotation_rows if a["family"] == "bbox_pedestrian"),
        "bbox_veh_files": sum(1 for a in annotation_rows if a["family"] == "bbox_vehicle"),
        "total_ann_files": len(annotation_rows),
        "event_phase_vqa": counts["train"]["event_phase_vqa"] + counts["val"]["event_phase_vqa"],
        "environment_vqa": counts["train"]["environment_vqa"] + counts["val"]["environment_vqa"],
        "total_vqa": len(vqa_rows),
        "total_windows": len(window_rows),
    }

    reg_checks: dict[str, bool] = {}
    for scope_key, expected in STAGE0_REGRESSION_TOTALS.items():
        for metric, exp_val in expected.items():
            actual = counts[scope_key].get(metric)
            reg_checks[f"{scope_key}.{metric}"] = actual == exp_val

    target_vids = [v for v in video_rows if f"/{TARGET_ANOMALY_SCENARIO}/" in v["video_key"]]
    target_wins = [w for w in window_rows if f"/{TARGET_ANOMALY_SCENARIO}/" in w["window_key"]]
    recon = _reconcile_stage0_discrepancies(raw_root, audit_dir, hf_tree_path, target_vids, target_wins)

    w_by_sk = dict(sorted(Counter(f"{w['split']}:{w['scene_kind']}" for w in window_rows).items()))
    v_by_sv = dict(sorted(Counter(f"{v['split']}:{v['view_type']}" for v in video_rows).items()))
    temporal_counts = dict(sorted(Counter(w["temporal_status"] for w in window_rows).items()))
    overrun_counts = dict(sorted(Counter(t["overrun_bucket"] for t in temporal_rows).items()))
    bbox_counts = dict(sorted(Counter(f"{b['category']}:{b['mapping_status']}" for b in bbox_mapping_rows).items()))
    ann_map_sum = dict(sorted(Counter(f"{a['family']}:{a['mapping_status']}" for a in annotation_rows).items()))
    q_by_code = dict(sorted(Counter(q["issue_code"] for q in quarantine_rows).items()))
    q_by_sev = dict(sorted(Counter(q["severity"] for q in quarantine_rows).items()))
    dec_counts = dict(sorted(Counter(v["decode_verification_status"] for v in video_rows).items()))
    vfr_cnt = sum(1 for v in video_rows if v["is_vfr_detected"] is True)

    summary: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "dataset_revision_hint": rev_sha,
        "dataset_revision_verification": rev_note,
        "decode_mode": decode_mode,
        "counts": counts,
        "regression_checks": {
            "all_passed": all(reg_checks.values()),
            "details": reg_checks,
        },
        "windows_by_split_and_kind": w_by_sk,
        "videos_by_split_and_view": v_by_sv,
        "temporal_status_counts": temporal_counts,
        "overrun_bucket_counts": overrun_counts,
        "bbox_status_counts": bbox_counts,
        "annotation_mapping_summary": ann_map_sum,
        "quarantine_counts_by_code": q_by_code,
        "quarantine_counts_by_severity": q_by_sev,
        "decode_status_counts": dec_counts,
        "vfr_detected_videos": vfr_cnt,
        "annotation_video_link_count": len(link_rows),
        "quarantine_total_rows": len(quarantine_rows),
    }

    # 10. Write deterministic data tables
    _write_csv(
        out_dir / "scenarios.csv",
        [
            "scenario_key", "split", "original_scenario_id", "canonical_rel_scenario", "rel_scenario_path",
            "scene_kind", "is_nested", "video_count", "camera_count", "views",
            "caption_available", "caption_file_count", "vqa_available", "vqa_file_count", "vqa_pair_count",
            "bbox_ped_file_count", "bbox_veh_file_count", "native_window_count", "quarantined_window_count",
            "integrity_status",
        ],
        scenario_rows,
    )
    _write_csv(
        out_dir / "videos.csv",
        [
            "video_key", "scenario_key", "split", "scene_kind", "camera_id", "camera_status", "view_type",
            "rel_video_path", "file_name", "file_size_bytes", "sha256", "source_availability",
            "codec", "width", "height", "r_frame_rate", "avg_frame_rate", "time_base",
            "container_duration_sec", "stream_duration_sec", "stream_start_time_sec", "reported_frame_count",
            "verified_decoded_frame_count", "first_verified_frame_ts", "last_verified_frame_ts",
            "last_non_na_pts_ts", "na_pts_frame_count", "median_frame_interval_sec",
            "last_frame_duration_sec", "last_frame_duration_source", "estimated_display_end_ts",
            "is_vfr_detected", "decode_verification_status",
            "caption_mapping_status", "bbox_ped_status", "bbox_veh_status", "native_window_count",
            "frame_extraction_eligible", "manual_review_eligible", "integrity_status",
        ],
        video_rows,
    )
    _write_csv(
        out_dir / "annotations.csv",
        [
            "annotation_key", "family", "split", "scenario_key", "view_group", "camera_id",
            "rel_path", "file_size_bytes", "sha256", "schema_variant",
            "native_scenario_ref", "native_video_refs", "parse_ok", "record_count",
            "mapping_status", "mapping_evidence", "warnings",
        ],
        annotation_rows,
    )
    _write_csv(
        out_dir / "annotation_video_links.csv",
        [
            "annotation_key", "family", "link_scope", "video_key", "scenario_key",
            "native_video_ref", "link_status", "evidence",
        ],
        link_rows,
    )
    _write_csv(
        out_dir / "windows.csv",
        [
            "window_key", "scenario_key", "video_key", "annotation_key", "split", "scene_kind",
            "camera_id", "view_type", "native_phase_id", "phase_index", "annotation_source",
            "native_start_sec", "native_end_sec", "original_duration_sec", "video_time_range_sec",
            "bounds_source", "available_overlap_sec", "start_underrun_sec", "end_overrun_sec",
            "temporal_status", "mapping_evidence", "technical_eligibility", "quarantine_reason",
        ],
        window_rows,
    )
    _write_jsonl(out_dir / "vqa_pairs.jsonl", vqa_rows)
    _write_csv(
        out_dir / "bbox_mappings.csv",
        [
            "bbox_mapping_key", "category", "scenario_key", "split", "video_key", "view_type",
            "camera_id", "annotation_key", "rel_bbox_path", "bbox_count",
            "min_image_id", "max_image_id", "mapping_status", "evidence", "candidate_alias_path",
        ],
        bbox_mapping_rows,
    )
    _write_csv(
        out_dir / "quarantine.csv",
        [
            "entity_key", "entity_type", "split", "scenario_key", "issue_code", "severity",
            "affected_operation", "evidence", "reason", "manual_review_required", "potentially_recoverable",
        ],
        quarantine_rows,
    )
    _write_csv(
        out_dir / "temporal_integrity.csv",
        [
            "window_key", "video_key", "scenario_key", "split", "view_type", "camera_id",
            "native_phase_id", "bounds_source", "original_duration_sec", "available_duration_sec",
            "missing_duration_sec", "available_fraction", "end_overrun_sec",
            "end_overrun_past_last_pts_sec", "approx_missing_frames", "overrun_vs_frame_interval",
            "is_vfr_detected", "temporal_status", "overrun_bucket",
        ],
        temporal_rows,
    )
    _write_text(out_dir / "discrepancy_reconciliation.md", _render_discrepancy_md(recon))
    _write_json(out_dir / "split_integrity.json", split_integrity)
    _write_json(out_dir / "source_index_summary.json", summary)

    # 11. Test results, report, checksums, provenance
    _write_text(out_dir / "test_results.txt", (test_results_text or "Run unit tests separately to populate.\n"))
    _write_text(
        out_dir / "stage1a_index_report.md",
        _render_stage1a_report(summary, split_integrity, recon, test_results_text or "", command_str),
    )

    hashed_files = DETERMINISTIC_OUTPUT_FILES + ["test_results.txt", "stage1a_index_report.md"]
    write_checksums_sha256(out_dir, hashed_files)

    elapsed = time.perf_counter() - t_start
    data_dir = Path(__file__).resolve().parent
    scripts_dir = data_dir.parents[2] / "scripts"
    src_files = list(data_dir.glob("*.py")) + [scripts_dir / "build_source_index.py"]
    audit_files = list(audit_dir.glob("*")) if audit_dir and audit_dir.is_dir() else []
    prov = collect_provenance(
        raw_root=raw_root,
        audit_dir=audit_dir,
        out_dir=out_dir,
        command_str=command_str,
        source_files=src_files,
        audit_input_files=audit_files,
        output_files=hashed_files + ["checksums.sha256"],
        dataset_revision_hint=rev_sha,
        dataset_revision_note=rev_note,
        execution_duration_sec=elapsed,
        decode_mode=decode_mode,
    )
    _write_json(out_dir / "provenance.json", prov)

    return {
        "summary": summary,
        "split_integrity": split_integrity,
        "reconciliation": recon,
    }
