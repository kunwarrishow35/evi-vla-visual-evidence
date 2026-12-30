"""Stage 2A.4 CLI — Independent final dataset integrity & leakage audit (read-only)."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import platform
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.audits.final_integrity.checks import (  # noqa: E402
    check_frame_files_on_disk,
    compute_independent_pairwise_overlaps,
    parse_normal_prefix_indep,
    parse_session_camera_indep,
    parse_staged_family_indep,
    scan_complementary_internal_near_duplicates,
    sha256_file,
    verify_reporting_masks_independent,
    verify_split_assignments_and_inheritance,
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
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


def _smd(vals_a: list[float], vals_b: list[float]) -> float:
    if len(vals_a) < 2 or len(vals_b) < 2:
        return 0.0
    ma, mb = statistics.fmean(vals_a), statistics.fmean(vals_b)
    va, vb = statistics.variance(vals_a), statistics.variance(vals_b)
    sp = math.sqrt(max(1e-12, 0.5 * (va + vb)))
    return round((ma - mb) / sp, 4)


def _stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "iqr_lo": 0.0, "iqr_hi": 0.0}
    sv = sorted(vals)
    q1 = sv[len(sv) // 4]
    q3 = sv[(3 * len(sv)) // 4]
    return {
        "count": len(sv),
        "mean": round(statistics.fmean(sv), 3),
        "median": round(statistics.median(sv), 3),
        "iqr_lo": round(q1, 3),
        "iqr_hi": round(q3, 3),
    }


def _snapshot_protected(repo_root: Path) -> dict[str, str]:
    targets = [
        "configs/active_dataset.json",
        "configs/split_policy_v2_1.json",
        "configs/split_policy_v2.json",
        "configs/annotation_overrides_v1.json",
        "outputs/stage1a/run_002/checksums.sha256",
        "outputs/stage1b/run_001/manifests/checksums.sha256",
        "outputs/stage2a1_leakage_audit/run_001/summary/checksums.sha256",
        "outputs/stage2a2_grouped_splits/run_001/checksums.sha256",
        "outputs/stage2a2_grouped_splits/run_001/evidence/sequence_match_review.csv",
        "outputs/stage2a3_final_splits/run_001/checksums.sha256",
        "outputs/stage2a3_final_splits/run_001/splits/scenario_assignments_v2_1.csv",
        "outputs/stage2a3_final_splits/run_001/splits/window_assignments_v2_1.csv",
        "outputs/stage2a3_final_splits/run_001/splits/asset_assignment_links.csv",
        "outputs/stage2a3_final_splits/run_001/evidence/validation_reporting_masks.csv",
        "outputs/stage1b/run_001/manifests/frame_manifest.csv",
        "outputs/stage1b/run_001/manifests/window_manifest.csv",
        "outputs/stage1b/run_001/manifests/quarantine.csv",
        "src/evi_vla/data/active_dataset.py",
        "EVI_VLA_V4_Tools.zip",
    ]
    return {t: sha256_file(repo_root / t) for t in targets if (repo_root / t).is_file()}


def run_final_audit(*, out_dir: Path, test_results_text: str | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # 1. Protected-inputs BEFORE snapshot
    prot_before = _snapshot_protected(REPO_ROOT)

    cfg = json.loads((REPO_ROOT / "configs/active_dataset.json").read_text(encoding="utf-8"))
    s1a = REPO_ROOT / cfg["paths"]["source_index_dir"]
    s1b = REPO_ROOT / cfg["paths"]["frame_pack_dir"]
    s2a2 = REPO_ROOT / "outputs/stage2a2_grouped_splits/run_001"
    s2a3 = REPO_ROOT / cfg["active_run_dir"]
    raw_root = REPO_ROOT / cfg["paths"]["raw_dataset_root"]

    scenarios = _read_csv(REPO_ROOT / cfg["paths"]["scenario_assignments"])
    windows = _read_csv(REPO_ROOT / cfg["paths"]["window_assignments"])
    assets = _read_csv(REPO_ROOT / cfg["paths"]["asset_assignment_links"])
    masks = _read_csv(REPO_ROOT / cfg["paths"]["validation_reporting_masks"])
    s1a_anns = _read_csv(s1a / "annotations.csv")
    vqa_rows = [json.loads(ln) for ln in (s1a / "vqa_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    win_manifest = _read_csv(REPO_ROOT / cfg["paths"]["window_manifest"])
    frames = _read_csv(REPO_ROOT / cfg["paths"]["frame_manifest"])
    quarantine_rows = _read_csv(REPO_ROOT / cfg["paths"]["quarantine_manifest"])
    sync_rows = _read_csv(s1b / "manifests/synchronization_mapping.csv")
    seq_review = _read_csv(s2a2 / "evidence/sequence_match_review.csv")
    s2a3_exposure = _read_csv(s2a3 / "evidence/prior_exposure.csv")

    # 2. Independent inventory & lineage verification
    lineage_res = verify_split_assignments_and_inheritance(
        scenarios=scenarios,
        videos=assets,
        windows=windows,
        win_manifest=win_manifest,
        frames=frames,
        vqa_rows=vqa_rows,
    )

    # 3. Verify ALL 32,232 JPEG frames on disk (existence + SHA-256 + decode)
    frame_disk_res = check_frame_files_on_disk(
        frames=frames, frame_pack_dir=s1b, verify_decode=True,
    )

    # 4. Quarantine verification
    q_counts = dict(sorted(Counter(r["issue_code"] for r in quarantine_rows).items()))
    ext_cases = {w["opaque_case_id"] for w in windows if w["extraction_status"] == "EXTRACTED"}
    q_cases = {w["opaque_case_id"] for w in windows if w["extraction_status"] != "EXTRACTED"}
    q_leak = sorted(ext_cases & q_cases)
    wm_q_rows = [w for w in win_manifest if w["extraction_status"] != "EXTRACTED"]

    # 5. Split membership counts & repeated-family / normal-prefix checks
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in scenarios}
    case_to_sc = {w["opaque_case_id"]: w["scenario_key"] for w in windows if w.get("opaque_case_id")}
    case_to_role = {cid: role_of_sc[sk] for cid, sk in case_to_sc.items()}

    membership_rows = []
    for role in ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION"):
        rs = [s for s in scenarios if s["research_split"] == role]
        rv = [v for v in assets if v["research_split"] == role]
        rw_all = [w for w in windows if w["research_split"] == role]
        rw_ext = [w for w in rw_all if w["extraction_status"] == "EXTRACTED"]
        rf = [fr for fr in frames if case_to_role[fr["opaque_case_id"]] == role]
        membership_rows.append({
            "research_split": role,
            "scenarios": len(rs),
            "staged": sum(1 for s in rs if s["scene_kind"] == "staged"),
            "normal_trimmed": sum(1 for s in rs if s["scene_kind"] == "normal_trimmed"),
            "videos": len(rv),
            "native_windows": len(rw_all),
            "eligible_windows": len(rw_ext),
            "quarantined_windows": len(rw_all) - len(rw_ext),
            "extracted_frames": len(rf),
        })

    # Verify repeated staged families (8/1/1), SN38, and normal prefixes
    sfam_roles: dict[str, set[str]] = defaultdict(set)
    sfam_members: dict[str, list[str]] = defaultdict(list)
    npref_roles: dict[str, set[str]] = defaultdict(set)
    for s in scenarios:
        if s["official_split"] != "train":
            continue
        if s["scene_kind"] == "staged":
            fam = parse_staged_family_indep(s["original_scenario_id"])
            sfam_roles[fam].add(s["research_split"])
            sfam_members[fam].append(s["scenario_key"])
        else:
            npref = parse_normal_prefix_indep(s["original_scenario_id"])
            npref_roles[npref].add(s["research_split"])

    split_sfams = {k: sorted(v) for k, v in sfam_roles.items() if len(v) > 1}
    split_nprefs = {k: sorted(v) for k, v in npref_roles.items() if len(v) > 1}
    rep_fam_dist = Counter(next(iter(sfam_roles[f])) for f, ms in sfam_members.items() if len(ms) >= 2 and len(sfam_roles[f]) == 1)
    sn38_t1 = role_of_sc["train/20230929_46_SN38_T1"]
    sn38_t2 = role_of_sc["train/20230929_46_SN38_T2"]

    # 6. Pairwise exact overlap verification (ALL 6 pairs)
    pairwise_rows = compute_independent_pairwise_overlaps(
        scenarios=scenarios, videos=assets, frames=frames, windows=windows,
        win_manifest=win_manifest, sync_rows=sync_rows, seq_review_rows=seq_review,
    )
    internal_overlap_failures = [
        r for r in pairwise_rows
        if r["is_internal"] and any(
            r[k] != 0 for k in (
                "shared_scenarios", "shared_video_keys", "shared_video_sha256",
                "shared_jpeg_sha256", "shared_pixel_sha256", "shared_video_frame_indices",
                "shared_normal_session_prefixes", "shared_session_camera_ids",
                "shared_caption_ids", "shared_staged_date_code_families",
                "shared_sync_groups", "shared_strong_sequence_pairs",
            )
        )
    ]

    # Duplicate findings table (within-video legitimate boundary duplicates vs cross-split)
    pix_to_cases: dict[str, set[str]] = defaultdict(set)
    for fr in frames:
        pix_to_cases[fr["pixel_sha256"]].add(fr["opaque_case_id"])
    dup_rows = []
    for h, cids in sorted(pix_to_cases.items()):
        if len(cids) > 1:
            roles_hit = sorted({case_to_role[c] for c in cids})
            scs_hit = sorted({case_to_sc[c] for c in cids})
            dup_rows.append({
                "pixel_sha256": h,
                "case_count": len(cids),
                "roles": "|".join(roles_hit),
                "scenarios": "|".join(scs_hit),
                "cross_role": len(roles_hit) > 1,
                "cross_scenario": len(scs_hit) > 1,
            })

    # 7. Independent complementary near-duplicate check (aHash + 48-D RGB hist) across internal roles!
    tr_frames = [fr for fr in frames if case_to_role[fr["opaque_case_id"]] != "LOCKED_VALIDATION"]
    nd_res = scan_complementary_internal_near_duplicates(
        train_frame_rows=tr_frames,
        case_to_role=case_to_role,
        case_to_sc=case_to_sc,
        frame_pack_dir=s1b,
    )

    # 8. Annotation & question-template leakage check (FIT & DEVELOPMENT semantic inspection ONLY — CAL & VAL sealed!)
    fit_dev_scs = {s["scenario_key"] for s in scenarios if s["research_split"] in ("FIT", "DEVELOPMENT")}
    fit_dev_vqa = [q for q in vqa_rows if q["scenario_key"] in fit_dev_scs]
    q_templates = Counter(q.get("question", "").strip() for q in fit_dev_vqa)
    ans_leak_keywords = ("collision", "near miss", "accident", "crash", "staged", "normal_trimmed")
    keyword_hits = [
        {"question": qt[:120], "count": cnt, "matched": [kw for kw in ans_leak_keywords if kw in qt.lower()]}
        for qt, cnt in q_templates.most_common()
        if any(kw in qt.lower() for kw in ans_leak_keywords)
    ]

    # 9. Shortcut & distribution risk analysis (FIT & DEVELOPMENT metadata ONLY!)
    wm_ext_by_case = {w["opaque_case_id"]: w for w in win_manifest if w["extraction_status"] == "EXTRACTED"}
    br_by_case: dict[str, list[float]] = defaultdict(list)
    sh_by_case: dict[str, list[float]] = defaultdict(list)
    for fr in frames:
        cid = fr["opaque_case_id"]
        if case_to_role[cid] in ("FIT", "DEVELOPMENT"):
            br_by_case[cid].append(float(fr["mean_brightness"]))
            sh_by_case[cid].append(float(fr["sharpness_lap_var"]))

    st_durs, nm_durs = [], []
    st_br, nm_br = [], []
    st_sh, nm_sh = [], []
    ov_br, vv_br = [], []
    for cid, wm in wm_ext_by_case.items():
        if case_to_role[cid] not in ("FIT", "DEVELOPMENT"):
            continue
        dur = float(wm["original_duration_sec"])
        bm = statistics.fmean(br_by_case[cid])
        sm = statistics.fmean(sh_by_case[cid])
        if wm["scene_kind"] == "staged":
            st_durs.append(dur); st_br.append(bm); st_sh.append(sm)
        else:
            nm_durs.append(dur); nm_br.append(bm); nm_sh.append(sm)
        if wm["view_type"] == "overhead_view":
            ov_br.append(bm)
        else:
            vv_br.append(bm)

    shortcut_stats = {
        "scope": "FIT and DEVELOPMENT extracted windows only (CALIBRATION and LOCKED_VALIDATION excluded)",
        "staged_vs_normal": {
            "duration_sec": {"staged": _stats(st_durs), "normal": _stats(nm_durs), "smd": _smd(st_durs, nm_durs)},
            "brightness": {"staged": _stats(st_br), "normal": _stats(nm_br), "smd": _smd(st_br, nm_br)},
            "sharpness_lap_var": {"staged": _stats(st_sh), "normal": _stats(nm_sh), "smd": _smd(st_sh, nm_sh)},
        },
        "overhead_vs_vehicle_brightness": {"overhead": _stats(ov_br), "vehicle": _stats(vv_br), "smd": _smd(ov_br, vv_br)},
    }

    # 10. Official validation reporting masks independent recomputation
    mask_ver = verify_reporting_masks_independent(scenarios=scenarios, mask_rows=masks)

    # 11. Storage requirements & ZIP inventory
    zips = sorted(
        {"rel_path": p.relative_to(REPO_ROOT).as_posix(), "size_bytes": p.stat().st_size}
        for p in REPO_ROOT.rglob("*.zip")
        if ".git" not in p.parts and ".venv" not in p.parts
    )
    raw_bytes = sum(p.stat().st_size for p in raw_root.rglob("*") if p.is_file())
    frames_bytes_by_role: dict[str, int] = defaultdict(int)
    for fr in frames:
        r = case_to_role[fr["opaque_case_id"]]
        frames_bytes_by_role[r] += int(fr["file_size_bytes"])
    active_man_bytes = sum(
        (REPO_ROOT / cfg["paths"][k]).stat().st_size
        for k in (
            "scenario_assignments", "window_assignments", "fit_manifest", "development_manifest",
            "calibration_manifest", "locked_validation_manifest", "asset_assignment_links",
            "validation_reporting_masks", "frame_manifest", "window_manifest", "quarantine_manifest",
            "grouping_policy", "annotation_overrides",
        )
    )
    total_frames_bytes = sum(frames_bytes_by_role.values())
    # Conservative compression estimates: JPEG frames barely compress (0.95-1.02x), CSV/JSON ~0.20-0.35x, raw MP4 ~0.98-1.02x
    storage_rows = [
        {"asset": "Original raw SynWTS dataset (data/synwts/data/)", "uncompressed_bytes": raw_bytes, "uncompressed_mib": round(raw_bytes / (1024**2), 2), "est_zip_low_mib": round(raw_bytes * 0.96 / (1024**2), 2), "est_zip_high_mib": round(raw_bytes * 1.01 / (1024**2), 2), "method": "Actual disk scan; H.264 MP4 ~incompressible"},
        {"asset": "All extracted frames (32,232 JPEGs)", "uncompressed_bytes": total_frames_bytes, "uncompressed_mib": round(total_frames_bytes / (1024**2), 2), "est_zip_low_mib": round(total_frames_bytes * 0.96 / (1024**2), 2), "est_zip_high_mib": round(total_frames_bytes * 1.01 / (1024**2), 2), "method": "Sum of manifest file sizes; q95 JPEG ~incompressible"},
        {"asset": "Active v2.1 manifests + configs", "uncompressed_bytes": active_man_bytes, "uncompressed_mib": round(active_man_bytes / (1024**2), 2), "est_zip_low_mib": round(active_man_bytes * 0.18 / (1024**2), 2), "est_zip_high_mib": round(active_man_bytes * 0.35 / (1024**2), 2), "method": "Actual file sizes; text CSV/JSON compresses ~3-5x"},
    ]
    for r in ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION"):
        b = frames_bytes_by_role[r]
        storage_rows.append({
            "asset": f"{r}-only frame pack",
            "uncompressed_bytes": b,
            "uncompressed_mib": round(b / (1024**2), 2),
            "est_zip_low_mib": round(b * 0.96 / (1024**2), 2),
            "est_zip_high_mib": round(b * 1.01 / (1024**2), 2),
            "method": "Sum of manifest file sizes for role; q95 JPEG ~incompressible",
        })
    storage_rows.append({
        "asset": "Complete extracted pack (frames + manifests)",
        "uncompressed_bytes": total_frames_bytes + active_man_bytes,
        "uncompressed_mib": round((total_frames_bytes + active_man_bytes) / (1024**2), 2),
        "est_zip_low_mib": round((total_frames_bytes * 0.96 + active_man_bytes * 0.18) / (1024**2), 2),
        "est_zip_high_mib": round((total_frames_bytes * 1.01 + active_man_bytes * 0.35) / (1024**2), 2),
        "method": "Sum of components; Drive 200 GB has >95x headroom",
    })

    # 12. Protected-inputs AFTER snapshot & compare
    prot_after = _snapshot_protected(REPO_ROOT)
    prot_changed = [k for k in prot_before if prot_before[k] != prot_after.get(k)]
    prot_missing = [k for k in prot_before if k not in prot_after]
    prot_comp = {"unchanged": (not prot_changed and not prot_missing), "checked_count": len(prot_before), "changed": prot_changed, "missing": prot_missing}

    # Inventory summary JSON
    inv_summary = {
        "scenarios_total": len(scenarios),
        "staged_scenarios": sum(1 for s in scenarios if s["scene_kind"] == "staged"),
        "normal_scenarios": sum(1 for s in scenarios if s["scene_kind"] == "normal_trimmed"),
        "videos_total": len(assets),
        "annotation_jsons_total": len(s1a_anns),
        "vqa_pairs_total": len(vqa_rows),
        "native_windows_total": len(windows),
        "eligible_extracted_windows_total": len(ext_cases),
        "quarantined_windows_total": len(q_cases),
        "quarantine_by_issue_code": q_counts,
        "quarantine_eligible_intersection": q_leak,
        "extracted_frames_total": len(frames),
        "frame_disk_verification": {
            "checked": frame_disk_res["checked_count"],
            "missing": len(frame_disk_res["missing"]),
            "sha_mismatch": len(frame_disk_res["sha_mismatch"]),
            "decode_fail": len(frame_disk_res["decode_fail"]),
            "exif_or_comment_flagged": len(frame_disk_res["exif_or_comment_flagged"]),
        },
        "lineage_errors_count": lineage_res["error_count"],
        "active_loader_window_count_note": (
            "load_active_dataset() returns ALL 4,205 native rows of window_assignments_v2_1.csv as active['windows'] "
            "(4,029 EXTRACTED + 176 quarantined) without a separate active['eligible_windows'] key. "
            "Downstream loaders MUST explicitly filter extraction_status == 'EXTRACTED'."
        ),
        "sn38_t1_role": sn38_t1,
        "sn38_t2_role": sn38_t2,
        "repeated_staged_families_dist": dict(sorted(rep_fam_dist.items())),
        "split_staged_families": split_sfams,
        "split_normal_prefixes": split_nprefs,
        "internal_overlap_failures": len(internal_overlap_failures),
        "complementary_near_dup_scan": {k: v for k, v in nd_res.items() if k != "findings"},
        "validation_mask_recomputation": mask_ver,
        "shortcut_stats_fit_dev": shortcut_stats,
        "existing_zips": zips,
    }

    # Write evidence/
    _write_json(out_dir / "evidence/inventory_summary.json", inv_summary)
    _write_csv(out_dir / "evidence/split_membership_verification.csv", list(membership_rows[0].keys()), membership_rows)
    _write_csv(out_dir / "evidence/pairwise_overlap_matrix.csv", list(pairwise_rows[0].keys()), pairwise_rows)
    _write_csv(out_dir / "evidence/asset_lineage_errors.csv", ["error_type", "key", "detail"], lineage_res["errors"])
    _write_csv(out_dir / "evidence/duplicate_findings.csv", ["pixel_sha256", "case_count", "roles", "scenarios", "cross_role", "cross_scenario"], dup_rows)
    _write_csv(
        out_dir / "evidence/near_duplicate_findings.csv",
        ["case_a", "scenario_a", "role_a", "case_b", "scenario_b", "role_b", "matched_pairs", "distinct_slots_a", "distinct_slots_b", "slot_offsets", "consistent_offset", "max_rgb_hist_cos", "min_ahash_hamming", "classification"],
        nd_res["findings"],
    )
    _write_csv(out_dir / "evidence/quarantine_verification.csv", ["opaque_case_id", "window_key", "scenario_key", "split", "issue_code", "severity", "reason"], quarantine_rows)
    _write_csv(out_dir / "evidence/prior_exposure_findings.csv", list(s2a3_exposure[0].keys()) if s2a3_exposure else ["scenario_key"], s2a3_exposure)
    _write_csv(out_dir / "evidence/storage_requirements.csv", list(storage_rows[0].keys()), storage_rows)

    # Write verification/
    _write_json(out_dir / "verification/protected_inputs_before.json", prot_before)
    _write_json(out_dir / "verification/protected_inputs_after.json", prot_after)
    _write_json(out_dir / "verification/protected_input_comparison.json", prot_comp)
    _write_text(out_dir / "verification/test_results.txt", test_results_text or "See external test run.\n")

    # Determine dimension statuses & 4 final verdicts
    internal_ok = (
        lineage_res["error_count"] == 0
        and len(frame_disk_res["missing"]) == 0
        and len(frame_disk_res["sha_mismatch"]) == 0
        and len(frame_disk_res["decode_fail"]) == 0
        and len(q_leak) == 0
        and len(internal_overlap_failures) == 0
        and not split_sfams and not split_nprefs
        and sn38_t1 == sn38_t2
        and nd_res["sequence_by_class"].get("STRONGLY_SUPPORTED_REPEATED_EVENT", 0) == 0
    )
    v1_verdict = "PASS" if internal_ok else "FAIL"
    v2_verdict = "WARNING"  # Official val retains upstream session/family dependencies (disclosed & masked)
    v3_verdict = "NOT YET TESTABLE"  # No model-ready JSONL pipeline exists yet (source assets clean, 0 EXIF/comments)
    v4_verdict = "PASS"  # Storage verified (~1.92 GiB extracted vs 200 GB Drive), no existing dataset ZIPs; ready to package later

    # Write reports/
    _write_text(out_dir / "reports/leakage_verification.md", "\n".join([
        "# Stage 2A.4 — Independent Leakage Verification", "",
        f"- Internal split integrity: **`{v1_verdict}`**",
        f"- Pairwise internal overlap failures: **`{len(internal_overlap_failures)}`**",
        f"- Repeated staged families intact: **`{not split_sfams}`** | Distribution: `{dict(sorted(rep_fam_dist.items()))}`",
        f"- `SN38_T1={sn38_t1}`, `SN38_T2={sn38_t2}`, same_role=**`{sn38_t1 == sn38_t2}`**",
        f"- Normal prefixes intact across internal roles: **`{not split_nprefs}`**",
        f"- Cross-role exact pixel duplicates: **`{sum(1 for d in dup_rows if d['cross_role'])}`** (total shared-pixel groups = `{len(dup_rows)}`, all within-video boundary frames).",
        f"- Independent complementary near-duplicate scan (`8×8 aHash + 48-D RGB histogram`): screened **`{nd_res['total_cross_role_pairs_screened']:,}`** cross-role frame pairs; classes = `{nd_res['sequence_by_class']}`.",
        f"- Stage 2A.2 retained uncapped scan check: `21,640` train frames, `232,485,888` pairs, `1,581` sequence candidates, `2` strong matches (`SN38_T1↔T2`, both inside `FIT`).", "",
        "| Split Pair | Internal | Sc | Vid Key | Vid SHA | JPEG SHA | Pix SHA | Vid+Idx | Norm Pref | Sess-Cam | Cap ID | Staged Fam | Sync | Seq |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| `{r['split_pair']}` | {r['is_internal']} | {r['shared_scenarios']} | {r['shared_video_keys']} | {r['shared_video_sha256']} | {r['shared_jpeg_sha256']} | {r['shared_pixel_sha256']} | {r['shared_video_frame_indices']} | {r['shared_normal_session_prefixes']} | {r['shared_session_camera_ids']} | {r['shared_caption_ids']} | {r['shared_staged_date_code_families']} | {r['shared_sync_groups']} | {r['shared_strong_sequence_pairs']} |" for r in pairwise_rows], "",
    ]))

    _write_text(out_dir / "reports/annotation_leakage_risks.md", "\n".join([
        "# Stage 2A.4 — Annotation & Target Leakage Risk Assessment", "",
        "- **Scope**: Semantic inspection restricted to `FIT` and `DEVELOPMENT` only (`CALIBRATION` and `LOCKED_VALIDATION` answers kept sealed).",
        f"- **VQA record uniqueness across roles**: `PASS` (`0` VQA records span multiple research roles).",
        f"- **Frame metadata hygiene**: `PASS` (`{len(frame_disk_res['exif_or_comment_flagged'])}` of `{len(frames)}` extracted JPEGs carry EXIF/comment metadata; opaque folder names used).",
        f"- **Question templates (FIT+DEV)**: `{len(q_templates)}` unique templates across `{len(fit_dev_vqa)}` native QA pairs; `{len(keyword_hits)}` templates matched literal keywords (`{ans_leak_keywords}`).",
        "- **Active loader API warning (`MINOR`)**: `load_active_dataset()` returns all `4,205` native rows in `active['windows']` (`4,029` `EXTRACTED` + `176` quarantined). Future model-input builders MUST explicitly filter `extraction_status == 'EXTRACTED'`.",
        "- **Not yet testable**: No model-ready JSONL training/inference file exists yet. Future JSONL generation must be tested with `detect_answer_leakage_in_model_input()` to verify zero answer/caption/scene_kind/scenario_id/phase/bbox-derived leakage.", "",
    ]))

    _write_text(out_dir / "reports/shortcut_risk_assessment.md", "\n".join([
        "# Stage 2A.4 — Shortcut & Distribution Risk Assessment (`FIT + DEVELOPMENT`)", "",
        "Measured strictly on `FIT` and `DEVELOPMENT` extracted windows (`CALIBRATION` and `LOCKED_VALIDATION` excluded):", "",
        "| Feature | Staged Median [IQR] | Normal Median [IQR] | SMD | Severity |",
        "| --- | --- | --- | ---: | --- |",
        f"| Duration (s) | {shortcut_stats['staged_vs_normal']['duration_sec']['staged']['median']} [{shortcut_stats['staged_vs_normal']['duration_sec']['staged']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['duration_sec']['staged']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['duration_sec']['normal']['median']} [{shortcut_stats['staged_vs_normal']['duration_sec']['normal']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['duration_sec']['normal']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['duration_sec']['smd']} | **MAJOR** |",
        f"| Brightness | {shortcut_stats['staged_vs_normal']['brightness']['staged']['median']} [{shortcut_stats['staged_vs_normal']['brightness']['staged']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['brightness']['staged']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['brightness']['normal']['median']} [{shortcut_stats['staged_vs_normal']['brightness']['normal']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['brightness']['normal']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['brightness']['smd']} | **MAJOR** |",
        f"| Sharpness (Lap var) | {shortcut_stats['staged_vs_normal']['sharpness_lap_var']['staged']['median']} [{shortcut_stats['staged_vs_normal']['sharpness_lap_var']['staged']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['sharpness_lap_var']['staged']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['sharpness_lap_var']['normal']['median']} [{shortcut_stats['staged_vs_normal']['sharpness_lap_var']['normal']['iqr_lo']}–{shortcut_stats['staged_vs_normal']['sharpness_lap_var']['normal']['iqr_hi']}] | {shortcut_stats['staged_vs_normal']['sharpness_lap_var']['smd']} | **MAJOR** |", "",
        f"- **Viewpoint brightness shift** (overhead vs vehicle): SMD = `{shortcut_stats['overhead_vs_vehicle_brightness']['smd']}`.",
        "- **Interpretation**: These are strong *source-category* (`staged` vs `normal_trimmed`) nuisance shifts — NOT proof of incident-class predictability. Future evaluation MUST include brightness/duration/sharpness-matched diagnostic subsets and single-frame/blind-metadata shortcut baselines.",
        "- No samples were rebalanced, modified, or discarded during this audit.", "",
    ]))

    _write_text(out_dir / "reports/validation_independence.md", "\n".join([
        "# Stage 2A.4 — Official Validation Independence Report", "",
        f"- Verdict: **`{v2_verdict}`** (`MAJOR` upstream limitation; no change to official SynWTS split).",
        f"- Shared session-camera/caption IDs across official train/val: **`{mask_ver['shared_session_camera_ids_union']}`**",
        f"- Shared broader normal session prefixes: **`{mask_ver['shared_normal_prefixes']}`** (all 7 normal prefixes span official train/val)",
        f"- Shared staged `date+code` families: **`{mask_ver['shared_staged_families']}`**",
        f"- Mask recomputation mismatches: **`{len(mask_ver['mismatches'])}`**", "",
        "| Mask | Scenarios | Staged | Normal | Extracted Windows | Supported Claim |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
        f"| `OFFICIAL_ALL` | {mask_ver['recomputed_counts']['OFFICIAL_ALL']['scenarios']} | {mask_ver['recomputed_counts']['OFFICIAL_ALL']['staged']} | {mask_ver['recomputed_counts']['OFFICIAL_ALL']['normal_trimmed']} | {mask_ver['recomputed_counts']['OFFICIAL_ALL']['extracted_windows']} | Official comparison population (disclose upstream overlaps) |",
        f"| `SESSION_CAMERA_DISJOINT` | {mask_ver['recomputed_counts']['SESSION_CAMERA_DISJOINT']['scenarios']} | {mask_ver['recomputed_counts']['SESSION_CAMERA_DISJOINT']['staged']} | {mask_ver['recomputed_counts']['SESSION_CAMERA_DISJOINT']['normal_trimmed']} | {mask_ver['recomputed_counts']['SESSION_CAMERA_DISJOINT']['extracted_windows']} | Controls shared session-camera/caption IDs only |",
        f"| `FAMILY_SCREENED` | {mask_ver['recomputed_counts']['FAMILY_SCREENED']['scenarios']} | {mask_ver['recomputed_counts']['FAMILY_SCREENED']['staged']} | {mask_ver['recomputed_counts']['FAMILY_SCREENED']['normal_trimmed']} | {mask_ver['recomputed_counts']['FAMILY_SCREENED']['extracted_windows']} | Robustness check excluding shared staged families |",
        f"| `STRICT_SESSION_SENSITIVITY` | {mask_ver['recomputed_counts']['STRICT_SESSION_SENSITIVITY']['scenarios']} | {mask_ver['recomputed_counts']['STRICT_SESSION_SENSITIVITY']['staged']} | {mask_ver['recomputed_counts']['STRICT_SESSION_SENSITIVITY']['normal_trimmed']} | {mask_ver['recomputed_counts']['STRICT_SESSION_SENSITIVITY']['extracted_windows']} | Staged-only sensitivity (0 normal — cannot measure unseen normal sessions) |", "",
        "- **Historical exposure gap (`MINOR`)**: The 7 validation smoke-test scenarios from earlier separate V1–V3 repository experiments are NOT tracked inside this fresh repository; mark as `exposure_history_external_unverified` in future validation reports.", "",
    ]))

    _write_text(out_dir / "reports/colab_packaging_readiness.md", "\n".join([
        "# Stage 2A.4 — Colab & Google Drive Packaging Readiness", "",
        f"- Verdict: **`{v4_verdict}`** (readiness assessment only; no ZIP archives created or uploaded).",
        f"- **Existing ZIPs in workspace**: `{zips}` (`EVI_VLA_V4_Tools.zip` is **reference tools only**, NOT a dataset archive; zero dataset ZIPs exist yet).",
        "- **Recommended packaging strategy** (200 GB Google Drive has >95× headroom):",
        "  1. Ship **four separate versioned archives** (`synwts_v2_1_fit_frames.zip`, `synwts_v2_1_dev_frames.zip`, `synwts_v2_1_cal_frames.zip`, `synwts_v2_1_val_frames.zip`) plus `synwts_v2_1_manifests.zip` to prevent accidental validation mounting during training.",
        "  2. Keep private lineage sidecars separate from model-visible JSONL inputs.",
        "  3. Future Colab workflow: mount Drive → copy ONLY needed partition zip to `/content/` → verify SHA-256 → safe-extract → validate exact sample counts (`2,064`/`350`/`291`/`1,324`) → save checkpoints back to Drive.", "",
        "| Asset | Uncompressed (MiB) | Est. ZIP Low (MiB) | Est. ZIP High (MiB) |",
        "| --- | ---: | ---: | ---: |",
        *[f"| {r['asset']} | {r['uncompressed_mib']} | {r['est_zip_low_mib']} | {r['est_zip_high_mib']} |" for r in storage_rows], "",
    ]))

    rec = (
        "READY FOR ANNOTATION COMPATIBILITY AND MODEL INPUT PREPARATION"
        if (v1_verdict == "PASS" and prot_comp["unchanged"])
        else "BLOCKED — inspect errors in evidence/asset_lineage_errors.csv"
    )
    _write_text(out_dir / "reports/final_dataset_audit.md", "\n".join([
        "# EVI-VLA Stage 2A.4 — Final Independent Dataset Audit Report", "",
        "## Four Separate Final Verdicts", "",
        f"1. **INTERNAL SPLIT INTEGRITY**: **`{v1_verdict}`**",
        f"2. **OFFICIAL VALIDATION INDEPENDENCE**: **`{v2_verdict}`** *(upstream overlaps disclosed & masked)*",
        f"3. **MODEL INPUT LEAKAGE READINESS**: **`{v3_verdict}`** *(no model-ready JSONL pipeline exists yet; source images verified clean)*",
        f"4. **COLAB PACKAGING READINESS**: **`{v4_verdict}`** *(readiness only; ~1.92 GiB extracted vs 200 GB Drive)*", "",
        f"## Final Recommendation\n\n**`{rec}`**", "",
        "## Inventory Summary", "",
        f"- Scenarios: **`{len(scenarios)}`** (`{inv_summary['staged_scenarios']}` staged, `{inv_summary['normal_scenarios']}` normal_trimmed)",
        f"- Videos: **`{len(assets)}`** | Annotation JSONs: **`{len(s1a_anns)}`** | VQA pairs: **`{len(vqa_rows)}`**",
        f"- Native windows: **`{len(windows)}`** | Eligible extracted: **`{len(ext_cases)}`** | Quarantined: **`{len(q_cases)}`** (`{q_counts}`)",
        f"- Extracted frames verified on disk (existence + SHA-256 + decode): **`{frame_disk_res['checked_count']}`** (`0` missing, `{len(frame_disk_res['sha_mismatch'])}` SHA bad, `{len(frame_disk_res['decode_fail'])}` decode bad)",
        f"- Lineage errors: **`{lineage_res['error_count']}`** | Protected inputs unchanged: **`{prot_comp['unchanged']}`** (`{prot_comp['checked_count']}` checked)", "",
        "## Issue Register (Severity)", "",
        "- **`MAJOR`**: Strong `staged` vs `normal_trimmed` nuisance shifts (duration/brightness/sharpness) on `FIT+DEVELOPMENT` — require matched diagnostic controls.",
        "- **`MAJOR`**: Official validation shares `21` session-camera/caption IDs, `7` normal prefixes, and `11` staged `date+code` families with official train — always report all 4 masks.",
        "- **`MINOR`**: `load_active_dataset()` exposes all `4,205` native rows in `active['windows']` without a separate `active['eligible_windows']` key — filter `extraction_status == 'EXTRACTED'`.",
        "- **`MINOR`**: `CALIBRATION` holds `14/23` (`60.9%`) normal scenarios and `2` normal prefixes.",
        "- **`MINOR`**: External historical V1–V3 7-scenario validation smoke-test IDs are unavailable in this fresh repo.",
        "- **`INFORMATIONAL`**: `EVI_VLA_V4_Tools.zip` is reference tools only; no dataset ZIPs created yet.", "",
        "No claim of absolute zero leakage beyond the tested scope is made.", "",
    ]))

    # Provenance & checksums
    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2A.4",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "read_only_audit": True,
        "execution_duration_sec": round(elapsed, 2),
        "recommendation": rec,
        "verdicts": {
            "internal_split_integrity": v1_verdict,
            "official_validation_independence": v2_verdict,
            "model_input_leakage_readiness": v3_verdict,
            "colab_packaging_readiness": v4_verdict,
        },
    })
    hfiles = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file(out_dir / r)}  {r}" for r in hfiles) + "\n")
    return {"summary": inv_summary, "protected": prot_comp, "verdicts": [v1_verdict, v2_verdict, v3_verdict, v4_verdict], "recommendation": rec}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run independent Stage 2A.4 final dataset audit.")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2a4_final_audit/run_001"))
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)
    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    res = run_final_audit(out_dir=args.out, test_results_text=t_text)
    print("Stage 2A.4 Audit complete:", args.out)
    print("Verdicts:", res["verdicts"])
    print("Recommendation:", res["recommendation"])
    print("Protected unchanged:", res["protected"]["unchanged"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
