"""Stage 2A.3 CLI — Build final SynWTS research splits v2.1 and reports."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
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

from evi_vla.data.grouped_splits_v2_1 import (  # noqa: E402
    SPLIT_VERSION_V2_1,
    UnionFind,
    _check_two_nonoverlapping_windows,
    enumerate_normal_prefix_placements,
    parse_grouping_keys,
    solve_staged_components_v2_1,
)
from evi_vla.data.provenance import sha256_file_streaming  # noqa: E402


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


def _verify_checksums(chk_path: Path, base_dir: Path) -> tuple[int, int]:
    n = bad = 0
    for ln in chk_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        exp, rel = ln.split("  ", 1)
        fp = base_dir / rel
        if not fp.is_file() or sha256_file_streaming(fp) != exp:
            bad += 1
        n += 1
    return n, bad


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.fmean(vals), 4),
        "median": round(statistics.median(vals), 4),
        "min": round(min(vals), 4),
        "max": round(max(vals), 4),
    }


def _union_shared_ids(rows: list[dict[str, Any]], key: str) -> int:
    seen: set[str] = set()
    for r in rows:
        v = r.get(key, "")
        if v:
            seen.add(v)
    return len(seen)


def build_grouped_splits_v2_1(
    *,
    policy_path: Path,
    raw_root: Path,
    stage1a_dir: Path,
    stage1b_dir: Path,
    stage2a2_dir: Path,
    out_dir: Path,
    stage2a_dir: Path | None = None,
    write_active_config: Path | None = None,
    test_results_text: str | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    """Build v2.1 splits using preserved Stage 1A/1B + Stage 2A.2 evidence ONLY.

    Note: Does NOT read any retired v1 or v2 assignment CSVs as required inputs!
    Optional ``stage2a_dir`` is used strictly for historical diff reporting if present.
    """
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # 1. Verify immutable source checksums (Stage 1A, 1B, and Stage 2A.2 evidence file)
    c1a = _verify_checksums(stage1a_dir / "checksums.sha256", stage1a_dir)
    c1b = _verify_checksums(stage1b_dir / "manifests/checksums.sha256", stage1b_dir)
    if c1a[1] or c1b[1]:
        raise RuntimeError(f"Protected source checksum mismatch: 1a={c1a}, 1b={c1b}")

    # Verify Stage 2A.2 sequence_match_review.csv and split_integrity_v2.json specifically (NO dependency on v2 split CSVs!)
    seq_review_path = stage2a2_dir / "evidence/sequence_match_review.csv"
    s2a2_integrity_path = stage2a2_dir / "reports/split_integrity_v2.json"
    s2a2_chk_path = stage2a2_dir / "checksums.sha256"
    s2a2_hashes: dict[str, str] = {}
    for ln in s2a2_chk_path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, rel = ln.split("  ", 1)
            s2a2_hashes[rel] = h
    for rel_ev in ("evidence/sequence_match_review.csv", "reports/split_integrity_v2.json"):
        if sha256_file_streaming(stage2a2_dir / rel_ev) != s2a2_hashes[rel_ev]:
            raise RuntimeError(f"Stage 2A.2 evidence checksum mismatch for {rel_ev}")

    s2a2_integrity = json.loads(s2a2_integrity_path.read_text(encoding="utf-8"))
    vis_cov = s2a2_integrity["within_train_visual_scan"]
    if (
        vis_cov.get("total_train_frames_scanned") != 21640
        or vis_cov.get("truncation_applied_before_aggregation") is not False
    ):
        raise RuntimeError(f"Stage 2A.2 visual scan evidence incomplete: {vis_cov}")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_sha = sha256_file_streaming(policy_path)
    seed = int(policy["seed"])

    # Load authoritative source tables
    scenarios = _read_csv(stage1a_dir / "scenarios.csv")
    videos = _read_csv(stage1a_dir / "videos.csv")
    anns = _read_csv(stage1a_dir / "annotations.csv")
    vqa_lines = [json.loads(ln) for ln in (stage1a_dir / "vqa_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    win_manifest = _read_csv(stage1b_dir / "manifests/window_manifest.csv")
    frames = _read_csv(stage1b_dir / "manifests/frame_manifest.csv")
    sync_rows = _read_csv(stage1b_dir / "manifests/synchronization_mapping.csv")
    seq_rows_ev = _read_csv(seq_review_path)

    # Optional Stage 1B frame brightness/sharpness stats for comparison report
    frame_diag_path = stage1b_dir / "manifests/frame_statistics.csv"
    frame_diag_by_case: dict[str, dict[str, str]] = {}
    if frame_diag_path.is_file():
        for r in _read_csv(frame_diag_path):
            cid = r.get("opaque_case_id", "")
            if cid:
                frame_diag_by_case[cid] = r

    ext_wins = [w for w in win_manifest if w["extraction_status"] == "EXTRACTED"]

    # 2. Inventory preservation gate
    gate_counts = {
        "total_scenarios": len(scenarios),
        "staged_scenarios": sum(1 for s in scenarios if s["scene_kind"] == "staged"),
        "normal_scenarios": sum(1 for s in scenarios if s["scene_kind"] == "normal_trimmed"),
        "train_staged": sum(1 for s in scenarios if s["split"] == "train" and s["scene_kind"] == "staged"),
        "train_normal": sum(1 for s in scenarios if s["split"] == "train" and s["scene_kind"] == "normal_trimmed"),
        "val_staged": sum(1 for s in scenarios if s["split"] == "val" and s["scene_kind"] == "staged"),
        "val_normal": sum(1 for s in scenarios if s["split"] == "val" and s["scene_kind"] == "normal_trimmed"),
        "train_ext_windows": sum(1 for w in ext_wins if w["split"] == "train"),
        "val_ext_windows": sum(1 for w in ext_wins if w["split"] == "val"),
        "total_videos": len(videos),
        "total_ann_files": len(anns),
        "total_vqa_pairs": len(vqa_lines),
        "total_native_windows": len(win_manifest),
        "total_extracted_windows": len(ext_wins),
        "quarantined_partial": sum(1 for w in win_manifest if w["extraction_status"] == "QUARANTINED_PARTIAL_END"),
        "quarantined_short": sum(1 for w in win_manifest if w["extraction_status"] == "QUARANTINED_SAMPLING"),
        "quarantined_unavail": sum(1 for w in win_manifest if w["extraction_status"] == "QUARANTINED_INVALID_STARTS_AFTER_VIDEO_END"),
        "total_frames": len(frames),
        "unique_pixel_sha256": len({fr["pixel_sha256"] for fr in frames if fr.get("pixel_sha256")}),
    }
    expected_gate = {
        "total_scenarios": 249, "staged_scenarios": 145, "normal_scenarios": 104,
        "train_staged": 97, "train_normal": 70, "val_staged": 48, "val_normal": 34,
        "train_ext_windows": 2705, "val_ext_windows": 1324,
        "total_videos": 846, "total_ann_files": 2409, "total_vqa_pairs": 11733,
        "total_native_windows": 4205, "total_extracted_windows": 4029,
        "quarantined_partial": 108, "quarantined_short": 62, "quarantined_unavail": 6,
        "total_frames": 32232,
    }
    mismatches = {k: (gate_counts[k], v) for k, v in expected_gate.items() if gate_counts[k] != v}
    if mismatches:
        raise RuntimeError(f"Inventory preservation gate FAILED: {mismatches}")

    # Parse grouping keys and overhead caption IDs (preserving raw JSON type)
    parsed_keys: dict[str, dict[str, str]] = {}
    cap_id_by_sc: dict[str, str] = {}
    cap_id_type_by_sc: dict[str, str] = {}
    for a in anns:
        if a["family"] == "caption" and a["view_group"] == "overhead_view":
            cap_id_by_sc[a["scenario_key"]] = a["native_scenario_ref"]
            cap_path = raw_root / a["rel_path"]
            if cap_path.is_file():
                d = json.loads(cap_path.read_text(encoding="utf-8-sig"))
                cap_id_type_by_sc[a["scenario_key"]] = type(d.get("id")).__name__

    for s in sorted(scenarios, key=lambda x: x["scenario_key"]):
        pk = parse_grouping_keys(s["original_scenario_id"], s["scene_kind"])
        if pk["ok"] != "true":
            raise RuntimeError(f"Unparsed scenario ID blocks v2.1 grouping: {s['scenario_key']} ({pk['reason']})")
        parsed_keys[s["scenario_key"]] = pk

    # Lookup maps
    sc_kind_by_key = {s["scenario_key"]: s["scene_kind"] for s in scenarios}
    case_to_sc = {w["opaque_case_id"]: w["scenario_key"] for w in ext_wins}
    ext_win_count_by_sc = Counter(w["scenario_key"] for w in ext_wins)
    wins_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    views_by_sc: dict[str, set[str]] = defaultdict(set)
    phases_by_sc: dict[str, set[str]] = defaultdict(set)
    dur_sum_by_sc: dict[str, float] = defaultdict(float)
    dur_cnt_by_sc: dict[str, int] = defaultdict(int)
    for w in ext_wins:
        sk = w["scenario_key"]
        wins_by_sc[sk].append(w)
        views_by_sc[sk].add(w["view_type"])
        phases_by_sc[sk].add(w["native_phase_id"])
        dur = float(w["native_end_sec"]) - float(w["native_start_sec"])
        dur_sum_by_sc[sk] += dur
        dur_cnt_by_sc[sk] += 1

    ov_cnt_by_sc: dict[str, int] = defaultdict(int)
    vid_cnt_by_sc: dict[str, int] = defaultdict(int)
    for v in videos:
        sk = v["scenario_key"]
        vid_cnt_by_sc[sk] += 1
        if v["view_type"] == "overhead_view":
            ov_cnt_by_sc[sk] += 1

    frame_src_by_case: dict[str, set[int]] = defaultdict(set)
    for fr in frames:
        frame_src_by_case[fr["opaque_case_id"]].add(int(fr["source_frame_index"]))

    # 3. Build transitive union-find components using OFFICIAL TRAIN ONLY
    train_scs = sorted(s["scenario_key"] for s in scenarios if s["split"] == "train")
    train_set = set(train_scs)
    uf = UnionFind()
    group_edges: list[dict[str, Any]] = []
    for sk in train_scs:
        uf.find(sk)

    def _add_edge(a: str, b: str, etype: str, conf: str, prov: str) -> None:
        if a == b:
            return
        uf.union(a, b)
        group_edges.append({"node_a": min(a, b), "node_b": max(a, b), "edge_type": etype, "confidence": conf, "provenance": prov})

    by_norm_pref: dict[str, list[str]] = defaultdict(list)
    by_norm_capid: dict[str, list[str]] = defaultdict(list)
    by_staged_fam: dict[str, list[str]] = defaultdict(list)
    for sk in train_scs:
        pk = parsed_keys[sk]
        if pk["session_prefix"]:
            by_norm_pref[pk["session_prefix"]].append(sk)
            cid_raw = cap_id_by_sc.get(sk, "")
            if cid_raw:
                by_norm_capid[f"{cap_id_type_by_sc.get(sk, 'unknown')}::{cid_raw}"].append(sk)
        elif pk["staged_family"]:
            by_staged_fam[pk["staged_family"]].append(sk)

    for pref, mems in sorted(by_norm_pref.items()):
        ms = sorted(mems)
        for other in ms[1:]:
            _add_edge(ms[0], other, "NORMAL_SESSION_PREFIX", "CONSERVATIVE_RULE", pref)
    for cid_ns, mems in sorted(by_norm_capid.items()):
        ms = sorted(mems)
        for other in ms[1:]:
            _add_edge(ms[0], other, "NORMAL_CAPTION_ID", "STRONGLY_SUPPORTED", cid_ns)
    for fam, mems in sorted(by_staged_fam.items()):
        ms = sorted(mems)
        for other in ms[1:]:
            _add_edge(ms[0], other, "STAGED_DATE_CODE_FAMILY", "CONSERVATIVE_RULE", fam)

    # Mandatory regression pairs
    for a, b in policy["mandatory_regression_pairs"]:
        if a in train_set and b in train_set:
            _add_edge(a, b, "MANDATORY_REGRESSION_PAIR", "CONFIRMED_POLICY", "SN38_T1_T2")

    # Exact video SHA-256 across train scenarios
    tr_vid_sha: dict[str, list[str]] = defaultdict(list)
    for v in videos:
        if v["split"] == "train" and v.get("sha256"):
            tr_vid_sha[v["sha256"]].append(v["scenario_key"])
    for h, mems in sorted(tr_vid_sha.items()):
        uniq = sorted(set(mems))
        for other in uniq[1:]:
            _add_edge(uniq[0], other, "EXACT_VIDEO_SHA256", "CONFIRMED", h[:16])

    # Exact pixel SHA-256 across train scenarios
    tr_px_scs: dict[str, set[str]] = defaultdict(set)
    for fr in frames:
        sk = case_to_sc[fr["opaque_case_id"]]
        if sk in train_set and fr.get("pixel_sha256"):
            tr_px_scs[fr["pixel_sha256"]].add(sk)
    for h, mems in sorted(tr_px_scs.items()):
        if len(mems) > 1:
            uniq = sorted(mems)
            for other in uniq[1:]:
                _add_edge(uniq[0], other, "EXACT_PIXEL_SHA256", "CONFIRMED", h[:16])

    # Reused uncapped Stage 2A.2 strongly supported sequence match edges
    seen_seq_pairs: set[tuple[str, str]] = set()
    for sr in seq_rows_ev:
        if sr.get("classification") == "STRONGLY_SUPPORTED_SEQUENCE_MATCH":
            sa, sb = sr["scenario_a"], sr["scenario_b"]
            if sa in train_set and sb in train_set and sa != sb:
                pk_pair = (min(sa, sb), max(sa, sb))
                if pk_pair not in seen_seq_pairs:
                    seen_seq_pairs.add(pk_pair)
                    _add_edge(
                        pk_pair[0], pk_pair[1],
                        "STRONG_SEQUENCE_MATCH_REUSED_S2A2",
                        "STRONGLY_SUPPORTED",
                        f"s2a2_seq:{sr['case_a']}<->{sr['case_b']}:n={sr['distinct_slots_a']}:off={sr['slot_offsets']}:cos={sr['max_cosine_sim']}:ssim={sr['best_pair_ssim']}",
                    )

    comps_map: dict[str, list[str]] = defaultdict(list)
    for sk in train_scs:
        comps_map[uf.find(sk)].append(sk)

    mixed_comps = [
        (cid, sorted(mems))
        for cid, mems in sorted(comps_map.items())
        if len({sc_kind_by_key[m] for m in mems}) > 1
    ]
    if mixed_comps:
        raise RuntimeError(f"Unexpected mixed staged/normal components: {mixed_comps}")

    # 4. Fixed normal-session placement (46/10/14)
    norm_prefix_counts = {p: len(mems) for p, mems in sorted(by_norm_pref.items())}
    enum_summary = enumerate_normal_prefix_placements(norm_prefix_counts)
    prefix_to_role: dict[str, str] = {}
    for role, plist in policy["normal_prefix_placement"].items():
        for p in plist:
            prefix_to_role[p] = role

    role_by_sc: dict[str, str] = {}
    staged_components: list[tuple[str, list[str]]] = []
    for cid, mems in sorted(comps_map.items()):
        mems_s = sorted(mems)
        if sc_kind_by_key[mems_s[0]] == "normal_trimmed":
            roles_hit = {prefix_to_role[parsed_keys[m]["session_prefix"]] for m in mems_s}
            if len(roles_hit) != 1:
                raise RuntimeError(f"Normal prefix conflict in component {cid}: {mems_s} -> {roles_hit}")
            role = next(iter(roles_hit))
            for m in mems_s:
                role_by_sc[m] = role
        else:
            staged_components.append((cid, mems_s))

    # Prior Stage 1B bbox overlay inspection set (NOT dependent on retired v1 panels!)
    s1b_overlay_scs = {
        "train/20230707_12_SN17_T1",
        "train/20230707_17_CY23_T1",
        "train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1",
        "train/normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2",
    }

    # 5. Optimize staged component distribution toward 8/1/1 repeated families
    dev_elig_map = {sk: _check_two_nonoverlapping_windows(wins_by_sc[sk], frame_src_by_case) for sk in train_scs}
    staged_targets = {r: int(policy["targets"][r]["staged"]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")}
    rep_targets = {r: int(policy["repeated_staged_family_targets"][r]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")}
    staged_roles, staged_diag = solve_staged_components_v2_1(
        components=staged_components,
        targets=staged_targets,
        repeated_family_targets=rep_targets,
        dev_eligible_map=dev_elig_map,
        views_by_sc=views_by_sc,
        phases_by_sc=phases_by_sc,
        ext_win_count_by_sc=dict(ext_win_count_by_sc),
        dur_sum_by_sc=dict(dur_sum_by_sc),
        dur_cnt_by_sc=dict(dur_cnt_by_sc),
        ov_cnt_by_sc=dict(ov_cnt_by_sc),
        vid_cnt_by_sc=dict(vid_cnt_by_sc),
        prior_inspected_scs=s1b_overlay_scs,
        required_dev_views=set(policy["constraints"]["required_dev_views"]),
        required_dev_phases=set(policy["constraints"]["required_dev_staged_phases"]),
        seed=seed,
    )
    for cid, mems in staged_components:
        for m in mems:
            role_by_sc[m] = staged_roles[cid]

    # Official validation strictly locked
    for s in scenarios:
        if s["split"] == "val":
            role_by_sc[s["scenario_key"]] = "LOCKED_VALIDATION"

    comp_id_by_sc = {sk: uf.find(sk) if sk in train_set else f"val::{sk}" for sk in sorted(role_by_sc)}

    # Build master tables
    assign_rows: list[dict[str, Any]] = []
    for s in sorted(scenarios, key=lambda x: x["scenario_key"]):
        sk = s["scenario_key"]
        pk = parsed_keys[sk]
        assign_rows.append({
            "scenario_key": sk,
            "original_scenario_id": s["original_scenario_id"],
            "official_split": s["split"],
            "research_split": role_by_sc[sk],
            "scene_kind": s["scene_kind"],
            "group_component_id": comp_id_by_sc[sk],
            "grouping_key": pk["session_prefix"] or pk["staged_family"],
            "take_family": pk["take_family"],
            "session_camera_prefix": pk["session_camera"],
            "caption_id": cap_id_by_sc.get(sk, ""),
            "caption_id_type": cap_id_type_by_sc.get(sk, ""),
            "eligible_window_count": ext_win_count_by_sc.get(sk, 0),
            "supports_2_nonoverlapping_windows": dev_elig_map.get(sk, _check_two_nonoverlapping_windows(wins_by_sc[sk], frame_src_by_case)),
            "assignment_seed": seed,
            "assignment_version": SPLIT_VERSION_V2_1,
        })

    win_assign_rows = [
        {
            "opaque_case_id": w["opaque_case_id"],
            "window_key": w["window_key"],
            "scenario_key": w["scenario_key"],
            "official_split": w["split"],
            "research_split": role_by_sc[w["scenario_key"]],
            "scene_kind": w["scene_kind"],
            "view_type": w["view_type"],
            "native_phase_id": w["native_phase_id"],
            "extraction_status": w["extraction_status"],
            "assignment_version": SPLIT_VERSION_V2_1,
        }
        for w in sorted(win_manifest, key=lambda x: x["window_key"])
    ]

    asset_link_rows = [
        {
            "video_key": v["video_key"],
            "scenario_key": v["scenario_key"],
            "official_split": v["split"],
            "research_split": role_by_sc[v["scenario_key"]],
            "view_type": v["view_type"],
            "camera_id": v["camera_id"],
            "sha256": v["sha256"],
            "assignment_version": SPLIT_VERSION_V2_1,
        }
        for v in sorted(videos, key=lambda x: x["video_key"])
    ]

    group_comp_rows = [
        {
            "component_id": cid,
            "role": role_by_sc[sorted(mems)[0]],
            "scenario_count": len(mems),
            "scene_kinds": "|".join(sorted({sc_kind_by_key[m] for m in mems})),
            "is_repeated_staged_family": (sc_kind_by_key[sorted(mems)[0]] == "staged" and len(mems) >= 2),
            "extracted_window_count": sum(ext_win_count_by_sc.get(m, 0) for m in mems),
            "members": "|".join(sorted(mems)),
        }
        for cid, mems in sorted(comps_map.items())
    ]

    staged_fam_rows = [
        {
            "component_id": cid,
            "staged_family": parsed_keys[sorted(mems)[0]]["staged_family"],
            "role": role_by_sc[sorted(mems)[0]],
            "scenario_count": len(mems),
            "is_repeated_family": len(mems) >= 2,
            "extracted_window_count": sum(ext_win_count_by_sc.get(m, 0) for m in mems),
            "all_members_2win_eligible": all(dev_elig_map[m] for m in mems),
            "any_prior_stage1b_overlay": any(m in s1b_overlay_scs for m in mems),
            "members": "|".join(sorted(mems)),
        }
        for cid, mems in sorted(staged_components, key=lambda x: (-len(x[1]), x[0]))
    ]

    # 6. Pairwise overlap verification across all 6 split pairs
    all_pairs = [
        ("FIT", "DEVELOPMENT"), ("FIT", "CALIBRATION"), ("DEVELOPMENT", "CALIBRATION"),
        ("FIT", "LOCKED_VALIDATION"), ("DEVELOPMENT", "LOCKED_VALIDATION"), ("CALIBRATION", "LOCKED_VALIDATION"),
    ]
    sc_by_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for a in assign_rows:
        sc_by_role[a["research_split"]].append(a)
    vid_sha_role: dict[str, set[str]] = defaultdict(set)
    for v in asset_link_rows:
        if v["sha256"]:
            vid_sha_role[v["research_split"]].add(v["sha256"])
    px_sha_role: dict[str, set[str]] = defaultdict(set)
    for fr in frames:
        px_sha_role[role_by_sc[case_to_sc[fr["opaque_case_id"]]]].add(fr["pixel_sha256"])
    sync_role_sets = [
        {role_by_sc[case_to_sc[c]] for c in sg["opaque_case_ids"].split("|") if c in case_to_sc}
        for sg in sync_rows
    ]
    strong_seq_pairs = list(seen_seq_pairs)

    pair_rows: list[dict[str, Any]] = []
    internal_violations = 0
    for sa, sb in all_pairs:
        la, lb = sc_by_role[sa], sc_by_role[sb]
        ov_sc = len({x["scenario_key"] for x in la} & {x["scenario_key"] for x in lb})
        ov_norm_pref = len({parsed_keys[x["scenario_key"]]["session_prefix"] for x in la if parsed_keys[x["scenario_key"]]["session_prefix"]} & {parsed_keys[x["scenario_key"]]["session_prefix"] for x in lb if parsed_keys[x["scenario_key"]]["session_prefix"]})
        ov_scam = len({x["session_camera_prefix"] for x in la if x["session_camera_prefix"]} & {x["session_camera_prefix"] for x in lb if x["session_camera_prefix"]})
        ov_capid = len({x["caption_id"] for x in la if x["caption_id"]} & {x["caption_id"] for x in lb if x["caption_id"]})
        ov_st_fam = len({parsed_keys[x["scenario_key"]]["staged_family"] for x in la if parsed_keys[x["scenario_key"]]["staged_family"]} & {parsed_keys[x["scenario_key"]]["staged_family"] for x in lb if parsed_keys[x["scenario_key"]]["staged_family"]})
        ov_vid = len(vid_sha_role[sa] & vid_sha_role[sb])
        ov_px = len(px_sha_role[sa] & px_sha_role[sb])
        ov_sync = sum(1 for sr in sync_role_sets if sa in sr and sb in sr)
        ov_seq = sum(1 for pa, pb in strong_seq_pairs if {role_by_sc[pa], role_by_sc[pb]} == {sa, sb})
        is_internal = sb != "LOCKED_VALIDATION"
        if is_internal and any((ov_sc, ov_norm_pref, ov_scam, ov_capid, ov_st_fam, ov_vid, ov_px, ov_sync, ov_seq)):
            internal_violations += 1
        pair_rows.append({
            "split_pair": f"{sa}_vs_{sb}",
            "is_internal_train_pair": is_internal,
            "shared_scenarios": ov_sc,
            "shared_normal_session_prefixes": ov_norm_pref,
            "shared_session_camera_ids": ov_scam,
            "shared_caption_ids": ov_capid,
            "shared_staged_date_code_families": ov_st_fam,
            "shared_video_sha256": ov_vid,
            "shared_pixel_sha256": ov_px,
            "shared_sync_groups": ov_sync,
            "shared_strong_sequence_pairs": ov_seq,
        })

    # Official train vs val dependency union
    tr_cap_union = {a["caption_id"] for a in assign_rows if a["official_split"] == "train" and a["scene_kind"] == "normal_trimmed" and a["caption_id"]}
    va_cap_union = {a["caption_id"] for a in assign_rows if a["official_split"] == "val" and a["scene_kind"] == "normal_trimmed" and a["caption_id"]}
    shared_tv_cap_union = sorted(tr_cap_union & va_cap_union)

    tr_stfam = {parsed_keys[a["scenario_key"]]["staged_family"] for a in assign_rows if a["official_split"] == "train" and parsed_keys[a["scenario_key"]]["staged_family"]}
    va_stfam = {parsed_keys[a["scenario_key"]]["staged_family"] for a in assign_rows if a["official_split"] == "val" and parsed_keys[a["scenario_key"]]["staged_family"]}
    shared_tv_stfam = sorted(tr_stfam & va_stfam)
    tr_npref = {parsed_keys[a["scenario_key"]]["session_prefix"] for a in assign_rows if a["official_split"] == "train" and parsed_keys[a["scenario_key"]]["session_prefix"]}

    # 7. Four keyed read-only validation reporting masks
    val_mask_rows: list[dict[str, Any]] = []
    mask_summary: dict[str, dict[str, int]] = {
        m: {"scenarios": 0, "staged": 0, "normal_trimmed": 0, "extracted_windows": 0}
        for m in ("OFFICIAL_ALL", "SESSION_CAMERA_DISJOINT", "FAMILY_SCREENED", "STRICT_SESSION_SENSITIVITY")
    }
    for a in assign_rows:
        if a["official_split"] != "val":
            continue
        sk = a["scenario_key"]
        pk = parsed_keys[sk]
        in_shared_scam = a["scene_kind"] == "normal_trimmed" and a["caption_id"] in shared_tv_cap_union
        in_shared_stfam = a["scene_kind"] == "staged" and pk["staged_family"] in shared_tv_stfam
        in_shared_npref = a["scene_kind"] == "normal_trimmed" and pk["session_prefix"] in tr_npref
        keep_a, keep_b = True, (not in_shared_scam)
        keep_c = keep_b and (not in_shared_stfam)
        keep_d = keep_c and (not in_shared_npref)
        val_mask_rows.append({
            "scenario_key": sk,
            "scene_kind": a["scene_kind"],
            "extracted_window_count": a["eligible_window_count"],
            "flag_shared_session_camera_id": in_shared_scam,
            "flag_shared_staged_date_code": in_shared_stfam,
            "flag_shared_normal_session_prefix": in_shared_npref,
            "keep_OFFICIAL_ALL": keep_a,
            "keep_SESSION_CAMERA_DISJOINT": keep_b,
            "keep_FAMILY_SCREENED": keep_c,
            "keep_STRICT_SESSION_SENSITIVITY": keep_d,
        })
        for m_name, keep in [
            ("OFFICIAL_ALL", keep_a),
            ("SESSION_CAMERA_DISJOINT", keep_b),
            ("FAMILY_SCREENED", keep_c),
            ("STRICT_SESSION_SENSITIVITY", keep_d),
        ]:
            if keep:
                mask_summary[m_name]["scenarios"] += 1
                mask_summary[m_name][a["scene_kind"]] += 1
                mask_summary[m_name]["extracted_windows"] += int(a["eligible_window_count"])

    # 8. Historical v2 -> v2.1 migration diff (if v2 manifest is present; NOT required for building v2.1!)
    v2_assign_path = stage2a2_dir / "splits/scenario_assignments_v2.csv"
    v2_role_by_sc: dict[str, str] = {}
    if v2_assign_path.is_file():
        v2_role_by_sc = {r["scenario_key"]: r["research_split"] for r in _read_csv(v2_assign_path)}

    change_rows: list[dict[str, Any]] = []
    for a in assign_rows:
        sk = a["scenario_key"]
        old_r = v2_role_by_sc.get(sk, "")
        new_r = a["research_split"]
        if old_r and old_r != new_r:
            change_rows.append({
                "scenario_key": sk,
                "scene_kind": a["scene_kind"],
                "old_role_v2": old_r,
                "new_role_v2_1": new_r,
                "group_component_id": a["group_component_id"],
                "reason": "staged_repeated_family_rebalancing_8_1_1",
            })

    # Prior exposure tracking (independent of retired v1 panels unless explicitly present)
    v1_dev48_scs: set[str] = set()
    v1_p20_scs: set[str] = set()
    v1_d12_scs: set[str] = set()
    if stage2a_dir is not None:
        for fname, target_set in [
            ("panels/development_48.csv", v1_dev48_scs),
            ("panels/pilot_20.csv", v1_p20_scs),
            ("panels/diagnostic_12.csv", v1_d12_scs),
        ]:
            fp = stage2a_dir / fname
            if fp.is_file():
                target_set.update(r["scenario_key"] for r in _read_csv(fp))
    exposure_rows = [
        {
            "scenario_key": a["scenario_key"],
            "old_role_v2": v2_role_by_sc.get(a["scenario_key"], ""),
            "new_role_v2_1": a["research_split"],
            "in_stage1b_bbox_overlay": a["scenario_key"] in s1b_overlay_scs,
            "in_retired_v1_dev48": a["scenario_key"] in v1_dev48_scs,
            "in_retired_v1_pilot20": a["scenario_key"] in v1_p20_scs,
            "in_retired_v1_diag12": a["scenario_key"] in v1_d12_scs,
            "human_review_completed": False,
            "note": "Selection alone is NOT proof of human exposure; zero completed reviewer JSONs exist.",
        }
        for a in assign_rows
        if (a["scenario_key"] in s1b_overlay_scs or a["scenario_key"] in v1_dev48_scs)
    ]

    # Distribution stats per role (duration, views, phases, brightness/sharpness if available)
    role_stats: dict[str, dict[str, Any]] = {}
    for role in ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION"):
        r_scs = [a["scenario_key"] for a in assign_rows if a["research_split"] == role]
        r_wins = [w for w in ext_wins if role_by_sc[w["scenario_key"]] == role]
        r_vids = [v for v in asset_link_rows if v["research_split"] == role]
        durs = [float(w["native_end_sec"]) - float(w["native_start_sec"]) for w in r_wins]
        brights = [float(frame_diag_by_case[w["opaque_case_id"]]["brightness_mean"]) for w in r_wins if w["opaque_case_id"] in frame_diag_by_case and frame_diag_by_case[w["opaque_case_id"]].get("brightness_mean")]
        sharps = [float(frame_diag_by_case[w["opaque_case_id"]]["sharpness_mean"]) for w in r_wins if w["opaque_case_id"] in frame_diag_by_case and frame_diag_by_case[w["opaque_case_id"]].get("sharpness_mean")]
        role_stats[role] = {
            "scenarios_total": len(r_scs),
            "staged": sum(1 for s in r_scs if sc_kind_by_key[s] == "staged"),
            "normal_trimmed": sum(1 for s in r_scs if sc_kind_by_key[s] == "normal_trimmed"),
            "total_components": sum(1 for c in group_comp_rows if c["role"] == role) if role != "LOCKED_VALIDATION" else len(r_scs),
            "repeated_staged_families": sum(1 for f in staged_fam_rows if f["role"] == role and f["is_repeated_family"]) if role != "LOCKED_VALIDATION" else 0,
            "singleton_staged_families": sum(1 for f in staged_fam_rows if f["role"] == role and not f["is_repeated_family"]) if role != "LOCKED_VALIDATION" else 0,
            "videos_total": len(r_vids),
            "videos_overhead": sum(1 for v in r_vids if v["view_type"] == "overhead_view"),
            "videos_vehicle": sum(1 for v in r_vids if v["view_type"] == "vehicle_view"),
            "extracted_windows": len(r_wins),
            "phases_present": sorted({w["native_phase_id"] for w in r_wins}),
            "duration_sec": _dist_stats(durs),
            "brightness": _dist_stats(brights),
            "sharpness": _dist_stats(sharps),
        }

    sn38_t1 = role_by_sc["train/20230929_46_SN38_T1"]
    sn38_t2 = role_by_sc["train/20230929_46_SN38_T2"]
    dev_2win_total = sum(1 for a in assign_rows if a["research_split"] == "DEVELOPMENT" and a["supports_2_nonoverlapping_windows"])

    # 9. Write ALL required outputs under out_dir
    a_cols = list(assign_rows[0].keys())
    _write_csv(out_dir / "splits/scenario_assignments_v2_1.csv", a_cols, assign_rows)
    for role, fname in [
        ("FIT", "fit.csv"), ("DEVELOPMENT", "development.csv"),
        ("CALIBRATION", "calibration.csv"), ("LOCKED_VALIDATION", "locked_validation.csv"),
    ]:
        _write_csv(out_dir / "splits" / fname, a_cols, [a for a in assign_rows if a["research_split"] == role])
    _write_csv(out_dir / "splits/window_assignments_v2_1.csv", list(win_assign_rows[0].keys()), win_assign_rows)
    _write_csv(out_dir / "splits/asset_assignment_links.csv", list(asset_link_rows[0].keys()), asset_link_rows)

    _write_csv(out_dir / "evidence/group_components.csv", list(group_comp_rows[0].keys()), group_comp_rows)
    _write_csv(out_dir / "evidence/group_edges.csv", ["node_a", "node_b", "edge_type", "confidence", "provenance"], group_edges)
    _write_csv(out_dir / "evidence/assignment_changes.csv", ["scenario_key", "scene_kind", "old_role_v2", "new_role_v2_1", "group_component_id", "reason"], change_rows)
    _write_csv(out_dir / "evidence/staged_family_distribution.csv", list(staged_fam_rows[0].keys()), staged_fam_rows)
    _write_csv(out_dir / "evidence/split_pair_overlap_v2_1.csv", list(pair_rows[0].keys()), pair_rows)
    _write_csv(out_dir / "evidence/validation_reporting_masks.csv", list(val_mask_rows[0].keys()), val_mask_rows)
    _write_csv(out_dir / "evidence/prior_exposure.csv", list(exposure_rows[0].keys()) if exposure_rows else ["scenario_key"], exposure_rows)

    v2_1_assign_sha = sha256_file_streaming(out_dir / "splits/scenario_assignments_v2_1.csv")
    v2_1_win_sha = sha256_file_streaming(out_dir / "splits/window_assignments_v2_1.csv")

    integrity_v2_1 = {
        "split_version": SPLIT_VERSION_V2_1,
        "seed": seed,
        "policy_sha256": policy_sha,
        "scenario_assignments_v2_1_sha256": v2_1_assign_sha,
        "window_assignments_v2_1_sha256": v2_1_win_sha,
        "inventory_gate_passed": True,
        "inventory_gate_counts": gate_counts,
        "normal_prefix_enumeration": enum_summary,
        "staged_solver_diagnostics": staged_diag,
        "role_statistics": role_stats,
        "mixed_staged_normal_components": len(mixed_comps),
        "internal_overlap_violations": internal_violations,
        "sn38_t1_role": sn38_t1,
        "sn38_t2_role": sn38_t2,
        "sn38_same_role_verified": (sn38_t1 == sn38_t2),
        "dev_scenarios_supporting_2_nonoverlapping_windows": dev_2win_total,
        "future_48_panel_feasible": dev_2win_total >= 24,
        "reused_stage2a2_visual_scan": vis_cov,
        "official_train_val_shared_caption_ids_union": len(shared_tv_cap_union),
        "official_train_val_shared_staged_families": len(shared_tv_stfam),
        "official_train_val_shared_normal_prefixes": len(tr_npref),
        "validation_reporting_masks": mask_summary,
        "moved_scenarios_from_v2_count": len(change_rows),
        "pairwise_overlaps": pair_rows,
    }
    _write_json(out_dir / "reports/split_integrity_v2_1.json", integrity_v2_1)
    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Pending test execution.\n")

    # Reports
    _write_text(out_dir / "reports/v2_vs_v2_1_comparison.md", "\n".join([
        "# Stage 2A.3 — v2 vs v2.1 Split Comparison", "",
        "| Metric | v2 (FIT / DEV / CAL / VAL) | v2.1 (FIT / DEV / CAL / VAL) |",
        "| --- | --- | --- |",
        f"| Scenarios | 120 / 24 / 23 / 82 | {role_stats['FIT']['scenarios_total']} / {role_stats['DEVELOPMENT']['scenarios_total']} / {role_stats['CALIBRATION']['scenarios_total']} / {role_stats['LOCKED_VALIDATION']['scenarios_total']} |",
        f"| Staged | 74 / 14 / 9 / 48 | {role_stats['FIT']['staged']} / {role_stats['DEVELOPMENT']['staged']} / {role_stats['CALIBRATION']['staged']} / {role_stats['LOCKED_VALIDATION']['staged']} |",
        f"| Normal | 46 / 10 / 14 / 34 | {role_stats['FIT']['normal_trimmed']} / {role_stats['DEVELOPMENT']['normal_trimmed']} / {role_stats['CALIBRATION']['normal_trimmed']} / {role_stats['LOCKED_VALIDATION']['normal_trimmed']} |",
        f"| Grouping components | 77 / 9 / 8 / 82 | {role_stats['FIT']['total_components']} / {role_stats['DEVELOPMENT']['total_components']} / {role_stats['CALIBRATION']['total_components']} / {role_stats['LOCKED_VALIDATION']['total_components']} |",
        f"| Repeated staged families (10 total) | **0 / 7 / 3** / — | **{role_stats['FIT']['repeated_staged_families']} / {role_stats['DEVELOPMENT']['repeated_staged_families']} / {role_stats['CALIBRATION']['repeated_staged_families']}** / — |",
        f"| Singleton staged families (77 total) | 74 / 0 / 3 / — | {role_stats['FIT']['singleton_staged_families']} / {role_stats['DEVELOPMENT']['singleton_staged_families']} / {role_stats['CALIBRATION']['singleton_staged_families']} / — |",
        f"| Source videos | 420 / 80 / 68 / 278 | {role_stats['FIT']['videos_total']} / {role_stats['DEVELOPMENT']['videos_total']} / {role_stats['CALIBRATION']['videos_total']} / {role_stats['LOCKED_VALIDATION']['videos_total']} |",
        f"| Extracted windows | 2,015 / 377 / 313 / 1,324 | {role_stats['FIT']['extracted_windows']} / {role_stats['DEVELOPMENT']['extracted_windows']} / {role_stats['CALIBRATION']['extracted_windows']} / {role_stats['LOCKED_VALIDATION']['extracted_windows']} |",
        f"| Internal overlap violations | 0 | **{internal_violations}** |",
        f"| DEV 2-window-eligible scenarios | 24 / 24 | **{dev_2win_total} / 24** |",
        f"| CAL prior-inspected overlay scenarios | 0 | **{len(staged_diag['cal_prior_inspected_scenarios'])}** |", "",
        f"Moved scenarios v2 → v2.1: **`{len(change_rows)}`** (see `evidence/assignment_changes.csv`).", "",
        "## Staged-Window Duration Statistics (v2.1)", "",
        "| Role | Mean (s) | Median (s) | Min (s) | Max (s) |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[f"| `{r}` | {role_stats[r]['duration_sec']['mean']} | {role_stats[r]['duration_sec']['median']} | {role_stats[r]['duration_sec']['min']} | {role_stats[r]['duration_sec']['max']} |" for r in ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION")], "",
        "## Limitations Preserved", "",
        "- `CALIBRATION` still carries 14/23 (60.9%) `normal_trimmed` scenarios and only 2 independent normal session prefixes.",
        "- Official validation remains structurally non-independent (`21` shared session-camera/caption IDs, `7` shared normal prefixes, `11` shared staged `date+code` families).", "",
    ]))

    _write_text(out_dir / "reports/validation_dependency_report.md", "\n".join([
        "# Stage 2A.3 — Official Validation Dependency Report", "",
        "- Official validation partition is **UNCHANGED**: `82` scenarios (`48` staged + `34` normal_trimmed), `1,324` extracted windows (`LOCKED_VALIDATION`).",
        f"- Shared session-camera/caption IDs across official train (167 scenarios) vs val (82 scenarios): **`{len(shared_tv_cap_union)}`** (union).",
        f"- Shared broader `YYYYMMDD_HHMMSS_normal` prefixes: **`{len(tr_npref)}`** (all 7 normal prefixes span official train/val).",
        f"- Shared staged `date+code` families: **`{len(shared_tv_stfam)}`**.",
        "- **Important**: Shared identifiers/families indicate upstream dataset relationship risk — they do not prove identical physical events without event-level evidence.", "",
        "## Predetermined Read-Only Reporting Masks", "",
        "| Mask | Scenarios | Staged | Normal | Extracted Windows |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[f"| `{m}` | {d['scenarios']} | {d['staged']} | {d['normal_trimmed']} | {d['extracted_windows']} |" for m, d in mask_summary.items()], "",
        "- `STRICT_SESSION_SENSITIVITY` retains **`0` normal scenarios** because all 7 normal prefixes span official train/val; it cannot evaluate generalization to unseen normal sessions.",
        "- Never treat official validation as completely independent or incident-class balanced.", "",
    ]))

    _write_text(out_dir / "reports/dataset_usage_guide.md", "\n".join([
        "# EVI-VLA Active Dataset Usage Guide (`v2.1`)", "",
        "Always load splits through `configs/active_dataset.json` and `evi_vla.data.active_dataset.load_active_dataset()`:", "",
        "```python",
        "from evi_vla.data.active_dataset import load_active_dataset, validate_active_panel",
        "active = load_active_dataset('configs/active_dataset.json')",
        "```", "",
        "- Active research split version: **`v2.1`** (separate from Stage 1A source index version **`v1`**).",
        "- Obsolete `v1` and `v2` assignments and retired Stage 2A review panels are strictly rejected with no silent fallback.",
        "- Rebuild reproducibly from preserved source inputs (independent of deleted files):", "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts/build_grouped_splits_v2_1.py --out outputs/stage2a3_final_splits/run_002",
        "```", "",
    ]))

    _write_text(out_dir / "reports/final_split_report.md", "\n".join([
        "# EVI-VLA Stage 2A.3 — Final Research Splits `v2.1` Report", "",
        f"- Active split version: **`{SPLIT_VERSION_V2_1}`** | Seed: `{seed}`",
        f"- Source index version: `v1` (`outputs/stage1a/run_002/`)",
        f"- Policy: `configs/split_policy_v2_1.json` (SHA-256 `{policy_sha}`)",
        f"- Master scenario assignments: `{out_dir.as_posix()}/splits/scenario_assignments_v2_1.csv` (SHA-256 `{v2_1_assign_sha}`)",
        f"- Internal overlap violations across all 3 train pairs: **`{internal_violations}`**",
        f"- SN38 regression check: `T1={sn38_t1}`, `T2={sn38_t2}`, same_role=**`{sn38_t1 == sn38_t2}`**",
        f"- Repeated staged families (10 total): **`{staged_diag['repeated_staged_families_achieved']}`** (target `8/1/1`)",
        f"- DEV 2-window-eligible scenarios: **`{dev_2win_total} / 24`** (future 48-case panel feasible: `{dev_2win_total >= 24}`)", "",
        "## Partition Summary", "",
        "| Role | Scenarios | Staged | Normal | Components | Repeated Staged Fam | Videos (ov/vv) | Windows |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| `{r}` | {role_stats[r]['scenarios_total']} | {role_stats[r]['staged']} | {role_stats[r]['normal_trimmed']} | {role_stats[r]['total_components']} | {role_stats[r]['repeated_staged_families']} | {role_stats[r]['videos_total']} ({role_stats[r]['videos_overhead']}/{role_stats[r]['videos_vehicle']}) | {role_stats[r]['extracted_windows']} |" for r in ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION")], "",
        "## Pairwise Overlap Matrix", "",
        "| Split Pair | Internal | Sc | Norm Pref | Sess-Cam | Cap ID | Staged Fam | Vid SHA | Px SHA | Sync | Seq |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| `{p['split_pair']}` | {p['is_internal_train_pair']} | {p['shared_scenarios']} | {p['shared_normal_session_prefixes']} | {p['shared_session_camera_ids']} | {p['shared_caption_ids']} | {p['shared_staged_date_code_families']} | {p['shared_video_sha256']} | {p['shared_pixel_sha256']} | {p['shared_sync_groups']} | {p['shared_strong_sequence_pairs']} |" for p in pair_rows], "",
    ]))

    # Optionally write authoritative configs/active_dataset.json ONLY if all gates pass
    if write_active_config is not None:
        if internal_violations != 0 or not (sn38_t1 == sn38_t2) or dev_2win_total < 24:
            raise RuntimeError("Refusing to write configs/active_dataset.json because a mandatory split gate failed.")
        rel_out = out_dir.as_posix()
        rel_cfg_paths = {
            "raw_dataset_root": raw_root.as_posix(),
            "source_index_dir": stage1a_dir.as_posix(),
            "frame_pack_dir": stage1b_dir.as_posix(),
            "frame_manifest": (stage1b_dir / "manifests/frame_manifest.csv").as_posix(),
            "window_manifest": (stage1b_dir / "manifests/window_manifest.csv").as_posix(),
            "quarantine_manifest": (stage1b_dir / "manifests/quarantine.csv").as_posix(),
            "annotation_overrides": "configs/annotation_overrides_v1.json",
            "grouping_policy": policy_path.as_posix(),
            "scenario_assignments": f"{rel_out}/splits/scenario_assignments_v2_1.csv",
            "window_assignments": f"{rel_out}/splits/window_assignments_v2_1.csv",
            "fit_manifest": f"{rel_out}/splits/fit.csv",
            "development_manifest": f"{rel_out}/splits/development.csv",
            "calibration_manifest": f"{rel_out}/splits/calibration.csv",
            "locked_validation_manifest": f"{rel_out}/splits/locked_validation.csv",
            "asset_assignment_links": f"{rel_out}/splits/asset_assignment_links.csv",
            "validation_reporting_masks": f"{rel_out}/evidence/validation_reporting_masks.csv",
        }
        sha_map = {
            k: sha256_file_streaming(REPO_ROOT / v)
            for k, v in rel_cfg_paths.items()
            if (REPO_ROOT / v).is_file()
        }
        active_payload = {
            "dataset_name": "SynWTS",
            "source_index_version": "v1",
            "active_split_version": SPLIT_VERSION_V2_1,
            "seed": seed,
            "active_run_dir": rel_out,
            "paths": rel_cfg_paths,
            "sha256": sha_map,
            "quarantine_summary": {
                "partial_end": gate_counts["quarantined_partial"],
                "insufficient_frames": gate_counts["quarantined_short"],
                "invalid_starts_after_video_end": gate_counts["quarantined_unavail"],
            },
            "expected_counts": {
                "scenarios": 249,
                "videos": 846,
                "annotations": 2409,
                "vqa_pairs": 11733,
                "extracted_windows": 4029,
                "extracted_frames": 32232,
                "FIT": 120,
                "DEVELOPMENT": 24,
                "CALIBRATION": 23,
                "LOCKED_VALIDATION": 82,
            },
        }
        write_active_config.parent.mkdir(parents=True, exist_ok=True)
        write_active_config.write_text(json.dumps(active_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    # Write provenance and checksums (excluding cleanup/ which is added later, plus provenance/checksums themselves)
    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2A.3",
        "split_version": SPLIT_VERSION_V2_1,
        "source_index_version": "v1",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "policy_sha256": policy_sha,
        "scenario_assignments_v2_1_sha256": v2_1_assign_sha,
        "window_assignments_v2_1_sha256": v2_1_win_sha,
        "stage1a_checksums_ok": c1a[0],
        "stage1b_checksums_ok": c1b[0],
        "depends_on_retired_v1_or_v2_assignment_csvs": False,
        "execution_duration_sec": round(elapsed, 2),
        "command": command_str,
    })
    hash_files = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256" and "cleanup/" not in p.relative_to(out_dir).as_posix()
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_streaming(out_dir / r)}  {r}" for r in hash_files) + "\n")
    return integrity_v2_1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build final deterministic SynWTS research splits v2.1.")
    parser.add_argument("--policy", type=Path, default=Path("configs/split_policy_v2_1.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/synwts/data"))
    parser.add_argument("--stage1a", type=Path, default=Path("outputs/stage1a/run_002"))
    parser.add_argument("--stage1b", type=Path, default=Path("outputs/stage1b/run_001"))
    parser.add_argument("--stage2a2", type=Path, default=Path("outputs/stage2a2_grouped_splits/run_001"))
    parser.add_argument("--stage2a", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--write-active-config", type=Path, default=None)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    cmd = " ".join("<test_results_file>" if i > 0 and sys.argv[i - 1] == "--test-results" else a for i, a in enumerate(sys.argv))
    res = build_grouped_splits_v2_1(
        policy_path=args.policy,
        raw_root=args.raw,
        stage1a_dir=args.stage1a,
        stage1b_dir=args.stage1b,
        stage2a2_dir=args.stage2a2,
        stage2a_dir=args.stage2a,
        out_dir=args.out,
        write_active_config=args.write_active_config,
        test_results_text=t_text,
        command_str=cmd,
    )
    print(f"Stage 2A.3 v2.1 complete: {args.out}")
    print(f"Internal overlap violations: {res['internal_overlap_violations']}")
    print(f"SN38 T1={res['sn38_t1_role']} T2={res['sn38_t2_role']} same={res['sn38_same_role_verified']}")
    print(f"Repeated staged families: {res['staged_solver_diagnostics']['repeated_staged_families_achieved']}")
    print(f"Components by role: { {r: res['role_statistics'][r]['total_components'] for r in ('FIT','DEVELOPMENT','CALIBRATION','LOCKED_VALIDATION')} }")
    print(f"Scenarios: { {r: res['role_statistics'][r]['scenarios_total'] for r in ('FIT','DEVELOPMENT','CALIBRATION','LOCKED_VALIDATION')} }")
    print(f"Windows: { {r: res['role_statistics'][r]['extracted_windows'] for r in ('FIT','DEVELOPMENT','CALIBRATION','LOCKED_VALIDATION')} }")
    print(f"DEV 2-win eligible: {res['dev_scenarios_supporting_2_nonoverlapping_windows']}/24")
    print(f"Assignments SHA-256: {res['scenario_assignments_v2_1_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
