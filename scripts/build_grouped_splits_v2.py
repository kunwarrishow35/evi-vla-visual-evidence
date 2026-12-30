"""Stage 2A.2 CLI — Build and verify SynWTS research splits v2."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import platform
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.grouped_splits_v2 import (  # noqa: E402
    SPLIT_VERSION,
    UnionFind,
    _check_two_nonoverlapping_windows,
    enumerate_normal_prefix_placements,
    parse_grouping_keys,
    scan_within_train_sequence_matches,
    solve_staged_components,
    validate_panel_against_v2,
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
        if not (base_dir / rel).is_file() or sha256_file_streaming(base_dir / rel) != exp:
            bad += 1
        n += 1
    return n, bad


def _union_shared_ids(pairs_list: list[dict[str, Any]]) -> int:
    """Fix for old [0]['count'] bug: count union of unique shared IDs across all pairs."""
    seen: set[str] = set()
    for entry in pairs_list:
        seen.update(entry.get("groups", []))
    return len(seen)


def build_grouped_splits_v2(
    *,
    policy_path: Path,
    raw_root: Path,
    stage1a_dir: Path,
    stage1b_dir: Path,
    stage2a_dir: Path,
    stage2a1_dir: Path,
    out_dir: Path,
    skip_visual_scan: bool = False,
    test_results_text: str | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # 1. Verify all protected input checksums
    c1a = _verify_checksums(stage1a_dir / "checksums.sha256", stage1a_dir)
    c1b = _verify_checksums(stage1b_dir / "manifests/checksums.sha256", stage1b_dir)
    c2a = _verify_checksums(stage2a_dir / "reports/checksums.sha256", stage2a_dir)
    c2a1 = _verify_checksums(stage2a1_dir / "summary/checksums.sha256", stage2a1_dir)
    if c1a[1] or c1b[1] or c2a[1] or c2a1[1]:
        raise RuntimeError(f"Input checksum mismatch: 1a={c1a}, 1b={c1b}, 2a={c2a}, 2a1={c2a1}")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_sha = sha256_file_streaming(policy_path)
    seed = int(policy["seed"])

    # Load source tables
    scenarios = _read_csv(stage1a_dir / "scenarios.csv")
    videos = _read_csv(stage1a_dir / "videos.csv")
    anns = _read_csv(stage1a_dir / "annotations.csv")
    vqa_lines = [json.loads(ln) for ln in (stage1a_dir / "vqa_pairs.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    win_manifest = _read_csv(stage1b_dir / "manifests/window_manifest.csv")
    frames = _read_csv(stage1b_dir / "manifests/frame_manifest.csv")
    sync_rows = _read_csv(stage1b_dir / "manifests/synchronization_mapping.csv")
    v1_assign = {r["scenario_key"]: r for r in _read_csv(stage2a_dir / "splits/scenario_assignments.csv")}
    dev48_v1 = _read_csv(stage2a_dir / "panels/development_48.csv")
    pilot20_v1 = _read_csv(stage2a_dir / "panels/pilot_20.csv")
    diag12_v1 = _read_csv(stage2a_dir / "panels/diagnostic_12.csv")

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
    gate_mismatches = {k: (gate_counts[k], v) for k, v in expected_gate.items() if gate_counts[k] != v}
    if gate_mismatches:
        raise RuntimeError(f"Inventory preservation gate FAILED: {gate_mismatches}")

    # Parse grouping keys for every scenario
    parsed_keys: dict[str, dict[str, str]] = {}
    cap_id_by_sc: dict[str, str] = {}
    cap_id_type_by_sc: dict[str, str] = {}
    for a in anns:
        if a["family"] == "caption" and a["view_group"] == "overhead_view":
            cap_id_by_sc[a["scenario_key"]] = a["native_scenario_ref"]
            # Check exact raw JSON type read-only for provenance
            cap_path = raw_root / a["rel_path"]
            if cap_path.is_file():
                d = json.loads(cap_path.read_text(encoding="utf-8-sig"))
                cap_id_type_by_sc[a["scenario_key"]] = type(d.get("id")).__name__

    for s in sorted(scenarios, key=lambda x: x["scenario_key"]):
        pk = parse_grouping_keys(s["original_scenario_id"], s["scene_kind"])
        if pk["ok"] != "true":
            raise RuntimeError(f"Unparsed scenario ID blocks v2 grouping: {s['scenario_key']} ({pk['reason']})")
        parsed_keys[s["scenario_key"]] = pk

    # Build lookup maps for windows & frames
    case_to_sc = {w["opaque_case_id"]: w["scenario_key"] for w in ext_wins}
    case_to_meta = {w["opaque_case_id"]: w for w in ext_wins}
    ext_win_count_by_sc = Counter(w["scenario_key"] for w in ext_wins)
    wins_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    views_by_sc: dict[str, set[str]] = defaultdict(set)
    phases_by_sc: dict[str, set[str]] = defaultdict(set)
    for w in ext_wins:
        wins_by_sc[w["scenario_key"]].append(w)
        views_by_sc[w["scenario_key"]].add(w["view_type"])
        phases_by_sc[w["scenario_key"]].add(w["native_phase_id"])
    frame_src_by_case: dict[str, set[int]] = defaultdict(set)
    for fr in frames:
        frame_src_by_case[fr["opaque_case_id"]].add(int(fr["source_frame_index"]))

    # 3. Uncapped label-free within-train cross-scenario visual similarity scan (Section 3B!)
    if skip_visual_scan:
        seq_rows: list[dict[str, Any]] = []
        strong_seq_edges: list[tuple[str, str, str]] = []
        vis_scan_summary = {"skipped": True, "strong_cross_scenario_edges": 0}
    else:
        tr_frames = [fr for fr in frames if case_to_meta[fr["opaque_case_id"]]["split"] == "train"]
        vg = policy["visual_similarity_gates"]
        seq_rows, strong_seq_edges, vis_scan_summary = scan_within_train_sequence_matches(
            train_frame_rows=tr_frames,
            case_to_sc=case_to_sc,
            case_to_meta=case_to_meta,
            stage1b_dir=stage1b_dir,
            cosine_gate=float(vg["cosine_sim_min"]),
            max_hamming=int(vg["max_dhash_hamming"]),
            strong_min_frames=int(vg["strong_sequence_min_frames"]),
        )

    # 4. Build union-find assignment components using OFFICIAL TRAIN ONLY
    uf = UnionFind()
    group_edges: list[dict[str, Any]] = []
    train_scs = sorted(s["scenario_key"] for s in scenarios if s["split"] == "train")
    for sk in train_scs:
        uf.find(sk)

    def _add_edge(a: str, b: str, etype: str, conf: str, prov: str) -> None:
        if a == b:
            return
        uf.union(a, b)
        group_edges.append({"node_a": min(a, b), "node_b": max(a, b), "edge_type": etype, "confidence": conf, "provenance": prov})

    # Rule A: normal_trimmed full YYYYMMDD_HHMMSS_normal prefix
    by_norm_pref: dict[str, list[str]] = defaultdict(list)
    by_norm_capid: dict[str, list[str]] = defaultdict(list)
    by_staged_fam: dict[str, list[str]] = defaultdict(list)
    for sk in train_scs:
        pk = parsed_keys[sk]
        if pk["session_prefix"]:
            by_norm_pref[pk["session_prefix"]].append(sk)
            cid_raw = cap_id_by_sc.get(sk, "")
            if cid_raw:
                cid_ns = f"{cap_id_type_by_sc.get(sk, 'unknown')}::{cid_raw}"
                by_norm_capid[cid_ns].append(sk)
        elif pk["staged_family"]:
            by_staged_fam[pk["staged_family"]].append(sk)

    for pref, mems in sorted(by_norm_pref.items()):
        for other in sorted(mems)[1:]:
            _add_edge(sorted(mems)[0], other, "NORMAL_SESSION_PREFIX", "CONSERVATIVE_RULE", pref)
    for cid_ns, mems in sorted(by_norm_capid.items()):
        for other in sorted(mems)[1:]:
            _add_edge(sorted(mems)[0], other, "NORMAL_CAPTION_ID", "STRONGLY_SUPPORTED", cid_ns)
    for fam, mems in sorted(by_staged_fam.items()):
        for other in sorted(mems)[1:]:
            _add_edge(sorted(mems)[0], other, "STAGED_DATE_CODE_FAMILY", "CONSERVATIVE_RULE", fam)

    # Rule B: explicit mandatory regression pair (SN38 T1 & T2)
    for a, b in policy["mandatory_regression_pairs"]:
        if a in train_scs and b in train_scs:
            _add_edge(a, b, "MANDATORY_REGRESSION_PAIR", "CONFIRMED_POLICY", "SN38_T1_T2")

    # Rule C: exact video SHA-256 across train scenarios
    tr_vid_sha: dict[str, list[str]] = defaultdict(list)
    for v in videos:
        if v["split"] == "train" and v.get("sha256"):
            tr_vid_sha[v["sha256"]].append(v["scenario_key"])
    for h, mems in sorted(tr_vid_sha.items()):
        uniq = sorted(set(mems))
        for other in uniq[1:]:
            _add_edge(uniq[0], other, "EXACT_VIDEO_SHA256", "CONFIRMED", h[:16])

    # Rule D: strongly supported within-train sequence matches
    for sa, sb, ev in strong_seq_edges:
        _add_edge(sa, sb, "STRONG_SEQUENCE_MATCH", "STRONGLY_SUPPORTED", ev)

    # Collect final components
    comps_map: dict[str, list[str]] = defaultdict(list)
    for sk in train_scs:
        comps_map[uf.find(sk)].append(sk)

    # Check if any component mixes staged & normal_trimmed
    mixed_comps = [
        (cid, sorted(mems))
        for cid, mems in sorted(comps_map.items())
        if len({parsed_keys[m]["session_prefix"] != "" for m in mems}) > 1
    ]

    # 5. Enumerate 3^7 normal prefix placements & assign normal components per policy
    norm_prefix_counts = {p: len(mems) for p, mems in sorted(by_norm_pref.items())}
    enum_summary = enumerate_normal_prefix_placements(norm_prefix_counts)
    placement_cfg = policy["normal_prefix_placement"]
    prefix_to_role: dict[str, str] = {}
    for role, plist in placement_cfg.items():
        for p in plist:
            prefix_to_role[p] = role

    role_by_sc: dict[str, str] = {}
    staged_components: list[tuple[str, list[str]]] = []
    for cid, mems in sorted(comps_map.items()):
        mems_s = sorted(mems)
        has_norm = any(parsed_keys[m]["session_prefix"] != "" for m in mems_s)
        if has_norm:
            roles_hit = {prefix_to_role[parsed_keys[m]["session_prefix"]] for m in mems_s if parsed_keys[m]["session_prefix"]}
            if len(roles_hit) > 1:
                raise RuntimeError(f"Hard edge merged normal prefixes with different policy placements: {mems_s} -> {roles_hit}")
            role = next(iter(roles_hit))
            for m in mems_s:
                role_by_sc[m] = role
        else:
            staged_components.append((cid, mems_s))

    s1b_overlay_scs = {
        "train/20230707_12_SN17_T1",
        "train/20230707_17_CY23_T1",
        "train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1",
        "train/normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2",
    }

    # 6. Solve staged components deterministically via exact subset-sum DP
    dev_elig_map = {sk: _check_two_nonoverlapping_windows(wins_by_sc[sk], frame_src_by_case) for sk in train_scs}
    staged_targets = {r: int(policy["targets"][r]["staged"]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")}
    staged_comp_roles, staged_diag = solve_staged_components(
        components=staged_components,
        targets=staged_targets,
        dev_eligible_map=dev_elig_map,
        views_by_sc=views_by_sc,
        phases_by_sc=phases_by_sc,
        ext_win_count_by_sc=dict(ext_win_count_by_sc),
        prior_inspected_scs=s1b_overlay_scs,
        seed=seed,
    )
    for cid, mems in staged_components:
        for m in mems:
            role_by_sc[m] = staged_comp_roles[cid]

    # Official validation strictly locked
    for s in scenarios:
        if s["split"] == "val":
            role_by_sc[s["scenario_key"]] = "LOCKED_VALIDATION"

    # Build scenario_assignments_v2.csv
    comp_id_by_sc = {sk: uf.find(sk) if sk in train_scs else f"val::{sk}" for sk in sorted(role_by_sc)}
    assign_rows: list[dict[str, Any]] = []
    for s in sorted(scenarios, key=lambda x: x["scenario_key"]):
        sk = s["scenario_key"]
        pk = parsed_keys[sk]
        gid = pk["session_prefix"] or pk["staged_family"]
        assign_rows.append({
            "scenario_key": sk,
            "original_scenario_id": s["original_scenario_id"],
            "official_split": s["split"],
            "research_split": role_by_sc[sk],
            "scene_kind": s["scene_kind"],
            "group_component_id": comp_id_by_sc[sk],
            "grouping_key": gid,
            "take_family": pk["take_family"],
            "session_camera_prefix": pk["session_camera"],
            "caption_id": cap_id_by_sc.get(sk, ""),
            "caption_id_type": cap_id_type_by_sc.get(sk, ""),
            "eligible_window_count": ext_win_count_by_sc.get(sk, 0),
            "supports_2_nonoverlapping_windows": dev_elig_map.get(sk, _check_two_nonoverlapping_windows(wins_by_sc[sk], frame_src_by_case)),
            "assignment_seed": seed,
            "assignment_version": SPLIT_VERSION,
        })

    # Window & asset assignment links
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
            "assignment_version": SPLIT_VERSION,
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
        }
        for v in sorted(videos, key=lambda x: x["video_key"])
    ]

    # Group components CSV
    group_comp_rows = [
        {
            "component_id": cid,
            "role": role_by_sc[sorted(mems)[0]],
            "scenario_count": len(mems),
            "scene_kinds": "|".join(sorted({parsed_keys[m]["session_prefix"] != "" and "normal_trimmed" or "staged" for m in mems})),
            "extracted_window_count": sum(ext_win_count_by_sc.get(m, 0) for m in mems),
            "members": "|".join(sorted(mems)),
        }
        for cid, mems in sorted(comps_map.items())
    ]

    # 7. Pairwise overlap verification across ALL 6 research split pairs + OFFICIAL_TRAIN_vs_VAL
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
    sync_role_sets: list[set[str]] = []
    for sg in sync_rows:
        cids = [x for x in sg["opaque_case_ids"].split("|") if x]
        sync_role_sets.append({role_by_sc[case_to_sc[c]] for c in cids if c in case_to_sc})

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
        is_internal = sb != "LOCKED_VALIDATION"
        if is_internal and any((ov_sc, ov_norm_pref, ov_scam, ov_capid, ov_st_fam, ov_vid, ov_px, ov_sync)):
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
        })

    # Also compute exact UNION of shared caption IDs across official train vs val (fixing old [0]['count'] bug!)
    tr_cap_union = {a["caption_id"] for a in assign_rows if a["official_split"] == "train" and a["scene_kind"] == "normal_trimmed" and a["caption_id"]}
    va_cap_union = {a["caption_id"] for a in assign_rows if a["official_split"] == "val" and a["scene_kind"] == "normal_trimmed" and a["caption_id"]}
    shared_tv_cap_union = sorted(tr_cap_union & va_cap_union)

    tr_stfam = {parsed_keys[a["scenario_key"]]["staged_family"] for a in assign_rows if a["official_split"] == "train" and parsed_keys[a["scenario_key"]]["staged_family"]}
    va_stfam = {parsed_keys[a["scenario_key"]]["staged_family"] for a in assign_rows if a["official_split"] == "val" and parsed_keys[a["scenario_key"]]["staged_family"]}
    shared_tv_stfam = sorted(tr_stfam & va_stfam)

    tr_npref = {parsed_keys[a["scenario_key"]]["session_prefix"] for a in assign_rows if a["official_split"] == "train" and parsed_keys[a["scenario_key"]]["session_prefix"]}

    # 8. Four keyed read-only validation reporting masks (Section 5!)
    val_mask_rows: list[dict[str, Any]] = []
    mask_summary: dict[str, dict[str, int]] = {}
    for m_name in ("OFFICIAL_ALL", "SESSION_CAMERA_DISJOINT", "FAMILY_SCREENED", "STRICT_SESSION_SENSITIVITY"):
        mask_summary[m_name] = {"scenarios": 0, "staged": 0, "normal_trimmed": 0, "extracted_windows": 0}

    for a in assign_rows:
        if a["official_split"] != "val":
            continue
        sk = a["scenario_key"]
        pk = parsed_keys[sk]
        in_shared_scam = a["scene_kind"] == "normal_trimmed" and a["caption_id"] in shared_tv_cap_union
        in_shared_stfam = a["scene_kind"] == "staged" and pk["staged_family"] in shared_tv_stfam
        in_shared_npref = a["scene_kind"] == "normal_trimmed" and pk["session_prefix"] in tr_npref

        keep_a = True
        keep_b = not in_shared_scam
        keep_c = keep_b and not in_shared_stfam
        keep_d = keep_c and not in_shared_npref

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

    # 9. Migration crosswalk & prior exposure tracking (v1 -> v2)
    d48_ids = {r["opaque_case_id"] for r in dev48_v1}
    p20_ids = {r["opaque_case_id"] for r in pilot20_v1}
    d12_ids = {r["opaque_case_id"] for r in diag12_v1}
    d48_scs = {r["scenario_key"] for r in dev48_v1}
    p20_scs = {r["scenario_key"] for r in pilot20_v1}
    d12_scs = {r["scenario_key"] for r in diag12_v1}
    s1b_overlay_scs = {
        "train/20230707_12_SN17_T1",
        "train/20230707_17_CY23_T1",
        "train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1",
        "train/normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2",
    }

    change_rows: list[dict[str, Any]] = []
    exposure_rows: list[dict[str, Any]] = []
    for a in assign_rows:
        sk = a["scenario_key"]
        old_r = v1_assign[sk]["research_split"]
        new_r = a["research_split"]
        if old_r != new_r:
            reason = "conservative_normal_prefix_grouping" if a["scene_kind"] == "normal_trimmed" else "conservative_staged_family_grouping_and_dp_solve"
            change_rows.append({
                "scenario_key": sk, "scene_kind": a["scene_kind"],
                "old_role_v1": old_r, "new_role_v2": new_r,
                "group_component_id": a["group_component_id"], "reason": reason,
            })
        if sk in d48_scs or sk in s1b_overlay_scs:
            exposure_rows.append({
                "scenario_key": sk, "old_role_v1": old_r, "new_role_v2": new_r,
                "in_v1_dev48": sk in d48_scs, "in_v1_pilot20": sk in p20_scs,
                "in_v1_diag12": sk in d12_scs, "in_stage1b_bbox_overlay": sk in s1b_overlay_scs,
                "human_review_completed": False,
                "note": "Selection alone is NOT proof of human exposure; no completed reviewer JSONs exist.",
            })

    # Verify SN38 explicit regression pair
    sn38_t1 = role_by_sc["train/20230929_46_SN38_T1"]
    sn38_t2 = role_by_sc["train/20230929_46_SN38_T2"]
    sn38_same_role = sn38_t1 == sn38_t2

    # Check old v1 panel compatibility
    v1_dev48_in_v2_dev = sum(1 for r in dev48_v1 if role_by_sc[r["scenario_key"]] == "DEVELOPMENT")
    v2_dev_scs = [a["scenario_key"] for a in assign_rows if a["research_split"] == "DEVELOPMENT"]
    v2_dev_2win = sum(1 for sk in v2_dev_scs if dev_elig_map[sk])

    # Counts summary by role & kind
    counts_v2 = dict(sorted(Counter(f"{a['research_split']}:{a['scene_kind']}" for a in assign_rows).items()))
    win_counts_v2 = dict(sorted(Counter(role_by_sc[w["scenario_key"]] for w in ext_wins).items()))

    # 10. Write ALL required outputs under out_dir
    a_cols = list(assign_rows[0].keys())
    _write_csv(out_dir / "splits/scenario_assignments_v2.csv", a_cols, assign_rows)
    for role, fname in [
        ("FIT", "fit.csv"), ("DEVELOPMENT", "development.csv"),
        ("CALIBRATION", "calibration.csv"), ("LOCKED_VALIDATION", "locked_validation.csv"),
    ]:
        _write_csv(out_dir / "splits" / fname, a_cols, [a for a in assign_rows if a["research_split"] == role])
    _write_csv(out_dir / "splits/window_assignments_v2.csv", list(win_assign_rows[0].keys()), win_assign_rows)
    _write_csv(out_dir / "splits/asset_assignment_links.csv", list(asset_link_rows[0].keys()), asset_link_rows)

    _write_csv(out_dir / "evidence/group_components.csv", list(group_comp_rows[0].keys()), group_comp_rows)
    _write_csv(out_dir / "evidence/group_edges.csv", ["node_a", "node_b", "edge_type", "confidence", "provenance"], group_edges)
    _write_csv(out_dir / "evidence/assignment_changes.csv", ["scenario_key", "scene_kind", "old_role_v1", "new_role_v2", "group_component_id", "reason"], change_rows)
    _write_csv(out_dir / "evidence/split_pair_overlap_v2.csv", list(pair_rows[0].keys()), pair_rows)
    _write_csv(out_dir / "evidence/sequence_match_review.csv", list(seq_rows[0].keys()) if seq_rows else ["case_a", "scenario_a", "classification"], seq_rows)
    _write_csv(out_dir / "evidence/validation_reporting_masks.csv", list(val_mask_rows[0].keys()), val_mask_rows)
    _write_csv(out_dir / "evidence/prior_exposure.csv", list(exposure_rows[0].keys()) if exposure_rows else ["scenario_key"], exposure_rows)

    v2_assign_sha = sha256_file_streaming(out_dir / "splits/scenario_assignments_v2.csv")

    integrity_v2 = {
        "split_version": SPLIT_VERSION,
        "seed": seed,
        "policy_sha256": policy_sha,
        "scenario_assignments_v2_sha256": v2_assign_sha,
        "inventory_gate_counts": gate_counts,
        "inventory_gate_passed": True,
        "normal_prefix_enumeration": enum_summary,
        "staged_solver_diagnostics": staged_diag,
        "mixed_staged_normal_components": len(mixed_comps),
        "internal_overlap_violations": internal_violations,
        "sn38_t1_role": sn38_t1,
        "sn38_t2_role": sn38_t2,
        "sn38_same_role_verified": sn38_same_role,
        "counts_by_role_and_kind": counts_v2,
        "extracted_windows_by_role": win_counts_v2,
        "within_train_visual_scan": vis_scan_summary,
        "official_train_val_shared_caption_ids_union": len(shared_tv_cap_union),
        "official_train_val_shared_staged_families": len(shared_tv_stfam),
        "validation_reporting_masks": mask_summary,
        "moved_scenarios_count": len(change_rows),
        "v1_dev48_retained_in_v2_dev": v1_dev48_in_v2_dev,
        "v2_dev_scenarios_supporting_2_nonoverlapping_windows": v2_dev_2win,
        "future_48_panel_feasible": v2_dev_2win >= 24,
    }
    _write_json(out_dir / "reports/split_integrity_v2.json", integrity_v2)

    # Panel compatibility report
    _write_text(out_dir / "reports/panel_compatibility.md", "\n".join([
        "# Stage 2A.2 — v1 Panel Compatibility Report", "",
        f"- All Stage 2A v1 panels (`development_48`, `pilot_20`, `diagnostic_12`, `matched_candidates`, `swap_candidates`) are **HISTORICAL / STALE** under v2.",
        f"- Old `development_48` cases still inside v2 `DEVELOPMENT`: **`{v1_dev48_in_v2_dev} / 48`**.",
        f"- v2 `DEVELOPMENT` scenarios supporting 2 distinct non-overlapping eligible windows: **`{v2_dev_2win} / 24`**.",
        f"- Future fresh 48-case panel feasible on v2 `DEVELOPMENT`: **`{v2_dev_2win >= 24}`**.",
        f"- Required v2 digest for future panel loaders: `{v2_assign_sha}` (validated via `evi_vla.data.grouped_splits_v2.validate_panel_against_v2`).",
        f"- Completed human reviews in Stage 2A `reviews/`: **`0`**.", "",
    ]))

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Run unit tests separately to populate.\n")

    _write_text(out_dir / "reports/split_remediation_report.md", "\n".join([
        "# EVI-VLA Stage 2A.2 — SynWTS Research Splits v2 Report", "",
        f"- Split version: `{SPLIT_VERSION}` | Seed: `{seed}`",
        f"- Config: `configs/split_policy_v2.json` (SHA-256 `{policy_sha}`)",
        f"- Assignments: `outputs/stage2a2_grouped_splits/run_001/splits/scenario_assignments_v2.csv` (SHA-256 `{v2_assign_sha}`)",
        f"- Internal overlap violations across all 3 train pairs: **`{internal_violations}`**",
        f"- SN38 regression check: `T1={sn38_t1}`, `T2={sn38_t2}`, same_role=**`{sn38_same_role}`**",
        f"- Moved scenarios v1 -> v2: `{len(change_rows)}`",
        f"- Stage 2A.1 `candidates_capped_at_5000`: only truncated `near_duplicate_frame_candidates.csv` export; `seq_tracker` aggregated ALL qualifying cross-split hits.", "",
        "## 1. Counts by Role and Scene Kind", "",
        f"`{counts_v2}`", "",
        "## 2. Extracted Windows by Role", "",
        f"`{win_counts_v2}`", "",
        "## 3. Normal-Prefix Enumeration (`3^7 = 2,187`)", "",
        f"`{enum_summary}`", "",
        "## 4. Staged Solver Diagnostics", "",
        f"`{staged_diag}`", "",
        "## 5. Within-Train Uncapped Visual Scan", "",
        f"`{vis_scan_summary}`", "",
        "## 6. Validation Reporting Masks (Read-Only, Official Val Unchanged)", "",
        "| Mask | Scenarios | Staged | Normal | Extracted Windows |",
        "| --- | ---: | ---: | ---: | ---: |",
        *[f"| `{m}` | {d['scenarios']} | {d['staged']} | {d['normal_trimmed']} | {d['extracted_windows']} |" for m, d in mask_summary.items()], "",
        "## 7. Pairwise Overlap Matrix", "",
        "| Split Pair | Internal | Sc | Norm Pref | Sess-Cam | Cap ID | Staged Fam | Vid SHA | Px SHA | Sync |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *[f"| `{p['split_pair']}` | {p['is_internal_train_pair']} | {p['shared_scenarios']} | {p['shared_normal_session_prefixes']} | {p['shared_session_camera_ids']} | {p['shared_caption_ids']} | {p['shared_staged_date_code_families']} | {p['shared_video_sha256']} | {p['shared_pixel_sha256']} | {p['shared_sync_groups']} |" for p in pair_rows], "",
        "## 8. Reproduction Command (PowerShell)", "",
        "```powershell",
        command_str or r".\.venv\Scripts\python.exe scripts/build_grouped_splits_v2.py --out outputs/stage2a2_grouped_splits/run_002",
        "```", "",
    ]))

    # Checksums (excluding provenance.json and checksums.sha256)
    hash_files = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name not in ("provenance.json", "checksums.sha256")
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_streaming(out_dir / r)}  {r}" for r in hash_files) + "\n")

    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2A.2",
        "split_version": SPLIT_VERSION,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "policy_sha256": policy_sha,
        "scenario_assignments_v2_sha256": v2_assign_sha,
        "input_checksums": {"stage1a": c1a[0], "stage1b": c1b[0], "stage2a": c2a[0], "stage2a1": c2a1[0]},
        "execution_duration_sec": round(elapsed, 2),
        "command": command_str,
    })
    return integrity_v2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic SynWTS research splits v2.")
    parser.add_argument("--policy", type=Path, default=Path("configs/split_policy_v2.json"))
    parser.add_argument("--raw", type=Path, default=Path("data/synwts/data"))
    parser.add_argument("--stage1a", type=Path, default=Path("outputs/stage1a/run_002"))
    parser.add_argument("--stage1b", type=Path, default=Path("outputs/stage1b/run_001"))
    parser.add_argument("--stage2a", type=Path, default=Path("outputs/stage2a/run_001"))
    parser.add_argument("--stage2a1", type=Path, default=Path("outputs/stage2a1_leakage_audit/run_001"))
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2a2_grouped_splits/run_001"))
    parser.add_argument("--skip-visual-scan", action="store_true")
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    res = build_grouped_splits_v2(
        policy_path=args.policy,
        raw_root=args.raw,
        stage1a_dir=args.stage1a,
        stage1b_dir=args.stage1b,
        stage2a_dir=args.stage2a,
        stage2a1_dir=args.stage2a1,
        out_dir=args.out,
        skip_visual_scan=args.skip_visual_scan,
        test_results_text=t_text,
        command_str=" ".join(
            "<test_results_file>" if i > 0 and sys.argv[i - 1] == "--test-results" else a
            for i, a in enumerate(sys.argv)
        ),
    )
    print(f"Stage 2A.2 v2 complete: {args.out}")
    print(f"Internal overlap violations: {res['internal_overlap_violations']}")
    print(f"SN38 T1={res['sn38_t1_role']} T2={res['sn38_t2_role']} same={res['sn38_same_role_verified']}")
    print(f"Counts: {res['counts_by_role_and_kind']}")
    print(f"Windows: {res['extracted_windows_by_role']}")
    print(f"Masks: {res['validation_reporting_masks']}")
    print(f"Assignments SHA-256: {res['scenario_assignments_v2_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
