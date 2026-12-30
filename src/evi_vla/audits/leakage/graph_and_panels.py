"""Dependency graph, split-pair matrix, multi-camera, panel exposure, and shortcut stats."""
from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from typing import Any

ALL_RESEARCH_SPLITS = ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION")
RESEARCH_PAIRS = [
    ("FIT", "DEVELOPMENT"),
    ("FIT", "CALIBRATION"),
    ("DEVELOPMENT", "CALIBRATION"),
    ("FIT", "LOCKED_VALIDATION"),
    ("DEVELOPMENT", "LOCKED_VALIDATION"),
    ("CALIBRATION", "LOCKED_VALIDATION"),
]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def build_dependency_graph(
    *,
    lineage_rows: list[dict[str, Any]],
    exact_video_sha_pairs: list[tuple[str, str]],
    scenario_assignments: dict[str, dict[str, str]],
    window_counts_by_sc: dict[str, int],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build multi-level dependency edges and connected components."""
    edges: list[dict[str, Any]] = []
    # Level A: CONFIRMED (exact video hash duplicate between scenarios)
    # Level B: STRONGLY_SUPPORTED (+ shared caption_id / session_camera_prefix)
    # Level C: POSSIBLE (+ shared YYYYMMDD_HHMMSS_normal session_prefix)
    uf_conf = _UnionFind()
    uf_strong = _UnionFind()
    uf_poss = _UnionFind()

    all_scs = sorted(r["scenario_key"] for r in lineage_rows)
    for sk in all_scs:
        for uf in (uf_conf, uf_strong, uf_poss):
            uf.find(sk)

    for sa, sb in exact_video_sha_pairs:
        uf_conf.union(sa, sb)
        uf_strong.union(sa, sb)
        uf_poss.union(sa, sb)
        edges.append({
            "node_a": sa, "node_b": sb, "edge_type": "EXACT_VIDEO_SHA256_MATCH",
            "confidence": "CONFIRMED", "provenance": "streaming_sha256_videos",
            "grouping_constraint": True,
        })

    # Group by caption_id
    by_capid: dict[str, list[str]] = defaultdict(list)
    by_sess: dict[str, list[str]] = defaultdict(list)
    for r in lineage_rows:
        if r["scene_kind"] == "normal_trimmed":
            by_capid[r["caption_id"]].append(r["scenario_key"])
            by_sess[r["session_prefix"]].append(r["scenario_key"])

    for cid, grp in sorted(by_capid.items()):
        if len(grp) < 2:
            continue
        base = sorted(grp)[0]
        for other in sorted(grp)[1:]:
            uf_strong.union(base, other)
            uf_poss.union(base, other)
            edges.append({
                "node_a": base, "node_b": other, "edge_type": "SHARED_CAPTION_ID_SESSION_CAMERA",
                "confidence": "STRONGLY_SUPPORTED", "provenance": f"caption.id={cid}",
                "grouping_constraint": True,
            })

    for sess, grp in sorted(by_sess.items()):
        if len(grp) < 2:
            continue
        base = sorted(grp)[0]
        for other in sorted(grp)[1:]:
            uf_poss.union(base, other)
            # Only add possible edge if not already strongly connected
            if uf_strong.find(base) != uf_strong.find(other):
                edges.append({
                    "node_a": base, "node_b": other, "edge_type": "SHARED_NORMAL_SESSION_TIMESTAMP_PREFIX",
                    "confidence": "POSSIBLE", "provenance": f"session_prefix={sess}",
                    "grouping_constraint": False,
                })

    comp_rows: list[dict[str, Any]] = []
    graph_summary: dict[str, Any] = {}
    for level_name, uf in [
        ("CONFIRMED", uf_conf),
        ("STRONGLY_SUPPORTED", uf_strong),
        ("POSSIBLE", uf_poss),
    ]:
        comps: dict[str, list[str]] = defaultdict(list)
        for sk in all_scs:
            comps[uf.find(sk)].append(sk)
        cross_comps = 0
        affected_scs = 0
        affected_wins = 0
        for root_id, members in sorted(comps.items()):
            splits_hit = sorted({scenario_assignments[m]["research_split"] for m in members})
            is_cross = len(splits_hit) > 1
            wins = sum(window_counts_by_sc.get(m, 0) for m in members)
            if is_cross:
                cross_comps += 1
                affected_scs += len(members)
                affected_wins += wins
            comp_rows.append({
                "confidence_level": level_name,
                "component_id": f"{level_name}::{root_id}",
                "scenario_count": len(members),
                "window_count": wins,
                "research_splits": "|".join(splits_hit),
                "crosses_research_splits": is_cross,
                "sample_scenarios": "|".join(sorted(members)[:5]),
            })
        graph_summary[level_name] = {
            "total_components": len(comps),
            "components_crossing_research_splits": cross_comps,
            "scenarios_in_cross_split_components": affected_scs,
            "windows_in_cross_split_components": affected_wins,
            "max_component_size": max(len(m) for m in comps.values()) if comps else 0,
        }
    return edges, comp_rows, graph_summary


def build_split_pair_matrix(
    *,
    lineage_rows: list[dict[str, Any]],
    video_rows: list[dict[str, str]],
    frame_rows: list[dict[str, str]],
    sim_hits_by_pair: dict[str, int],
    case_to_split: dict[str, str],
    scenario_assignments: dict[str, dict[str, str]],
) -> list[dict[str, Any]]:
    """Compute complete overlap matrix for all 6 research pairs + official train vs val."""
    sc_by_rsp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sc_by_osp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in lineage_rows:
        sc_by_rsp[r["research_split"]].append(r)
        sc_by_osp[r["official_split"]].append(r)

    vid_sha_rsp: dict[str, set[str]] = defaultdict(set)
    vid_sha_osp: dict[str, set[str]] = defaultdict(set)
    for v in video_rows:
        sk = v["scenario_key"]
        rsp = scenario_assignments[sk]["research_split"]
        osp = scenario_assignments[sk]["official_split"]
        if v.get("sha256"):
            vid_sha_rsp[rsp].add(v["sha256"])
            vid_sha_osp[osp].add(v["sha256"])

    jpeg_sha_rsp: dict[str, set[str]] = defaultdict(set)
    px_sha_rsp: dict[str, set[str]] = defaultdict(set)
    jpeg_sha_osp: dict[str, set[str]] = defaultdict(set)
    px_sha_osp: dict[str, set[str]] = defaultdict(set)
    for fr in frame_rows:
        rsp = case_to_split.get(fr["opaque_case_id"], "UNKNOWN")
        osp = "val" if rsp == "LOCKED_VALIDATION" else "train"
        jpeg_sha_rsp[rsp].add(fr["file_sha256"])
        px_sha_rsp[rsp].add(fr["pixel_sha256"])
        jpeg_sha_osp[osp].add(fr["file_sha256"])
        px_sha_osp[osp].add(fr["pixel_sha256"])

    def _row(label: str, la: list[dict[str, Any]], lb: list[dict[str, Any]], vsha_a: set[str], vsha_b: set[str], jsha_a: set[str], jsha_b: set[str], psha_a: set[str], psha_b: set[str], sim_hits: int) -> dict[str, Any]:
        canon_a = {r["scenario_key"].split("/", 1)[1] for r in la}
        canon_b = {r["scenario_key"].split("/", 1)[1] for r in lb}
        leaf_a = {r["original_scenario_id"] for r in la}
        leaf_b = {r["original_scenario_id"] for r in lb}
        cap_a = {r["caption_id"] for r in la}
        cap_b = {r["caption_id"] for r in lb}
        scam_a = {r["session_camera_prefix"] for r in la if r["scene_kind"] == "normal_trimmed"}
        scam_b = {r["session_camera_prefix"] for r in lb if r["scene_kind"] == "normal_trimmed"}
        sess_a = {r["session_prefix"] for r in la if r["scene_kind"] == "normal_trimmed"}
        sess_b = {r["session_prefix"] for r in lb if r["scene_kind"] == "normal_trimmed"}
        shared_cap = cap_a & cap_b
        shared_scam = scam_a & scam_b
        shared_sess = sess_a & sess_b
        aff_a = sum(1 for r in la if r["caption_id"] in shared_cap)
        aff_b = sum(1 for r in lb if r["caption_id"] in shared_cap)
        return {
            "split_pair": label,
            "scenarios_a": len(la),
            "scenarios_b": len(lb),
            "shared_canonical_keys": len(canon_a & canon_b),
            "shared_leaf_ids": len(leaf_a & leaf_b),
            "shared_caption_ids": len(shared_cap),
            "shared_session_camera_prefixes": len(shared_scam),
            "shared_session_prefixes_possible": len(shared_sess),
            "affected_scenarios_by_caption_id_a": aff_a,
            "affected_pct_a": round(100.0 * aff_a / len(la), 2) if la else 0.0,
            "affected_scenarios_by_caption_id_b": aff_b,
            "affected_pct_b": round(100.0 * aff_b / len(lb), 2) if lb else 0.0,
            "shared_video_sha256": len(vsha_a & vsha_b),
            "shared_jpeg_sha256": len(jsha_a & jsha_b),
            "shared_pixel_sha256": len(psha_a & psha_b),
            "near_dup_frame_candidates": sim_hits,
        }

    matrix: list[dict[str, Any]] = []
    for sa, sb in RESEARCH_PAIRS:
        lbl = f"{sa}_vs_{sb}"
        matrix.append(_row(
            lbl, sc_by_rsp[sa], sc_by_rsp[sb],
            vid_sha_rsp[sa], vid_sha_rsp[sb],
            jpeg_sha_rsp[sa], jpeg_sha_rsp[sb],
            px_sha_rsp[sa], px_sha_rsp[sb],
            sim_hits_by_pair.get(lbl, 0),
        ))
    tv_sim = (
        sim_hits_by_pair.get("FIT_vs_LOCKED_VALIDATION", 0)
        + sim_hits_by_pair.get("DEVELOPMENT_vs_LOCKED_VALIDATION", 0)
        + sim_hits_by_pair.get("CALIBRATION_vs_LOCKED_VALIDATION", 0)
    )
    matrix.append(_row(
        "OFFICIAL_TRAIN_vs_VAL", sc_by_osp["train"], sc_by_osp["val"],
        vid_sha_osp["train"], vid_sha_osp["val"],
        jpeg_sha_osp["train"], jpeg_sha_osp["val"],
        px_sha_osp["train"], px_sha_osp["val"],
        tv_sim,
    ))
    return matrix


def audit_panels_contamination(
    *,
    dev48: list[dict[str, str]],
    pilot20: list[dict[str, str]],
    diag12: list[dict[str, str]],
    lineage_rows: list[dict[str, Any]],
    frame_rows: list[dict[str, str]],
    stage1b_overlay_cases: set[str],
    stage1b_contact_cases: set[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Audit panel independence vs FIT/CALIBRATION/LOCKED_VALIDATION & prior visual exposure."""
    lin_by_sc = {r["scenario_key"]: r for r in lineage_rows}
    p20_ids = {r["opaque_case_id"] for r in pilot20}
    d12_ids = {r["opaque_case_id"] for r in diag12}

    capids_by_split: dict[str, set[str]] = defaultdict(set)
    sess_by_split: dict[str, set[str]] = defaultdict(set)
    for r in lineage_rows:
        capids_by_split[r["research_split"]].add(r["caption_id"])
        if r["scene_kind"] == "normal_trimmed":
            sess_by_split[r["research_split"]].add(r["session_prefix"])

    # Check source-frame reuse across dev48 cases
    src_by_case: dict[str, set[tuple[str, str]]] = defaultdict(set)
    for fr in frame_rows:
        cid = fr["opaque_case_id"]
        src_by_case[cid].add((cid, fr["source_frame_index"]))

    rows: list[dict[str, Any]] = []
    hits_val_capid = 0
    hits_val_sess = 0
    hits_fit_capid = 0
    hits_cal_capid = 0
    for r in dev48:
        cid = r["opaque_case_id"]
        sk = r["scenario_key"]
        lin = lin_by_sc[sk]
        cap_id = lin["caption_id"]
        sess = lin["session_prefix"]
        ov_fit = cap_id in capids_by_split["FIT"]
        ov_cal = cap_id in capids_by_split["CALIBRATION"]
        ov_val = cap_id in capids_by_split["LOCKED_VALIDATION"]
        ov_val_sess = lin["scene_kind"] == "normal_trimmed" and sess in sess_by_split["LOCKED_VALIDATION"]
        if ov_val:
            hits_val_capid += 1
        if ov_val_sess:
            hits_val_sess += 1
        if ov_fit:
            hits_fit_capid += 1
        if ov_cal:
            hits_cal_capid += 1
        rows.append({
            "opaque_case_id": cid,
            "scenario_key": sk,
            "scene_kind": r["scene_kind"],
            "view_type": r["view_type"],
            "in_pilot20": cid in p20_ids,
            "in_diagnostic12": cid in d12_ids,
            "caption_id_in_fit": ov_fit,
            "caption_id_in_calibration": ov_cal,
            "caption_id_in_locked_val": ov_val,
            "session_prefix_in_locked_val": ov_val_sess,
            "in_stage1b_contact_sheet": cid in stage1b_contact_cases,
            "in_stage1b_bbox_overlay_scenario": sk in stage1b_overlay_cases,
        })

    return rows, {
        "dev48_total": len(dev48),
        "dev48_cases_sharing_caption_id_with_fit": hits_fit_capid,
        "dev48_cases_sharing_caption_id_with_cal": hits_cal_capid,
        "dev48_cases_sharing_caption_id_with_locked_val": hits_val_capid,
        "dev48_cases_sharing_session_prefix_with_locked_val": hits_val_sess,
        "dev48_in_stage1b_contact_sheets": sum(1 for x in rows if x["in_stage1b_contact_sheet"]),
        "dev48_in_stage1b_bbox_overlay_scenarios": sum(1 for x in rows if x["in_stage1b_bbox_overlay_scenario"]),
    }


def compute_shortcut_effect_sizes(
    *,
    win_manifest: list[dict[str, str]],
    frame_rows: list[dict[str, str]],
    scenario_assignments: dict[str, dict[str, str]],
    dev48_ids: set[str],
) -> dict[str, Any]:
    """Compute descriptive median/IQR and standardized mean difference (SMD) — train splits only."""
    by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in frame_rows:
        by_case[fr["opaque_case_id"]].append(fr)

    records: list[dict[str, Any]] = []
    for w in win_manifest:
        if w["extraction_status"] != "EXTRACTED":
            continue
        sp = scenario_assignments[w["scenario_key"]]["research_split"]
        if sp == "LOCKED_VALIDATION":
            continue  # Do not use official validation for shortcut tuning/stats
        cid = w["opaque_case_id"]
        frs = by_case.get(cid, [])
        brs = [float(r["mean_brightness"]) for r in frs if r.get("mean_brightness", "") != ""]
        shs = [float(r["sharpness_lap_var"]) for r in frs if r.get("sharpness_lap_var", "") != ""]
        records.append({
            "case_id": cid,
            "scenario_key": w["scenario_key"],
            "research_split": sp,
            "scene_kind": w["scene_kind"],
            "view_type": w["view_type"],
            "in_dev48": cid in dev48_ids,
            "duration_sec": float(w["original_duration_sec"]),
            "brightness": statistics.mean(brs) if brs else 0.0,
            "sharpness": statistics.mean(shs) if shs else 0.0,
        })

    def _stats_smd(group_a: list[dict[str, Any]], group_b: list[dict[str, Any]], field: str) -> dict[str, Any]:
        va = [r[field] for r in group_a]
        vb = [r[field] for r in group_b]
        if not va or not vb:
            return {}
        ma, mb = statistics.mean(va), statistics.mean(vb)
        sa = statistics.pstdev(va)
        sb = statistics.pstdev(vb)
        sp = ((sa**2 + sb**2) / 2.0) ** 0.5
        smd = (ma - mb) / sp if sp > 0 else 0.0
        qa = statistics.quantiles(va, n=4) if len(va) >= 4 else [min(va), statistics.median(va), max(va)]
        qb = statistics.quantiles(vb, n=4) if len(vb) >= 4 else [min(vb), statistics.median(vb), max(vb)]
        return {
            "a_median": round(statistics.median(va), 3),
            "a_iqr": [round(qa[0], 3), round(qa[2], 3)],
            "b_median": round(statistics.median(vb), 3),
            "b_iqr": [round(qb[0], 3), round(qb[2], 3)],
            "smd": round(smd, 3),
        }

    staged = [r for r in records if r["scene_kind"] == "staged"]
    norm = [r for r in records if r["scene_kind"] == "normal_trimmed"]
    ov = [r for r in records if r["view_type"] == "overhead_view"]
    vh = [r for r in records if r["view_type"] == "vehicle_view"]
    fit_r = [r for r in records if r["research_split"] == "FIT"]
    dev_r = [r for r in records if r["research_split"] == "DEVELOPMENT"]
    d48_r = [r for r in records if r["in_dev48"]]

    return {
        "staged_vs_normal_trimmed": {f: _stats_smd(staged, norm, f) for f in ("duration_sec", "brightness", "sharpness")},
        "overhead_vs_vehicle_view": {f: _stats_smd(ov, vh, f) for f in ("duration_sec", "brightness", "sharpness")},
        "fit_vs_development": {f: _stats_smd(fit_r, dev_r, f) for f in ("duration_sec", "brightness", "sharpness")},
        "dev48_vs_dev_pool": {f: _stats_smd(d48_r, dev_r, f) for f in ("duration_sec", "brightness", "sharpness")},
    }
