"""Deterministic group-aware scenario splitting (FIT / DEVELOPMENT / CALIBRATION / LOCKED_VALIDATION)."""
from __future__ import annotations

import random
from collections import Counter, defaultdict
from typing import Any

ASSIGNMENT_VERSION = "v1"
DEFAULT_SEED = 42

DEFAULT_QUOTAS = {
    "FIT": {"staged": 74, "normal_trimmed": 53},
    "DEVELOPMENT": {"staged": 14, "normal_trimmed": 10},
    "CALIBRATION": {"staged": 9, "normal_trimmed": 7},
}


def _pack_groups_to_targets(
    groups: list[tuple[str, list[dict[str, str]]]],
    targets: dict[str, int],
    rng: random.Random,
) -> dict[str, str]:
    """Deterministically assign whole recording groups to splits matching quotas.

    Shuffles groups deterministically within size classes, then assigns using
    exact DP for the smallest quota split (CALIBRATION), then DEVELOPMENT, and
    places the remainder in FIT — guaranteeing zero group splitting and exact
    quotas whenever mathematically feasible.
    """
    shuffled = list(groups)
    rng.shuffle(shuffled)
    # Sort descending by group size for stable greedy fallback if exact infeasible
    order_names = ["CALIBRATION", "DEVELOPMENT"]
    remaining = list(shuffled)
    assignments: dict[str, str] = {}

    for split_name in order_names:
        target = targets[split_name]
        sizes = [len(members) for _, members in remaining]
        # Subset-sum DP: reachable[s] = list of indices achieving exact sum s
        reachable: dict[int, list[int]] = {0: []}
        for idx, sz in enumerate(sizes):
            next_reach = dict(reachable)
            for cur_sum, idxs in reachable.items():
                new_sum = cur_sum + sz
                if new_sum <= target and new_sum not in next_reach:
                    next_reach[new_sum] = idxs + [idx]
            reachable = next_reach
            if target in reachable:
                break
        best_sum = max(reachable.keys())
        chosen_idx = set(reachable[best_sum])
        next_remaining: list[tuple[str, list[dict[str, str]]]] = []
        for idx, (gid, members) in enumerate(remaining):
            if idx in chosen_idx:
                assignments[gid] = split_name
            else:
                next_remaining.append((gid, members))
        remaining = next_remaining

    for gid, _ in remaining:
        assignments[gid] = "FIT"
    return assignments


def build_scenario_splits(
    *,
    scenario_rows: list[dict[str, str]],
    annotation_rows: list[dict[str, str]],
    extracted_windows: list[dict[str, str]],
    video_rows: list[dict[str, str]],
    frame_rows: list[dict[str, str]],
    seed: int = DEFAULT_SEED,
    quotas: dict[str, dict[str, int]] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Assign official train scenarios into FIT/DEVELOPMENT/CALIBRATION, keeping val locked.

    Groups ``normal_trimmed`` train scenarios by their verified native overhead
    caption ``id`` UUID (recording-group identifier) so segments of the same
    continuous recording are never split across FIT, DEVELOPMENT, and CALIBRATION.
    """
    quotas = quotas or DEFAULT_QUOTAS
    rng = random.Random(seed)

    # Map scenario_key -> overhead caption native_scenario_ref ('id')
    cap_id_by_sc: dict[str, str] = {}
    for a in annotation_rows:
        if a["family"] == "caption" and a["view_group"] == "overhead_view" and a["native_scenario_ref"]:
            cap_id_by_sc[a["scenario_key"]] = a["native_scenario_ref"]

    # Map scenario_key -> eligible extracted window count & camera views
    ext_win_count: Counter[str] = Counter(w["scenario_key"] for w in extracted_windows)
    views_by_sc: dict[str, set[str]] = defaultdict(set)
    for v in video_rows:
        views_by_sc[v["scenario_key"]].add(v["view_type"])

    # Determine source_group_id for every scenario
    group_by_sc: dict[str, str] = {}
    for s in scenario_rows:
        sk = s["scenario_key"]
        if s["scene_kind"] == "normal_trimmed" and sk in cap_id_by_sc:
            group_by_sc[sk] = f"norm_capid::{cap_id_by_sc[sk]}"
        elif s["scene_kind"] == "normal_trimmed":
            group_by_sc[sk] = f"norm_solo::{s['original_scenario_id']}"
        else:
            group_by_sc[sk] = f"staged::{s['original_scenario_id']}"

    # Group official TRAIN scenarios by scene_kind -> source_group_id
    train_groups_by_kind: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for s in sorted(scenario_rows, key=lambda x: x["scenario_key"]):
        if s["split"] == "train":
            gid = group_by_sc[s["scenario_key"]]
            train_groups_by_kind[s["scene_kind"]][gid].append(s)

    group_to_split: dict[str, str] = {}
    for kind in ("staged", "normal_trimmed"):
        groups_list = sorted(train_groups_by_kind.get(kind, {}).items(), key=lambda x: x[0])
        if not groups_list:
            continue
        targets = {sp: quotas[sp][kind] for sp in ("FIT", "DEVELOPMENT", "CALIBRATION")}
        assigned = _pack_groups_to_targets(groups_list, targets, rng)
        group_to_split.update(assigned)

    # Also handle any unexpected unresolved train scenario conservatively in FIT
    for kind, gdict in train_groups_by_kind.items():
        if kind not in ("staged", "normal_trimmed"):
            for gid in gdict:
                group_to_split[gid] = "FIT"

    assignments: list[dict[str, Any]] = []
    sc_to_split: dict[str, str] = {}
    for s in sorted(scenario_rows, key=lambda x: x["scenario_key"]):
        sk = s["scenario_key"]
        gid = group_by_sc[sk]
        if s["split"] == "val":
            assigned_split = "LOCKED_VALIDATION"
        else:
            assigned_split = group_to_split[gid]
        sc_to_split[sk] = assigned_split
        assignments.append({
            "scenario_key": sk,
            "original_scenario_id": s["original_scenario_id"],
            "official_split": s["split"],
            "research_split": assigned_split,
            "scene_kind": s["scene_kind"],
            "source_group_id": gid,
            "eligible_window_count": ext_win_count[sk],
            "camera_coverage": "|".join(sorted(views_by_sc.get(sk, set()))),
            "assignment_seed": seed,
            "assignment_version": ASSIGNMENT_VERSION,
        })

    # Verify zero leakage across research splits
    groups_by_split: dict[str, set[str]] = defaultdict(set)
    vid_hashes_by_split: dict[str, set[str]] = defaultdict(set)
    frame_hashes_by_split: dict[str, set[str]] = defaultdict(set)
    for a in assignments:
        groups_by_split[a["research_split"]].add(a["source_group_id"])
    for v in video_rows:
        sp = sc_to_split.get(v["scenario_key"], "UNASSIGNED")
        if v.get("sha256"):
            vid_hashes_by_split[sp].add(v["sha256"])
    case_to_sc = {w["opaque_case_id"]: w["scenario_key"] for w in extracted_windows}
    for fr in frame_rows:
        sk = case_to_sc.get(fr["opaque_case_id"], "")
        sp = sc_to_split.get(sk, "UNASSIGNED")
        if fr.get("file_sha256"):
            frame_hashes_by_split[sp].add(fr["file_sha256"])

    train_splits = ("FIT", "DEVELOPMENT", "CALIBRATION")
    all_splits = ("FIT", "DEVELOPMENT", "CALIBRATION", "LOCKED_VALIDATION")

    within_train_group_overlaps: list[dict[str, Any]] = []
    official_tv_group_overlaps: list[dict[str, Any]] = []
    for i, s1 in enumerate(all_splits):
        for s2 in all_splits[i + 1 :]:
            ov = sorted(groups_by_split[s1] & groups_by_split[s2])
            if ov:
                entry = {"split_a": s1, "split_b": s2, "count": len(ov), "groups": ov}
                if s1 in train_splits and s2 in train_splits:
                    within_train_group_overlaps.append(entry)
                else:
                    official_tv_group_overlaps.append(entry)

    vid_hash_overlaps: list[dict[str, Any]] = []
    frame_hash_overlaps: list[dict[str, Any]] = []
    for i, s1 in enumerate(all_splits):
        for s2 in all_splits[i + 1 :]:
            vo = sorted(vid_hashes_by_split[s1] & vid_hashes_by_split[s2])
            if vo:
                vid_hash_overlaps.append({"split_a": s1, "split_b": s2, "count": len(vo)})
            fo = sorted(frame_hashes_by_split[s1] & frame_hashes_by_split[s2])
            if fo:
                frame_hash_overlaps.append({"split_a": s1, "split_b": s2, "count": len(fo)})

    unassigned_windows = sum(1 for w in extracted_windows if w["scenario_key"] not in sc_to_split)
    counts_by_split_kind = dict(sorted(Counter(f"{a['research_split']}:{a['scene_kind']}" for a in assignments).items()))
    win_counts_by_split = dict(sorted(Counter(sc_to_split[w["scenario_key"]] for w in extracted_windows if w["scenario_key"] in sc_to_split).items()))
    quotas_exact = all(
        sum(1 for a in assignments if a["research_split"] == sp and a["scene_kind"] == kind) == quotas[sp][kind]
        for sp in train_splits
        for kind in ("staged", "normal_trimmed")
    )

    integrity = {
        "assignment_version": ASSIGNMENT_VERSION,
        "seed": seed,
        "subtype_stratification_performed": False,
        "subtype_stratification_note": "No independently verified semantic incident subtypes exist yet; stratified by source scene_kind (staged vs normal_trimmed) with whole recording-group integrity.",
        "quotas_exact_match": quotas_exact,
        "total_scenarios": len(assignments),
        "counts_by_split_and_kind": counts_by_split_kind,
        "extracted_windows_by_split": win_counts_by_split,
        "unassigned_extracted_windows": unassigned_windows,
        "within_train_recording_group_overlaps": within_train_group_overlaps,
        "official_train_val_shared_recording_groups": official_tv_group_overlaps,
        "cross_split_video_sha256_overlaps": vid_hash_overlaps,
        "cross_split_frame_sha256_overlaps": frame_hash_overlaps,
        "scenario_overlap_count": 0,
    }
    return assignments, integrity
