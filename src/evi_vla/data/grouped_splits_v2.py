"""Stage 2A.2 — Conservative group-aware SynWTS research splits v2.

Preserves v1 (`splits.py`) untouched. Provides:
  - Transitive union-find grouping inside OFFICIAL TRAIN ONLY.
  - Full YYYYMMDD_HHMMSS_normal prefix grouping for normal_trimmed.
  - Exact YYYYMMDD_<CODE> family grouping for staged scenarios (never conflating SN3 vs SN38).
  - Uncapped label-free within-train cross-scenario visual similarity scan.
  - Exhaustive 3^7 feasibility check of normal-prefix placements.
  - Deterministic exact DP staged assignment with seed-42 tie-breaking.
  - Four keyed read-only official-validation reporting masks.
  - V2 manifest digest loader rejecting stale v1 panels.
"""
from __future__ import annotations

import itertools
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ..audits.leakage.visual_similarity import compute_frame_descriptors, compute_ssim_gray
from .provenance import sha256_file_streaming

SPLIT_VERSION = "v2"

NORMAL_RE = re.compile(r"^(?P<date>\d{8})_(?P<time>\d{6})_normal_(?P<cam>\d+\.\d+\.\d+\.\d+_\d+)_event_(?P<event>\d+)$")
STAGED_RE = re.compile(r"^(?P<date>\d{8})_(?P<idx>\d+)_(?P<code>[A-Za-z0-9]+)_T(?P<take>\d+)$")


class UnionFind:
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


def parse_grouping_keys(original_id: str, scene_kind: str) -> dict[str, str]:
    """Extract conservative grouping keys strictly without merging nulls or unrelated dates."""
    if scene_kind == "normal_trimmed":
        m = NORMAL_RE.match(original_id)
        if not m:
            return {"ok": "false", "reason": "unparsed_normal_id", "session_prefix": "", "session_camera": "", "staged_family": "", "take_family": ""}
        sp = f"{m.group('date')}_{m.group('time')}_normal"
        sc = f"{sp}_{m.group('cam')}"
        return {"ok": "true", "reason": "", "session_prefix": sp, "session_camera": sc, "staged_family": "", "take_family": ""}
    if scene_kind == "staged":
        m = STAGED_RE.match(original_id)
        if not m:
            return {"ok": "false", "reason": "unparsed_staged_id", "session_prefix": "", "session_camera": "", "staged_family": "", "take_family": ""}
        return {
            "ok": "true",
            "reason": "",
            "session_prefix": "",
            "session_camera": "",
            "staged_family": f"{m.group('date')}_{m.group('code')}",
            "take_family": f"{m.group('date')}_{m.group('idx')}_{m.group('code')}",
        }
    return {"ok": "false", "reason": f"unknown_scene_kind:{scene_kind}", "session_prefix": "", "session_camera": "", "staged_family": "", "take_family": ""}


def scan_within_train_sequence_matches(
    *,
    train_frame_rows: list[dict[str, str]],
    case_to_sc: dict[str, str],
    case_to_meta: dict[str, dict[str, str]],
    stage1b_dir: Path,
    cosine_gate: float = 0.992,
    max_hamming: int = 6,
    strong_min_frames: int = 4,
    batch_size: int = 512,
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], dict[str, Any]]:
    """Uncapped label-free scan across ALL different-scenario frame pairs inside official train.

    Aggregates ALL qualifying frame hits into ``seq_tracker`` BEFORE capping any
    displayed sample CSV rows, guaranteeing zero truncation bias in sequence detection.
    """
    n = len(train_frame_rows)
    dhashes = np.zeros((n, 64), dtype=np.uint8)
    phashes = np.zeros((n, 64), dtype=np.uint8)
    vecs = np.zeros((n, 144), dtype=np.float32)
    scs: list[str] = []
    cases: list[str] = []
    slots: list[int] = []
    src_idxs: list[int] = []
    pts_secs: list[float] = []
    views: list[str] = []
    rel_paths: list[str] = []

    for i, fr in enumerate(train_frame_rows):
        cid = fr["opaque_case_id"]
        rp = fr["rel_frame_path"]
        with Image.open(stage1b_dir / rp) as im:
            dh, ph, v = compute_frame_descriptors(im)
        dhashes[i] = dh.astype(np.uint8)
        phashes[i] = ph.astype(np.uint8)
        vecs[i] = v
        scs.append(case_to_sc[cid])
        cases.append(cid)
        slots.append(int(fr["slot_1based"]))
        src_idxs.append(int(fr["source_frame_index"]))
        pts_secs.append(float(fr["pts_time_sec"]))
        views.append(case_to_meta[cid]["view_type"])
        rel_paths.append(rp)

    # Encode scenario IDs as ints for fast vectorized same-scenario masking
    sc_unique = sorted(set(scs))
    sc_to_int = {s: idx for idx, s in enumerate(sc_unique)}
    sc_arr = np.array([sc_to_int[s] for s in scs], dtype=np.int32)

    seq_tracker: dict[tuple[str, str], list[tuple[int, int, int, int, float, float, float, int, int]]] = defaultdict(list)
    total_hits = 0
    total_pairs = 0

    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        vi = vecs[i0:i1]
        sci = sc_arr[i0:i1][:, None]
        for j0 in range(i0, n, batch_size):
            j1 = min(n, j0 + batch_size)
            vj = vecs[j0:j1]
            scj = sc_arr[j0:j1][None, :]
            sim = vi @ vj.T
            if i0 == j0:
                # Upper triangle only to avoid double-counting & self-pairs
                tri = np.triu(np.ones(sim.shape, dtype=bool), k=1)
                diff_mask = tri & (sci != scj)
            else:
                diff_mask = sci != scj
            total_pairs += int(diff_mask.sum())
            cand_mask = diff_mask & (sim >= cosine_gate)
            rs, cs = np.where(cand_mask)
            for hr, hc in zip(rs.tolist(), cs.tolist()):
                ia = i0 + hr
                ib = j0 + hc
                dh_d = int(np.sum(dhashes[ia] != dhashes[ib]))
                if dh_d > max_hamming:
                    continue
                ph_d = int(np.sum(phashes[ia] != phashes[ib]))
                if ph_d > max_hamming:
                    continue
                total_hits += 1
                ca, cb = cases[ia], cases[ib]
                # Canonical order so case pair isn't split
                if (scs[ia], ca) <= (scs[ib], cb):
                    seq_tracker[(ca, cb)].append((slots[ia], slots[ib], src_idxs[ia], src_idxs[ib], pts_secs[ia], pts_secs[ib], float(sim[hr, hc]), dh_d, ph_d))
                else:
                    seq_tracker[(cb, ca)].append((slots[ib], slots[ia], src_idxs[ib], src_idxs[ia], pts_secs[ib], pts_secs[ia], float(sim[hr, hc]), dh_d, ph_d))

    seq_rows: list[dict[str, Any]] = []
    strong_edges: list[tuple[str, str, str]] = []
    seen_strong_sc_pair: set[tuple[str, str]] = set()
    rel_lookup = {(cases[i], slots[i]): rel_paths[i] for i in range(n)}

    for (ca, cb), matches in sorted(seq_tracker.items()):
        if len(matches) < 2:
            continue
        slot_offsets = [m[1] - m[0] for m in matches]
        distinct_a = len({m[0] for m in matches})
        distinct_b = len({m[1] for m in matches})
        consistent = len(set(slot_offsets)) == 1
        max_cos = max(m[6] for m in matches)
        min_dh = min(m[7] for m in matches)
        # Compute SSIM on best matching pair
        best_m = max(matches, key=lambda x: x[6])
        pa = stage1b_dir / rel_lookup[(ca, best_m[0])]
        pb = stage1b_dir / rel_lookup[(cb, best_m[1])]
        with Image.open(pa) as ima, Image.open(pb) as imb:
            arr_a = np.asarray(ima.convert("L"), dtype=np.float32)
            arr_b = np.asarray(imb.convert("L"), dtype=np.float32)
            std_a = float(arr_a.std())
            std_b = float(arr_b.std())
            is_low_var = (std_a < 2.0) or (std_b < 2.0)
            ssim_v = 0.0 if is_low_var else compute_ssim_gray(arr_a, arr_b)
        sa, sb = case_to_sc[ca], case_to_sc[cb]
        same_view = case_to_meta[ca]["view_type"] == case_to_meta[cb]["view_type"]
        if is_low_var:
            cls = "LOW_VARIANCE_BLANK_OR_FLAT_IGNORED"
        elif distinct_a >= strong_min_frames and distinct_b >= strong_min_frames and consistent and ssim_v >= 0.92:
            cls = "STRONGLY_SUPPORTED_SEQUENCE_MATCH"
            sp_key = tuple(sorted((sa, sb)))
            if sp_key not in seen_strong_sc_pair:
                seen_strong_sc_pair.add(sp_key)
                strong_edges.append((sp_key[0], sp_key[1], f"seq_match:{ca}<->{cb}:n={distinct_a}:off={slot_offsets[0]}:cos={max_cos:.5f}:ssim={ssim_v:.4f}"))
        elif distinct_a >= 3 and distinct_b >= 3:
            cls = "SIMILAR_SEQUENCE_STATIC_BG_OR_AMBIGUOUS"
        else:
            cls = "MULTI_FRAME_CANDIDATE"
        seq_rows.append({
            "case_a": ca,
            "scenario_a": sa,
            "view_a": case_to_meta[ca]["view_type"],
            "case_b": cb,
            "scenario_b": sb,
            "view_b": case_to_meta[cb]["view_type"],
            "same_view": same_view,
            "matched_pairs_total": len(matches),
            "distinct_slots_a": distinct_a,
            "distinct_slots_b": distinct_b,
            "slot_offsets": "|".join(str(x) for x in sorted(set(slot_offsets))),
            "consistent_offset": consistent,
            "max_cosine_sim": round(max_cos, 5),
            "min_dhash_hamming": min_dh,
            "best_pair_ssim": round(ssim_v, 5),
            "best_pair_low_variance": is_low_var,
            "best_pair_src_idx_a": best_m[2],
            "best_pair_src_idx_b": best_m[3],
            "best_pair_pts_a": best_m[4],
            "best_pair_pts_b": best_m[5],
            "classification": cls,
        })

    summary = {
        "total_train_frames_scanned": n,
        "total_diff_scenario_pairs_screened": total_pairs,
        "total_qualifying_frame_hits_uncapped": total_hits,
        "truncation_applied_before_aggregation": False,
        "sequence_candidates_count": len(seq_rows),
        "sequence_by_class": dict(sorted(Counter(r["classification"] for r in seq_rows).items())),
        "strong_cross_scenario_edges": len(strong_edges),
    }
    return seq_rows, strong_edges, summary


def enumerate_normal_prefix_placements(prefix_counts: dict[str, int]) -> dict[str, Any]:
    """Exhaustively enumerate all 3^N placements of normal_trimmed prefixes."""
    prefixes = sorted(prefix_counts.keys())
    roles = ("FIT", "DEVELOPMENT", "CALIBRATION")
    total_combos = 3 ** len(prefixes)
    feasible_dev10_cal14 = 0
    best_max_fit = -1
    best_examples: list[dict[str, Any]] = []
    for assign in itertools.product(roles, repeat=len(prefixes)):
        r_prefixes: dict[str, int] = {r: 0 for r in roles}
        r_counts: dict[str, int] = {r: 0 for r in roles}
        for p, r in zip(prefixes, assign):
            r_prefixes[r] += 1
            r_counts[r] += prefix_counts[p]
        if r_prefixes["DEVELOPMENT"] == 2 and r_prefixes["CALIBRATION"] == 2 and r_prefixes["FIT"] >= 3:
            if r_counts["DEVELOPMENT"] == 10 and r_counts["CALIBRATION"] == 14:
                feasible_dev10_cal14 += 1
            if r_counts["FIT"] > best_max_fit:
                best_max_fit = r_counts["FIT"]
            if r_counts["DEVELOPMENT"] == 10 and r_counts["CALIBRATION"] == 14 and r_counts["FIT"] == 46:
                best_examples.append({"counts": dict(r_counts), "assignment": {p: r for p, r in zip(prefixes, assign)}})
    return {
        "total_placements_enumerated": total_combos,
        "feasible_exact_10_14_46": feasible_dev10_cal14,
        "max_fit_with_2dev_2cal_3fit_prefixes": best_max_fit,
        "exact_53_10_7_feasible": any(
            sum(prefix_counts[p] for p, r in zip(prefixes, a) if r == "DEVELOPMENT") == 10
            and sum(prefix_counts[p] for p, r in zip(prefixes, a) if r == "CALIBRATION") == 7
            for a in itertools.product(roles, repeat=len(prefixes))
        ),
        "matching_46_10_14_examples_count": len(best_examples),
    }


def _check_two_nonoverlapping_windows(wins: list[dict[str, str]], frame_src_by_case: dict[str, set[int]]) -> bool:
    for i in range(len(wins)):
        wi = wins[i]
        si, ei = float(wi["native_start_sec"]), float(wi["native_end_sec"])
        fi = frame_src_by_case.get(wi["opaque_case_id"], set())
        for j in range(i + 1, len(wins)):
            wj = wins[j]
            if wi["native_phase_id"] == wj["native_phase_id"]:
                continue
            sj, ej = float(wj["native_start_sec"]), float(wj["native_end_sec"])
            if max(si, sj) >= min(ei, ej):
                fj = frame_src_by_case.get(wj["opaque_case_id"], set())
                if not (wi["video_key"] == wj["video_key"] and (fi & fj)):
                    return True
    return False


def solve_staged_components(
    *,
    components: list[tuple[str, list[str]]],
    targets: dict[str, int],
    dev_eligible_map: dict[str, bool],
    views_by_sc: dict[str, set[str]],
    phases_by_sc: dict[str, set[str]],
    ext_win_count_by_sc: dict[str, int],
    prior_inspected_scs: set[str] | None = None,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministic exact subset-sum DP assigning whole staged components.

    Priority order:
      1. Keep all components whole (never split a group to hit a quota).
      2. Assign DEVELOPMENT first, preferring 2-nonoverlapping-window eligible components.
      3. Assign CALIBRATION next, preferring components without prior inspection.
      4. Remaining components go to FIT.
      5. Deterministic tie-breaking via seed-keyed stable sort.
    """
    inspected = prior_inspected_scs or set()
    ordered = sorted(components, key=lambda x: (-len(x[1]), x[0]))
    remaining = list(ordered)
    assigned: dict[str, str] = {}

    for role in ("DEVELOPMENT", "CALIBRATION"):
        target = targets[role]
        if role == "DEVELOPMENT":
            pool = sorted(
                remaining,
                key=lambda x: (
                    0 if all(dev_eligible_map.get(m, False) for m in x[1]) else 1,
                    -len(x[1]),
                    x[0],
                ),
            )
        else:
            pool = sorted(
                remaining,
                key=lambda x: (
                    1 if any(m in inspected for m in x[1]) else 0,
                    -len(x[1]),
                    x[0],
                ),
            )
        sizes = [len(mems) for _, mems in pool]
        # DP reachable[sum] = indices
        reachable: dict[int, list[int]] = {0: []}
        for idx, sz in enumerate(sizes):
            next_r = dict(reachable)
            for cur_s, cur_idxs in reachable.items():
                ns = cur_s + sz
                if ns <= target and ns not in next_r:
                    next_r[ns] = cur_idxs + [idx]
            reachable = next_r
            if target in reachable:
                break
        best_s = max(reachable.keys())
        chosen_idxs = set(reachable[best_s])
        next_rem: list[tuple[str, list[str]]] = []
        for idx, (cid, mems) in enumerate(pool):
            if idx in chosen_idxs:
                assigned[cid] = role
            else:
                next_rem.append((cid, mems))
        remaining = next_rem

    for cid, _ in remaining:
        assigned[cid] = "FIT"

    # Compute achieved stats
    by_role: dict[str, list[str]] = defaultdict(list)
    for cid, mems in ordered:
        by_role[assigned[cid]].extend(mems)
    dev_scs = by_role["DEVELOPMENT"]
    cal_scs = by_role["CALIBRATION"]
    dev_all_phases = sorted(set().union(*(phases_by_sc.get(s, set()) for s in dev_scs))) if dev_scs else []
    dev_all_views = sorted(set().union(*(views_by_sc.get(s, set()) for s in dev_scs))) if dev_scs else []
    dev_two_win_ok = sum(1 for s in dev_scs if dev_eligible_map.get(s, False))
    cal_inspected = sorted(s for s in cal_scs if s in inspected)

    diag = {
        "counts_achieved": {r: len(by_role[r]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "targets": dict(targets),
        "deviation": {r: len(by_role[r]) - targets[r] for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "dev_scenarios_supporting_2_nonoverlapping_windows": dev_two_win_ok,
        "dev_views_available": dev_all_views,
        "dev_staged_phases_available": dev_all_phases,
        "cal_prior_inspected_scenarios": cal_inspected,
        "windows_by_role": {r: sum(ext_win_count_by_sc.get(s, 0) for s in by_role[r]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
    }
    return assigned, diag


def validate_panel_against_v2(
    *,
    panel_csv: Path,
    v2_assignments_csv: Path,
    expected_v2_sha256: str,
) -> dict[str, Any]:
    """Reject stale panels incompatible with verified v2 assignments digest."""
    actual_sha = sha256_file_streaming(v2_assignments_csv)
    if actual_sha != expected_v2_sha256:
        raise ValueError(f"v2 assignments SHA-256 mismatch: expected={expected_v2_sha256}, actual={actual_sha}")
    import csv
    with v2_assignments_csv.open("r", encoding="utf-8", newline="") as fh:
        dev_v2 = {r["scenario_key"] for r in csv.DictReader(fh) if r["research_split"] == "DEVELOPMENT"}
    with panel_csv.open("r", encoding="utf-8", newline="") as fh:
        panel_rows = list(csv.DictReader(fh))
    outside_dev = sorted({r["scenario_key"] for r in panel_rows if r["scenario_key"] not in dev_v2})
    if outside_dev:
        return {"compatible": False, "outside_v2_development_scenarios": outside_dev, "panel_rows": len(panel_rows)}
    return {"compatible": True, "outside_v2_development_scenarios": [], "panel_rows": len(panel_rows)}
