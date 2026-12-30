"""Stage 2A.3 — Final conservative group-aware SynWTS research splits v2.1.

Reuses v2's validated parsing, UnionFind, normal-prefix enumeration, and
non-overlapping window feasibility check. Improves staged repeated-family
representativeness by targeting an 8/1/1 distribution across
FIT / DEVELOPMENT / CALIBRATION instead of 0/7/3.
"""
from __future__ import annotations

import hashlib
import itertools
from collections import defaultdict
from typing import Any

from .grouped_splits_v2 import (
    UnionFind,
    _check_two_nonoverlapping_windows,
    enumerate_normal_prefix_placements,
    parse_grouping_keys,
)

SPLIT_VERSION_V2_1 = "v2.1"

__all__ = [
    "SPLIT_VERSION_V2_1",
    "UnionFind",
    "_check_two_nonoverlapping_windows",
    "enumerate_normal_prefix_placements",
    "parse_grouping_keys",
    "solve_staged_components_v2_1",
]


def _stable_tie(seed: int, cid: str) -> str:
    return hashlib.sha256(f"{seed}::{cid}".encode("utf-8")).hexdigest()


def _pick_balanced_singletons(
    pool: list[tuple[str, list[str]]],
    need: int,
    *,
    target_mean_wins: float,
    target_mean_dur: float,
    target_ov_share: float,
    already_wins: float,
    already_dur_sum: float,
    already_dur_cnt: int,
    already_ov: int,
    already_vids: int,
    win_cnt_by_sc: dict[str, int],
    dur_sum_by_sc: dict[str, float],
    dur_cnt_by_sc: dict[str, int],
    ov_cnt_by_sc: dict[str, int],
    vid_cnt_by_sc: dict[str, int],
    seed: int,
) -> list[tuple[str, list[str]]]:
    """Deterministic greedy balanced selection matching global staged distributions."""
    if need <= 0:
        return []
    if len(pool) <= need:
        return list(pool)

    # Pre-order pool deterministically for reproducible tie-breaking
    rem = sorted(pool, key=lambda x: (_stable_tie(seed, x[0]), x[0]))
    chosen: list[tuple[str, list[str]]] = []
    cur_wins = already_wins
    cur_dur_sum = already_dur_sum
    cur_dur_cnt = already_dur_cnt
    cur_ov = already_ov
    cur_vids = already_vids
    n_existing = 0

    for _ in range(need):
        n_existing += 1
        best_idx = 0
        best_cost = float("inf")
        best_tie = ""
        for idx, (cid, mems) in enumerate(rem):
            mw = sum(win_cnt_by_sc.get(m, 0) for m in mems)
            mds = sum(dur_sum_by_sc.get(m, 0.0) for m in mems)
            mdc = sum(dur_cnt_by_sc.get(m, 0) for m in mems)
            mov = sum(ov_cnt_by_sc.get(m, 0) for m in mems)
            mv = sum(vid_cnt_by_sc.get(m, 0) for m in mems)

            nw = (cur_wins + mw) / max(1, len(chosen) + 1)
            nd = (cur_dur_sum + mds) / max(1, cur_dur_cnt + mdc)
            nov = (cur_ov + mov) / max(1, cur_vids + mv)

            c_win = abs(nw - target_mean_wins) / max(1.0, target_mean_wins)
            c_dur = abs(nd - target_mean_dur) / max(0.25, target_mean_dur)
            c_ov = abs(nov - target_ov_share) / max(0.1, target_ov_share)
            cost = c_win + c_dur + 0.5 * c_ov
            tie = _stable_tie(seed, cid)
            if cost < best_cost - 1e-12 or (abs(cost - best_cost) <= 1e-12 and tie < best_tie):
                best_cost = cost
                best_idx = idx
                best_tie = tie
        pick = rem.pop(best_idx)
        chosen.append(pick)
        mems = pick[1]
        cur_wins += sum(win_cnt_by_sc.get(m, 0) for m in mems)
        cur_dur_sum += sum(dur_sum_by_sc.get(m, 0.0) for m in mems)
        cur_dur_cnt += sum(dur_cnt_by_sc.get(m, 0) for m in mems)
        cur_ov += sum(ov_cnt_by_sc.get(m, 0) for m in mems)
        cur_vids += sum(vid_cnt_by_sc.get(m, 0) for m in mems)
    return chosen


def solve_staged_components_v2_1(
    *,
    components: list[tuple[str, list[str]]],
    targets: dict[str, int],
    repeated_family_targets: dict[str, int],
    dev_eligible_map: dict[str, bool],
    views_by_sc: dict[str, set[str]],
    phases_by_sc: dict[str, set[str]],
    ext_win_count_by_sc: dict[str, int],
    dur_sum_by_sc: dict[str, float] | None = None,
    dur_cnt_by_sc: dict[str, int] | None = None,
    ov_cnt_by_sc: dict[str, int] | None = None,
    vid_cnt_by_sc: dict[str, int] | None = None,
    prior_inspected_scs: set[str] | None = None,
    required_dev_views: set[str] | None = None,
    required_dev_phases: set[str] | None = None,
    seed: int = 42,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Deterministic constrained optimizer for v2.1 staged components.

    Priority order:
      1. Keep all components whole (never split a family).
      2. Meet exact staged scenario quotas (74/14/9) if feasible; else closest feasible.
      3. Satisfy DEVELOPMENT feasibility (all dev scenarios support 2 non-overlapping
         windows, both views, all 5 staged phases).
      4. Match repeated-family targets (default 8 FIT / 1 DEVELOPMENT / 1 CALIBRATION).
      5. Minimize prior-inspected scenarios in CALIBRATION.
      6. Balance eligible windows, mean duration, and camera-view shares against the
         global train staged distribution.
      7. Resolve remaining ties deterministically with seed 42 + SHA-256 keys.
    """
    inspected = prior_inspected_scs or set()
    req_views = required_dev_views or {"overhead_view", "vehicle_view"}
    req_phases = required_dev_phases or {"0", "1", "2", "3", "4"}
    d_sum = dur_sum_by_sc or {}
    d_cnt = dur_cnt_by_sc or {}
    ov_map = ov_cnt_by_sc or {}
    vid_map = vid_cnt_by_sc or {}

    norm_comps = sorted(((cid, sorted(mems)) for cid, mems in components), key=lambda x: x[0])
    all_scs = [m for _, mems in norm_comps for m in mems]
    n_all = max(1, len(all_scs))
    global_mean_wins = sum(ext_win_count_by_sc.get(m, 0) for m in all_scs) / n_all
    g_ds = sum(d_sum.get(m, 0.0) for m in all_scs)
    g_dc = sum(d_cnt.get(m, 0) for m in all_scs)
    global_mean_dur = (g_ds / g_dc) if g_dc else 1.0
    g_ov = sum(ov_map.get(m, 0) for m in all_scs)
    g_vid = sum(vid_map.get(m, 0) for m in all_scs)
    global_ov_share = (g_ov / g_vid) if g_vid else 0.7

    repeated = [c for c in norm_comps if len(c[1]) >= 2]
    singletons = [c for c in norm_comps if len(c[1]) == 1]

    # Check if exact repeated-family target path is structurally feasible
    t_dev_rep = int(repeated_family_targets.get("DEVELOPMENT", 0))
    t_cal_rep = int(repeated_family_targets.get("CALIBRATION", 0))
    t_fit_rep = int(repeated_family_targets.get("FIT", 0))
    exact_size2_case = (
        all(len(c[1]) == 2 for c in repeated)
        and (t_dev_rep + t_cal_rep + t_fit_rep == len(repeated))
        and (2 * t_dev_rep <= targets["DEVELOPMENT"])
        and (2 * t_cal_rep <= targets["CALIBRATION"])
        and (2 * t_fit_rep <= targets["FIT"])
        and ((targets["DEVELOPMENT"] - 2 * t_dev_rep) + (targets["CALIBRATION"] - 2 * t_cal_rep) + (targets["FIT"] - 2 * t_fit_rep) == len(singletons))
    )

    if exact_size2_case:
        # Enumerate all feasible (DEV repeated, CAL repeated) combinations — for 10 families & (1,1) this is 90 combos!
        best_score: tuple[Any, ...] | None = None
        best_assign: dict[str, str] | None = None
        best_mode = "exact_8_1_1_enumerated"

        dev_sing_elig = [c for c in singletons if dev_eligible_map.get(c[1][0], False)]
        need_dev_s = targets["DEVELOPMENT"] - 2 * t_dev_rep
        need_cal_s = targets["CALIBRATION"] - 2 * t_cal_rep

        # Deterministic check of candidate repeated-family assignments
        for dev_reps in itertools.combinations(repeated, t_dev_rep):
            dev_rep_ids = {c[0] for c in dev_reps}
            dev_rep_mems = [m for _, mems in dev_reps for m in mems]
            dev_rep_2win_bad = sum(1 for m in dev_rep_mems if not dev_eligible_map.get(m, False))
            rem_reps = [c for c in repeated if c[0] not in dev_rep_ids]

            # Choose DEV singletons once per dev_reps candidate
            dev_sing_pool = dev_sing_elig if len(dev_sing_elig) >= need_dev_s else singletons
            dev_chosen_s = _pick_balanced_singletons(
                dev_sing_pool, need_dev_s,
                target_mean_wins=global_mean_wins, target_mean_dur=global_mean_dur, target_ov_share=global_ov_share,
                already_wins=sum(ext_win_count_by_sc.get(m, 0) for m in dev_rep_mems),
                already_dur_sum=sum(d_sum.get(m, 0.0) for m in dev_rep_mems),
                already_dur_cnt=sum(d_cnt.get(m, 0) for m in dev_rep_mems),
                already_ov=sum(ov_map.get(m, 0) for m in dev_rep_mems),
                already_vids=sum(vid_map.get(m, 0) for m in dev_rep_mems),
                win_cnt_by_sc=ext_win_count_by_sc, dur_sum_by_sc=d_sum, dur_cnt_by_sc=d_cnt,
                ov_cnt_by_sc=ov_map, vid_cnt_by_sc=vid_map, seed=seed,
            )
            dev_s_ids = {c[0] for c in dev_chosen_s}
            dev_mems = dev_rep_mems + [m for _, mems in dev_chosen_s for m in mems]
            dev_views = set().union(*(views_by_sc.get(m, set()) for m in dev_mems)) if dev_mems else set()
            dev_phases = set().union(*(phases_by_sc.get(m, set()) for m in dev_mems)) if dev_mems else set()
            missing_views = len(req_views - dev_views)
            missing_phases = len(req_phases - dev_phases)
            dev_2win_bad = dev_rep_2win_bad + sum(1 for _, mems in dev_chosen_s for m in mems if not dev_eligible_map.get(m, False))

            rem_s_all = [c for c in singletons if c[0] not in dev_s_ids]
            rem_s_clean = [c for c in rem_s_all if c[1][0] not in inspected]
            cal_sing_pool = rem_s_clean if len(rem_s_clean) >= need_cal_s else rem_s_all

            for cal_reps in itertools.combinations(rem_reps, t_cal_rep):
                cal_rep_ids = {c[0] for c in cal_reps}
                cal_rep_mems = [m for _, mems in cal_reps for m in mems]
                cal_chosen_s = _pick_balanced_singletons(
                    cal_sing_pool, need_cal_s,
                    target_mean_wins=global_mean_wins, target_mean_dur=global_mean_dur, target_ov_share=global_ov_share,
                    already_wins=sum(ext_win_count_by_sc.get(m, 0) for m in cal_rep_mems),
                    already_dur_sum=sum(d_sum.get(m, 0.0) for m in cal_rep_mems),
                    already_dur_cnt=sum(d_cnt.get(m, 0) for m in cal_rep_mems),
                    already_ov=sum(ov_map.get(m, 0) for m in cal_rep_mems),
                    already_vids=sum(vid_map.get(m, 0) for m in cal_rep_mems),
                    win_cnt_by_sc=ext_win_count_by_sc, dur_sum_by_sc=d_sum, dur_cnt_by_sc=d_cnt,
                    ov_cnt_by_sc=ov_map, vid_cnt_by_sc=vid_map, seed=seed,
                )
                cal_s_ids = {c[0] for c in cal_chosen_s}
                cal_mems = cal_rep_mems + [m for _, mems in cal_chosen_s for m in mems]
                fit_mems = [
                    m for cid, mems in norm_comps
                    if cid not in dev_rep_ids and cid not in dev_s_ids and cid not in cal_rep_ids and cid not in cal_s_ids
                    for m in mems
                ]
                cal_inspected_cnt = sum(1 for m in cal_mems if m in inspected)

                # Distribution balance loss across FIT, DEVELOPMENT, CALIBRATION
                balance_loss = 0.0
                for mems in (fit_mems, dev_mems, cal_mems):
                    nm = max(1, len(mems))
                    mw = sum(ext_win_count_by_sc.get(m, 0) for m in mems) / nm
                    mds = sum(d_sum.get(m, 0.0) for m in mems)
                    mdc = sum(d_cnt.get(m, 0) for m in mems)
                    md = (mds / mdc) if mdc else global_mean_dur
                    mov = sum(ov_map.get(m, 0) for m in mems)
                    mv = sum(vid_map.get(m, 0) for m in mems)
                    ov_sh = (mov / mv) if mv else global_ov_share
                    balance_loss += (
                        abs(mw - global_mean_wins) / max(1.0, global_mean_wins)
                        + abs(md - global_mean_dur) / max(0.25, global_mean_dur)
                        + 0.5 * abs(ov_sh - global_ov_share) / max(0.1, global_ov_share)
                    )

                tie_key = (
                    "|".join(sorted(dev_rep_ids)),
                    "|".join(sorted(cal_rep_ids)),
                )
                score = (dev_2win_bad, missing_views, missing_phases, cal_inspected_cnt, round(balance_loss, 9), tie_key)
                if best_score is None or score < best_score:
                    best_score = score
                    cand_assign: dict[str, str] = {}
                    for cid, _ in norm_comps:
                        if cid in dev_rep_ids or cid in dev_s_ids:
                            cand_assign[cid] = "DEVELOPMENT"
                        elif cid in cal_rep_ids or cid in cal_s_ids:
                            cand_assign[cid] = "CALIBRATION"
                        else:
                            cand_assign[cid] = "FIT"
                    best_assign = cand_assign
        assigned = best_assign or {}
        solver_mode = best_mode
    else:
        # General fallback DP for impossible quotas or non-size-2 repeated components (never splits a component!)
        solver_mode = "general_dp_fallback_preserves_groups"
        remaining = list(norm_comps)
        assigned = {}
        for role in ("DEVELOPMENT", "CALIBRATION"):
            target = targets[role]
            if role == "DEVELOPMENT":
                pool = sorted(
                    remaining,
                    key=lambda x: (
                        0 if all(dev_eligible_map.get(m, False) for m in x[1]) else 1,
                        -len(x[1]),
                        _stable_tie(seed, x[0]),
                    ),
                )
            else:
                pool = sorted(
                    remaining,
                    key=lambda x: (
                        1 if any(m in inspected for m in x[1]) else 0,
                        -len(x[1]),
                        _stable_tie(seed, x[0]),
                    ),
                )
            reachable: dict[int, list[int]] = {0: []}
            for idx, (_, mems) in enumerate(pool):
                sz = len(mems)
                next_r = dict(reachable)
                for cur_s, cur_idxs in reachable.items():
                    ns = cur_s + sz
                    if ns <= target and ns not in next_r:
                        next_r[ns] = cur_idxs + [idx]
                reachable = next_r
                if target in reachable:
                    break
            chosen_idxs = set(reachable[max(reachable.keys())])
            next_rem = []
            for idx, (cid, mems) in enumerate(pool):
                if idx in chosen_idxs:
                    assigned[cid] = role
                else:
                    next_rem.append((cid, mems))
            remaining = next_rem
        for cid, _ in remaining:
            assigned[cid] = "FIT"

    # Diagnostics computed strictly from actual assignments
    by_role: dict[str, list[str]] = defaultdict(list)
    rep_by_role: dict[str, int] = {"FIT": 0, "DEVELOPMENT": 0, "CALIBRATION": 0}
    sing_by_role: dict[str, int] = {"FIT": 0, "DEVELOPMENT": 0, "CALIBRATION": 0}
    comp_by_role: dict[str, int] = {"FIT": 0, "DEVELOPMENT": 0, "CALIBRATION": 0}
    for cid, mems in norm_comps:
        r = assigned[cid]
        comp_by_role[r] += 1
        by_role[r].extend(mems)
        if len(mems) >= 2:
            rep_by_role[r] += 1
        else:
            sing_by_role[r] += 1

    dev_scs = by_role["DEVELOPMENT"]
    cal_scs = by_role["CALIBRATION"]
    dev_all_phases = sorted(set().union(*(phases_by_sc.get(s, set()) for s in dev_scs))) if dev_scs else []
    dev_all_views = sorted(set().union(*(views_by_sc.get(s, set()) for s in dev_scs))) if dev_scs else []
    dev_two_win_ok = sum(1 for s in dev_scs if dev_eligible_map.get(s, False))
    cal_inspected = sorted(s for s in cal_scs if s in inspected)

    diag = {
        "solver_mode": solver_mode,
        "counts_achieved": {r: len(by_role[r]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "targets": {r: targets[r] for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "deviation": {r: len(by_role[r]) - targets[r] for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "staged_components_by_role": comp_by_role,
        "repeated_staged_families_achieved": rep_by_role,
        "repeated_staged_families_targets": {r: repeated_family_targets.get(r, 0) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "repeated_staged_families_deviation": {r: rep_by_role[r] - repeated_family_targets.get(r, 0) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
        "singleton_staged_families_achieved": sing_by_role,
        "dev_scenarios_supporting_2_nonoverlapping_windows": dev_two_win_ok,
        "dev_views_available": dev_all_views,
        "dev_staged_phases_available": dev_all_phases,
        "cal_prior_inspected_scenarios": cal_inspected,
        "windows_by_role": {r: sum(ext_win_count_by_sc.get(s, 0) for s in by_role[r]) for r in ("FIT", "DEVELOPMENT", "CALIBRATION")},
    }
    return assigned, diag
