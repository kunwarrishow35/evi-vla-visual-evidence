"""Deterministic Track A / Track B panel selection and multi-resolution extraction."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

from evi_vla.data.active_dataset import load_active_dataset
from evi_vla.data.frame_extraction import decode_selected_frames_rgb
from evi_vla.data.frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg
from evi_vla.data.frame_sampling import BASELINE_JPEG_QUALITY, select_midpoint_frames
from evi_vla.diagnostics.diagnostic_prompts import (
    BASELINE_SYSTEM_PROMPT,
    D3_PROMPTS,
    build_verification_user_prompt,
    prompt_text_sha256,
)
from evi_vla.model_inputs.temporal_windows import (
    compute_context_4s_interval,
    probe_decoded_frame_pts,
)

LOW_SIZE = (448, 252)
HIGH_SIZE = (896, 504)
NUM_FRAMES = 8

NATIVE_VQA_SYSTEM_PROMPT = (
    "You are a visual evidence analyst examining traffic camera footage. "
    "Answer the question based strictly on the supplied frames."
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    path.write_bytes(data.encode("utf-8"))


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    import io

    path.parent.mkdir(parents=True, exist_ok=True)
    cols = fieldnames or (list(rows[0].keys()) if rows else [])
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def make_opaque_ms_id(prefix: str, key: str) -> str:
    d = hashlib.sha256(f"evi_vla_ms_v1::{prefix}::{key}".encode("utf-8")).hexdigest()
    return f"{prefix}_{d[:16]}"


def select_track_a_native_vqa(
    *,
    dev_inputs: list[dict[str, Any]],
    dev_refs: dict[str, dict[str, Any]],
    lineage_by_id: dict[str, dict[str, str]],
    target: int = 48,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Deterministically select up to ``target`` DEV native VQA items.

    Balances across available templates, maximizes distinct scenarios, and
    avoids repeating the same ``opaque_case_id`` visual sequence whenever possible.
    Zero dependence on model predictions or baseline failures.
    """
    rng = random.Random(int(seed))
    by_tmpl_sc: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))

    for inp in sorted(dev_inputs, key=lambda r: r["sample_id"]):
        sid = inp["sample_id"]
        if sid not in dev_refs or sid not in lineage_by_id:
            raise ValueError(f"Missing ref/lineage for DEV native VQA {sid!r}")
        lin = lineage_by_id[sid]
        if lin["role"] != "DEVELOPMENT":
            raise ValueError(f"Non-DEVELOPMENT item leaked into Track A selection: {sid} ({lin['role']})")
        tmpl = lin["question_template"] or inp["question"]
        sc = lin["scenario_key"]
        by_tmpl_sc[tmpl][sc].append(inp)

    templates = sorted(by_tmpl_sc.keys())
    for tmpl in templates:
        for sc in by_tmpl_sc[tmpl]:
            by_tmpl_sc[tmpl][sc].sort(key=lambda r: r["sample_id"])
            rng.shuffle(by_tmpl_sc[tmpl][sc])

    per_tmpl_quota = target // len(templates) if templates else 0
    remainder = target - per_tmpl_quota * len(templates)
    selected: list[dict[str, Any]] = []
    used_sample_ids: set[str] = set()
    used_case_counts: dict[str, int] = defaultdict(int)
    used_sc_counts: dict[str, int] = defaultdict(int)

    for t_idx, tmpl in enumerate(templates):
        quota = per_tmpl_quota + (1 if t_idx < remainder else 0)
        sc_buckets = by_tmpl_sc[tmpl]
        picked_for_tmpl = 0
        # Round-robin across distinct scenarios preferring unused visual sequences (opaque_case_id)
        sc_order = sorted(sc_buckets.keys())
        rng.shuffle(sc_order)
        passes = 0
        while picked_for_tmpl < quota and passes < 10:
            passes += 1
            sc_order.sort(key=lambda s: (used_sc_counts[s], s))
            progressed = False
            for sc in sc_order:
                if picked_for_tmpl >= quota:
                    break
                cands = [c for c in sc_buckets[sc] if c["sample_id"] not in used_sample_ids]
                if not cands:
                    continue
                # Prefer least-used opaque_case_id first
                cands.sort(key=lambda c: (used_case_counts[lineage_by_id[c["sample_id"]]["opaque_case_id"]], c["sample_id"]))
                chosen = cands[0]
                sid = chosen["sample_id"]
                cid = lineage_by_id[sid]["opaque_case_id"]
                selected.append(chosen)
                used_sample_ids.add(sid)
                used_case_counts[cid] += 1
                used_sc_counts[sc] += 1
                picked_for_tmpl += 1
                progressed = True
            if not progressed:
                break

    selected.sort(key=lambda r: r["sample_id"])
    return selected


def select_fresh_track_b_windows(
    *,
    dev_scenarios: list[dict[str, str]],
    dev_extracted_windows: list[dict[str, str]],
    used_scenario_keys: set[str],
    target_overhead: int = 6,
    target_vehicle: int = 6,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Select 1 EXTRACTED window per unused DEVELOPMENT scenario with balanced views.

    Scenarios that only have one available view type are assigned first so exact
    view balance (6 overhead + 6 vehicle) is preserved deterministically.
    """
    rng = random.Random(int(seed))
    wins_by_sc_view: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for w in dev_extracted_windows:
        if w["research_split"] != "DEVELOPMENT":
            raise ValueError(f"Non-DEVELOPMENT window leaked: {w.get('window_key')}")
        if w["extraction_status"] != "EXTRACTED":
            continue
        sk = w["scenario_key"]
        if sk in used_scenario_keys:
            continue
        wins_by_sc_view[sk][w["view_type"]].append(w)

    unused = sorted([r for r in dev_scenarios if r["scenario_key"] not in used_scenario_keys], key=lambda r: r["scenario_key"])
    need_ov = target_overhead
    need_vv = target_vehicle
    chosen_view: dict[str, str] = {}

    # 1. Forced single-view scenarios first
    flex: list[dict[str, str]] = []
    for r in unused:
        sk = r["scenario_key"]
        has_ov = bool(wins_by_sc_view[sk].get("overhead_view"))
        has_vv = bool(wins_by_sc_view[sk].get("vehicle_view"))
        if has_ov and not has_vv:
            chosen_view[sk] = "overhead_view"
            need_ov -= 1
        elif has_vv and not has_ov:
            chosen_view[sk] = "vehicle_view"
            need_vv -= 1
        elif has_ov and has_vv:
            flex.append(r)

    # 2. Balance flexible scenarios separately within staged and normal_trimmed
    for kind in ("staged", "normal_trimmed"):
        group = [r for r in flex if r.get("scene_kind") == kind]
        rng.shuffle(group)
        for r in group:
            sk = r["scenario_key"]
            if need_ov >= need_vv and need_ov > 0:
                chosen_view[sk] = "overhead_view"
                need_ov -= 1
            elif need_vv > 0:
                chosen_view[sk] = "vehicle_view"
                need_vv -= 1
            elif need_ov > 0:
                chosen_view[sk] = "overhead_view"
                need_ov -= 1

    picked: list[dict[str, str]] = []
    for r in unused:
        sk = r["scenario_key"]
        vt = chosen_view.get(sk)
        if not vt:
            continue
        cands = sorted(wins_by_sc_view[sk][vt], key=lambda w: w["window_key"])
        # Pick deterministic middle candidate for diverse temporal position (prediction-independent)
        picked.append(cands[len(cands) // 2])
    return picked


def format_native_vqa_user_prompt(question: str, choices: list[dict[str, str]], *, include_frames: bool = True) -> str:
    prefix = "Watch the supplied single-camera frames in chronological order.\n" if include_frames else ""
    opts = "\n".join(f"{c['key']}. {c['text']}" for c in choices)
    return f"{prefix}{question}\n{opts}\nReturn only the letter."


def get_frozen_verification_prompts() -> dict[str, dict[str, str]]:
    """Return exact frozen V0 (Stage 2D) and P1 (Stage 3C) verification prompts with SHA-256."""
    v0_sys = BASELINE_SYSTEM_PROMPT
    v0_usr = build_verification_user_prompt("orig")
    p1_sys = D3_PROMPTS["P1"]["system"]
    p1_usr = D3_PROMPTS["P1"]["user"]
    return {
        "V0_original": {
            "prompt_version": "verification_prompt_v1",
            "system_prompt": v0_sys,
            "user_prompt": v0_usr,
            "sha256": prompt_text_sha256(v0_sys, v0_usr),
        },
        "P1_concise": {
            "prompt_version": "verification_prompt_p1_concise",
            "system_prompt": p1_sys,
            "user_prompt": p1_usr,
            "sha256": prompt_text_sha256(p1_sys, p1_usr),
        },
    }


def _verify_saved_frame(dest: Path, size: tuple[int, int]) -> dict[str, Any]:
    ver = compute_image_stats_and_verify(dest, size[0], size[1])
    if not ver["ok"]:
        raise RuntimeError(f"Frame verification failed for {dest}: {ver['error']}")
    if ver.get("has_exif_metadata") or ver.get("has_comment_metadata"):
        raise RuntimeError(f"Metadata leaked into clean JPEG {dest}")
    return ver


def prepare_model_selection_dataset(
    *,
    repo_root: Path,
    out_dir: Path,
    config_path: Path | str = "configs/model_selection_v1.json",
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
) -> dict[str, Any]:
    """Build Stage 3D Track A (48) & Track B (24) panels and extract LOW/HIGH frames."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {out_dir}")
    for sub in ("inputs", "frames/low", "frames/high", "private", "review", "release", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    cfg = json.loads((repo_root / config_path).read_text(encoding="utf-8"))
    seed = int(cfg["seed"])
    active = load_active_dataset(repo_root / "configs/active_dataset.json", repo_root=repo_root)
    raw_root = active["paths"]["raw_dataset_root"]
    s1a_dir = active["paths"]["source_index_dir"]
    s1b_dir = active["paths"]["frame_pack_dir"]
    s2b_dir = repo_root / "outputs/stage2b_model_inputs/run_001"
    s2c_dir = repo_root / "outputs/stage2c_temporal_pilot/run_001"

    videos_by_key = {r["video_key"]: r for r in _read_csv(s1a_dir / "videos.csv")}
    s1b_wins_by_case = {r["opaque_case_id"]: r for r in _read_csv(s1b_dir / "manifests/window_manifest.csv")}
    s1b_wins_by_key = {r["window_key"]: r for r in _read_csv(s1b_dir / "manifests/window_manifest.csv")}
    s1b_frames_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in _read_csv(s1b_dir / "manifests/frame_manifest.csv"):
        s1b_frames_by_case[fr["opaque_case_id"]].append(fr)
    for cid in s1b_frames_by_case:
        s1b_frames_by_case[cid].sort(key=lambda r: int(r["slot_1based"]))

    # --- TRACK A: Native VQA (target 48 DEV examples, native phase intervals preserved) ---
    dev_inputs_2b = _read_jsonl(s2b_dir / "native_vqa/development/inputs.jsonl")
    dev_refs_2b = {r["sample_id"]: r for r in _read_jsonl(s2b_dir / "private/development/references.jsonl")}
    s2b_lineage = {r["sample_id"]: r for r in _read_csv(s2b_dir / "private/lineage.csv")}
    fit_base_full = json.loads((s2b_dir / "private/fit_template_baseline.json").read_text(encoding="utf-8"))

    selected_a = select_track_a_native_vqa(
        dev_inputs=dev_inputs_2b,
        dev_refs=dev_refs_2b,
        lineage_by_id=s2b_lineage,
        target=int(cfg["targets"]["track_a_native_vqa"]),
        seed=seed,
    )

    # Plan extraction jobs keyed by video_key for single-pass FFmpeg decoding!
    # job: {case_id, slot_1based, src_idx, dst_low, dst_high, copy_low_from}
    extraction_jobs_by_vid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    track_a_inputs: list[dict[str, Any]] = []
    track_a_refs: list[dict[str, Any]] = []
    track_a_lineage: list[dict[str, Any]] = []
    correspondence_rows: list[dict[str, Any]] = []

    for inp in selected_a:
        old_sid = inp["sample_id"]
        lin = s2b_lineage[old_sid]
        ref = dev_refs_2b[old_sid]
        case_id = lin["opaque_case_id"]
        wm = s1b_wins_by_case[case_id]
        if wm["extraction_status"] != "EXTRACTED":
            raise RuntimeError(f"Track A selected non-EXTRACTED window: {case_id}")
        fr_rows = s1b_frames_by_case[case_id]
        if len(fr_rows) != NUM_FRAMES:
            raise RuntimeError(f"Expected 8 Stage 1B frames for {case_id}, got {len(fr_rows)}")

        ms_sid = make_opaque_ms_id("msa", old_sid)
        low_rels: list[str] = []
        high_rels: list[str] = []
        vkey = wm["video_key"]

        for fr in fr_rows:
            slot = int(fr["slot_1based"])
            src_idx = int(fr["source_frame_index"])
            l_rel = f"frames/low/{case_id}/frame_{slot:02d}.jpg"
            h_rel = f"frames/high/{case_id}/frame_{slot:02d}.jpg"
            low_rels.append(l_rel)
            high_rels.append(h_rel)
            extraction_jobs_by_vid[vkey].append({
                "track": "track_a_native_vqa",
                "sample_id": ms_sid,
                "case_id": case_id,
                "slot_1based": slot,
                "src_idx": src_idx,
                "pts_time_sec": float(fr["pts_time_sec"]),
                "l_rel": l_rel,
                "h_rel": h_rel,
                "copy_low_from": s1b_dir / fr["rel_frame_path"],
                "extract_low": False,
                "extract_high": True,
            })

        choices = inp["choices"]
        track_a_inputs.append({
            "sample_id": ms_sid,
            "task_type": "native_vqa",
            "system_prompt": NATIVE_VQA_SYSTEM_PROMPT,
            "user_prompt_visual": format_native_vqa_user_prompt(inp["question"], choices, include_frames=True),
            "user_prompt_text_only": format_native_vqa_user_prompt(inp["question"], choices, include_frames=False),
            "question": inp["question"],
            "choices": choices,
            "allowed_choices": [c["key"] for c in choices],
            "frames_low": low_rels,
            "frames_high": high_rels,
        })
        track_a_refs.append({
            "sample_id": ms_sid,
            "source_stage2b_sample_id": old_sid,
            "normalized_answer_key": ref["normalized_answer_key"],
            "normalized_answer_text": ref["normalized_answer_text"],
            "original_answer_key": ref["original_answer_key"],
            "scoring_format": ref["scoring_format"],
            "mapping_evidence": ref["mapping_evidence"],
            "question_template": lin["question_template"],
            "choices": choices,
        })
        track_a_lineage.append({
            "sample_id": ms_sid,
            "source_stage2b_sample_id": old_sid,
            "opaque_case_id": case_id,
            "scenario_key": lin["scenario_key"],
            "scene_kind": lin["scene_kind"],
            "view_type": lin["view_type"],
            "camera_id": lin["camera_id"],
            "video_key": vkey,
            "question_template": lin["question_template"],
            "native_start_sec": lin["native_start_sec"],
            "native_end_sec": lin["native_end_sec"],
        })

    # --- TRACK B: 24 Verification Cases (12 exploratory exposed + 12 fresh unexposed) ---
    prompts = get_frozen_verification_prompts()
    s2c_pairs = _read_csv(s2c_dir / "private/pairs.csv")
    s2c_flin_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in _read_csv(s2c_dir / "private/frame_lineage.csv"):
        if fr["variant"] == "CONTEXT_4S_8":
            s2c_flin_by_case[fr["opaque_case_id"]].append(fr)
    for cid in s2c_flin_by_case:
        s2c_flin_by_case[cid].sort(key=lambda r: int(r["slot_1based"]))

    track_b_inputs: list[dict[str, Any]] = []
    track_b_lineage: list[dict[str, Any]] = []
    used_dev_scs: set[str] = set()

    # B1: Existing 12 exploratory CONTEXT_4S_8 cases (EXACT source frames & intervals preserved!)
    s2c_ctx_inputs = {r["sample_id"]: r for r in _read_jsonl(s2c_dir / "inputs/context4s8.jsonl")}
    for pr in sorted(s2c_pairs, key=lambda r: r["sample_id_context4s8"]):
        old_ctx_sid = pr["sample_id_context4s8"]
        used_dev_scs.add(pr["scenario_key"])
        # Derive opaque_case_id from first frame path
        first_rel = s2c_ctx_inputs[old_ctx_sid]["frames"][0]
        ctx_case_id = first_rel.split("/")[1]
        fr_rows = s2c_flin_by_case[ctx_case_id]
        if len(fr_rows) != NUM_FRAMES:
            raise RuntimeError(f"Expected 8 Stage 2C frames for {ctx_case_id}, got {len(fr_rows)}")

        # Resolve video_key from Stage 1A videos.csv by (scenario_key, view_type, camera_id)
        matches = [
            vk for vk, vr in videos_by_key.items()
            if vr["scenario_key"] == pr["scenario_key"] and vr["view_type"] == pr["view_type"] and vr["camera_id"] == pr["camera_id"]
        ]
        if len(matches) != 1:
            raise RuntimeError(f"Expected 1 source video match for 2C pair {old_ctx_sid}, got {matches}")
        vkey = matches[0]
        ms_sid = make_opaque_ms_id("msb", old_ctx_sid)

        low_rels: list[str] = []
        high_rels: list[str] = []
        for fr in fr_rows:
            slot = int(fr["slot_1based"])
            src_idx = int(fr["source_frame_index"])
            l_rel = f"frames/low/{ctx_case_id}/frame_{slot:02d}.jpg"
            h_rel = f"frames/high/{ctx_case_id}/frame_{slot:02d}.jpg"
            low_rels.append(l_rel)
            high_rels.append(h_rel)
            extraction_jobs_by_vid[vkey].append({
                "track": "track_b_verification",
                "sample_id": ms_sid,
                "case_id": ctx_case_id,
                "slot_1based": slot,
                "src_idx": src_idx,
                "pts_time_sec": float(fr["pts_time_sec"]),
                "l_rel": l_rel,
                "h_rel": h_rel,
                "copy_low_from": s2c_dir / fr["rel_frame_path"],
                "extract_low": False,
                "extract_high": True,
            })

        track_b_inputs.append({
            "sample_id": ms_sid,
            "task_type": "hypothesis_verification",
            "hypothesis_id": "pedestrian_vehicle_conflict",
            "allowed_choices": ["A", "B", "C"],
            "answer_mapping": cfg["answer_mapping"],
            "prompts": {k: {"prompt_version": v["prompt_version"], "system_prompt": v["system_prompt"], "user_prompt": v["user_prompt"]} for k, v in prompts.items()},
            "frames_low": low_rels,
            "frames_high": high_rels,
        })
        track_b_lineage.append({
            "sample_id": ms_sid,
            "exposure_subset": "exploratory_exposed_12",
            "source_stage2c_sample_id": old_ctx_sid,
            "opaque_case_id": ctx_case_id,
            "scenario_key": pr["scenario_key"],
            "scene_kind": pr["scene_kind"],
            "view_type": pr["view_type"],
            "camera_id": pr["camera_id"],
            "video_key": vkey,
            "phase_start_sec": pr["phase_start_sec"],
            "phase_end_sec": pr["phase_end_sec"],
            "ctx_start_sec": pr["ctx_start_sec"],
            "ctx_end_sec": pr["ctx_end_sec"],
            "proxy_anchor_sec": pr["proxy_anchor_sec"],
            "relation_to_phase": pr["relation_to_phase"],
            "flags": pr["flags"],
        })

    # B2: Fresh 12 unexposed DEVELOPMENT scenarios (exact 6 overhead + 6 vehicle)
    dev_scenarios = _read_csv(active["paths"]["development_manifest"])
    dev_extracted_only = [
        w for w in active["windows"]
        if w["research_split"] == "DEVELOPMENT" and w["extraction_status"] == "EXTRACTED"
    ]
    fresh_wins = select_fresh_track_b_windows(
        dev_scenarios=dev_scenarios,
        dev_extracted_windows=dev_extracted_only,
        used_scenario_keys=used_dev_scs,
        target_overhead=6,
        target_vehicle=6,
        seed=seed,
    )
    if len(fresh_wins) != 12:
        raise RuntimeError(f"Expected 12 fresh DEVELOPMENT scenarios, got {len(fresh_wins)}")

    for fw in fresh_wins:
        wkey = fw["window_key"]
        wm = s1b_wins_by_key[wkey]
        vkey = wm["video_key"]
        vinfo = videos_by_key[vkey]
        mp4_path = raw_root / vinfo["rel_video_path"]
        pts_list = probe_decoded_frame_pts(mp4_path, ffprobe_bin=ffprobe_bin)
        src_start = float(wm["verified_video_start_sec"]) if wm.get("verified_video_start_sec") else float(pts_list[0])
        src_end = float(wm["verified_video_display_end_sec"]) if wm.get("verified_video_display_end_sec") else float(vinfo["estimated_display_end_ts"])
        p_start = float(wm["native_start_sec"])
        p_end = float(wm["native_end_sec"])

        ctx_info = compute_context_4s_interval(
            phase_start=p_start, phase_end=p_end, source_start=src_start, source_end=src_end
        )
        if not ctx_info["eligible"]:
            raise RuntimeError(f"Fresh window {wkey} ineligible for CONTEXT_4S_8: {ctx_info['skip_reason']}")
        sel = select_midpoint_frames(pts_list, ctx_info["ctx_start_sec"], ctx_info["ctx_end_sec"], NUM_FRAMES)
        if not sel["ok"]:
            raise RuntimeError(f"Midpoint selection failed for fresh window {wkey}: {sel['reason']}")

        fresh_case_id = make_opaque_ms_id("msf", wkey)
        ms_sid = make_opaque_ms_id("msb", wkey)
        low_rels = []
        high_rels = []
        for s_row in sel["selected"]:
            slot = int(s_row["slot_1based"])
            src_idx = int(s_row["source_frame_index"])
            l_rel = f"frames/low/{fresh_case_id}/frame_{slot:02d}.jpg"
            h_rel = f"frames/high/{fresh_case_id}/frame_{slot:02d}.jpg"
            low_rels.append(l_rel)
            high_rels.append(h_rel)
            extraction_jobs_by_vid[vkey].append({
                "track": "track_b_verification",
                "sample_id": ms_sid,
                "case_id": fresh_case_id,
                "slot_1based": slot,
                "src_idx": src_idx,
                "pts_time_sec": float(s_row["pts_time_sec"]),
                "l_rel": l_rel,
                "h_rel": h_rel,
                "copy_low_from": None,
                "extract_low": True,
                "extract_high": True,
            })

        track_b_inputs.append({
            "sample_id": ms_sid,
            "task_type": "hypothesis_verification",
            "hypothesis_id": "pedestrian_vehicle_conflict",
            "allowed_choices": ["A", "B", "C"],
            "answer_mapping": cfg["answer_mapping"],
            "prompts": {k: {"prompt_version": v["prompt_version"], "system_prompt": v["system_prompt"], "user_prompt": v["user_prompt"]} for k, v in prompts.items()},
            "frames_low": low_rels,
            "frames_high": high_rels,
        })
        track_b_lineage.append({
            "sample_id": ms_sid,
            "exposure_subset": "fresh_unexposed_12",
            "source_stage2c_sample_id": "",
            "opaque_case_id": fresh_case_id,
            "scenario_key": fw["scenario_key"],
            "scene_kind": fw["scene_kind"],
            "view_type": fw["view_type"],
            "camera_id": wm["camera_id"],
            "video_key": vkey,
            "phase_start_sec": ctx_info["phase_start_sec"],
            "phase_end_sec": ctx_info["phase_end_sec"],
            "ctx_start_sec": ctx_info["ctx_start_sec"],
            "ctx_end_sec": ctx_info["ctx_end_sec"],
            "proxy_anchor_sec": ctx_info["proxy_anchor_sec"],
            "relation_to_phase": ctx_info["relation_to_phase"],
            "flags": "|".join(ctx_info["flags"]),
        })

    # --- Execute SINGLE-PASS per-video FFmpeg extraction (original MP4 -> HIGH, & LOW for fresh 12) ---
    for vkey in sorted(extraction_jobs_by_vid.keys()):
        jobs = extraction_jobs_by_vid[vkey]
        vinfo = videos_by_key[vkey]
        mp4_path = raw_root / vinfo["rel_video_path"]
        src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
        needed_idx = sorted({j["src_idx"] for j in jobs})
        decoded = decode_selected_frames_rgb(mp4_path, needed_idx, src_w, src_h, ffmpeg_bin=ffmpeg_bin)

        for j in jobs:
            l_dst = out_dir / j["l_rel"]
            h_dst = out_dir / j["h_rel"]
            if j["extract_low"]:
                if not l_dst.is_file():
                    save_clean_rgb_jpeg(decoded[j["src_idx"]], l_dst, LOW_SIZE[0], LOW_SIZE[1], BASELINE_JPEG_QUALITY)
            else:
                if not l_dst.is_file():
                    l_dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(j["copy_low_from"], l_dst)
            if j["extract_high"] and not h_dst.is_file():
                save_clean_rgb_jpeg(decoded[j["src_idx"]], h_dst, HIGH_SIZE[0], HIGH_SIZE[1], BASELINE_JPEG_QUALITY)

            vl = _verify_saved_frame(l_dst, LOW_SIZE)
            vh = _verify_saved_frame(h_dst, HIGH_SIZE)
            correspondence_rows.append({
                "track": j["track"],
                "sample_id": j["sample_id"],
                "opaque_case_id": j["case_id"],
                "video_key": vkey,
                "slot_1based": j["slot_1based"],
                "source_frame_index": j["src_idx"],
                "pts_time_sec": round(j["pts_time_sec"], 6),
                "low_rel_path": j["l_rel"],
                "high_rel_path": j["h_rel"],
                "low_sha256": vl["file_sha256"],
                "high_sha256": vh["file_sha256"],
                "low_size": f"{vl['width']}x{vl['height']}",
                "high_size": f"{vh['width']}x{vh['height']}",
                "has_exif_or_comment": False,
            })
        decoded.clear()

    # Deduplicate correspondence rows cleanly (in case two Track A items share one opaque_case_id)
    seen_corr: set[tuple[str, str, int]] = set()
    unique_corr: list[dict[str, Any]] = []
    for cr in correspondence_rows:
        ck = (cr["sample_id"], cr["opaque_case_id"], int(cr["slot_1based"]))
        if ck not in seen_corr:
            seen_corr.add(ck)
            unique_corr.append(cr)

    # Sort Track B inputs deterministically by opaque sample_id
    track_b_inputs.sort(key=lambda r: r["sample_id"])
    track_b_lineage.sort(key=lambda r: r["sample_id"])

    # --- Build blind review roster (LOW & HIGH as independent review items with LOW-first gating) ---
    review_items: list[dict[str, Any]] = []
    for inp in track_b_inputs:
        review_items.append({
            "case_key": f"rev__{inp['sample_id']}__LOW",
            "review_id": make_opaque_ms_id("rv", f"{inp['sample_id']}::LOW"),
            "sample_id": inp["sample_id"],
            "resolution": "LOW",
            "frames": inp["frames_low"],
        })
        review_items.append({
            "case_key": f"rev__{inp['sample_id']}__HIGH",
            "review_id": make_opaque_ms_id("rv", f"{inp['sample_id']}::HIGH"),
            "sample_id": inp["sample_id"],
            "resolution": "HIGH",
            "frames": inp["frames_high"],
        })
    (out_dir / "review/review_manifest.json").write_bytes(
        (json.dumps({"items": review_items, "low_first_gating": True, "active_split_version": "v2.1"}, indent=2) + "\n").encode("utf-8")
    )

    # --- Write model-facing inputs (NO answers, NO scenario names, NO camera IDs) ---
    _write_jsonl(out_dir / "inputs/track_a_native_vqa_48.jsonl", track_a_inputs)
    _write_jsonl(out_dir / "inputs/track_b_verification_24.jsonl", track_b_inputs)
    (out_dir / "inputs/verification_prompts.json").write_bytes(
        (json.dumps(prompts, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    # --- Write private references & lineage ---
    _write_jsonl(out_dir / "private/track_a_references.jsonl", track_a_refs)
    _write_csv(out_dir / "private/track_a_lineage.csv", track_a_lineage)
    _write_csv(out_dir / "private/track_b_lineage.csv", track_b_lineage)
    _write_csv(out_dir / "private/frame_correspondence.csv", unique_corr)
    (out_dir / "private/fit_template_majority_model.json").write_bytes(
        (json.dumps({"fit_only_template_majority_model": fit_base_full["fit_only_template_majority_model"]}, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )

    # Summary counts
    low_unique_paths = {r["low_rel_path"] for r in unique_corr}
    high_unique_paths = {r["high_rel_path"] for r in unique_corr}
    a_distinct_scs = len({r["scenario_key"] for r in track_a_lineage})
    b_distinct_scs = len({r["scenario_key"] for r in track_b_lineage})
    b_views = {v: sum(1 for r in track_b_lineage if r["view_type"] == v) for v in ("overhead_view", "vehicle_view")}
    b_exposure = {e: sum(1 for r in track_b_lineage if r["exposure_subset"] == e) for e in ("exploratory_exposed_12", "fresh_unexposed_12")}

    summary = {
        "track_a_count": len(track_a_inputs),
        "track_a_distinct_scenarios": a_distinct_scs,
        "track_a_views": {"vehicle_view": sum(1 for r in track_a_lineage if r["view_type"] == "vehicle_view")},
        "track_a_distinct_cases": len({r["opaque_case_id"] for r in track_a_lineage}),
        "track_b_count": len(track_b_inputs),
        "track_b_distinct_scenarios": b_distinct_scs,
        "track_b_views": b_views,
        "track_b_exposure": b_exposure,
        "unique_low_images": len(low_unique_paths),
        "unique_high_images": len(high_unique_paths),
        "frame_correspondence_rows": len(unique_corr),
        "prompts_sha256": {k: v["sha256"] for k, v in prompts.items()},
        "human_review_status": "PENDING",
    }
    (out_dir / "private/selection_summary.json").write_bytes(
        (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8")
    )
    return summary
