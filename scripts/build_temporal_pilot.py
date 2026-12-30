"""Prompt 10A CLI — Build paired PHASE_8 vs CONTEXT_4S_8 temporal-window pilot (DEV only)."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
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

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.data.frame_extraction import decode_selected_frames_rgb  # noqa: E402
from evi_vla.data.frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg  # noqa: E402
from evi_vla.data.frame_sampling import (  # noqa: E402
    BASELINE_HEIGHT,
    BASELINE_JPEG_QUALITY,
    BASELINE_WIDTH,
    select_midpoint_frames,
)
from evi_vla.data.provenance import sha256_file_streaming  # noqa: E402
from evi_vla.model_inputs.prompting import load_inputs_jsonl, render_prompt  # noqa: E402
from evi_vla.model_inputs.temporal_windows import (  # noqa: E402
    compute_context_4s_interval,
    evaluate_sibling_timing,
    probe_decoded_frame_pts,
    render_paired_contact_sheet,
)

FIXED_CLAIM_PROMPT = (
    "Watch this single camera in time order. Is there a visible pedestrian-vehicle conflict "
    "in this interval? Choose A for clear conflict, B for a clear view showing no conflict, "
    "or C if the interaction cannot be judged from this view. Return only the letter."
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


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage2c_tp_v1::{key}'.encode('utf-8')).hexdigest()[:16]}"


def build_temporal_pilot(
    *,
    active_config_path: Path,
    roster_jsonl: Path,
    stage2b_control_csv: Path,
    out_dir: Path,
    test_results_text: str | None = None,
    command_str: str = "",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    # Load authoritative active dataset v2.1 (verifies SHA-256 of pinned manifests!)
    active = load_active_dataset(active_config_path, repo_root=REPO_ROOT, verify_hashes=True, verify_lineage=True)
    raw_root = active["paths"]["raw_dataset_root"]
    s1a_dir = active["paths"]["source_index_dir"]
    s1b_dir = active["paths"]["frame_pack_dir"]

    # Record pre-run hashes of roster and pinned manifests
    roster_sha_before = sha256_file_streaming(roster_jsonl)
    s2b_ctrl_sha_before = sha256_file_streaming(stage2b_control_csv)

    roster_rows = load_inputs_jsonl(roster_jsonl)
    if len(roster_rows) != 12:
        raise RuntimeError(f"Expected exactly 12 roster rows in {roster_jsonl}, got {len(roster_rows)}")

    ctrl_by_sid = {r["sample_id"]: r for r in _read_csv(stage2b_control_csv)}
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in active["scenarios"]}
    win_manifest_by_case = {
        w["opaque_case_id"]: w
        for w in _read_csv(active["paths"]["window_manifest"])
        if w["extraction_status"] == "EXTRACTED"
    }
    videos_by_key = {v["video_key"]: v for v in _read_csv(s1a_dir / "videos.csv")}
    videos_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for v in videos_by_key.values():
        videos_by_sc[v["scenario_key"]].append(v)
    sync_by_sc: dict[str, list[dict[str, str]]] = defaultdict(list)
    for sr in _read_csv(s1b_dir / "manifests/synchronization_mapping.csv"):
        sync_by_sc[sr["scenario_key"]].append(sr)
    frames_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in _read_csv(active["paths"]["frame_manifest"]):
        frames_by_case[fr["opaque_case_id"]].append(fr)

    # Verify strict DEVELOPMENT roster invariants (blocking on role corruption!)
    seen_scs: set[str] = set()
    view_ctr: Counter[str] = Counter()
    kind_ctr: Counter[str] = Counter()
    for r in roster_rows:
        sid = r["sample_id"]
        if sid not in ctrl_by_sid:
            raise RuntimeError(f"Roster sample_id missing from Stage 2B control_pairs.csv: {sid}")
        sk = ctrl_by_sid[sid]["scenario_key"]
        if role_of_sc.get(sk) != "DEVELOPMENT":
            raise RuntimeError(f"BLOCKING role corruption: {sk} has role {role_of_sc.get(sk)!r}, expected 'DEVELOPMENT'")
        if sk in seen_scs:
            raise RuntimeError(f"Duplicate scenario in stance roster: {sk}")
        seen_scs.add(sk)
        cid = ctrl_by_sid[sid]["opaque_case_id"]
        if cid not in win_manifest_by_case:
            raise RuntimeError(f"Roster case {cid} ({sk}) is NOT an EXTRACTED eligible window!")
        wm = win_manifest_by_case[cid]
        view_ctr[wm["view_type"]] += 1
        kind_ctr[wm["scene_kind"]] += 1

    # Record source video hashes before extraction
    video_shas_before: dict[str, str] = {}
    phase8_jsonl: list[dict[str, Any]] = []
    ctx4s8_jsonl: list[dict[str, Any]] = []
    pair_rows: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    sibling_rows: list[dict[str, Any]] = []
    frames_dir = out_dir / "frames"
    diag_dir = out_dir / "diagnostics"

    for r in roster_rows:
        sid = r["sample_id"]
        ctrl = ctrl_by_sid[sid]
        cid_a = ctrl["opaque_case_id"]
        wm = win_manifest_by_case[cid_a]
        sk = wm["scenario_key"]
        vk = wm["video_key"]
        vinfo = videos_by_key[vk]
        video_path = raw_root / vinfo["rel_video_path"]
        video_shas_before[vk] = sha256_file_streaming(video_path) if video_path.is_file() else "MISSING"

        phase_start = float(wm["native_start_sec"])
        phase_end = float(wm["native_end_sec"])
        a_frames = sorted(frames_by_case[cid_a], key=lambda x: int(x["slot_1based"]))
        a_src_idxs = [int(f["source_frame_index"]) for f in a_frames]
        assert [int(f["slot_1based"]) for f in a_frames] == [1, 2, 3, 4, 5, 6, 7, 8]

        # Probe actual decoded PTS timestamps directly from the original DEV MP4
        if not video_path.is_file():
            pair_rows.append({
                "orig_sample_id": sid, "scenario_key": sk, "camera_id": wm["camera_id"],
                "view_type": wm["view_type"], "scene_kind": wm["scene_kind"],
                "native_phase_id": wm["native_phase_id"], "status": "SKIPPED_MISSING_VIDEO",
                "skip_reason": "missing_source_mp4",
            })
            continue

        try:
            pts_list = probe_decoded_frame_pts(video_path)
        except Exception as exc:
            pair_rows.append({
                "orig_sample_id": sid, "scenario_key": sk, "camera_id": wm["camera_id"],
                "view_type": wm["view_type"], "scene_kind": wm["scene_kind"],
                "native_phase_id": wm["native_phase_id"], "status": "SKIPPED_UNREADABLE_VIDEO",
                "skip_reason": str(exc)[:180],
            })
            continue

        src_start = float(vinfo["first_verified_frame_ts"])
        src_end = float(vinfo["estimated_display_end_ts"])
        plan = compute_context_4s_interval(
            phase_start=phase_start,
            phase_end=phase_end,
            source_start=src_start,
            source_end=src_end,
        )
        if not plan["eligible"]:
            pair_rows.append({
                "orig_sample_id": sid, "scenario_key": sk, "camera_id": wm["camera_id"],
                "view_type": wm["view_type"], "scene_kind": wm["scene_kind"],
                "native_phase_id": wm["native_phase_id"], "status": "SKIPPED_INTERVAL",
                "skip_reason": plan["skip_reason"],
            })
            continue

        sel_res = select_midpoint_frames(pts_list, plan["ctx_start_sec"], plan["ctx_end_sec"], num_frames=8)
        if not sel_res["ok"]:
            pair_rows.append({
                "orig_sample_id": sid, "scenario_key": sk, "camera_id": wm["camera_id"],
                "view_type": wm["view_type"], "scene_kind": wm["scene_kind"],
                "native_phase_id": wm["native_phase_id"], "status": "SKIPPED_SAMPLING",
                "skip_reason": sel_res["reason"],
            })
            continue

        b_selected = sel_res["selected"]
        b_src_idxs = [x["source_frame_index"] for x in b_selected]
        assert len(set(b_src_idxs)) == 8 and b_src_idxs == sorted(b_src_idxs)

        # Decode clean original pixels in ONE FFmpeg pass and save 448x252 q95 JPEGs with opaque ID
        src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
        decoded = decode_selected_frames_rgb(video_path, b_src_idxs, src_w, src_h)
        cid_b = _opaque_id("cx", f"{wm['window_key']}::{plan['ctx_start_sec']}::{plan['ctx_end_sec']}")
        b_rel_paths: list[str] = []
        b_abs_paths: list[Path] = []
        b_px_shas: list[str] = []
        for s_item in b_selected:
            slot = s_item["slot_1based"]
            sidx = s_item["source_frame_index"]
            fname = f"frame_{slot:02d}.jpg"
            dest = frames_dir / cid_b / fname
            rel_dest = f"frames/{cid_b}/{fname}"
            tf = save_clean_rgb_jpeg(decoded[sidx], dest, BASELINE_WIDTH, BASELINE_HEIGHT, BASELINE_JPEG_QUALITY)
            ver = compute_image_stats_and_verify(dest, BASELINE_WIDTH, BASELINE_HEIGHT)
            if not ver["ok"]:
                raise RuntimeError(f"Clean JPEG verification failed for {rel_dest}: {ver['error']}")
            b_rel_paths.append(rel_dest)
            b_abs_paths.append(dest)
            b_px_shas.append(ver["pixel_sha256"])
            lineage_rows.append({
                "orig_sample_id": sid,
                "variant": "CONTEXT_4S_8",
                "opaque_case_id": cid_b,
                "scenario_key": sk,
                "camera_id": wm["camera_id"],
                "view_type": wm["view_type"],
                "slot_1based": slot,
                "rel_frame_path": rel_dest,
                "source_frame_index": sidx,
                "pts_time_sec": s_item["pts_time_sec"],
                "target_time_sec": s_item["target_time_sec"],
                "sampling_error_sec": s_item["sampling_error_sec"],
                "file_sha256": ver["file_sha256"],
                "pixel_sha256": ver["pixel_sha256"],
                "has_padding": tf["has_padding"],
                "has_exif_metadata": ver["has_exif_metadata"],
                "has_comment_metadata": ver["has_comment_metadata"],
            })
        decoded.clear()

        # Also log PHASE_8 reference lineage (no copying!)
        a_abs_paths = [s1b_dir / f["rel_frame_path"] for f in a_frames]
        a_rel_refs = [f["rel_frame_path"] for f in a_frames]
        for f in a_frames:
            lineage_rows.append({
                "orig_sample_id": sid,
                "variant": "PHASE_8",
                "opaque_case_id": cid_a,
                "scenario_key": sk,
                "camera_id": wm["camera_id"],
                "view_type": wm["view_type"],
                "slot_1based": f["slot_1based"],
                "rel_frame_path": f["rel_frame_path"],
                "source_frame_index": f["source_frame_index"],
                "pts_time_sec": f["pts_time_sec"],
                "target_time_sec": f["target_time_sec"],
                "sampling_error_sec": f["sampling_error_sec"],
                "file_sha256": f["file_sha256"],
                "pixel_sha256": f["pixel_sha256"],
                "has_padding": f["has_padding"],
                "has_exif_metadata": f["has_exif_metadata"],
                "has_comment_metadata": f["has_comment_metadata"],
            })

        # Distinct opaque IDs for A and B (zero variant/pair cues in model-facing JSONL!)
        sid_a = _opaque_id("tp", f"A::{wm['window_key']}")
        sid_b = _opaque_id("tp", f"B::{wm['window_key']}::{plan['ctx_start_sec']}")
        phase8_jsonl.append({
            "sample_id": sid_a,
            "frames": a_rel_refs,
            "question": FIXED_CLAIM_PROMPT,
            "choices": None,
            "task_type": "stance_probe_unscored",
        })
        ctx4s8_jsonl.append({
            "sample_id": sid_b,
            "frames": b_rel_paths,
            "question": FIXED_CLAIM_PROMPT,
            "choices": None,
            "task_type": "stance_probe_unscored",
        })

        shared_src_frames = len(set(a_src_idxs) & set(b_src_idxs))
        exact_identical_frames = (a_src_idxs == b_src_idxs)
        sheet_dest = diag_dir / f"pair_{len(pair_rows) + 1:02d}_{sk.split('/')[-1]}_{wm['view_type']}.jpg"
        render_paired_contact_sheet(
            phase_paths=a_abs_paths,
            ctx_paths=b_abs_paths,
            dest=sheet_dest,
            header_a=f"A: PHASE_8 [{phase_start:.2f}..{phase_end:.2f}s, {plan['phase_duration_sec']:.2f}s] {wm['view_type']} {sk.split('/')[-1]}",
            header_b=f"B: CONTEXT_4S_8 [{plan['ctx_start_sec']:.2f}..{plan['ctx_end_sec']:.2f}s, {plan['ctx_duration_sec']:.2f}s] rel={plan['relation_to_phase']} flags={','.join(plan['flags']) or 'none'}",
        )

        # Sibling camera timing inspection (no sibling shifting or extra extraction!)
        sibling_rows.extend(evaluate_sibling_timing(
            scenario_key=sk,
            selected_camera_id=wm["camera_id"],
            ctx_start=plan["ctx_start_sec"],
            ctx_end=plan["ctx_end_sec"],
            scenario_videos=videos_by_sc[sk],
            sync_rows_for_scenario=sync_by_sc[sk],
        ))

        pair_rows.append({
            "orig_sample_id": sid,
            "sample_id_phase8": sid_a,
            "sample_id_context4s8": sid_b,
            "scenario_key": sk,
            "camera_id": wm["camera_id"],
            "view_type": wm["view_type"],
            "scene_kind": wm["scene_kind"],
            "native_phase_id": wm["native_phase_id"],
            "status": "READY",
            "skip_reason": "",
            "source_start_sec": src_start,
            "source_display_end_sec": src_end,
            "source_duration_sec": plan["source_duration_sec"],
            "proxy_anchor_sec": plan["proxy_anchor_sec"],
            "phase_start_sec": plan["phase_start_sec"],
            "phase_end_sec": plan["phase_end_sec"],
            "phase_duration_sec": plan["phase_duration_sec"],
            "ctx_start_sec": plan["ctx_start_sec"],
            "ctx_end_sec": plan["ctx_end_sec"],
            "ctx_duration_sec": plan["ctx_duration_sec"],
            "pre_anchor_sec": plan["pre_anchor_sec"],
            "post_anchor_sec": plan["post_anchor_sec"],
            "shift_from_desired_sec": plan["shift_from_desired_sec"],
            "overlap_with_phase_sec": plan["overlap_with_phase_sec"],
            "phase_lost_sec": plan["phase_lost_sec"],
            "phase_content_lost": plan["phase_content_lost"],
            "cropped_gt_4s": plan["cropped_gt_4s"],
            "needs_gt_2s_post_anchor": plan["needs_gt_2s_post_anchor"],
            "relation_to_phase": plan["relation_to_phase"],
            "shared_source_frame_count": shared_src_frames,
            "exact_identical_frames": exact_identical_frames,
            "distinct_pixel_frames_b": len(set(b_px_shas)),
            "flags": "|".join(plan["flags"]),
            "contact_sheet_rel": sheet_dest.relative_to(out_dir).as_posix(),
        })

    # Write model inputs & private tables
    _write_jsonl(out_dir / "inputs/phase8.jsonl", phase8_jsonl)
    _write_jsonl(out_dir / "inputs/context4s8.jsonl", ctx4s8_jsonl)
    _write_csv(out_dir / "private/pairs.csv", list(pair_rows[0].keys()), pair_rows)
    _write_csv(out_dir / "private/frame_lineage.csv", list(lineage_rows[0].keys()), lineage_rows)
    _write_csv(out_dir / "private/sibling_timing.csv", list(sibling_rows[0].keys()) if sibling_rows else ["scenario_key"], sibling_rows)

    # Input-only dry run: verify rendered prompt is BYTE-IDENTICAL for A and B (only pixels vary!)
    loaded_a = load_inputs_jsonl(out_dir / "inputs/phase8.jsonl")
    loaded_b = load_inputs_jsonl(out_dir / "inputs/context4s8.jsonl")
    assert len(loaded_a) == len(loaded_b)
    for ra, rb in zip(loaded_a, loaded_b):
        pa = render_prompt(ra)
        pb = render_prompt(rb)
        assert pa == pb, "Rendered prompt differs between PHASE_8 and CONTEXT_4S_8!"
        assert ra["sample_id"] != rb["sample_id"]

    # Post-run hash check on roster, control_pairs, and source MP4s
    assert sha256_file_streaming(roster_jsonl) == roster_sha_before
    assert sha256_file_streaming(stage2b_control_csv) == s2b_ctrl_sha_before
    video_shas_after = {vk: sha256_file_streaming(raw_root / videos_by_key[vk]["rel_video_path"]) for vk in video_shas_before}
    assert video_shas_before == video_shas_after

    # Summary statistics (distinguishing overlapping flag counts!)
    ready_rows = [p for p in pair_rows if p["status"] == "READY"]
    n_expanded_4s = sum(1 for p in ready_rows if p["relation_to_phase"] == "expanded" and abs(p["ctx_duration_sec"] - 4.0) < 1e-4)
    n_cropped = sum(1 for p in ready_rows if p["cropped_gt_4s"])
    n_identical = sum(1 for p in ready_rows if p["exact_identical_frames"])
    n_short_src = sum(1 for p in ready_rows if "SHORT_SOURCE" in p["flags"])
    n_shifted = sum(1 for p in ready_rows if "BOUNDARY_SHIFTED" in p["flags"])
    n_post_gt2 = sum(1 for p in ready_rows if p["needs_gt_2s_post_anchor"])
    n_skipped = len(pair_rows) - len(ready_rows)
    max_future_calls = len(ready_rows) + (len(ready_rows) - n_identical)

    _write_text(out_dir / "reports/temporal_pilot.md", "\n".join([
        "# Stage 2C (Prompt 10A) — Paired Temporal-Window Pilot Report", "",
        f"- Roster: `outputs/stage2b_model_inputs/run_001/diagnostics/stance_dev12_unscored.jsonl` (`12` distinct `DEVELOPMENT` scenarios; views `{dict(sorted(view_ctr.items()))}`; kinds `{dict(sorted(kind_ctr.items()))}`)",
        f"- Ready pairs: **`{len(ready_rows)} / 12`** | Skipped: **`{n_skipped}`** | New clean JPEGs extracted: **`{len(ready_rows) * 8}`** (`448×252` RGB q95, `0` EXIF/comments)",
        f"- Rendered claim identical across all `{len(ready_rows)}` A/B pairs: **`True`** (input-only dry run passed)",
        f"- Max future inference calls (skipping exact identical variants): **`{max_future_calls}`** (`{len(ready_rows)}` A + `{len(ready_rows) - n_identical}` non-identical B)", "",
        "## Overlapping Flag Summary", "",
        f"- Full 4.0s expansions (`expanded` & `ctx_dur == 4.0s`): **`{n_expanded_4s}`**",
        f"- Cropped phases (`phase_dur > 4.0s`): **`{n_cropped}`**",
        f"- Exact identical variants (`same 8 source frame indices`): **`{n_identical}`**",
        f"- Short source (`2 <= L < 4s`): **`{n_short_src}`**",
        f"- Boundary-shifted (`start` or `end` clamped): **`{n_shifted}`**",
        f"- Post-anchor > 2.0s (`offline replay only`): **`{n_post_gt2}`**", "",
        "## Case Table", "",
        "| # | Scenario | View | Kind | Phase (s) | Ctx (s) | Pre / Post (s) | Rel | Shared Fr | Flags | Status |",
        "| ---: | --- | --- | --- | ---: | ---: | --- | --- | ---: | --- | --- |",
        *[
            f"| {i} | `{p['scenario_key'].split('/')[-1]}` | `{p['view_type']}` | `{p['scene_kind']}` | {p['phase_duration_sec']:.3f} | {p['ctx_duration_sec']:.3f} | {p['pre_anchor_sec']:.2f} / {p['post_anchor_sec']:.2f} | `{p['relation_to_phase']}` | {p['shared_source_frame_count']}/8 | `{p['flags'] or 'none'}` | `{p['status']}` |"
            if p["status"] == "READY"
            else f"| {i} | `{p['scenario_key'].split('/')[-1]}` | `{p['view_type']}` | `{p['scene_kind']}` | — | — | — | — | — | `{p['skip_reason']}` | `{p['status']}` |"
            for i, p in enumerate(pair_rows, 1)
        ], "",
        "## Reproduction Command (PowerShell)", "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts/build_temporal_pilot.py --out outputs/stage2c_temporal_pilot/run_002",
        "```", "",
    ]))

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Pending test capture.\n")
    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2C_Prompt_10A",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "roster_sha256": roster_sha_before,
        "ready_pairs": len(ready_rows),
        "skipped_pairs": n_skipped,
        "new_jpegs_extracted": len(ready_rows) * 8,
        "max_future_inference_calls": max_future_calls,
        "sibling_cameras_checked": len(sibling_rows),
        "execution_duration_sec": round(elapsed, 2),
        "command": command_str,
    })

    hfiles = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_streaming(out_dir / r)}  {r}" for r in hfiles) + "\n")
    return {
        "ready_pairs": len(ready_rows),
        "skipped_pairs": n_skipped,
        "new_jpegs": len(ready_rows) * 8,
        "expanded_4s": n_expanded_4s,
        "cropped": n_cropped,
        "identical": n_identical,
        "short_src": n_short_src,
        "shifted": n_shifted,
        "post_gt2": n_post_gt2,
        "max_future_calls": max_future_calls,
        "pairs": pair_rows,
        "sibling_count": len(sibling_rows),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Prompt 10A paired temporal-window pilot.")
    parser.add_argument("--active-config", type=Path, default=Path("configs/active_dataset.json"))
    parser.add_argument("--roster", type=Path, default=Path("outputs/stage2b_model_inputs/run_001/diagnostics/stance_dev12_unscored.jsonl"))
    parser.add_argument("--controls", type=Path, default=Path("outputs/stage2b_model_inputs/run_001/private/control_pairs.csv"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    cmd = " ".join("<test_results_file>" if i > 0 and sys.argv[i - 1] == "--test-results" else a for i, a in enumerate(sys.argv))
    res = build_temporal_pilot(
        active_config_path=args.active_config,
        roster_jsonl=args.roster,
        stage2b_control_csv=args.controls,
        out_dir=args.out,
        test_results_text=t_text,
        command_str=cmd,
    )
    print(f"Stage 2C Temporal Pilot complete: {args.out}")
    print(f"Ready: {res['ready_pairs']}/12 | Skipped: {res['skipped_pairs']} | New JPEGs: {res['new_jpegs']}")
    print(f"Flags: expanded_4s={res['expanded_4s']}, cropped={res['cropped']}, identical={res['identical']}, short_src={res['short_src']}, shifted={res['shifted']}, post_gt2={res['post_gt2']}")
    print(f"Max future inference calls: {res['max_future_calls']} | Sibling records: {res['sibling_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
