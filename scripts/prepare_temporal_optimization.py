"""Stage 3E primary preparation CLI: T1–T5 frames, diagnostics, viewer, and Colab release."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.data.frame_extraction import decode_selected_frames_rgb  # noqa: E402
from evi_vla.data.frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg  # noqa: E402
from evi_vla.data.frame_sampling import BASELINE_JPEG_QUALITY  # noqa: E402
from evi_vla.diagnostics.diagnostic_prompts import (  # noqa: E402
    BASELINE_SYSTEM_PROMPT,
    D3_PROMPTS,
    build_verification_user_prompt,
    prompt_text_sha256,
)
from evi_vla.model_inputs.temporal_windows import probe_decoded_frame_pts  # noqa: E402
from evi_vla.temporal_optimization.diagnostics import (  # noqa: E402
    analyze_annotation_compatibility,
    compute_actor_size_diagnostics,
    compute_sequence_visual_diagnostics,
)
from evi_vla.temporal_optimization.intervals import (  # noqa: E402
    compute_temporal_metadata,
    compute_trigger_context_6s_interval,
    parse_fps_rational,
    select_uniform_frames,
)
from evi_vla.temporal_optimization.packaging import build_temporal_release_archives  # noqa: E402
from evi_vla.temporal_optimization.viewer import build_comparison_viewer  # noqa: E402

LOW_SIZE = (448, 252)
HIGH_SIZE = (896, 504)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage3e_v1::{prefix}::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_bytes(b"")
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    path.write_bytes(buf.getvalue().encode("utf-8"))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8"))


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def _allocate_out_dir(requested: Path) -> Path:
    if not requested.exists():
        return requested
    parent = requested.parent
    for idx in range(2, 100):
        cand = parent / f"run_{idx:03d}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"Could not allocate unused run directory under {parent}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Stage 3E T1–T5 spatiotemporal optimization assets.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/stage3e_temporal_optimization/run_001")
    ap.add_argument("--config", type=Path, default=Path("configs/temporal_optimization_v1.json"))
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    args = ap.parse_args()

    out_req = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_dir = _allocate_out_dir(out_req)
    for sub in ("frames/T1", "frames/T2", "frames/T3", "frames/T4", "frames/T5", "inputs", "private", "diagnostics", "viewer", "release", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT)
    raw_root = active["paths"]["raw_dataset_root"]
    s1a_dir = active["paths"]["source_index_dir"]
    s3d_dir = REPO_ROOT / cfg["source_stage3d_run"]

    # Load exact Stage 3D Track B 24-case roster & frame correspondence
    tb_lineage = sorted(_read_csv(s3d_dir / "private/track_b_lineage.csv"), key=lambda r: r["sample_id"])
    tb_corr = _read_csv(s3d_dir / "private/frame_correspondence.csv")
    videos_by_key = {r["video_key"]: r for r in _read_csv(s1a_dir / "videos.csv")}
    dev_sc_set = {r["scenario_key"] for r in active["scenarios"] if r["research_split"] == "DEVELOPMENT"}

    if len(tb_lineage) != 24:
        raise RuntimeError(f"Expected 24 Track B cases, got {len(tb_lineage)}")
    for r in tb_lineage:
        if r["scenario_key"] not in dev_sc_set:
            raise RuntimeError(f"Non-DEVELOPMENT scenario in Track B roster: {r['scenario_key']}")

    corr_by_sid: dict[str, list[dict[str, str]]] = defaultdict(list)
    for cr in tb_corr:
        if cr["track"] == "track_b_verification":
            corr_by_sid[cr["sample_id"]].append(cr)
    for sid in corr_by_sid:
        corr_by_sid[sid].sort(key=lambda x: int(x["slot_1based"]))

    # Exact frozen prompts (read from verified source code — zero paraphrasing!)
    p1_sys = D3_PROMPTS["P1"]["system"]
    p1_usr = D3_PROMPTS["P1"]["user"]
    v0_sys = BASELINE_SYSTEM_PROMPT
    v0_usr = build_verification_user_prompt("orig")
    prompts_doc = {
        "primary_prompt": {
            "id": "P1_concise",
            "system_prompt": p1_sys,
            "user_prompt": p1_usr,
            "sha256": prompt_text_sha256(p1_sys, p1_usr),
        },
        "reference_prompt": {
            "id": "V0_original",
            "system_prompt": v0_sys,
            "user_prompt": v0_usr,
            "sha256": prompt_text_sha256(v0_sys, v0_usr),
        },
    }
    _write_json(out_dir / "inputs/prompts.json", prompts_doc)

    # Storage & data structures
    public_by_cfg: dict[str, list[dict[str, Any]]] = {c: [] for c in ("T1", "T2", "T3", "T4", "T5")}
    lineage_rows: list[dict[str, Any]] = []
    frame_lin_rows: list[dict[str, Any]] = []
    diag_rows: list[dict[str, Any]] = []
    viewer_cases: list[dict[str, Any]] = []
    t1_t5_corr_for_actors: list[dict[str, Any]] = []

    src_durations: list[float] = []
    t1_in_t2_exact = 0
    t4_boundary_limited = 0

    for idx_case, row in enumerate(tb_lineage):
        sid = row["sample_id"]
        vkey = row["video_key"]
        vinfo = videos_by_key[vkey]
        mp4_path = raw_root / vinfo["rel_video_path"]
        src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
        src_fps = parse_fps_rational(vinfo.get("avg_frame_rate") or vinfo.get("r_frame_rate"))
        pts_list = probe_decoded_frame_pts(mp4_path, ffprobe_bin=args.ffprobe)

        src_start = float(vinfo["first_verified_frame_ts"]) if vinfo.get("first_verified_frame_ts") else float(pts_list[0])
        src_end = float(vinfo["estimated_display_end_ts"]) if vinfo.get("estimated_display_end_ts") else (float(pts_list[-1]) + (1.0 / (src_fps or 30.0)))
        src_durations.append(src_end - src_start)

        # Stage 3D verified T1/T5 rows
        t1_rows = corr_by_sid[sid]
        if len(t1_rows) != 8:
            raise RuntimeError(f"Expected 8 T1/T5 correspondence rows for {sid}, got {len(t1_rows)}")
        t1_indices = [int(r["source_frame_index"]) for r in t1_rows]
        t1_pts = [float(r["pts_time_sec"]) for r in t1_rows]
        t1_start, t1_end = float(row["ctx_start_sec"]), float(row["ctx_end_sec"])
        anchor = float(row["proxy_anchor_sec"])

        # Compute intervals for T2, T3, T4
        t2_sel = select_uniform_frames(pts_list, t1_start, t1_end, 16)
        if not t2_sel["ok"]:
            raise RuntimeError(f"T2 selection failed for {sid}: {t2_sel['reason']}")
        t2_indices = [int(s["source_frame_index"]) for s in t2_sel["selected"]]
        t2_pts = [float(s["pts_time_sec"]) for s in t2_sel["selected"]]
        if set(t1_indices).issubset(set(t2_indices)):
            t1_in_t2_exact += 1

        t3_sel = select_uniform_frames(pts_list, src_start, src_end, 16)
        if not t3_sel["ok"]:
            raise RuntimeError(f"T3 selection failed for {sid}: {t3_sel['reason']}")
        t3_indices = [int(s["source_frame_index"]) for s in t3_sel["selected"]]
        t3_pts = [float(s["pts_time_sec"]) for s in t3_sel["selected"]]

        t4_int = compute_trigger_context_6s_interval(
            anchor_sec=anchor, source_start=src_start, source_end=src_end, pre_sec=4.0, post_sec=2.0
        )
        if t4_int["boundary_limited"]:
            t4_boundary_limited += 1
        t4_sel = select_uniform_frames(pts_list, t4_int["win_start_sec"], t4_int["win_end_sec"], 16)
        if not t4_sel["ok"]:
            raise RuntimeError(f"T4 selection failed for {sid}: {t4_sel['reason']}")
        t4_indices = [int(s["source_frame_index"]) for s in t4_sel["selected"]]
        t4_pts = [float(s["pts_time_sec"]) for s in t4_sel["selected"]]

        # ONE single-pass software FFmpeg decode per MP4 covering union of T2, T3, T4 frame indices!
        need_decode = sorted(set(t2_indices) | set(t3_indices) | set(t4_indices))
        decoded = decode_selected_frames_rgb(mp4_path, need_decode, src_w, src_h, ffmpeg_bin=args.ffmpeg)

        case_oid = _opaque_id("ec", sid)
        viewer_variants: dict[str, Any] = {}

        plan_specs = [
            ("T1", t1_indices, t1_pts, t1_start, t1_end, LOW_SIZE, "copy_low", [], False),
            ("T2", t2_indices, t2_pts, t1_start, t1_end, LOW_SIZE, "extract", ["T1_EXACT_SUBSET"] if set(t1_indices).issubset(set(t2_indices)) else [], False),
            ("T3", t3_indices, t3_pts, src_start, src_end, LOW_SIZE, "extract", ["RETROSPECTIVE_OFFLINE_ONLY"], True),
            ("T4", t4_indices, t4_pts, t4_int["win_start_sec"], t4_int["win_end_sec"], LOW_SIZE, "extract", ["OFFLINE_PROXY_ANCHOR"] + t4_int["flags"], False),
            ("T5", t1_indices, t1_pts, t1_start, t1_end, HIGH_SIZE, "copy_high", ["HIGH_RES_OF_T1"], False),
        ]

        for cid, indices, pts_vals, w_start, w_end, size, mode, extra_flags, retro_only in plan_specs:
            f_rels: list[str] = []
            f_paths: list[Path] = []
            for slot_1, (sidx, pts_t) in enumerate(zip(indices, pts_vals), 1):
                rel = f"frames/{cid}/{case_oid}/frame_{slot_1:02d}.jpg"
                dst = out_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if mode == "copy_low":
                    shutil.copy2(s3d_dir / t1_rows[slot_1 - 1]["low_rel_path"], dst)
                elif mode == "copy_high":
                    shutil.copy2(s3d_dir / t1_rows[slot_1 - 1]["high_rel_path"], dst)
                else:
                    save_clean_rgb_jpeg(decoded[sidx], dst, size[0], size[1], BASELINE_JPEG_QUALITY)

                ver = compute_image_stats_and_verify(dst, size[0], size[1])
                if not ver["ok"] or ver.get("has_exif_metadata") or ver.get("has_comment_metadata"):
                    raise RuntimeError(f"Frame integrity failed for {rel}: {ver}")
                f_rels.append(rel)
                f_paths.append(dst)
                frame_lin_rows.append({
                    "config_id": cid,
                    "sample_id": sid,
                    "case_opaque_id": case_oid,
                    "slot_1based": slot_1,
                    "source_frame_index": sidx,
                    "pts_time_sec": round(pts_t, 6),
                    "rel_frame_path": rel,
                    "file_sha256": ver["file_sha256"],
                    "width": ver["width"],
                    "height": ver["height"],
                    "has_exif_or_comment": False,
                })
                if cid == "T1":
                    t1_t5_corr_for_actors.append({
                        "video_key": vkey,
                        "view_type": row["view_type"],
                        "source_frame_index": sidx,
                    })

            tmeta = compute_temporal_metadata(
                selected_indices=indices,
                selected_pts=pts_vals,
                window_start=w_start,
                window_end=w_end,
                source_start=src_start,
                source_end=src_end,
                source_fps=src_fps,
            )
            vdiag = compute_sequence_visual_diagnostics(f_paths)
            if not vdiag.get("ok"):
                raise RuntimeError(f"Visual diagnostics failed for {cid}/{sid}: {vdiag}")

            input_id = _opaque_id("ti", f"{cid}::{sid}")
            is_smoke = (idx_case == 0) and cid in ("T1", "T2", "T5")
            public_by_cfg[cid].append({
                "input_id": input_id,
                "case_opaque_id": case_oid,
                "config_id": cid,
                "num_frames": len(indices),
                "resolution": [size[0], size[1]],
                "frames": f_rels,
                "temporal_metadata": tmeta,
                "hypothesis_id": "pedestrian_vehicle_conflict",
                "prompt_version": "P1_concise",
                "system_prompt": p1_sys,
                "user_prompt": p1_usr,
                "allowed_choices": ["A", "B", "C"],
                "answer_mapping": {"A": "supports", "B": "contradicts", "C": "not_visible"},
                "is_smoke": is_smoke,
            })
            lineage_rows.append({
                "input_id": input_id,
                "config_id": cid,
                "sample_id": sid,
                "case_opaque_id": case_oid,
                "scenario_key": row["scenario_key"],
                "view_type": row["view_type"],
                "exposure_subset": row["exposure_subset"],
                "scene_kind": row["scene_kind"],
                "video_key": vkey,
                "anchor_sec": round(anchor, 6),
                "retrospective_offline_only": retro_only,
                "boundary_limited": bool(cid == "T4" and t4_int["boundary_limited"]),
                "flags": "|".join(extra_flags),
                **tmeta,
            })
            diag_rows.append({
                "config_id": cid,
                "sample_id": sid,
                "view_type": row["view_type"],
                "exposure_subset": row["exposure_subset"],
                "boundary_limited": bool(cid == "T4" and t4_int["boundary_limited"]),
                "window_duration_sec": tmeta["window_duration_sec"],
                "effective_sampling_fps": tmeta["effective_sampling_fps"],
                "window_video_coverage_ratio": tmeta["window_video_coverage_ratio"],
                "is_nonuniform": tmeta["is_nonuniform"],
                **{k: vdiag[k] for k in (
                    "unique_pixel_frames", "exact_pixel_dup_rate", "near_dup_pair_rate",
                    "mean_brightness", "mean_contrast_std", "raw_sharpness_lap_var",
                    "common_scale_sharpness_lap_var", "mean_frame_diff_l1",
                    "raw_flow_mean_px", "residual_flow_mean_px", "global_shift_mean_px",
                    "unreliable_camera_comp_pairs",
                )},
            })
            viewer_variants[cid] = {
                "num_frames": len(indices),
                "resolution": f"{size[0]}x{size[1]}",
                "window_start_sec": tmeta["sampling_start_sec"],
                "window_end_sec": tmeta["sampling_end_sec"],
                "window_duration_sec": tmeta["window_duration_sec"],
                "pts_sec": [round(x, 6) for x in pts_vals],
                "frames": [f"../{r}" for r in f_rels],
            }

        decoded.clear()
        viewer_cases.append({"display_id": case_oid, "variants": viewer_variants})

    # Write public JSONL manifests & deterministic inference plan (120 logical calls)
    for cid in ("T1", "T2", "T3", "T4", "T5"):
        _write_jsonl(out_dir / f"inputs/{cid.lower()}.jsonl", public_by_cfg[cid])

    inf_plan = {
        "model_id": cfg["primary_model_plan"]["model_id"],
        "model_revision": cfg["primary_model_plan"]["model_revision"],
        "prompt_id": "P1_concise",
        "prompt_sha256": prompts_doc["primary_prompt"]["sha256"],
        "counts_by_config": {c: len(public_by_cfg[c]) for c in ("T1", "T2", "T3", "T4", "T5")},
        "total_logical_calls": sum(len(public_by_cfg[c]) for c in ("T1", "T2", "T3", "T4", "T5")),
        "smoke_input_ids": [r["input_id"] for c in ("T1", "T2", "T5") for r in public_by_cfg[c] if r["is_smoke"]],
        "required_metrics_to_log": [
            "predicted_stance", "raw_choice_logits", "normalized_choice_scores",
            "prob_margin", "entropy", "unconstrained_top_token_id",
            "prompt_token_count", "visual_token_count", "video_grid_thw",
            "second_per_grid_ts", "preprocessing_sec", "forward_sec",
            "total_call_sec", "peak_allocated_mib", "peak_reserved_mib",
            "failure_status", "run_fingerprint",
        ],
    }
    _write_json(out_dir / "inputs/inference_plan.json", inf_plan)

    # Write private lineage & diagnostics
    _write_csv(out_dir / "private/lineage_t1_t5.csv", lineage_rows)
    _write_csv(out_dir / "private/frame_lineage.csv", frame_lin_rows)
    _write_csv(out_dir / "diagnostics/sequence_diagnostics.csv", diag_rows)

    actor_stats = compute_actor_size_diagnostics(
        raw_root=raw_root,
        bbox_mappings_csv=s1a_dir / "bbox_mappings.csv",
        correspondence_rows=t1_t5_corr_for_actors,
    )
    _write_json(out_dir / "diagnostics/actor_size_stats.json", actor_stats)

    ann_compat = analyze_annotation_compatibility(
        annotations_csv=s1a_dir / "annotations.csv",
        track_b_scenarios={r["scenario_key"] for r in tb_lineage},
    )
    _write_json(out_dir / "diagnostics/annotation_compatibility.json", ann_compat)

    # Build viewer
    viewer_path = build_comparison_viewer(out_dir, viewer_cases)

    # Compute aggregate table stats (measured!)
    agg: dict[str, dict[str, Any]] = {}
    for cid in ("T1", "T2", "T3", "T4", "T5"):
        sub = [d for d in diag_rows if d["config_id"] == cid]
        c_bytes = sum((out_dir / fl["rel_frame_path"]).stat().st_size for fl in frame_lin_rows if fl["config_id"] == cid)
        agg[cid] = {
            "cases": len(sub),
            "frames_per_case": cfg["configurations"][cid]["num_frames"],
            "resolution": f"{cfg['configurations'][cid]['resolution'][0]}x{cfg['configurations'][cid]['resolution'][1]}",
            "mean_duration_sec": round(float(statistics.fmean(d["window_duration_sec"] for d in sub)), 3),
            "mean_effective_fps": round(float(statistics.fmean(d["effective_sampling_fps"] for d in sub)), 3),
            "mean_video_coverage_pct": round(100.0 * float(statistics.fmean(d["window_video_coverage_ratio"] for d in sub)), 1),
            "mean_exact_dup_rate": round(float(statistics.fmean(d["exact_pixel_dup_rate"] for d in sub)), 4),
            "mean_raw_flow_px": round(float(statistics.fmean(d["raw_flow_mean_px"] for d in sub)), 3),
            "mean_residual_flow_px": round(float(statistics.fmean(d["residual_flow_mean_px"] for d in sub)), 3),
            "mean_raw_sharpness": round(float(statistics.fmean(d["raw_sharpness_lap_var"] for d in sub)), 1),
            "mean_common_sharpness": round(float(statistics.fmean(d["common_scale_sharpness_lap_var"] for d in sub)), 1),
            "est_visual_tokens": cfg["configurations"][cid]["est_visual_tokens"],
            "storage_mib": round(c_bytes / (1024 ** 2), 2),
        }
    _write_json(out_dir / "diagnostics/aggregate_summary.json", {
        "source_duration_sec": {"min": round(min(src_durations), 3), "max": round(max(src_durations), 3), "mean": round(statistics.fmean(src_durations), 3)},
        "t1_exact_subset_of_t2_cases": t1_in_t2_exact,
        "t4_boundary_limited_cases": t4_boundary_limited,
        "by_config": agg,
    })

    # Package portable Colab archives
    release_res = build_temporal_release_archives(out_dir, out_dir / "release")

    # Single consolidated Markdown summary
    md = [
        "# Stage 3E — Spatiotemporal Visual Evidence Optimization Summary",
        "",
        f"- **Run dir**: `{out_dir.relative_to(REPO_ROOT).as_posix()}`",
        f"- **Roster**: `24` distinct `DEVELOPMENT` scenarios (`12 overhead_view`, `12 vehicle_view`, `12 exposed`, `12 fresh`).",
        f"- **Source durations**: min=`{min(src_durations):.3f}s`, max=`{max(src_durations):.3f}s`, mean=`{statistics.fmean(src_durations):.3f}s`",
        f"- **T1 exact subset of T2**: `{t1_in_t2_exact}/24` cases",
        f"- **T4 boundary-limited cases**: `{t4_boundary_limited}/24` cases",
        f"- **Unique stored frames**: `{len(frame_lin_rows)}` files across T1–T5",
        "",
        "| Metric | T1 | T2 | T3 | T4 | T5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        "| Valid cases | " + " | ".join(str(agg[c]["cases"]) for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Frames / case | " + " | ".join(str(agg[c]["frames_per_case"]) for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Resolution | " + " | ".join(agg[c]["resolution"] for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Mean duration (s) | " + " | ".join(f"{agg[c]['mean_duration_sec']:.3f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Effective FPS | " + " | ".join(f"{agg[c]['mean_effective_fps']:.3f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Video coverage (%) | " + " | ".join(f"{agg[c]['mean_video_coverage_pct']:.1f}%" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Exact dup rate | " + " | ".join(f"{agg[c]['mean_exact_dup_rate']:.4f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Raw flow (px) | " + " | ".join(f"{agg[c]['mean_raw_flow_px']:.3f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Residual flow (px) | " + " | ".join(f"{agg[c]['mean_residual_flow_px']:.3f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Common-scale sharpness | " + " | ".join(f"{agg[c]['mean_common_sharpness']:.1f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Est. visual tokens | " + " | ".join(str(agg[c]["est_visual_tokens"]) for c in ("T1","T2","T3","T4","T5")) + " |",
        "| Storage (MiB) | " + " | ".join(f"{agg[c]['storage_mib']:.2f}" for c in ("T1","T2","T3","T4","T5")) + " |",
        "",
        "## Release Archives",
        f"- Public: `{Path(release_res['inference_zip']['path']).name}` (`{release_res['inference_zip']['size_bytes']}` bytes, SHA-256 `{release_res['inference_zip']['sha256']}`)",
        f"- Private: `{Path(release_res['private_zip']['path']).name}` (`{release_res['private_zip']['size_bytes']}` bytes, SHA-256 `{release_res['private_zip']['sha256']}`)",
        f"- Viewer: `{viewer_path.relative_to(REPO_ROOT).as_posix()}`",
        "",
        "## Key Distinctions",
        "- All metrics above are label-independent **measured** input diagnostics (except `Est. visual tokens`, which are **estimates** awaiting real Colab verification).",
        "- No VLM inference, stance labels, or accuracy improvements are claimed in Stage 3E.",
    ]
    (out_dir / "reports/temporal_optimization_summary.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    # Provenance & checksums
    _write_json(out_dir / "provenance.json", {
        "stage": "3E",
        "code_version": "stage3e_v1",
        "decode_backend": cfg["decode_backend"],
        "prompt_sha256": prompts_doc["primary_prompt"]["sha256"],
        "total_planned_calls": inf_plan["total_logical_calls"],
        "release": release_res,
    })
    chk_lines = [
        f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}"
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "checksums.sha256"
    ]
    (out_dir / "checksums.sha256").write_bytes(("\n".join(chk_lines) + "\n").encode("utf-8"))

    print(json.dumps({
        "status": "OK",
        "out_dir": str(out_dir),
        "t1_in_t2_exact": t1_in_t2_exact,
        "t4_boundary_limited": t4_boundary_limited,
        "source_duration_sec": {"min": round(min(src_durations), 3), "max": round(max(src_durations), 3), "mean": round(statistics.fmean(src_durations), 3)},
        "aggregate": agg,
        "actor_size_stats": actor_stats,
        "annotation_compatibility": {k: ann_compat[k] for k in ("development_scenarios_checked", "annotation_files_found", "files_by_family", "scenarios_with_family")},
        "release": release_res,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
