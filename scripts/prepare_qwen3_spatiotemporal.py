"""Prepare Stage 3E v2 (T1–T7) assets reusing T1–T5 verbatim and extracting T6 & T7."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import shutil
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
from evi_vla.model_inputs.temporal_windows import probe_decoded_frame_pts  # noqa: E402
from evi_vla.qwen3_spatiotemporal.packaging import build_v2_release_archives  # noqa: E402
from evi_vla.qwen3_spatiotemporal.runtime import TEXT_ONLY_USER_P1  # noqa: E402
from evi_vla.qwen3_spatiotemporal.t7_sampling import select_interaction_centered_16_frames  # noqa: E402
from evi_vla.temporal_optimization.intervals import compute_temporal_metadata, parse_fps_rational  # noqa: E402

LOW_SIZE = (448, 252)
HIGH_SIZE = (896, 504)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage3e_v2::{prefix}::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _read_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        p.write_bytes(b"")
        return
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    p.write_bytes(buf.getvalue().encode("utf-8"))


def _write_jsonl(p: Path, rows: list[dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)).encode("utf-8"))


def _write_json(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def _allocate_out_dir(req: Path) -> Path:
    if not req.exists():
        return req
    for idx in range(2, 100):
        cand = req.parent / f"run_{idx:03d}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"No unused run directory under {req.parent}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Stage 3E v2 (T1–T7) assets for Qwen3-VL-4B.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/stage3e_spatiotemporal_v2/run_001")
    ap.add_argument("--config", type=Path, default=Path("configs/qwen3_spatiotemporal_v1.json"))
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    args = ap.parse_args()

    out_req = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_dir = _allocate_out_dir(out_req)
    for sub in ("frames/T1", "frames/T2", "frames/T3", "frames/T4", "frames/T5", "frames/T6", "frames/T7", "inputs", "private", "release", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    cfg = json.loads((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    v1_dir = REPO_ROOT / cfg["source_stage3e_v1_run"]

    # 1. Verify Stage 3E v1 archive SHA-256s before reuse
    v1_dev_sha = _sha256_file(v1_dir / "release/EVI_VLA_TEMPORAL_DEV_v1.zip")
    v1_priv_sha = _sha256_file(v1_dir / "release/EVI_VLA_TEMPORAL_PRIVATE_v1.zip")
    if v1_dev_sha != cfg["expected_stage3e_v1_dev_sha256"]:
        raise RuntimeError(f"Stage 3E v1 public ZIP SHA mismatch: {v1_dev_sha}")
    if v1_priv_sha != cfg["expected_stage3e_v1_private_sha256"]:
        raise RuntimeError(f"Stage 3E v1 private ZIP SHA mismatch: {v1_priv_sha}")

    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT)
    raw_root = active["paths"]["raw_dataset_root"]
    videos_by_key = {r["video_key"]: r for r in _read_csv(active["paths"]["source_index_dir"] / "videos.csv")}

    # Load v1 lineage & frame lineage
    v1_lin = _read_csv(v1_dir / "private/lineage_t1_t5.csv")
    v1_flin = _read_csv(v1_dir / "private/frame_lineage.csv")
    v1_prompts = json.loads((v1_dir / "inputs/prompts.json").read_text(encoding="utf-8"))
    p1_sys = v1_prompts["primary_prompt"]["system_prompt"]
    p1_usr = v1_prompts["primary_prompt"]["user_prompt"]

    flin_by_cfg_sid: dict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for fr in v1_flin:
        flin_by_cfg_sid[(fr["config_id"], fr["sample_id"])].append(fr)
    for k in flin_by_cfg_sid:
        flin_by_cfg_sid[k].sort(key=lambda r: int(r["slot_1based"]))

    # Index T3 lineage rows (exact 24 DEVELOPMENT cases)
    t3_lin_by_sid = {r["sample_id"]: r for r in v1_lin if r["config_id"] == "T3"}
    if len(t3_lin_by_sid) != 24:
        raise RuntimeError(f"Expected 24 T3 cases, got {len(t3_lin_by_sid)}")

    public_by_cfg: dict[str, list[dict[str, Any]]] = {c: [] for c in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")}
    new_lineage_rows: list[dict[str, Any]] = []
    new_frame_lineage: list[dict[str, Any]] = []
    t7_alloc_rows: list[dict[str, Any]] = []

    # 2. Reuse T1–T5 verbatim (copy clean verified JPEGs without recompression, add relative frame_pts_sec!)
    for cid in ("T1", "T2", "T3", "T4", "T5"):
        src_rows = [json.loads(ln) for ln in (v1_dir / f"inputs/{cid.lower()}.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        v1_lin_by_iid = {r["input_id"]: r for r in v1_lin if r["config_id"] == cid}
        for r in src_rows:
            lr = v1_lin_by_iid[r["input_id"]]
            sid = lr["sample_id"]
            frows = flin_by_cfg_sid[(cid, sid)]
            abs_pts = [float(fr["pts_time_sec"]) for fr in frows]
            t0 = abs_pts[0]
            rel_pts = [round(t - t0, 6) for t in abs_pts]

            new_frames: list[str] = []
            for fr in frows:
                dst = out_dir / fr["rel_frame_path"]
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(v1_dir / fr["rel_frame_path"], dst)
                new_frames.append(fr["rel_frame_path"])
                new_frame_lineage.append(dict(fr))

            tm = dict(r["temporal_metadata"])
            tm["frame_pts_sec"] = rel_pts
            r_out = dict(r)
            r_out["frames"] = new_frames
            r_out["temporal_metadata"] = tm
            public_by_cfg[cid].append(r_out)
            new_lineage_rows.append(dict(lr))

    # 3. Extract T6 (FULL_VIDEO_16_HIGH matching T3 indices) and T7 (INTERACTION_CENTERED_16_LOW 4/8/4)
    ordered_sids = sorted(t3_lin_by_sid.keys())
    smoke_sid = ordered_sids[0]
    for sid in ordered_sids:
        t3_lr = t3_lin_by_sid[sid]
        case_oid = t3_lr["case_opaque_id"]
        vkey = t3_lr["video_key"]
        vinfo = videos_by_key[vkey]
        mp4_path = raw_root / vinfo["rel_video_path"]
        src_w, src_h = int(vinfo["width"]), int(vinfo["height"])
        src_fps = parse_fps_rational(vinfo.get("avg_frame_rate") or vinfo.get("r_frame_rate"))
        pts_list = probe_decoded_frame_pts(mp4_path, ffprobe_bin=args.ffprobe)

        src_start = float(t3_lr["sampling_start_sec"])
        src_end = float(t3_lr["sampling_end_sec"])
        anchor = float(t3_lr["anchor_sec"])

        # T6 uses exact T3 source_frame_indices & timestamps
        t3_frows = flin_by_cfg_sid[("T3", sid)]
        t6_indices = [int(fr["source_frame_index"]) for fr in t3_frows]
        t6_pts = [float(fr["pts_time_sec"]) for fr in t3_frows]

        # T7 deterministic 4/8/4 allocation around oracle proxy anchor
        t7_sel = select_interaction_centered_16_frames(
            frame_timestamps=pts_list,
            source_start=src_start,
            source_end=src_end,
            anchor_sec=anchor,
            dense_half_width_sec=float(cfg["t7_allocation"]["dense_half_width_sec"]),
            target_early=int(cfg["t7_allocation"]["target_early"]),
            target_dense=int(cfg["t7_allocation"]["target_dense"]),
            target_late=int(cfg["t7_allocation"]["target_late"]),
        )
        if not t7_sel["ok"]:
            raise RuntimeError(f"T7 allocation failed for {sid}: {t7_sel['reason']}")
        t7_indices = t7_sel["indices"]
        t7_pts = t7_sel["pts"]
        t7_alloc_rows.append({
            "sample_id": sid,
            "case_opaque_id": case_oid,
            "view_type": t3_lr["view_type"],
            "anchor_sec": round(anchor, 6),
            "dense_start_sec": t7_sel["dense_start_sec"],
            "dense_end_sec": t7_sel["dense_end_sec"],
            "quota_early": t7_sel["quotas"]["early"],
            "quota_dense": t7_sel["quotas"]["dense"],
            "quota_late": t7_sel["quotas"]["late"],
            "avail_early": t7_sel["available_by_region"]["early"],
            "avail_dense": t7_sel["available_by_region"]["dense"],
            "avail_late": t7_sel["available_by_region"]["late"],
            "redistributed": t7_sel["redistributed"],
            "indices_json": json.dumps(t7_indices),
            "oracle_proxy_note": t7_sel["oracle_proxy_note"],
        })

        # ONE single-pass software FFmpeg decode per video covering T6 union T7
        decoded = decode_selected_frames_rgb(mp4_path, sorted(set(t6_indices) | set(t7_indices)), src_w, src_h, ffmpeg_bin=args.ffmpeg)

        for cid, indices, pts_vals, size, extra_flags in (
            ("T6", t6_indices, t6_pts, HIGH_SIZE, ["HIGH_RES_OF_T3", "RETROSPECTIVE_OFFLINE_ONLY", "CONDITIONAL_ON_GPU_SMOKE"]),
            ("T7", t7_indices, t7_pts, LOW_SIZE, ["INTERACTION_CENTERED_4_8_4", "OFFLINE_PROXY_ANCHOR", "NONUNIFORM_TIMESTAMPS"]),
        ):
            f_rels: list[str] = []
            for slot_1, (sidx, pts_t) in enumerate(zip(indices, pts_vals), 1):
                rel = f"frames/{cid}/{case_oid}/frame_{slot_1:02d}.jpg"
                dst = out_dir / rel
                save_clean_rgb_jpeg(decoded[sidx], dst, size[0], size[1], BASELINE_JPEG_QUALITY)
                ver = compute_image_stats_and_verify(dst, size[0], size[1])
                if not ver["ok"] or ver.get("has_exif_metadata") or ver.get("has_comment_metadata"):
                    raise RuntimeError(f"Frame integrity failed for {rel}: {ver}")
                f_rels.append(rel)
                new_frame_lineage.append({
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

            tmeta = compute_temporal_metadata(
                selected_indices=indices,
                selected_pts=pts_vals,
                window_start=src_start,
                window_end=src_end,
                source_start=src_start,
                source_end=src_end,
                source_fps=src_fps,
            )
            t0 = pts_vals[0]
            tmeta["frame_pts_sec"] = [round(t - t0, 6) for t in pts_vals]

            iid = _opaque_id("tq", f"{cid}::{sid}")
            public_by_cfg[cid].append({
                "input_id": iid,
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
                "is_smoke": (sid == smoke_sid),
            })
            new_lineage_rows.append({
                "input_id": iid,
                "config_id": cid,
                "sample_id": sid,
                "case_opaque_id": case_oid,
                "scenario_key": t3_lr["scenario_key"],
                "view_type": t3_lr["view_type"],
                "exposure_subset": t3_lr["exposure_subset"],
                "scene_kind": t3_lr["scene_kind"],
                "video_key": vkey,
                "anchor_sec": round(anchor, 6),
                "retrospective_offline_only": True,
                "boundary_limited": bool(cid == "T7" and t7_sel["redistributed"]),
                "flags": "|".join(extra_flags),
                **{k: v for k, v in tmeta.items() if k != "frame_pts_sec"},
            })
        decoded.clear()

    # Mark consistent smoke case across T1, T2, T5, T6, T7
    smoke_case_oid = t3_lin_by_sid[smoke_sid]["case_opaque_id"]
    for cid in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        for r in public_by_cfg[cid]:
            r["is_smoke"] = (cid in ("T1", "T2", "T5", "T6", "T7")) and (r["case_opaque_id"] == smoke_case_oid)
        _write_jsonl(out_dir / f"inputs/{cid.lower()}.jsonl", public_by_cfg[cid])

    text_ctrl = {
        "input_id": "tc_shared_p1_text_only",
        "case_opaque_id": "text_only_control",
        "config_id": "TEXT_ONLY",
        "num_frames": 0,
        "resolution": [0, 0],
        "frames": [],
        "temporal_metadata": {},
        "hypothesis_id": "pedestrian_vehicle_conflict",
        "prompt_version": "P1_concise_text_only",
        "system_prompt": p1_sys,
        "user_prompt": TEXT_ONLY_USER_P1,
        "allowed_choices": ["A", "B", "C"],
        "answer_mapping": {"A": "supports", "B": "contradicts", "C": "not_visible"},
        "is_smoke": False,
    }
    _write_json(out_dir / "inputs/text_only_control.json", text_ctrl)
    _write_json(out_dir / "inputs/prompts.json", v1_prompts)

    # Cross-scenario camera-matched donor mapping (private; for future supervised swapped-video control)
    donor_rows: list[dict[str, Any]] = []
    by_view: dict[str, list[dict[str, str]]] = defaultdict(list)
    for sid in ordered_sids:
        by_view[t3_lin_by_sid[sid]["view_type"]].append(t3_lin_by_sid[sid])
    for vt, grp in sorted(by_view.items()):
        grp.sort(key=lambda r: r["case_opaque_id"])
        for i, src in enumerate(grp):
            dn = grp[(i + 1) % len(grp)]
            donor_rows.append({
                "view_type": vt,
                "case_opaque_id": src["case_opaque_id"],
                "donor_case_opaque_id": dn["case_opaque_id"],
                "note": "Exact input reuse only; not a supervised swap evaluation without verified labels.",
            })

    exp_plan = {
        "model_id": cfg["model"]["model_id"],
        "quantization": cfg["model"]["quantization"],
        "prompt_id": "P1_concise",
        "prompt_sha256": v1_prompts["primary_prompt"]["sha256"],
        "counts_by_config": {c: len(public_by_cfg[c]) for c in ("T1", "T2", "T3", "T4", "T5", "T6", "T7")},
        "primary_visual_calls": 168,
        "text_only_control_calls": 1,
        "smoke_case_opaque_id": smoke_case_oid,
        "smoke_configs": ["T1", "T2", "T5", "T6", "T7"],
    }
    _write_json(out_dir / "inputs/experiment_plan.json", exp_plan)
    _write_csv(out_dir / "private/lineage_t1_t7.csv", new_lineage_rows)
    _write_csv(out_dir / "private/frame_lineage.csv", new_frame_lineage)
    _write_csv(out_dir / "private/t7_allocations.csv", t7_alloc_rows)
    _write_csv(out_dir / "private/donor_mapping.csv", donor_rows)

    # Package v2 release archives
    runtime_py = SRC_DIR / "evi_vla/qwen3_spatiotemporal/runtime.py"
    rel_res = build_v2_release_archives(out_dir, out_dir / "release", runtime_py)

    # Preparation summary report
    t7_redist = sum(1 for r in t7_alloc_rows if r["redistributed"])
    md = [
        "# Stage 3E v2 — Qwen3-VL-4B Spatiotemporal Preparation (T1–T7)",
        "",
        f"- **Run dir**: `{out_dir.relative_to(REPO_ROOT).as_posix()}`",
        f"- **Model target**: `Qwen/Qwen3-VL-4B-Instruct` (4-bit NF4 double-quant, FP16 compute, SDPA)",
        f"- **T1–T5**: Reused verbatim from verified Stage 3E v1 (zero re-extraction)",
        f"- **T6 (`FULL_VIDEO_16_HIGH`)**: `24` cases × `16` frames (`896×504`), extracted from original MP4s at exact `T3` indices/timestamps",
        f"- **T7 (`INTERACTION_CENTERED_16_LOW`)**: `24` cases × `16` frames (`448×252`), `4/8/4` allocation around oracle proxy anchor (`{t7_redist}/24` redistributed)",
        f"- **Primary budget**: `168` visual calls (`24 × 7`) + `1` shared text-only control",
        f"- **Unique frame files**: `{rel_res['inference_zip']['unique_frame_files']}`",
        f"- **Public ZIP**: `{Path(rel_res['inference_zip']['path']).name}` (`{rel_res['inference_zip']['size_bytes']}` bytes, SHA-256 `{rel_res['inference_zip']['sha256']}`)",
        f"- **Private ZIP**: `{Path(rel_res['private_zip']['path']).name}` (`{rel_res['private_zip']['size_bytes']}` bytes, SHA-256 `{rel_res['private_zip']['sha256']}`)",
        "",
        "## Limitations & Team Integration Status",
        "- `Alpha-gh/EVI-VLA-carla` (commit `720e7c1`) reference files are unavailable locally; exact `EvidenceRecord` schema integration remains pending.",
        "- `T7` anchor uses the annotated phase midpoint (offline oracle-timing proxy); not a deployed upstream trigger.",
        "- `T6` inference is conditional on real T4 GPU memory smoke check (no silent resizing or quantization switch).",
    ]
    (out_dir / "reports/qwen3_spatiotemporal_prep.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    _write_json(out_dir / "provenance.json", {
        "stage": "3E_v2_Prompt14B",
        "v1_public_sha256_verified": v1_dev_sha,
        "v1_private_sha256_verified": v1_priv_sha,
        "t7_redistributed_cases": t7_redist,
        "release": rel_res,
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
        "counts_by_config": exp_plan["counts_by_config"],
        "t7_redistributed": t7_redist,
        "release": rel_res,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
