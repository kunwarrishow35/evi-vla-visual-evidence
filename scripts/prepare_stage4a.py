"""One primary CLI to prepare Stage 4A: 48-item blind DEV panel, FIT 128 candidates, and 12 AI pilot sheets."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.supervision.fit_candidates import prepare_fit_supervision  # noqa: E402
from evi_vla.supervision.panel_48 import build_eval_panel_48  # noqa: E402


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _allocate_out_dir(req: Path) -> Path:
    if not req.exists():
        return req
    for idx in range(2, 100):
        cand = req.parent / f"run_{idx:03d}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"No unused run directory under {req.parent}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Stage 4A evaluation panel and FIT supervision.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/stage4a_supervision/run_001")
    ap.add_argument("--v2-run", type=Path, default=REPO_ROOT / "outputs/stage3e_spatiotemporal_v2/run_002")
    ap.add_argument("--s2b-run", type=Path, default=REPO_ROOT / "outputs/stage2b_model_inputs/run_001")
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    args = ap.parse_args()

    out_dir = _allocate_out_dir(args.out if args.out.is_absolute() else (REPO_ROOT / args.out))
    for sub in ("evaluation", "training_candidates", "ai_provisional", "review/reviewer_A", "review/reviewer_B", "review/adjudication", "private", "reports"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT)
    v2_run = args.v2_run if args.v2_run.is_absolute() else (REPO_ROOT / args.v2_run)
    s2b_run = args.s2b_run if args.s2b_run.is_absolute() else (REPO_ROOT / args.s2b_run)

    panel_sum = build_eval_panel_48(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        active_cfg=active,
        v2_run_dir=v2_run,
        ffmpeg_bin=args.ffmpeg,
        ffprobe_bin=args.ffprobe,
        seed=42,
    )
    fit_sum = prepare_fit_supervision(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        active_cfg=active,
        s2b_run_dir=s2b_run,
        target_candidates=128,
        ai_pilot_count=12,
        ffmpeg_bin=args.ffmpeg,
        ffprobe_bin=args.ffprobe,
        seed=42,
    )

    prov = {
        "stage": "4A_supervision_prep",
        "active_split_version": "v2.1",
        "v2_source_run": str(v2_run.relative_to(REPO_ROOT).as_posix()),
        "s2b_source_run": str(s2b_run.relative_to(REPO_ROOT).as_posix()),
        "panel_48_summary": panel_sum,
        "fit_summary": fit_sum,
    }
    (out_dir / "provenance.json").write_bytes((json.dumps(prov, indent=2, sort_keys=True) + "\n").encode("utf-8"))

    # Concise markdown report
    md = [
        "# Stage 4A — Evaluation Panel (48 Items) & FIT Supervision Summary",
        "",
        f"- **Run dir**: `{out_dir.relative_to(REPO_ROOT).as_posix()}`",
        f"- **DEV Panel**: `{panel_sum['total_items']}` items (`{panel_sum['distinct_scenarios']}` distinct scenarios, `{panel_sum['distinct_cameras']}` distinct cameras)",
        f"- **By view**: `{panel_sum['by_view']}` | **By kind**: `{panel_sum['by_scene_kind']}`",
        f"- **Duration (s)**: min `{panel_sum['duration_min_sec']}`, mean `{panel_sum['duration_mean_sec']}`, max `{panel_sum['duration_max_sec']}`",
        f"- **Frozen Qwen3 predictions matched**: `{panel_sum['with_frozen_qwen3_pred']}/48` (`{panel_sum['additional_t6_calls_needed']}` new opposite-camera `T6` calls needed)",
        f"- **Roadmap p.6 note**: {panel_sum['roadmap_p6_discrepancy']}",
        "",
        "## FIT Supervision Candidates",
        f"- **Pool**: `{fit_sum['inventory']['fit_scenarios']}` scenarios, `{fit_sum['inventory']['fit_extracted_windows']}` extracted windows, `{fit_sum['inventory']['fit_videos']}` videos",
        f"- **Selected candidates**: `{fit_sum['selected_candidates']}` across `{fit_sum['selected_distinct_scenarios']}` scenarios (`{fit_sum['selected_by_view']}`, `{fit_sum['selected_by_kind']}`)",
        f"- **By supervision category**: `{fit_sum['selected_by_supervision_category']}`",
        f"- **AI-assisted pilot contact sheets prepared**: `{fit_sum['ai_pilot_prepared']}` (stored separately under `ai_provisional/`)",
    ]
    (out_dir / "reports/stage4a_summary.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    chk_lines = [
        f"{_sha256_file(p)}  {p.relative_to(out_dir).as_posix()}"
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "checksums.sha256" and "review/" not in p.relative_to(out_dir).as_posix()
    ]
    (out_dir / "checksums.sha256").write_bytes(("\n".join(chk_lines) + "\n").encode("utf-8"))

    print(json.dumps({"status": "OK", "out_dir": str(out_dir), "panel_48": panel_sum, "fit": {k: v for k, v in fit_sum.items() if k != "inventory"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
