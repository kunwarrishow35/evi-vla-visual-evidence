"""CLI entry point for Stage 2A.1 read-only forensic data leakage audit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.audits.leakage.runner import run_leakage_audit  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Stage 2A.1 read-only data leakage audit.")
    parser.add_argument("--raw", type=Path, default=Path("data/synwts/data"))
    parser.add_argument("--stage0", type=Path, default=Path("outputs/stage0/run_001"))
    parser.add_argument("--stage1a", type=Path, default=Path("outputs/stage1a/run_002"))
    parser.add_argument("--stage1b", type=Path, default=Path("outputs/stage1b/run_001"))
    parser.add_argument("--stage2a", type=Path, default=Path("outputs/stage2a/run_001"))
    parser.add_argument("--out", type=Path, default=Path("outputs/stage2a1_leakage_audit/run_001"))
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    res = run_leakage_audit(
        raw_root=args.raw,
        stage0_dir=args.stage0,
        stage1a_dir=args.stage1a,
        stage1b_dir=args.stage1b,
        stage2a_dir=args.stage2a,
        out_dir=args.out,
        test_results_text=t_text,
        command_str=" ".join(sys.argv),
    )
    ls = res["leakage_summary"]
    print(f"Stage 2A.1 audit complete: {args.out}")
    print(f"Shared official train/val caption IDs: {ls['caption_id_summary']['cross_official_train_val_shared_ids']}")
    print(f"Bijection holds (caption.id <-> session_cam): {ls['lineage_summary']['caption_id_to_session_camera_bijection_holds']}")
    print(f"Visual sim screened pairs: {ls['visual_similarity_summary']['total_cross_split_frame_pairs_screened']:,}")
    print(f"Visual sim hits by pair: {ls['visual_similarity_summary']['hits_by_split_pair']}")
    print(f"Sequence candidates: {ls['visual_similarity_summary']['sequence_by_class']}")
    print(f"Dev48 panel exposure: {ls['panel_exposure_summary']}")
    print(f"Elapsed: {ls['execution_duration_sec']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
