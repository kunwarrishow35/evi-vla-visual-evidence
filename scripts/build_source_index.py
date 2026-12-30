"""CLI entry point for Stage 1A — Versioned Source Index (v1)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.source_index import DECODE_MODES, build_source_index  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build deterministic versioned Source Index v1 from raw SynWTS (CPU only, read-only)."
    )
    parser.add_argument("--raw", type=Path, default=Path("data/synwts/data"), help="Raw SynWTS data directory.")
    parser.add_argument("--audit", type=Path, default=Path("outputs/stage0/run_001"), help="Completed Stage 0 audit directory.")
    parser.add_argument("--out", type=Path, default=Path("outputs/stage1a/run_001"), help="New output directory (must not exist).")
    parser.add_argument(
        "--decode-mode",
        choices=DECODE_MODES,
        default="suspect_and_target",
        help="Read-only ffprobe -show_frames decode scope (default: suspect_and_target).",
    )
    parser.add_argument("--max-workers", type=int, default=4, help="Max worker threads for read-only ffprobe.")
    parser.add_argument("--no-probe", action="store_true", help="Skip ffprobe metadata & decode checks.")
    parser.add_argument("--test-results", type=Path, default=None, help="Optional captured unittest output file to embed.")
    args = parser.parse_args(argv)

    audit_dir = args.audit if args.audit and args.audit.is_dir() else None
    test_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    cmd_str = " ".join(sys.argv)

    result = build_source_index(
        raw_root=args.raw,
        out_dir=args.out,
        audit_dir=audit_dir,
        decode_mode="none" if args.no_probe else args.decode_mode,
        probe_videos=not args.no_probe,
        max_workers=args.max_workers,
        test_results_text=test_text,
        command_str=cmd_str,
    )

    s = result["summary"]
    si = result["split_integrity"]
    print(f"Stage 1A Source Index v1 complete: {args.out}")
    print(f"Regression counts all passed: {s['regression_checks']['all_passed']}")
    print(f"Combined: scenarios={s['counts']['combined']['total_scenarios']}, videos={s['counts']['combined']['videos']}, "
          f"annotations={s['counts']['combined']['total_ann_files']}, windows={s['counts']['combined']['total_windows']}, "
          f"vqa_pairs={s['counts']['combined']['total_vqa']}")
    print(f"Temporal statuses: {s['temporal_status_counts']}")
    print(f"Quarantine rows: {s['quarantine_total_rows']} ({s['quarantine_counts_by_severity']})")
    print(f"FK errors: {si['foreign_key_error_count']}, dup keys: {si['duplicate_key_total']}, "
          f"cross-split SHA dupes: {len(si['cross_split_exact_sha256_duplicates'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
