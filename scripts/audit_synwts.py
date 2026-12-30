"""CLI entry point for the Stage 0 read-only raw SynWTS dataset audit."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.inventory import audit_synwts  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only Stage 0 audit of the raw SynWTS dataset (no GPU, no writes to raw data)."
    )
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path("data/synwts/data"),
        help="Path to raw SynWTS data root (default: data/synwts/data).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("outputs/stage0/run_001"),
        help="New output directory (refuses to overwrite existing directory).",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=Path("tools/reference/EVI_VLA_V4_Tools"),
        help="Directory containing demo_records.jsonl and demo_sidecar.jsonl.",
    )
    parser.add_argument(
        "--no-probe",
        action="store_true",
        help="Skip ffprobe video metadata checks.",
    )
    parser.add_argument(
        "--test-results",
        type=Path,
        default=None,
        help="Optional path to a captured unittest output file to embed into test_results.txt and the report.",
    )
    args = parser.parse_args(argv)

    fixtures_dir = args.fixtures_dir if args.fixtures_dir and args.fixtures_dir.is_dir() else None
    test_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None

    summary = audit_synwts(
        raw_root=args.raw,
        out_dir=args.out,
        fixtures_dir=fixtures_dir,
        probe_videos=not args.no_probe,
        test_results_text=test_text,
    )

    hyp = summary["normal_scenario_hypothesis"]["classification"]
    print(f"Stage 0 audit complete: {args.out}")
    print(f"Normal scenario hypothesis: {hyp}")
    for row in summary["split_comparison_rows"]:
        print(
            f"  {row['split']}: scenarios={row['observed_total_scenarios']} "
            f"(staged={row['observed_staged_scenarios']}, normal={row['observed_normal_scenarios']}, "
            f"unresolved={row['observed_unresolved_scenarios']}), "
            f"videos={row['observed_videos']}, vqa_pairs={row['observed_vqa_pairs']}"
        )
    print(f"Timestamp anomaly rows: {summary['timestamp_anomaly_investigation']['total_anomaly_rows']}")
    print(f"Fixture validation: {summary['fixture_validation']['status']}")
    print(f"Issues by severity: {summary['issue_counts_by_severity']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
