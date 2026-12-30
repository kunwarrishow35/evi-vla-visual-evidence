"""Compare independent Reviewer A and Reviewer B blind submissions.

Validates the supplied panel CSV against ``configs/active_dataset.json``
(active split version ``v2.1``). Retired Stage 2A v1 panels are rejected.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset, validate_active_panel  # noqa: E402
from evi_vla.review.agreement import compare_submissions  # noqa: E402
from evi_vla.review.storage import ReviewStore  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute inter-reviewer agreement and adjudication queue.")
    parser.add_argument("--active-config", type=Path, default=Path("configs/active_dataset.json"))
    parser.add_argument("--panel-csv", type=Path, required=True, help="Path to a v2.1-compatible review panel CSV.")
    parser.add_argument("--panel-name", type=str, default="active_panel")
    parser.add_argument("--reviews-root", type=Path, default=Path("outputs/stage2a3_final_splits/reviews"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    active = load_active_dataset(args.active_config, repo_root=REPO_ROOT)
    validate_active_panel(args.panel_csv, active=active)

    with args.panel_csv.open("r", encoding="utf-8", newline="") as fh:
        case_ids = [r["opaque_case_id"] for r in csv.DictReader(fh)]

    store_a = ReviewStore(args.reviews_root / "reviewer_A", "A")
    store_b = ReviewStore(args.reviews_root / "reviewer_B", "B")
    report = compare_submissions(store_a.list_latest_submitted(), store_b.list_latest_submitted(), case_ids)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
