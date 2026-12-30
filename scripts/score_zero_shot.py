"""Offline CLI entry point for scoring frozen Stage 3A 49-call predictions."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.zero_shot.archive import (  # noqa: E402
    PINNED_SCORING_ZIP_SHA256,
    load_and_validate_inference_pack,
)
from evi_vla.zero_shot.plan import build_experiment_plan  # noqa: E402
from evi_vla.zero_shot.scoring import score_frozen_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Score frozen Stage 3A predictions offline.")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--scoring-zip", type=Path, required=True)
    ap.add_argument("--sums", type=Path, default=None)
    ap.add_argument("--inference-pack-dir", type=Path, default=None)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--pinned-sha256", default=PINNED_SCORING_ZIP_SHA256)
    args = ap.parse_args()

    plan = None
    if args.inference_pack_dir is not None:
        pack_data = load_and_validate_inference_pack(args.inference_pack_dir)
        plan = build_experiment_plan(pack_data)

    res = score_frozen_run(
        run_dir=args.run_dir,
        scoring_zip_path=args.scoring_zip,
        sums_path=args.sums,
        pinned_scoring_sha256=args.pinned_sha256,
        plan=plan,
        output_dir=args.output_dir,
    )
    print(res["status"])
    if res["status"] == "SCORING_PENDING":
        print(res["reason"])
    else:
        print(json.dumps({
            "evaluation_dir": res["evaluation_dir"],
            "native_vqa_A": res["metrics"]["native_vqa"]["condition_A_text_only"],
            "native_vqa_B": res["metrics"]["native_vqa"]["condition_B_8frames"],
        }, indent=2))


if __name__ == "__main__":
    main()
