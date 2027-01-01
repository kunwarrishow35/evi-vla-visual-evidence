"""Offline evaluator CLI for Stage 4A: frozen Qwen3 predictions vs blind human reviews + G1 gate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.supervision.evaluator import EXPECTED_FROZEN_SHA256, evaluate_predictions_against_reviews  # noqa: E402
from evi_vla.supervision.review_app_v2 import compute_agreement_and_export  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate frozen Qwen3 predictions against Stage 4A reviews.")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "outputs/stage4a_supervision/run_001")
    ap.add_argument(
        "--predictions",
        type=Path,
        default=REPO_ROOT / "outputs/stage4a_supervision/run_001/evaluation/imported_predictions/predictions.jsonl",
    )
    ap.add_argument("--delta-predictions", type=Path, default=None)
    ap.add_argument("--delta-sha256", default=None)
    ap.add_argument("--expected-sha256", default=EXPECTED_FROZEN_SHA256)
    ap.add_argument("--nonvisual-f1", type=float, default=None)
    ap.add_argument("--swapped-f1", type=float, default=None)
    args = ap.parse_args()

    rdir = args.run_dir if args.run_dir.is_absolute() else (REPO_ROOT / args.run_dir)
    pred_p = args.predictions if args.predictions.is_absolute() else (REPO_ROOT / args.predictions)

    agreement = compute_agreement_and_export(rdir / "evaluation/review_manifest_48.json", rdir / "review")
    if args.delta_predictions is not None:
        from evi_vla.supervision.stage4b import evaluate_combined_48
        dp = args.delta_predictions if args.delta_predictions.is_absolute() else (REPO_ROOT / args.delta_predictions)
        evaluation = evaluate_combined_48(
            lineage_csv=rdir / "private/eval_panel_lineage_48.csv",
            reviews_root=rdir / "review",
            original_pred_path=pred_p,
            delta_pred_path=dp,
            expected_orig_sha256=args.expected_sha256,
            expected_delta_sha256=args.delta_sha256,
            nonvisual_control_f1=args.nonvisual_f1,
            swapped_video_f1=args.swapped_f1,
        )
    else:
        evaluation = evaluate_predictions_against_reviews(
            lineage_csv=rdir / "private/eval_panel_lineage_48.csv",
            reviews_root=rdir / "review",
            predictions_path=pred_p if pred_p.is_file() else None,
            expected_pred_sha256=args.expected_sha256,
            nonvisual_control_f1=args.nonvisual_f1,
            swapped_video_f1=args.swapped_f1,
        )
    out = {"agreement": {k: v for k, v in agreement.items() if k != "records"}, "evaluation": evaluation}
    out_p = rdir / "reports/evaluation_result.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_bytes((json.dumps(out, indent=2, sort_keys=True) + "\n").encode("utf-8"))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
