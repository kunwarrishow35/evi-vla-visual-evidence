"""Prepare Stage 3D MODEL_SELECTION_DEV_v1 Track A/B panels, LOW/HIGH frames, and archives."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.model_selection.packaging import (  # noqa: E402
    build_inference_archive,
    build_private_archive,
    write_sha256sums,
)
from evi_vla.model_selection.selection import prepare_model_selection_dataset  # noqa: E402


def _write_summary_md(out_dir: Path, summary: dict, inf_res: dict, priv_res: dict) -> None:
    lines = [
        "# Stage 3D — Model Selection Evaluation Preparation (`MODEL_SELECTION_DEV_v1`)",
        "",
        "## Panel Counts",
        f"- **Track A (Native VQA, native phase intervals)**: `{summary['track_a_count']}` examples | `{summary['track_a_distinct_scenarios']}` distinct `DEVELOPMENT` scenarios | `{summary['track_a_distinct_cases']}` distinct visual cases | views: `{summary['track_a_views']}` *(vehicle_view-only limitation retained)*",
        f"- **Track B (Verification, 4 s context)**: `{summary['track_b_count']}` cases | `{summary['track_b_distinct_scenarios']}` distinct `DEVELOPMENT` scenarios | views: `{summary['track_b_views']}` | exposure: `{summary['track_b_exposure']}`",
        f"- **Images (identical source-frame indices & order)**: `{summary['unique_low_images']}` unique LOW (`448x252` RGB) + `{summary['unique_high_images']}` unique HIGH (`896x504` RGB) JPEGs | `{summary['frame_correspondence_rows']}` correspondence rows",
        f"- **Verification prompts frozen**: `{summary['prompts_sha256']}`",
        f"- **Human verification review status**: **`{summary['human_review_status']}`** *(no fabricated labels)*",
        "",
        "## Release Archives",
        f"- `{Path(inf_res['zip_path']).name}`: `{inf_res['size_bytes']}` bytes | `{inf_res['entries']}` entries | SHA-256 `{inf_res['sha256']}`",
        f"- `{Path(priv_res['zip_path']).name}`: `{priv_res['size_bytes']}` bytes | `{priv_res['entries']}` entries | SHA-256 `{priv_res['sha256']}`",
        "",
        "## Next Steps (Manual)",
        "1. Launch simplified blind review on `127.0.0.1` (`scripts/run_model_selection_review.py --run-dir ... --reviewer A`).",
        "2. Rebuild private scoring archive independently (`scripts/package_model_selection.py --run-dir ... --private-only`).",
        "3. Proceed to Prompt 13B (Notebook 04 for M1–M4) once ready.",
    ]
    (out_dir / "reports/model_selection_preparation.md").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare Stage 3D MODEL_SELECTION_DEV_v1 dataset & archives.")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/stage3d_model_selection/run_001")
    ap.add_argument("--config", type=Path, default=Path("configs/model_selection_v1.json"))
    ap.add_argument("--ffmpeg", default="ffmpeg")
    ap.add_argument("--ffprobe", default="ffprobe")
    args = ap.parse_args()

    out_dir = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    summary = prepare_model_selection_dataset(
        repo_root=REPO_ROOT,
        out_dir=out_dir,
        config_path=args.config,
        ffmpeg_bin=args.ffmpeg,
        ffprobe_bin=args.ffprobe,
    )
    release_dir = out_dir / "release"
    inf_res = build_inference_archive(out_dir, release_dir)
    priv_res = build_private_archive(out_dir, release_dir)
    sums_p = write_sha256sums(release_dir)
    _write_summary_md(out_dir, summary, inf_res, priv_res)

    print(json.dumps({
        "status": "PREPARATION_COMPLETE_REVIEW_PENDING",
        "out_dir": str(out_dir),
        "summary": summary,
        "inference_zip": {"sha256": inf_res["sha256"], "size_bytes": inf_res["size_bytes"], "entries": inf_res["entries"]},
        "private_zip": {"sha256": priv_res["sha256"], "size_bytes": priv_res["size_bytes"], "entries": priv_res["entries"]},
        "sums_file": str(sums_p),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
