"""Package or independently rebuild Stage 3D MODEL_SELECTION_DEV_v1 Colab archives."""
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Package Stage 3D MODEL_SELECTION_DEV_v1 archives.")
    ap.add_argument("--run-dir", type=Path, default=Path("outputs/stage3d_model_selection/run_001"))
    ap.add_argument("--private-only", action="store_true", help="Rebuild only the private scoring ZIP after human review.")
    args = ap.parse_args(argv)

    run_dir = args.run_dir if args.run_dir.is_absolute() else (REPO_ROOT / args.run_dir)
    release_dir = run_dir / "release"
    result: dict = {}
    if not args.private_only:
        result["inference"] = build_inference_archive(run_dir, release_dir)
    result["private"] = build_private_archive(run_dir, release_dir)
    result["sums_file"] = str(write_sha256sums(release_dir))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
