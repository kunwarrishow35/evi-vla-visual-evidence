"""Launch simplified localhost-only blind human review UI for Stage 3D LOW/HIGH pairs."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.model_selection.review_app import create_simplified_review_server  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run simplified blind LOW/HIGH review server on 127.0.0.1.")
    ap.add_argument("--run-dir", type=Path, default=Path("outputs/stage3d_model_selection/run_001"))
    ap.add_argument("--reviewer", choices=("A", "B", "adjudication"), required=True)
    ap.add_argument("--port", type=int, default=8766)
    args = ap.parse_args(argv)

    run_dir = args.run_dir if args.run_dir.is_absolute() else (REPO_ROOT / args.run_dir)
    manifest_p = run_dir / "review/review_manifest.json"
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Missing review manifest: {manifest_p}")
    sub = "adjudication" if args.reviewer == "adjudication" else f"reviewer_{args.reviewer}"
    reviewer_dir = run_dir / "review/submissions" / sub

    server = create_simplified_review_server(
        host="127.0.0.1",
        port=args.port,
        manifest_path=manifest_p,
        run_root=run_dir,
        reviewer_dir=reviewer_dir,
        reviewer=args.reviewer,
    )
    print(f"Simplified blind review UI running at http://127.0.0.1:{args.port}/ (Reviewer {args.reviewer})")
    print("LOW-resolution review is strictly gated before HIGH-resolution pairs. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping review server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
