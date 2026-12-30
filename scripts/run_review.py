"""Start local localhost-only blind single-camera review browser UI.

Requires an explicit panel CSV validated against ``configs/active_dataset.json``
(active split version ``v2.1``). Retired Stage 2A v1 panels are rejected.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset, validate_active_panel  # noqa: E402
from evi_vla.review.server import create_server  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run local blind review server on 127.0.0.1.")
    parser.add_argument("--active-config", type=Path, default=Path("configs/active_dataset.json"))
    parser.add_argument("--panel-csv", type=Path, required=True, help="Path to a v2.1-compatible review panel CSV.")
    parser.add_argument("--panel-name", type=str, default="active_panel")
    parser.add_argument("--reviews-root", type=Path, default=Path("outputs/stage2a3_final_splits/reviews"))
    parser.add_argument("--reviewer", choices=("A", "B", "adjudication"), required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)

    active = load_active_dataset(args.active_config, repo_root=REPO_ROOT)
    validate_active_panel(args.panel_csv, active=active)
    stage1b_dir = active["paths"]["frame_pack_dir"]

    sub = "adjudication" if args.reviewer == "adjudication" else f"reviewer_{args.reviewer}"
    reviewer_dir = args.reviews_root / sub

    server = create_server(
        host="127.0.0.1",
        port=args.port,
        reviewer=args.reviewer,
        panel_name=args.panel_name,
        panel_csv=args.panel_csv,
        stage1b_dir=stage1b_dir,
        reviewer_dir=reviewer_dir,
    )
    print(f"Blind review server running at http://127.0.0.1:{args.port}/ (Reviewer {args.reviewer}, panel {args.panel_name}, split v2.1)")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
