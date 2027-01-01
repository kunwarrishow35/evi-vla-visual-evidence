"""Launch the localhost two-mode blind review server for the 48-item Stage 4A T6 panel."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.supervision.review_app_v2 import create_two_mode_server  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4A localhost two-mode blind review app.")
    ap.add_argument("--run-dir", type=Path, default=REPO_ROOT / "outputs/stage4a_supervision/run_001")
    ap.add_argument("--reviewer", choices=["A", "B", "adjudication"], default="A")
    ap.add_argument("--port", type=int, default=8767)
    args = ap.parse_args()

    rdir = args.run_dir if args.run_dir.is_absolute() else (REPO_ROOT / args.run_dir)
    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT)
    srv = create_two_mode_server(
        host="127.0.0.1",
        port=args.port,
        manifest_path=rdir / "evaluation/review_manifest_48.json",
        private_lineage_csv=rdir / "private/eval_panel_lineage_48.csv",
        stage4a_root=rdir,
        raw_dataset_root=active["paths"]["raw_dataset_root"],
        reviews_root=rdir / "review",
        reviewer=args.reviewer,
    )
    print(f"EVI-VLA Two-Mode Blind Review running for Reviewer {args.reviewer} at http://127.0.0.1:{args.port}/", flush=True)
    print(f"Annotations saved atomically under: {(rdir / 'review' / ('adjudication' if args.reviewer == 'adjudication' else f'reviewer_{args.reviewer}')).resolve()}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped cleanly.", flush=True)
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
