"""One CLI to execute Stage 4B Phases A–E and write concise reports + delta-24 ZIP."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.supervision.stage4b import (  # noqa: E402
    MODEL_ID,
    MODEL_REVISION,
    audit_and_snapshot_reviews,
    build_delta24_release,
    evaluate_matched_24,
)


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _allocate_out_dir(req: Path) -> Path:
    if not req.exists():
        return req
    for idx in range(2, 100):
        cand = req.parent / f"run_{idx:03d}"
        if not cand.exists():
            return cand
    raise RuntimeError(f"No unused run dir under {req.parent}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Run Stage 4B audit, matched-24 eval, and delta-24 pack.")
    ap.add_argument("--stage4a", type=Path, default=REPO_ROOT / "outputs/stage4a_supervision/run_001")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/stage4b_baseline_evaluation/run_001")
    args = ap.parse_args()

    s4a = args.stage4a if args.stage4a.is_absolute() else (REPO_ROOT / args.stage4a)
    out = _allocate_out_dir(args.out if args.out.is_absolute() else (REPO_ROOT / args.out))
    for sub in ("audit", "evaluation", "release", "reports"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT)
    pred_p = s4a / "evaluation/imported_predictions/predictions.jsonl"
    audit = audit_and_snapshot_reviews(stage4a_dir=s4a, out_dir=out, active_cfg=active)
    m24 = evaluate_matched_24(
        valid_a=audit["valid_a"],
        lin_by_rid=audit["lin_by_rid"],
        pred_path=pred_p,
        out_dir=out,
    )
    rel = build_delta24_release(
        stage4a_dir=s4a,
        out_dir=out,
        runtime_py_path=REPO_ROOT / "src/evi_vla/qwen3_spatiotemporal/runtime.py",
        existing_pred_path=pred_p,
    )

    sw = m24["primary_scenario_weighted"]
    uw = m24["unweighted_camera_level"]
    ac = audit["summary"]["counts"]
    md = [
        "# Stage 4B — Annotation Audit & Provisional Qwen3-VL-4B Baseline Report",
        "",
        f"- **Model**: `{MODEL_ID}` @ `{MODEL_REVISION}` (4-bit NF4 double-quant, FP16 compute, SDPA)",
        f"- **Annotation provenance**: Panel-level AI assistance disclosed; item-level status unknown; Reviewer B pending.",
        "",
        "## Phase A — Annotation Counts",
        *(f"- `{k}`: `{v}`" for k, v in ac.items()),
        "",
        "## Phase B — Submitted Stance Distribution (48 items)",
        f"- Counts: `{audit['summary']['distribution']}` | `%`: `{audit['summary']['distribution_pct']}`",
        f"- By view: `{audit['summary']['by_view']}`",
        f"- Cross-camera scenarios same/diff: `{audit['summary']['cross_camera_scenarios_same_stance']}` / `{audit['summary']['cross_camera_scenarios_diff_stance']}`",
        "",
        "## Phase D — `PROVISIONAL_REVIEWER_A_MATCHED24`",
        f"- Eligible matched: `{m24['eligible_matched_items']}` (unresolved excluded: `{m24['unresolved_excluded']}`)",
        f"- **Scenario-weighted**: acc=`{sw['accuracy']}`, macro-F1=`{sw['macro_f1']}`, balanced_acc=`{sw['balanced_accuracy']}`",
        f"- **Unweighted**: acc=`{uw['accuracy']}`, macro-F1=`{uw['macro_f1']}`, balanced_acc=`{uw['balanced_accuracy']}`",
        f"- Per-class (weighted): `{sw['per_class']}`",
        f"- Confusion matrix (raw, `[supports, contradicts, not_visible]`): `{sw['confusion_matrix_raw']}`",
        f"- Error categories: `{m24['error_category_counts']}`",
        "",
        "## Phase E — Delta-24 Release",
        f"- ZIP: `{Path(rel['zip_path']).name}` (`{rel['size_bytes']}` B, SHA-256 `{rel['zip_sha256']}`)",
        f"- Smoke IDs (counted in 24): `{rel['smoke_input_ids']}`",
        "",
        "## G1 Status & Caveat",
        "- **G1 INCOMPLETE**: Pending (1) Reviewer B independent review of first 20 + disputes, (2) delta-24 Colab predictions, (3) FIT-fitted strongest nonvisual baseline, and (4) scenario-disjoint matched swapped-video control.",
    ]
    (out / "reports/stage4b_report.md").write_bytes(("\n".join(md) + "\n").encode("utf-8"))

    chk_lines = [
        f"{_sha(p)}  {p.relative_to(out).as_posix()}"
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "checksums.sha256"
    ]
    (out / "checksums.sha256").write_bytes(("\n".join(chk_lines) + "\n").encode("utf-8"))

    print(json.dumps({
        "status": "OK",
        "out_dir": str(out),
        "audit_counts": ac,
        "distribution": audit["summary"]["distribution"],
        "by_view": audit["summary"]["by_view"],
        "matched24_weighted": sw,
        "matched24_unweighted": uw,
        "matched24_by_view": m24["by_view_unweighted"],
        "matched24_errors": m24["error_category_counts"],
        "margin_stats": m24["score_margin_descriptive_uncalibrated"],
        "release": rel,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
