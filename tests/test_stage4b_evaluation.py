"""Focused regression tests for Stage 4B (audit, matched-24, delta-24, combined-48, Notebook 05)."""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.supervision.stage4b import (  # noqa: E402
    DELTA_ZIP_NAME,
    MODEL_REVISION,
    PROMPT_SHA256,
    audit_and_snapshot_reviews,
    evaluate_combined_48,
)


class TestStage4BEvaluation(unittest.TestCase):
    def test_01_audit_detects_missing_invalid_revised_and_unresolved(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s4a = root / "s4a"
            out = root / "out"
            for sub in ("evaluation/frames/ev_1", "evaluation/frames/ev_2", "evaluation/frames/ev_3", "private", "review/reviewer_A", "review/reviewer_B", "review/adjudication"):
                (s4a / sub).mkdir(parents=True)
            out.mkdir()
            items = []
            lin_rows = []
            for idx in (1, 2, 3):
                rid = f"ev_{idx}"
                frels = []
                for s in range(1, 17):
                    fp = s4a / f"evaluation/frames/{rid}/f_{s:02d}.jpg"
                    Image.new("RGB", (16, 16)).save(fp)
                    frels.append(fp.relative_to(s4a).as_posix())
                items.append({"review_id": rid, "num_frames": 16, "frames": frels, "frame_pts_sec": [float(i) for i in range(16)], "duration_sec": 15.0})
                lin_rows.append({
                    "review_id": rid, "input_id": f"tq_{idx}", "scenario_key": f"sc_{idx}",
                    "view_type": "overhead_view", "scene_kind": "staged", "exposure_subset": "fresh",
                    "has_frozen_qwen3_pred": "True",
                })
            (s4a / "evaluation/review_manifest_48.json").write_text(json.dumps({"items": items}), encoding="utf-8")
            with (s4a / "private/eval_panel_lineage_48.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(lin_rows[0].keys()))
                w.writeheader(); w.writerows(lin_rows)
            dev_m = root / "dev.csv"
            with dev_m.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["scenario_key"])
                w.writeheader()
                for idx in (1, 2, 3):
                    w.writerow({"scenario_key": f"sc_{idx}"})
            # ev_1 valid & revised; ev_2 unresolved; ev_3 missing; ev_bad invalid stance
            (s4a / "review/reviewer_A/ev_1.json").write_text(json.dumps({
                "review_id": "ev_1", "reviewer": "A", "representation": "T6", "stance": "supports",
                "unresolved": False, "saved_at_utc": "2027-01-01T00:00:00+00:00",
                "initial_blinded_stance": "not_visible", "history": [{"stance": "not_visible"}],
            }), encoding="utf-8")
            (s4a / "review/reviewer_A/ev_2.json").write_text(json.dumps({
                "review_id": "ev_2", "reviewer": "A", "representation": "T6", "stance": None,
                "unresolved": True, "saved_at_utc": "2027-01-01T00:00:00+00:00",
            }), encoding="utf-8")
            (s4a / "review/reviewer_A/ev_bad.json").write_text(json.dumps({
                "review_id": "ev_bad", "reviewer": "A", "representation": "T6", "stance": "maybe",
                "unresolved": False, "saved_at_utc": "2027-01-01T00:00:00+00:00",
            }), encoding="utf-8")
            res = audit_and_snapshot_reviews(stage4a_dir=s4a, out_dir=out, active_cfg={"active_split_version": "v2.1", "paths": {"development_manifest": dev_m}})
            c = res["summary"]["counts"]
            self.assertEqual(c["EXPECTED_ITEMS"], 3)
            self.assertEqual(c["VALID_SUBMISSIONS"], 2)
            self.assertEqual(c["RESOLVED_ITEMS"], 1)
            self.assertEqual(c["UNRESOLVED_ITEMS"], 1)
            self.assertEqual(c["MISSING_ITEMS"], 1)
            self.assertEqual(c["UNEXPECTED_ITEMS"], 1)
            self.assertEqual(c["REVISED_ITEMS"], 1)
            self.assertEqual(c["INDEPENDENTLY_DOUBLE_REVIEWED_ITEMS"], 0)
            self.assertEqual(res["summary"]["reviewer_b_pending_count"], 3)

    def test_02_combined_48_rejects_overlap_and_missing_coverage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "evaluation").mkdir(); (root / "private").mkdir(); (root / "review/reviewer_A").mkdir(parents=True)
            items = [{"review_id": f"r{i}"} for i in range(48)]
            (root / "evaluation/review_manifest_48.json").write_text(json.dumps({"items": items}), encoding="utf-8")
            lin_p = root / "private/eval_panel_lineage_48.csv"
            with lin_p.open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["review_id", "input_id", "scenario_key", "view_type", "exposure_subset"])
                w.writeheader()
                for i in range(48):
                    w.writerow({"review_id": f"r{i}", "input_id": f"i{i}", "scenario_key": f"s{i // 2}", "view_type": "overhead_view" if i % 2 == 0 else "vehicle_view", "exposure_subset": "dev"})
                    (root / f"review/reviewer_A/r{i}.json").write_text(json.dumps({"review_id": f"r{i}", "stance": ["supports", "contradicts", "not_visible"][i % 3], "unresolved": False}), encoding="utf-8")

            orig_p = root / "orig.jsonl"
            delta_p = root / "delta.jsonl"
            orig_rows = [{"input_id": f"i{i}", "config_id": "T6", "status": "OK", "predicted_stance": ["supports", "contradicts", "not_visible"][i % 3]} for i in range(24)]
            delta_rows = [{"input_id": f"i{i}", "config_id": "T6", "status": "OK", "predicted_stance": ["supports", "contradicts", "not_visible"][i % 3]} for i in range(24, 48)]
            orig_p.write_text("\n".join(json.dumps(r) for r in orig_rows) + "\n", encoding="utf-8")
            delta_p.write_text("\n".join(json.dumps(r) for r in delta_rows) + "\n", encoding="utf-8")

            # Valid 48/48 provisional run
            res = evaluate_combined_48(
                lineage_csv=lin_p, reviews_root=root / "review",
                original_pred_path=orig_p, delta_pred_path=delta_p,
                expected_orig_sha256=None, expected_delta_sha256=None,
            )
            self.assertEqual(res["evaluation_label"], "PROVISIONAL_COMBINED_48")
            self.assertEqual(res["combined_predictions_count"], 48)
            self.assertEqual(res["primary_scenario_weighted"]["accuracy"], 1.0)
            self.assertEqual(res["primary_scenario_weighted"]["macro_f1"], 1.0)
            self.assertEqual(res["g1_gate"]["status"], "PENDING_G1_PREREQUISITES")

            # Reject overlap
            bad_d = root / "bad_delta.jsonl"
            bad_d.write_text("\n".join(json.dumps(r) for r in ([orig_rows[0]] + delta_rows[1:])) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_combined_48(lineage_csv=lin_p, reviews_root=root / "review", original_pred_path=orig_p, delta_pred_path=bad_d, expected_orig_sha256=None)

            # Reject missing coverage
            short_d = root / "short_delta.jsonl"
            short_d.write_text("\n".join(json.dumps(r) for r in delta_rows[:-1]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                evaluate_combined_48(lineage_csv=lin_p, reviews_root=root / "review", original_pred_path=orig_p, delta_pred_path=short_d, expected_orig_sha256=None)

    def test_03_real_stage4b_release_and_notebook05(self) -> None:
        rdir = REPO_ROOT / "outputs/stage4b_baseline_evaluation/run_001"
        nb_p = REPO_ROOT / "notebooks/05_evi_vla_qwen3_t6_delta_evaluation.ipynb"
        if not (rdir / "release" / DELTA_ZIP_NAME).is_file() or not nb_p.is_file():
            self.skipTest("Stage 4B release or Notebook 05 not yet built")

        zp = rdir / "release" / DELTA_ZIP_NAME
        zsha = hashlib.sha256(zp.read_bytes()).hexdigest()
        with zipfile.ZipFile(zp, "r") as zf:
            names = zf.namelist()
            self.assertIn("inputs/t6_delta_24.jsonl", names)
            self.assertIn("runtime/qwen3_runtime.py", names)
            rows = [json.loads(ln) for ln in zf.read("inputs/t6_delta_24.jsonl").decode("utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(rows), 24)
            self.assertEqual(sum(1 for r in rows if r.get("is_smoke")), 2)

        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 9)
        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        for c in code_cells:
            src = "".join(c["source"])
            ast.parse(src)
            compile(src, f"nb05_{c['id']}", "exec")
        self.assertIn(zsha, all_code)
        self.assertIn(MODEL_REVISION, all_code)
        self.assertIn(PROMPT_SHA256, all_code)
        self.assertIn("RUN_REMAINING = False", "".join(code_cells[6]["source"]))
        self.assertNotIn("C:\\", all_code)
        for mk in ("STAGE4B_INPUTS_OK", "STAGE4B_MODEL_READY", "STAGE4B_PREFLIGHT_OK", "STAGE4B_SMOKE_OK", "STAGE4B_DELTA_INFERENCE_COMPLETE"):
            self.assertIn(mk, all_code)


if __name__ == "__main__":
    unittest.main()
