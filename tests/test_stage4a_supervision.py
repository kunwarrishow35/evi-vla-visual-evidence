"""Focused automated tests for Stage 4A (panel, review app, FIT/DEV isolation, evaluator & G1)."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from evi_vla.supervision.evaluator import evaluate_predictions_against_reviews, load_predictions_verified  # noqa: E402
from evi_vla.supervision.review_app_v2 import (  # noqa: E402
    TwoModeReviewStore,
    compute_agreement_and_export,
    create_two_mode_server,
)


def _make_fixture(root: Path) -> dict[str, Path]:
    (root / "evaluation/frames/ev_1").mkdir(parents=True)
    (root / "evaluation/frames/ev_2").mkdir(parents=True)
    (root / "raw").mkdir(parents=True)
    (root / "private").mkdir(parents=True)
    (root / "review").mkdir(parents=True)

    frames_1, frames_2 = [], []
    for i in range(1, 5):
        p1 = root / f"evaluation/frames/ev_1/frame_{i:02d}.jpg"
        p2 = root / f"evaluation/frames/ev_2/frame_{i:02d}.jpg"
        Image.new("RGB", (64, 36), (i * 20, 0, 0)).save(p1)
        Image.new("RGB", (64, 36), (0, i * 20, 0)).save(p2)
        frames_1.append(p1.relative_to(root).as_posix())
        frames_2.append(p2.relative_to(root).as_posix())

    (root / "raw/v1.mp4").write_bytes(b"0123456789ABCDEF" * 4)
    (root / "raw/v2.mp4").write_bytes(b"FEDCBA9876543210" * 4)

    manifest = {
        "panel_id": "test_panel",
        "representation": "T6_FULL_VIDEO_16_HIGH",
        "items": [
            {"review_id": "ev_1", "num_frames": 4, "resolution": [64, 36], "frames": frames_1, "frame_pts_sec": [0.0, 1.0, 2.0, 3.0], "duration_sec": 4.0, "hypothesis_text": "H"},
            {"review_id": "ev_2", "num_frames": 4, "resolution": [64, 36], "frames": frames_2, "frame_pts_sec": [0.0, 1.0, 2.0, 3.0], "duration_sec": 4.0, "hypothesis_text": "H"},
        ],
    }
    mp = root / "evaluation/review_manifest_48.json"
    mp.write_text(json.dumps(manifest), encoding="utf-8")

    lin_p = root / "private/eval_panel_lineage_48.csv"
    with lin_p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["review_id", "input_id", "scenario_key", "view_type", "rel_video_path"])
        w.writeheader()
        w.writerow({"review_id": "ev_1", "input_id": "tq_1", "scenario_key": "sc_A", "view_type": "overhead_view", "rel_video_path": "raw/v1.mp4"})
        w.writerow({"review_id": "ev_2", "input_id": "tq_2", "scenario_key": "sc_B", "view_type": "vehicle_view", "rel_video_path": "raw/v2.mp4"})
    return {"manifest": mp, "lineage": lin_p, "raw": root / "raw", "reviews": root / "review"}


class TestStage4ASupervision(unittest.TestCase):
    def test_01_two_mode_gating_blinding_history_and_http_range(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_fixture(root)
            srv = create_two_mode_server(
                host="127.0.0.1", port=0,
                manifest_path=fx["manifest"], private_lineage_csv=fx["lineage"],
                stage4a_root=root, raw_dataset_root=root, reviews_root=fx["reviews"], reviewer="A",
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                # 1. Public list is strictly blinded (no video path / scenario / stance prediction)
                items_raw = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/items").read().decode("utf-8")
                for bad in ("sc_A", "sc_B", "v1.mp4", "overhead_view", "predicted_stance", "tq_1"):
                    self.assertNotIn(bad, items_raw)

                # 2. Mode B video locked BEFORE Mode A save (403 Forbidden)
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/api/video/ev_1")
                self.assertEqual(ctx.exception.code, 403)

                # 3. Mode A frame accessible
                self.assertGreater(len(urllib.request.urlopen(f"http://127.0.0.1:{port}/api/frame/ev_1/0").read()), 10)

                # 4. Save Mode A blinded decision
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/save",
                    data=json.dumps({"review_id": "ev_1", "stance": "not_visible", "unresolved": False, "observation": "distant"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                self.assertEqual(json.loads(urllib.request.urlopen(req).read())["ok"], True)

                # 5. Mode B unlocked + HTTP 206 Range streaming works
                vreq = urllib.request.Request(f"http://127.0.0.1:{port}/api/video/ev_1", headers={"Range": "bytes=0-15"})
                with urllib.request.urlopen(vreq) as vr:
                    self.assertEqual(vr.status, 206)
                    self.assertEqual(len(vr.read()), 16)

                # 6. Context flag NEVER alters Mode A blinded stance
                freq = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/context_flag",
                    data=json.dumps({"review_id": "ev_1", "full_video_revealed_absent_action": True}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                self.assertTrue(json.loads(urllib.request.urlopen(freq).read())["ok"])

                # 7. Editing keeps initial_blinded_stance & revision history
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/api/save",
                    data=json.dumps({"review_id": "ev_1", "stance": "supports", "unresolved": False, "observation": "edit"}).encode(),
                    headers={"Content-Type": "application/json"},
                )
                urllib.request.urlopen(req2)
                saved = json.loads((fx["reviews"] / "reviewer_A/ev_1.json").read_text(encoding="utf-8"))
                self.assertEqual(saved["initial_blinded_stance"], "not_visible")
                self.assertEqual(saved["stance"], "supports")
                self.assertEqual(len(saved["history"]), 1)
                self.assertTrue(saved["full_video_revealed_absent_action"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_02_reviewer_isolation_agreement_kappa_and_adjudication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_fixture(root)
            st_a = TwoModeReviewStore(manifest_path=fx["manifest"], private_lineage_csv=fx["lineage"], stage4a_root=root, raw_dataset_root=root, reviews_root=fx["reviews"], reviewer="A")
            st_b = TwoModeReviewStore(manifest_path=fx["manifest"], private_lineage_csv=fx["lineage"], stage4a_root=root, raw_dataset_root=root, reviews_root=fx["reviews"], reviewer="B")
            st_j = TwoModeReviewStore(manifest_path=fx["manifest"], private_lineage_csv=fx["lineage"], stage4a_root=root, raw_dataset_root=root, reviews_root=fx["reviews"], reviewer="adjudication")
            st_a.save_mode_a(review_id="ev_1", stance="supports", unresolved=False)
            st_a.save_mode_a(review_id="ev_2", stance="contradicts", unresolved=False)
            # Reviewer B cannot see Reviewer A records
            self.assertFalse(st_b.list_public_items()[0]["saved"])
            st_b.save_mode_a(review_id="ev_1", stance="supports", unresolved=False)
            st_b.save_mode_a(review_id="ev_2", stance="not_visible", unresolved=False)

            ag = compute_agreement_and_export(fx["manifest"], fx["reviews"])
            self.assertEqual(ag["joint_ab_count"], 2)
            self.assertEqual(ag["raw_agreement_rate"], 0.5)
            self.assertEqual(ag["disagreement_count"], 1)
            self.assertIsNotNone(ag["cohens_kappa"])
            self.assertFalse(ag["human_adjudication_complete"])

            st_j.save_mode_a(review_id="ev_2", stance="contradicts", unresolved=False)
            ag2 = compute_agreement_and_export(fx["manifest"], fx["reviews"])
            self.assertTrue(ag2["human_adjudication_complete"])

    def test_03_evaluator_hash_duplicate_unresolved_and_pending(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fx = _make_fixture(root)
            # 1. Pending human labels
            res_p = evaluate_predictions_against_reviews(lineage_csv=fx["lineage"], reviews_root=fx["reviews"], predictions_path=None)
            self.assertEqual(res_p["status"], "EVALUATION_PENDING_HUMAN_LABELS")

            # 2. Write predictions & verify hash + duplicate rejection
            pred_p = root / "predictions.jsonl"
            p_bytes = (
                json.dumps({"input_id": "tq_1", "config_id": "T6", "status": "OK", "predicted_stance": "supports"}) + "\n"
                + json.dumps({"input_id": "tq_2", "config_id": "T6", "status": "OK", "predicted_stance": "contradicts"}) + "\n"
            ).encode("utf-8")
            pred_p.write_bytes(p_bytes)
            sha = hashlib.sha256(p_bytes).hexdigest()
            with self.assertRaises(ValueError):
                load_predictions_verified(pred_p, expected_sha256="0" * 64)

            dup_p = root / "dup.jsonl"
            dup_p.write_bytes(p_bytes + json.dumps({"input_id": "tq_1", "config_id": "T6", "status": "OK", "predicted_stance": "supports"}).encode("utf-8") + b"\n")
            with self.assertRaises(ValueError):
                load_predictions_verified(dup_p, expected_sha256=None)

            # 3. Unresolved excluded from denominator
            st_a = TwoModeReviewStore(manifest_path=fx["manifest"], private_lineage_csv=fx["lineage"], stage4a_root=root, raw_dataset_root=root, reviews_root=fx["reviews"], reviewer="A")
            st_a.save_mode_a(review_id="ev_1", stance="supports", unresolved=False)
            st_a.save_mode_a(review_id="ev_2", stance=None, unresolved=True)
            res_e = evaluate_predictions_against_reviews(lineage_csv=fx["lineage"], reviews_root=fx["reviews"], predictions_path=pred_p, expected_pred_sha256=sha)
            self.assertEqual(res_e["status"], "EVALUATED")
            self.assertEqual(res_e["evaluated_joined"], 1)
            self.assertEqual(res_e["unresolved_excluded"], 1)
            self.assertEqual(res_e["ordinary_metrics"]["accuracy"], 1.0)
            self.assertEqual(res_e["g1_gate"]["status"], "PENDING_G1_PREREQUISITES")

    def test_04_real_stage4a_run_001_isolation_and_counts(self) -> None:
        rdir = REPO_ROOT / "outputs/stage4a_supervision/run_001"
        if not (rdir / "evaluation/review_manifest_48.json").is_file():
            self.skipTest("Stage 4A run_001 not yet generated")
        man = json.loads((rdir / "evaluation/review_manifest_48.json").read_text(encoding="utf-8"))
        self.assertEqual(man["total_items"], 48)
        self.assertEqual(len(man["items"]), 48)
        # Ensure zero answer/prediction/path leakage in blind public manifest
        raw_txt = (rdir / "evaluation/review_manifest_48.json").read_text(encoding="utf-8")
        for bad in ("staged", "normal_trimmed", "overhead_view", "vehicle_view", "predicted_stance", "2023", "SN"):
            self.assertNotIn(bad, raw_txt)
        # Ensure FIT and DEV are strictly disjoint
        dev_lin = list(csv.DictReader((rdir / "private/eval_panel_lineage_48.csv").open(encoding="utf-8")))
        fit_c = list(csv.DictReader((rdir / "training_candidates/fit_candidates_128.csv").open(encoding="utf-8")))
        dev_sc = {r["scenario_key"] for r in dev_lin}
        fit_sc = {r["scenario_key"] for r in fit_c}
        self.assertEqual(len(dev_sc), 24)
        self.assertEqual(len(dev_lin), 48)
        self.assertTrue(dev_sc.isdisjoint(fit_sc))
        self.assertEqual(sum(1 for r in dev_lin if r["has_frozen_qwen3_pred"] == "True"), 24)
        # Ensure AI provisional FIT records (fc_*) never enter DEV reviewer_A/B
        valid_ev_ids = {it["review_id"] for it in man["items"]}
        for sub in ("review/reviewer_A", "review/reviewer_B"):
            for fp in (rdir / sub).glob("*.json"):
                self.assertIn(fp.stem, valid_ev_ids, f"Non-panel record found in {sub}: {fp.name}")
                self.assertFalse(fp.stem.startswith("fc_"), f"FIT AI record leaked into {sub}: {fp.name}")
                obj = json.loads(fp.read_text(encoding="utf-8"))
                self.assertNotIn("ai_assisted_fit_pilot", str(obj))


if __name__ == "__main__":
    unittest.main()
