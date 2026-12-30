"""Automated tests for Stage 2A — Overrides, Splits, Panels, Agreement & Blind Review Server."""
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
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.annotation_overrides import apply_annotation_overrides  # noqa: E402
from evi_vla.data.panel_selection import build_development_panels  # noqa: E402
from evi_vla.data.splits import build_scenario_splits  # noqa: E402
from evi_vla.review.agreement import cohens_kappa, compare_submissions, export_score_py_gold_csv  # noqa: E402
from evi_vla.review.schema import empty_review_record, validate_review_record  # noqa: E402
from evi_vla.review.server import create_server  # noqa: E402
from evi_vla.review.storage import ReviewStore  # noqa: E402


def _make_synthetic_dataset(n_staged: int = 12, n_norm: int = 8) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    scs, anns, wins, vids, frs = [], [], [], [], []
    # Train staged
    for i in range(n_staged):
        sk = f"train/20230707_{i}_SN_T1"
        scs.append({"scenario_key": sk, "split": "train", "original_scenario_id": f"20230707_{i}_SN_T1", "scene_kind": "staged"})
        anns.append({"family": "caption", "view_group": "overhead_view", "scenario_key": sk, "native_scenario_ref": f"st_{i}"})
        vk = f"vid::{sk}/overhead_view/cam1"
        vids.append({"video_key": vk, "scenario_key": sk, "view_type": "overhead_view", "sha256": f"sha_st_{i}"})
        for p in range(5):
            cid = f"c_{hashlib.sha256(f'{sk}_{p}'.encode()).hexdigest()[:16]}"
            wins.append({
                "opaque_case_id": cid, "window_key": f"win::{sk}::p{p}", "video_key": vk,
                "scenario_key": sk, "split": "train", "scene_kind": "staged",
                "view_type": "overhead_view" if i % 2 == 0 else "vehicle_view", "camera_id": "cam1",
                "native_phase_id": str(p), "native_start_sec": str(p * 2.0), "native_end_sec": str(p * 2.0 + 1.5),
                "original_duration_sec": "1.5", "extraction_status": "EXTRACTED",
            })
            for sl in range(1, 9):
                frs.append({"opaque_case_id": cid, "slot_1based": str(sl), "source_frame_index": str(p * 30 + sl), "mean_brightness": "110.0", "sharpness_lap_var": "1400.0", "file_sha256": f"f_{cid}_{sl}"})
    # Train normal_trimmed with shared recording group pair!
    for i in range(n_norm):
        sk = f"train/normal_trimmed/n_{i}"
        gid = f"grp_{i // 2}" if i < 4 else f"grp_{i}"
        scs.append({"scenario_key": sk, "split": "train", "original_scenario_id": f"n_{i}", "scene_kind": "normal_trimmed"})
        anns.append({"family": "caption", "view_group": "overhead_view", "scenario_key": sk, "native_scenario_ref": gid})
        vk = f"vid::{sk}/overhead_view/cam1"
        vids.append({"video_key": vk, "scenario_key": sk, "view_type": "overhead_view", "sha256": f"sha_n_{i}"})
        for p in range(3):
            cid = f"c_{hashlib.sha256(f'{sk}_{p}'.encode()).hexdigest()[:16]}"
            wins.append({
                "opaque_case_id": cid, "window_key": f"win::{sk}::p{p}", "video_key": vk,
                "scenario_key": sk, "split": "train", "scene_kind": "normal_trimmed",
                "view_type": "overhead_view" if i % 2 == 0 else "vehicle_view", "camera_id": "cam1",
                "native_phase_id": str(p), "native_start_sec": str(p * 1.5), "native_end_sec": str(p * 1.5 + 0.8),
                "original_duration_sec": "0.8", "extraction_status": "EXTRACTED",
            })
            for sl in range(1, 9):
                frs.append({"opaque_case_id": cid, "slot_1based": str(sl), "source_frame_index": str(p * 20 + sl), "mean_brightness": "135.0", "sharpness_lap_var": "2000.0", "file_sha256": f"f_{cid}_{sl}"})
    # Val scenario
    scs.append({"scenario_key": "val/v_0", "split": "val", "original_scenario_id": "v_0", "scene_kind": "staged"})
    vids.append({"video_key": "vid::val/v_0/overhead_view/cam1", "scenario_key": "val/v_0", "view_type": "overhead_view", "sha256": "sha_val_0"})
    return scs, anns, wins, vids, frs


class TestStage2A(unittest.TestCase):
    def test_01_deterministic_group_aware_splits(self) -> None:
        scs, anns, wins, vids, frs = _make_synthetic_dataset()
        quotas = {"FIT": {"staged": 6, "normal_trimmed": 4}, "DEVELOPMENT": {"staged": 4, "normal_trimmed": 2}, "CALIBRATION": {"staged": 2, "normal_trimmed": 2}}
        a1, i1 = build_scenario_splits(scenario_rows=scs, annotation_rows=anns, extracted_windows=wins, video_rows=vids, frame_rows=frs, seed=42, quotas=quotas)
        a2, i2 = build_scenario_splits(scenario_rows=scs, annotation_rows=anns, extracted_windows=wins, video_rows=vids, frame_rows=frs, seed=42, quotas=quotas)
        self.assertEqual(a1, a2)
        self.assertTrue(i1["quotas_exact_match"])
        self.assertEqual(i1["within_train_recording_group_overlaps"], [])
        self.assertEqual(i1["unassigned_extracted_windows"], 0)
        self.assertEqual(i1["cross_split_video_sha256_overlaps"], [])
        self.assertEqual(i1["cross_split_frame_sha256_overlaps"], [])
        self.assertEqual(sum(1 for a in a1 if a["research_split"] == "LOCKED_VALIDATION"), 1)

    def test_02_panel_construction_and_subsets(self) -> None:
        scs, anns, wins, vids, frs = _make_synthetic_dataset()
        dev_scs = {s["scenario_key"] for s in scs if s["split"] == "train"}
        res = build_development_panels(dev_scenario_keys=dev_scs, extracted_windows=wins, frame_rows=frs, seed=42)
        d_rows = res["development_48"]
        p_rows = res["pilot_20"]
        g_rows = res["diagnostic_12"]
        # Max 2 per scenario
        from collections import Counter
        self.assertTrue(all(v <= 2 for v in Counter(r["scenario_key"] for r in d_rows).values()))
        # Pilot & diagnostic are subsets of dev panel
        d_ids = {r["opaque_case_id"] for r in d_rows}
        self.assertTrue({r["opaque_case_id"] for r in p_rows}.issubset(d_ids))
        self.assertTrue({r["opaque_case_id"] for r in g_rows}.issubset(d_ids))
        # All 5 staged phases covered
        self.assertEqual(set(res["staged_phase_coverage_dev48"].keys()), {"0", "1", "2", "3", "4"})

    def test_03_annotation_override_hash_check(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            rel = "annotations/bbox_annotated/pedestrian/train/sc/overhead_view/f_vehile_view_bbox.json"
            fp = d / rel
            fp.parent.mkdir(parents=True)
            fp.write_text('{"annotations":[]}', encoding="utf-8")
            real_sha = hashlib.sha256(fp.read_bytes()).hexdigest()

            ov_ok = d / "ov_ok.json"
            ov_ok.write_text(json.dumps({"override_version": "v1", "overrides": [{
                "override_id": "o1", "original_rel_path": rel, "annotation_family": "bbox_pedestrian",
                "scenario_key": "train/sc", "corrected_target_video_key": "vid::train/sc/vehicle_view/vehicle_view",
                "original_sha256": real_sha, "status": "VISUALLY_SUPPORTED_ALIAS", "human_signoff": "not_recorded",
            }]}), encoding="utf-8")
            ann_rows = [{"rel_path": rel, "scenario_key": "train/sc", "sha256": real_sha}]
            bb_rows = [{"category": "pedestrian", "video_key": "vid::train/sc/vehicle_view/vehicle_view", "rel_bbox_path": "", "mapping_status": "AMBIGUOUS", "evidence": ""}]
            eff, log = apply_annotation_overrides(bbox_mapping_rows=bb_rows, annotation_rows=ann_rows, overrides_path=ov_ok, raw_root=d)
            self.assertEqual(log["applied_count"], 1)
            self.assertEqual(eff[0]["effective_status"], "VISUALLY_SUPPORTED_ALIAS")

            # Tampered hash must be rejected
            ov_bad = d / "ov_bad.json"
            ov_bad.write_text(json.dumps({"override_version": "v1", "overrides": [{
                "override_id": "o1", "original_rel_path": rel, "annotation_family": "bbox_pedestrian",
                "scenario_key": "train/sc", "corrected_target_video_key": "vid::train/sc/vehicle_view/vehicle_view",
                "original_sha256": "0" * 64, "status": "VISUALLY_SUPPORTED_ALIAS",
            }]}), encoding="utf-8")
            eff2, log2 = apply_annotation_overrides(bbox_mapping_rows=bb_rows, annotation_rows=ann_rows, overrides_path=ov_bad, raw_root=d)
            self.assertEqual(log2["applied_count"], 0)
            self.assertEqual(log2["rejected_count"], 1)
            self.assertEqual(eff2[0]["effective_status"], "AMBIGUOUS")

    def test_04_schema_validation_and_evidence_rules(self) -> None:
        r = empty_review_record("c_0123456789abcdef", "A")
        r.update({
            "ped_visible": "yes", "vehicle_or_ego_context": "yes", "interaction_visible": "yes",
            "closing": "yes", "avoidance": "no", "visible_contact": "no", "visible_clearance": "yes",
            "stance": "supports", "incident_type": "no_incident",  # invalid pair!
            "evidence_frames": [2], "reason": "test", "review_status": "submitted",
        })
        errs = validate_review_record(r, require_complete=True)
        self.assertTrue(any("invalid_stance_type_pair" in e for e in errs))
        self.assertTrue(any("temporal_motion_claim_requires_at_least_two_evidence_frames" in e for e in errs))

        # Valid complete record
        r["incident_type"] = "near_miss"
        r["evidence_frames"] = [2, 5]
        self.assertEqual(validate_review_record(r, require_complete=True), [])

    def test_05_storage_atomic_resume_and_immutable_snapshots(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            st_a = ReviewStore(Path(td) / "reviewer_A", "A")
            st_b = ReviewStore(Path(td) / "reviewer_B", "B")
            cid = "c_0123456789abcdef"
            rec = empty_review_record(cid, "A")
            rec["reason"] = "partial note"
            st_a.save_draft(rec)
            self.assertEqual(st_a.load(cid)["reason"], "partial note")
            # Reviewer B isolated
            self.assertEqual(st_b.load(cid)["reason"], "")
            # Submit creates immutable v001 then v002 without overwriting v001
            rec.update({
                "ped_visible": "no", "vehicle_or_ego_context": "yes", "interaction_visible": "no",
                "closing": "no", "avoidance": "no", "visible_contact": "no", "visible_clearance": "yes",
                "stance": "contradicts", "incident_type": "no_incident", "evidence_frames": [1], "reason": "clear empty crossing",
            })
            _, s1 = st_a.submit(rec)
            rec["reason"] = "updated wording"
            _, s2 = st_a.submit(rec)
            self.assertNotEqual(s1, s2)
            self.assertTrue(s1.is_file() and s2.is_file())
            self.assertEqual(json.loads(s1.read_text(encoding="utf-8"))["reason"], "clear empty crossing")

    def test_06_cohens_kappa_and_agreement_and_export(self) -> None:
        # Undefined cases
        k0, r0 = cohens_kappa([], [])
        self.assertIsNone(k0)
        self.assertEqual(r0, "undefined_zero_joint_cases")
        k1, r1 = cohens_kappa(["supports", "supports"], ["supports", "supports"])
        self.assertIsNone(k1)
        self.assertIn("pe_equals_1", r1)
        # Defined case
        k, rk = cohens_kappa(["supports", "contradicts", "supports", "contradicts"], ["supports", "contradicts", "contradicts", "contradicts"])
        self.assertEqual(rk, "ok")
        self.assertIsNotNone(k)

        ra = {"c1": {"stance": "supports", "incident_type": "collision", "review_status": "submitted", "ped_visible": "yes"}}
        rb = {"c1": {"stance": "supports", "incident_type": "near_miss", "review_status": "submitted", "ped_visible": "yes"}}
        cmp_res = compare_submissions(ra, rb, ["c1", "c2"])
        self.assertEqual(cmp_res["joint_reviewed_count"], 1)
        self.assertEqual(cmp_res["adjudication_queue"][0]["priority"], "HIGH")
        self.assertEqual(cmp_res["missing_reviewer_a"], ["c2"])

        with tempfile.TemporaryDirectory() as td:
            out_g = Path(td) / "gold.csv"
            with self.assertRaises(ValueError):
                export_score_py_gold_csv(
                    [{"case_id": "c1", "review_status": "unresolved", "stance": "supports", "incident_type": "collision"}],
                    {"c1": {"scenario_key": "train/s", "view_type": "overhead_view"}},
                    out_g,
                )

    def test_07_blind_review_http_server_isolation_and_path_safety(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cid = "c_abcdef0123456789"
            # Create synthetic stage1b structure
            fdir = d / "s1b/frames" / cid
            fdir.mkdir(parents=True)
            fm_rows = []
            for sl in range(1, 9):
                fp = fdir / f"frame_{sl:02d}.jpg"
                Image.new("RGB", (448, 252), (sl * 20, 100, 120)).save(fp, format="JPEG", quality=90)
                fm_rows.append({"opaque_case_id": cid, "slot_1based": str(sl), "relative_time_sec": str(sl * 0.2), "rel_frame_path": f"frames/{cid}/frame_{sl:02d}.jpg"})
            (d / "s1b/manifests").mkdir(parents=True)
            with (d / "s1b/manifests/frame_manifest.csv").open("w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=["opaque_case_id", "slot_1based", "relative_time_sec", "rel_frame_path"])
                w.writeheader()
                w.writerows(fm_rows)

            panel_csv = d / "pilot.csv"
            panel_csv.write_text(f"opaque_case_id,scenario_key\n{cid},SECRET_SCENARIO_NAME\n", encoding="utf-8")

            srv = create_server(host="127.0.0.1", port=0, reviewer="A", panel_name="pilot20", panel_csv=panel_csv, stage1b_dir=d / "s1b", reviewer_dir=d / "revA")
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                raw_meta = urllib.request.urlopen(f"http://127.0.0.1:{port}/api/meta").read().decode("utf-8")
                self.assertNotIn("SECRET_SCENARIO_NAME", raw_meta)
                self.assertNotIn("scenario_key", raw_meta)
                jpg = urllib.request.urlopen(f"http://127.0.0.1:{port}/frame/{cid}/1").read()
                self.assertGreater(len(jpg), 500)
                # Path traversal rejected
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/frame/../pilot.csv/1")
                self.assertEqual(ctx.exception.code, 404)
            finally:
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
