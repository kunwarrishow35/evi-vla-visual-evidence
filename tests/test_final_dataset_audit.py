"""Synthetic regression tests for Stage 2A.4 independent final dataset audit."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.audits.final_integrity.checks import (  # noqa: E402
    check_frame_files_on_disk,
    compute_independent_pairwise_overlaps,
    detect_answer_leakage_in_model_input,
    scan_complementary_internal_near_duplicates,
    sha256_file,
    verify_reporting_masks_independent,
    verify_split_assignments_and_inheritance,
)


class TestStage2A4FinalAudit(unittest.TestCase):
    def _base_fixtures(self):
        scenarios = [
            {"scenario_key": "train/20230929_1_SN1_T1", "original_scenario_id": "20230929_1_SN1_T1", "official_split": "train", "research_split": "FIT", "scene_kind": "staged", "caption_id": "10", "eligible_window_count": "1"},
            {"scenario_key": "train/20230929_2_SN2_T1", "original_scenario_id": "20230929_2_SN2_T1", "official_split": "train", "research_split": "DEVELOPMENT", "scene_kind": "staged", "caption_id": "11", "eligible_window_count": "1"},
            {"scenario_key": "val/20230929_3_SN3_T1", "original_scenario_id": "20230929_3_SN3_T1", "official_split": "val", "research_split": "LOCKED_VALIDATION", "scene_kind": "staged", "caption_id": "12", "eligible_window_count": "1"},
        ]
        videos = [
            {"video_key": "v1", "scenario_key": "train/20230929_1_SN1_T1", "camera_id": "c1", "view_type": "overhead_view", "sha256": "aaa"},
            {"video_key": "v2", "scenario_key": "train/20230929_2_SN2_T1", "camera_id": "c2", "view_type": "overhead_view", "sha256": "bbb"},
        ]
        windows = [
            {"opaque_case_id": "k1", "window_key": "w1", "scenario_key": "train/20230929_1_SN1_T1", "research_split": "FIT", "extraction_status": "EXTRACTED"},
            {"opaque_case_id": "k2", "window_key": "w2", "scenario_key": "train/20230929_2_SN2_T1", "research_split": "DEVELOPMENT", "extraction_status": "EXTRACTED"},
        ]
        wm = [
            {"opaque_case_id": "k1", "window_key": "w1", "video_key": "v1", "camera_id": "c1", "view_type": "overhead_view", "extraction_status": "EXTRACTED"},
            {"opaque_case_id": "k2", "window_key": "w2", "video_key": "v2", "camera_id": "c2", "view_type": "overhead_view", "extraction_status": "EXTRACTED"},
        ]
        frames = [
            {"opaque_case_id": "k1", "slot_1based": str(i), "rel_frame_path": f"k1/{i}.jpg", "file_sha256": f"f1_{i}", "pixel_sha256": f"p1_{i}", "source_frame_index": str(i)}
            for i in range(1, 9)
        ] + [
            {"opaque_case_id": "k2", "slot_1based": str(i), "rel_frame_path": f"k2/{i}.jpg", "file_sha256": f"f2_{i}", "pixel_sha256": f"p2_{i}", "source_frame_index": str(i)}
            for i in range(1, 9)
        ]
        vqa = [{"qa_key": "q1", "scenario_key": "train/20230929_1_SN1_T1"}]
        return scenarios, videos, windows, wm, frames, vqa

    def test_01_detects_duplicate_frames_across_partitions(self) -> None:
        scenarios, videos, windows, wm, frames, _ = self._base_fixtures()
        frames[-1]["pixel_sha256"] = frames[0]["pixel_sha256"]
        ov = compute_independent_pairwise_overlaps(
            scenarios=scenarios, videos=videos, frames=frames, windows=windows,
            win_manifest=wm, sync_rows=[], seq_review_rows=[],
        )
        fit_dev = next(r for r in ov if r["split_pair"] == "FIT_vs_DEVELOPMENT")
        self.assertEqual(fit_dev["shared_pixel_sha256"], 1)

    def test_02_detects_recompressed_near_duplicate_sequence(self) -> None:
        rng = np.random.default_rng(11)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            yy, xx = np.mgrid[0:252, 0:448]
            fr_rows = []
            for sl in range(1, 5):
                base = ((xx / 448.0 * 90) + (yy / 252.0 * 60) + rng.integers(0, 8, (252, 448)))
                bx = 30 + (sl - 1) * 95
                by = 30 + ((sl - 1) % 2) * 100
                base[by:by + 85, bx:bx + 85] += 115
                u8 = np.clip(base[:, :, None].repeat(3, axis=2), 0, 255).astype(np.uint8)
                Image.fromarray(u8, mode="RGB").save(d / f"a_{sl}.jpg", quality=95)
                Image.fromarray(u8, mode="RGB").save(d / f"b_{sl}.jpg", quality=55)
                fr_rows.append({"opaque_case_id": "ca", "slot_1based": str(sl), "rel_frame_path": f"a_{sl}.jpg"})
                fr_rows.append({"opaque_case_id": "cb", "slot_1based": str(sl), "rel_frame_path": f"b_{sl}.jpg"})
            res = scan_complementary_internal_near_duplicates(
                train_frame_rows=fr_rows,
                case_to_role={"ca": "FIT", "cb": "DEVELOPMENT"},
                case_to_sc={"ca": "train/sA", "cb": "train/sB"},
                frame_pack_dir=d,
            )
            self.assertEqual(res["sequence_by_class"].get("STRONGLY_SUPPORTED_REPEATED_EVENT", 0), 1)

    def test_03_detects_same_scenario_assigned_twice(self) -> None:
        scenarios, videos, windows, wm, frames, vqa = self._base_fixtures()
        scenarios.append(dict(scenarios[0], research_split="DEVELOPMENT"))
        res = verify_split_assignments_and_inheritance(scenarios=scenarios, videos=videos, windows=windows, win_manifest=wm, frames=frames, vqa_rows=vqa)
        self.assertTrue(any(e["error_type"] == "DUPLICATE_OR_CONFLICTING_SCENARIO_ROLE" for e in res["errors"]))

    def test_04_detects_same_recording_session_crossing_internal_roles(self) -> None:
        scenarios = [
            {"scenario_key": "train/n1", "original_scenario_id": "20231013_101845_normal_192.168.0.14_1_event_0", "official_split": "train", "research_split": "FIT", "scene_kind": "normal_trimmed", "caption_id": "u1"},
            {"scenario_key": "train/n2", "original_scenario_id": "20231013_101845_normal_192.168.0.28_2_event_1", "official_split": "train", "research_split": "CALIBRATION", "scene_kind": "normal_trimmed", "caption_id": "u2"},
        ]
        ov = compute_independent_pairwise_overlaps(scenarios=scenarios, videos=[], frames=[], windows=[], win_manifest=[], sync_rows=[], seq_review_rows=[])
        fc = next(r for r in ov if r["split_pair"] == "FIT_vs_CALIBRATION")
        self.assertEqual(fc["shared_normal_session_prefixes"], 1)

    def test_05_detects_incorrect_camera_assignment(self) -> None:
        scenarios, videos, windows, wm, frames, vqa = self._base_fixtures()
        wm[0]["camera_id"] = "WRONG_CAM"
        res = verify_split_assignments_and_inheritance(scenarios=scenarios, videos=videos, windows=windows, win_manifest=wm, frames=frames, vqa_rows=vqa)
        self.assertTrue(any(e["error_type"] == "CAMERA_ID_MISMATCH" for e in res["errors"]))

    def test_06_detects_missing_image_reference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            res = check_frame_files_on_disk(
                frames=[{"rel_frame_path": "missing.jpg", "file_sha256": "0" * 64}],
                frame_pack_dir=d,
            )
            self.assertEqual(res["missing"], ["missing.jpg"])

    def test_07_detects_quarantined_sample_in_eligible_inputs(self) -> None:
        scenarios, videos, windows, wm, frames, vqa = self._base_fixtures()
        wm[0]["extraction_status"] = "QUARANTINED_PARTIAL_END"
        res = verify_split_assignments_and_inheritance(scenarios=scenarios, videos=videos, windows=windows, win_manifest=wm, frames=frames, vqa_rows=vqa)
        self.assertTrue(any(e["error_type"] == "QUARANTINED_WINDOW_MARKED_ELIGIBLE" for e in res["errors"]))

    def test_08_detects_incorrect_split_inheritance(self) -> None:
        scenarios, videos, windows, wm, frames, vqa = self._base_fixtures()
        windows[0]["research_split"] = "CALIBRATION"
        res = verify_split_assignments_and_inheritance(scenarios=scenarios, videos=videos, windows=windows, win_manifest=wm, frames=frames, vqa_rows=vqa)
        self.assertTrue(any(e["error_type"] == "WINDOW_ROLE_MISMATCH" for e in res["errors"]))

    def test_09_detects_answer_containing_model_input(self) -> None:
        leaked = detect_answer_leakage_in_model_input({
            "frames": ["f1.jpg"],
            "question": "Is there a conflict?",
            "correct_answer": "A",
            "scene_kind": "staged",
            "original_scenario_id": "20230929_1_SN1_T1",
        })
        self.assertEqual(leaked, ["correct_answer", "original_scenario_id", "scene_kind"])

    def test_10_detects_invalid_reporting_mask_membership(self) -> None:
        scenarios = [
            {"scenario_key": "train/n1", "original_scenario_id": "20231013_101845_normal_192.168.0.14_1_event_0", "official_split": "train", "scene_kind": "normal_trimmed", "eligible_window_count": "2"},
            {"scenario_key": "val/n1", "original_scenario_id": "20231013_101845_normal_192.168.0.14_1_event_9", "official_split": "val", "scene_kind": "normal_trimmed", "eligible_window_count": "3"},
        ]
        bad_masks = [{
            "scenario_key": "val/n1",
            "keep_OFFICIAL_ALL": "True",
            "keep_SESSION_CAMERA_DISJOINT": "True",  # WRONG — shares session-camera ID with train/n1!
            "keep_FAMILY_SCREENED": "True",
            "keep_STRICT_SESSION_SENSITIVITY": "True",
        }]
        res = verify_reporting_masks_independent(scenarios=scenarios, mask_rows=bad_masks)
        self.assertTrue(any("SESSION_CAMERA_DISJOINT" in m for m in res["mismatches"]))


if __name__ == "__main__":
    unittest.main()
