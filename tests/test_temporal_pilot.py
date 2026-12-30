"""Focused synthetic unit tests for Prompt 10A paired temporal-window pilot."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.frame_sampling import select_midpoint_frames  # noqa: E402
from evi_vla.model_inputs.temporal_windows import (  # noqa: E402
    compute_context_4s_interval,
    evaluate_sibling_timing,
)


class TestTemporalPilot10A(unittest.TestCase):
    def test_01_interior_expansion_to_exact_4s(self) -> None:
        res = compute_context_4s_interval(phase_start=5.0, phase_end=6.0, source_start=0.0, source_end=12.0)
        self.assertTrue(res["eligible"])
        self.assertAlmostEqual(res["proxy_anchor_sec"], 5.5)
        self.assertAlmostEqual(res["ctx_start_sec"], 3.5)
        self.assertAlmostEqual(res["ctx_end_sec"], 7.5)
        self.assertEqual(res["relation_to_phase"], "expanded")
        self.assertFalse(res["phase_content_lost"])
        self.assertEqual(res["flags"], [])

    def test_02_boundary_start_and_end_shifts_and_post_anchor_flag(self) -> None:
        r_start = compute_context_4s_interval(phase_start=0.0, phase_end=1.0, source_start=0.0, source_end=10.0)
        self.assertAlmostEqual(r_start["ctx_start_sec"], 0.0)
        self.assertAlmostEqual(r_start["ctx_end_sec"], 4.0)
        self.assertIn("SHIFTED_RIGHT_AT_START", r_start["flags"])
        self.assertIn("POST_ANCHOR_GT_2S", r_start["flags"])
        self.assertTrue(r_start["needs_gt_2s_post_anchor"])

        r_end = compute_context_4s_interval(phase_start=9.0, phase_end=10.0, source_start=0.0, source_end=10.0)
        self.assertAlmostEqual(r_end["ctx_start_sec"], 6.0)
        self.assertAlmostEqual(r_end["ctx_end_sec"], 10.0)
        self.assertIn("SHIFTED_LEFT_AT_END", r_end["flags"])

    def test_03_nonzero_timestamp_origin(self) -> None:
        res = compute_context_4s_interval(phase_start=30.0, phase_end=31.0, source_start=30.0, source_end=40.0)
        self.assertAlmostEqual(res["ctx_start_sec"], 30.0)
        self.assertAlmostEqual(res["ctx_end_sec"], 34.0)
        self.assertAlmostEqual(res["pre_anchor_sec"], 0.5)
        self.assertAlmostEqual(res["post_anchor_sec"], 3.5)

    def test_04_short_source_2_to_4_and_lt_2_skipped(self) -> None:
        r_short = compute_context_4s_interval(phase_start=0.5, phase_end=1.5, source_start=0.0, source_end=3.0)
        self.assertTrue(r_short["eligible"])
        self.assertIn("SHORT_SOURCE", r_short["flags"])
        self.assertAlmostEqual(r_short["ctx_duration_sec"], 3.0)

        r_skip = compute_context_4s_interval(phase_start=0.2, phase_end=1.0, source_start=0.0, source_end=1.8)
        self.assertFalse(r_skip["eligible"])
        self.assertIn("SOURCE_SHORTER_THAN_2S", r_skip["skip_reason"])

    def test_05_long_phase_cropped_and_identical(self) -> None:
        r_long = compute_context_4s_interval(phase_start=2.0, phase_end=8.0, source_start=0.0, source_end=12.0)
        self.assertTrue(r_long["cropped_gt_4s"])
        self.assertTrue(r_long["phase_content_lost"])
        self.assertEqual(r_long["relation_to_phase"], "shortened")
        self.assertIn("CROPPED_PHASE_GT_4S", r_long["flags"])

        r_eq = compute_context_4s_interval(phase_start=3.0, phase_end=7.0, source_start=0.0, source_end=10.0)
        self.assertEqual(r_eq["relation_to_phase"], "identical")
        self.assertFalse(r_eq["phase_content_lost"])

    def test_06_half_open_end_exclusion_and_insufficient_frames(self) -> None:
        # 8 frames at 0.0..3.5, plus a 9th frame exactly AT end=4.0 -> excluded!
        ts = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        sel = select_midpoint_frames(ts, 0.0, 4.0, num_frames=8)
        self.assertTrue(sel["ok"])
        self.assertEqual(sel["eligible_count"], 8)
        self.assertTrue(all(x["pts_time_sec"] < 4.0 for x in sel["selected"]))
        idxs = [x["source_frame_index"] for x in sel["selected"]]
        self.assertEqual(len(set(idxs)), 8)
        self.assertEqual(idxs, sorted(idxs))

        # Insufficient (<8) frames
        bad = select_midpoint_frames([0.0, 0.5, 1.0], 0.0, 4.0, num_frames=8)
        self.assertFalse(bad["ok"])
        self.assertIn("INSUFFICIENT_DISTINCT_FRAMES", bad["reason"])

    def test_07_sibling_timing_never_shifts_and_flags_oob(self) -> None:
        sibs = evaluate_sibling_timing(
            scenario_key="train/s1",
            selected_camera_id="cam_a",
            ctx_start=2.0,
            ctx_end=6.0,
            scenario_videos=[
                {"camera_id": "cam_a", "view_type": "overhead_view", "first_verified_frame_ts": "0.0", "estimated_display_end_ts": "10.0"},
                {"camera_id": "cam_b", "view_type": "overhead_view", "first_verified_frame_ts": "0.0", "estimated_display_end_ts": "5.0"},
                {"camera_id": "vehicle_view", "view_type": "vehicle_view", "first_verified_frame_ts": "0.0", "estimated_display_end_ts": "10.0"},
            ],
            sync_rows_for_scenario=[{"sync_status": "MATCHED_NATIVE_TIMESTAMPS"}],
        )
        by_cam = {r["sibling_camera_id"]: r for r in sibs}
        self.assertEqual(by_cam["cam_b"]["mapping_status"], "PROPOSED_INTERVAL_OUT_OF_SIBLING_BOUNDS")
        self.assertEqual(by_cam["vehicle_view"]["mapping_status"], "EXACT_INTERVAL_WITHIN_BOUNDS_NATIVE_ONLY")
        self.assertAlmostEqual(by_cam["cam_b"]["proposed_end_sec"], 6.0)

    def test_08_overwrite_protection(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("b10a", REPO_ROOT / "scripts/build_temporal_pilot.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileExistsError):
                mod.build_temporal_pilot(
                    active_config_path=REPO_ROOT / "configs/active_dataset.json",
                    roster_jsonl=REPO_ROOT / "outputs/stage2b_model_inputs/run_001/diagnostics/stance_dev12_unscored.jsonl",
                    stage2b_control_csv=REPO_ROOT / "outputs/stage2b_model_inputs/run_001/private/control_pairs.csv",
                    out_dir=Path(td),
                )


if __name__ == "__main__":
    unittest.main()
