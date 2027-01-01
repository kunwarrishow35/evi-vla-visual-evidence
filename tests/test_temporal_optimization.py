"""Focused automated tests for Stage 3E temporal optimization (T1–T5)."""
from __future__ import annotations

import json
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

from evi_vla.diagnostics.diagnostic_prompts import D3_PROMPTS  # noqa: E402
from evi_vla.temporal_optimization.diagnostics import (  # noqa: E402
    compute_sequence_visual_diagnostics,
    estimate_block_flow_pair,
)
from evi_vla.temporal_optimization.intervals import (  # noqa: E402
    compute_temporal_metadata,
    compute_trigger_context_6s_interval,
    select_uniform_frames,
)
from evi_vla.temporal_optimization.packaging import (  # noqa: E402
    STANDALONE_TEMPORAL_RUNTIME_PY,
    build_temporal_release_archives,
)


class TestStage3ETemporalOptimization(unittest.TestCase):
    def test_01_trigger_context_6s_boundary_and_no_shift_later(self) -> None:
        # Interior anchor: exact [anchor-4, anchor+2) = 6.0s
        r1 = compute_trigger_context_6s_interval(anchor_sec=6.0, source_start=0.0, source_end=12.0)
        self.assertEqual((r1["win_start_sec"], r1["win_end_sec"]), (2.0, 8.0))
        self.assertEqual(r1["duration_sec"], 6.0)
        self.assertFalse(r1["boundary_limited"])

        # Early anchor: must NOT shift later past anchor+2.0!
        r2 = compute_trigger_context_6s_interval(anchor_sec=1.5, source_start=0.0, source_end=12.0)
        self.assertEqual((r2["win_start_sec"], r2["win_end_sec"]), (0.0, 3.5))
        self.assertAlmostEqual(r2["actual_post_trigger_sec"], 2.0)
        self.assertTrue(r2["boundary_limited"])
        self.assertIn("PRE_TRIGGER_BOUNDARY_LIMITED", r2["flags"])

        # Late anchor: clamped at source_end
        r3 = compute_trigger_context_6s_interval(anchor_sec=11.0, source_start=0.0, source_end=12.0)
        self.assertEqual((r3["win_start_sec"], r3["win_end_sec"]), (7.0, 12.0))
        self.assertIn("POST_TRIGGER_BOUNDARY_LIMITED", r3["flags"])

        # Reject invalid bounds / non-finite values
        with self.assertRaises(ValueError):
            compute_trigger_context_6s_interval(anchor_sec=float("nan"), source_start=0.0, source_end=10.0)
        with self.assertRaises(ValueError):
            compute_trigger_context_6s_interval(anchor_sec=5.0, source_start=10.0, source_end=10.0)

    def test_02_temporal_metadata_vfr_and_monotonic_checks(self) -> None:
        # Uniform 30fps-like sampling over 4s with 16 frames
        pts_u = [i * (4.0 / 15.0) for i in range(16)]
        idx_u = [round(t * 30) for t in pts_u]
        meta_u = compute_temporal_metadata(
            selected_indices=idx_u, selected_pts=pts_u, window_start=0.0, window_end=4.0, source_start=0.0, source_end=10.0, source_fps=30.0
        )
        self.assertEqual(meta_u["distinct_source_indices"], 16)
        self.assertAlmostEqual(meta_u["effective_sampling_fps"], 15.0 / 4.0, places=4)
        self.assertFalse(meta_u["is_nonuniform"])

        # Nonuniform / VFR timestamps flagged explicitly
        pts_vfr = [0.0, 0.1, 0.15, 1.0, 1.1, 2.5, 2.6, 4.0]
        meta_v = compute_temporal_metadata(
            selected_indices=list(range(8)), selected_pts=pts_vfr, window_start=0.0, window_end=4.0, source_start=0.0, source_end=10.0
        )
        self.assertTrue(meta_v["is_nonuniform"])
        self.assertTrue(meta_v["single_fps_limitation"])

        # Reject duplicate or decreasing indices / timestamps
        with self.assertRaises(ValueError):
            compute_temporal_metadata(selected_indices=[0, 1, 1], selected_pts=[0.0, 0.1, 0.2], window_start=0.0, window_end=1.0, source_start=0.0, source_end=1.0)
        with self.assertRaises(ValueError):
            compute_temporal_metadata(selected_indices=[0, 1, 2], selected_pts=[0.0, 0.2, 0.1], window_start=0.0, window_end=1.0, source_start=0.0, source_end=1.0)

    def test_03_short_video_no_frame_duplication(self) -> None:
        short_pts = [i * 0.1 for i in range(10)]  # Only 10 frames available
        res = select_uniform_frames(short_pts, 0.0, 1.0, 16)
        self.assertFalse(res["ok"])
        self.assertIn("INSUFFICIENT_DISTINCT_FRAMES", res["reason"])

    def test_04_motion_diagnostics_and_failure_handling(self) -> None:
        g0 = np.zeros((126, 224), dtype=np.float32)
        g0[40:60, 80:100] = 255.0
        g1 = np.zeros((126, 224), dtype=np.float32)
        g1[40:60, 83:103] = 255.0  # shifted right by 3 px
        fl = estimate_block_flow_pair(g0, g1)
        self.assertTrue(fl["ok"])
        self.assertGreater(fl["raw_flow_mean"], 0.0)

        # Graceful failure on missing image
        bad = compute_sequence_visual_diagnostics([Path("/nonexistent/frame_01.jpg")])
        self.assertFalse(bad["ok"])

    def test_05_packaging_isolation_and_standalone_render(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sub in ("inputs", "private", "diagnostics", "release", "frames/T1/c1", "frames/T2/c1", "frames/T3/c1", "frames/T4/c1", "frames/T5/c1"):
                (root / sub).mkdir(parents=True)
            for cid, sz, nf in (("T1", (448, 252), 8), ("T2", (448, 252), 16), ("T3", (448, 252), 16), ("T4", (448, 252), 16), ("T5", (896, 504), 8)):
                frels = []
                for i in range(1, nf + 1):
                    rel = f"frames/{cid}/c1/frame_{i:02d}.jpg"
                    Image.new("RGB", sz, (10, 20, 30)).save(root / rel)
                    frels.append(rel)
                rec = {
                    "input_id": f"ti_{cid}",
                    "case_opaque_id": "ec_1",
                    "config_id": cid,
                    "num_frames": nf,
                    "resolution": list(sz),
                    "frames": frels,
                    "temporal_metadata": {"num_frames": nf},
                    "hypothesis_id": "pedestrian_vehicle_conflict",
                    "prompt_version": "P1_concise",
                    "system_prompt": D3_PROMPTS["P1"]["system"],
                    "user_prompt": D3_PROMPTS["P1"]["user"],
                    "allowed_choices": ["A", "B", "C"],
                    "answer_mapping": {"A": "supports", "B": "contradicts", "C": "not_visible"},
                    "is_smoke": cid in ("T1", "T2", "T5"),
                }
                (root / f"inputs/{cid.lower()}.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")
            (root / "inputs/prompts.json").write_text("{}", encoding="utf-8")
            (root / "inputs/inference_plan.json").write_text("{}", encoding="utf-8")
            (root / "private/lineage_t1_t5.csv").write_text("a\n1\n", encoding="utf-8")
            (root / "diagnostics/sequence_diagnostics.csv").write_text("b\n2\n", encoding="utf-8")

            res = build_temporal_release_archives(root, root / "release")
            self.assertEqual(res["inference_zip"]["standalone_rendered_calls"], 5)
            # Standalone runtime rejects forbidden private key
            ns: dict = {}
            exec(STANDALONE_TEMPORAL_RUNTIME_PY, ns)
            with self.assertRaises(ValueError):
                ns["render_public_prompt"]({
                    "input_id": "ti_x", "case_opaque_id": "ec_1", "config_id": "T1",
                    "num_frames": 8, "resolution": [448, 252], "frames": [], "temporal_metadata": {},
                    "hypothesis_id": "pedestrian_vehicle_conflict", "prompt_version": "P1_concise",
                    "system_prompt": "S", "user_prompt": "U", "allowed_choices": ["A", "B", "C"],
                    "answer_mapping": {}, "is_smoke": False, "scenario_key": "LEAK",
                })


if __name__ == "__main__":
    unittest.main()
