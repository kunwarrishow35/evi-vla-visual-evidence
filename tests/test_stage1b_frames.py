"""Synthetic unit tests for Stage 1B — Frame Extraction & Visual Integrity."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.frame_extraction import extract_windows_for_video  # noqa: E402
from evi_vla.data.frame_integrity import compute_image_stats_and_verify, save_clean_rgb_jpeg  # noqa: E402
from evi_vla.data.frame_sampling import (  # noqa: E402
    compute_letterbox_transform,
    make_opaque_case_id,
    select_midpoint_frames,
)


class TestStage1BFrames(unittest.TestCase):
    def test_01_eight_frame_midpoint_sampling_chronological_and_deterministic(self) -> None:
        ts = [i * 0.1 for i in range(40)]  # 0.0 .. 3.9s
        r1 = select_midpoint_frames(ts, 0.5, 3.5, 8)
        r2 = select_midpoint_frames(ts, 0.5, 3.5, 8)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1, r2)
        sel = r1["selected"]
        self.assertEqual(len(sel), 8)
        idxs = [s["source_frame_index"] for s in sel]
        self.assertEqual(idxs, sorted(idxs))
        self.assertEqual(len(set(idxs)), 8)
        for s in sel:
            self.assertGreaterEqual(s["pts_time_sec"], 0.5)
            self.assertLess(s["pts_time_sec"], 3.5)

    def test_02_half_open_endpoint_excludes_end_time(self) -> None:
        # Exactly 8 frames in [0.0, 0.8), plus 1 frame right at 0.8 (excluded!)
        ts = [round(i * 0.1, 4) for i in range(9)]
        r = select_midpoint_frames(ts, 0.0, 0.8, 8)
        self.assertTrue(r["ok"])
        self.assertEqual([s["source_frame_index"] for s in r["selected"]], list(range(8)))

    def test_03_insufficient_distinct_frames_quarantined(self) -> None:
        ts = [0.0, 0.1, 0.2, 0.3, 0.4]
        r = select_midpoint_frames(ts, 0.0, 0.5, 8)
        self.assertFalse(r["ok"])
        self.assertIn("INSUFFICIENT_DISTINCT_FRAMES", r["reason"])

    def test_04_variable_frame_rate_and_nonzero_origin(self) -> None:
        # Nonzero start 10.2s, irregular spacing
        ts = [10.0, 10.2, 10.25, 10.6, 10.65, 11.1, 11.5, 11.9, 12.4, 12.5, 13.0]
        r = select_midpoint_frames(ts, 10.2, 13.0, 8)
        self.assertTrue(r["ok"])
        sel = r["selected"]
        self.assertEqual(len(sel), 8)
        self.assertEqual(len({s["source_frame_index"] for s in sel}), 8)
        for s in sel:
            self.assertGreaterEqual(s["pts_time_sec"], 10.2)
            self.assertLess(s["pts_time_sec"], 13.0)

    def test_05_nonpositive_window_rejected(self) -> None:
        r = select_midpoint_frames([0.0, 1.0], 2.0, 2.0, 8)
        self.assertFalse(r["ok"])
        self.assertEqual(r["reason"], "NONPOSITIVE_WINDOW_DURATION")

    def test_06_letterbox_aspect_ratio_preservation(self) -> None:
        # Exact 16:9 -> no padding
        tf16 = compute_letterbox_transform(1920, 1080, 448, 252)
        self.assertFalse(tf16["has_padding"])
        self.assertEqual((tf16["resized_width"], tf16["resized_height"]), (448, 252))

        # 4:3 -> padded horizontally, aspect preserved
        tf43 = compute_letterbox_transform(640, 480, 448, 252)
        self.assertTrue(tf43["has_padding"])
        self.assertEqual(tf43["resized_height"], 252)
        self.assertGreater(tf43["pad_left"], 0)
        self.assertAlmostEqual(tf43["scale_x"], tf43["scale_y"], places=2)

    def test_07_clean_rgb_jpeg_strips_exif_and_verifies_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "clean.jpg"
            im = Image.new("RGB", (640, 480), (120, 140, 160))
            tf = save_clean_rgb_jpeg(im, dest, 448, 252, quality=95)
            self.assertTrue(tf["has_padding"])
            ver = compute_image_stats_and_verify(dest, 448, 252)
            self.assertTrue(ver["ok"])
            self.assertEqual(ver["mode"], "RGB")
            self.assertEqual((ver["width"], ver["height"]), (448, 252))
            self.assertFalse(ver["has_exif_metadata"])
            self.assertFalse(ver["has_comment_metadata"])

    def test_08_opaque_case_id_leakage_free_and_stable(self) -> None:
        wk = "win::train/20230707_12_SN17_T1/overhead_view/192.168.0.11_1::p4::i0::deadbeef"
        c1 = make_opaque_case_id(wk)
        c2 = make_opaque_case_id(wk)
        self.assertEqual(c1, c2)
        self.assertTrue(c1.startswith("c_"))
        for forbidden in ("train", "20230707", "SN17", "overhead", "192.168", "p4", "normal"):
            self.assertNotIn(forbidden.lower(), c1.lower())

    def test_09_real_ffmpeg_extract_8_frames_static_scene(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            self.skipTest("ffmpeg unavailable")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mp4 = d / "static.mp4"
            subprocess.run([
                ffmpeg, "-v", "quiet", "-y",
                "-f", "lavfi", "-i", "color=c=gray:s=320x180:d=1.0:r=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
            ], check=True)
            ts = [i * 0.1 for i in range(10)]
            sel = select_midpoint_frames(ts, 0.0, 1.0, 8)
            self.assertTrue(sel["ok"])
            cid = make_opaque_case_id("synthetic_test_win")
            frecs, wres = extract_windows_for_video(
                video_path=mp4, src_width=320, src_height=180,
                window_plans=[{
                    "window_key": "synthetic_test_win", "opaque_case_id": cid,
                    "video_key": "vid::syn", "scenario_key": "train/syn",
                    "split": "train", "scene_kind": "staged",
                    "view_type": "overhead_view", "camera_id": "cam1",
                    "selected": sel["selected"],
                }],
                frames_root=d / "frames", ffmpeg_bin=ffmpeg,
            )
            self.assertEqual(len(frecs), 8)
            self.assertTrue(wres[0]["extraction_ok"])
            self.assertEqual(wres[0]["distinct_source_frames"], 8)
            # Static solid color video legitimately has 1 unique decoded pixel hash
            self.assertEqual(wres[0]["distinct_pixel_frames"], 1)
            for r in frecs:
                self.assertTrue(r["decode_ok"])
                self.assertFalse(r["has_exif_metadata"])
                self.assertNotIn("stance", r)
                self.assertNotIn("incident_type", r)


if __name__ == "__main__":
    unittest.main()
