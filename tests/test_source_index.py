"""Synthetic unit tests for Stage 1A — Versioned Source Index (v1)."""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.annotation_mapping import (  # noqa: E402
    BBOX_AMBIGUOUS,
    BBOX_MISSING,
    BBOX_NOT_APPLICABLE,
    BBOX_PRESENT_EMPTY,
    BBOX_PRESENT_NONEMPTY,
    parse_caption_detailed,
    parse_vqa_detailed,
)
from evi_vla.data.provenance import make_scenario_key, make_video_key, sha256_file_streaming  # noqa: E402
from evi_vla.data.source_index import DETERMINISTIC_OUTPUT_FILES, build_source_index  # noqa: E402
from evi_vla.data.temporal_integrity import (  # noqa: E402
    STATUS_DECODE_FAILURE,
    STATUS_INVALID_AFTER_END,
    STATUS_INVALID_BEFORE_START,
    STATUS_INVALID_NONPOSITIVE,
    STATUS_MISSING_TEMPORAL,
    STATUS_PARTIAL_BOTH,
    STATUS_PARTIAL_END,
    STATUS_PARTIAL_START,
    STATUS_UNRESOLVED_ORIGIN,
    STATUS_VALID,
    analyze_decoded_timestamps,
    classify_temporal_window,
    decode_frame_timestamps,
)


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _snapshot(root: Path) -> dict[str, tuple[int, str]]:
    return {
        p.relative_to(root).as_posix(): (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }


def _build_synthetic_repo(raw: Path) -> None:
    sc = "20230707_12_SN17_T1"
    c1 = f"{sc}_192.168.0.11_1.mp4"
    c2 = f"{sc}_192.168.0.12_3.mp4"
    cv = f"{sc}_vehicle_view.mp4"
    _write_bytes(raw / "videos/train" / sc / "overhead_view" / c1, b"cam1_bytes")
    _write_bytes(raw / "videos/train" / sc / "overhead_view" / c2, b"cam2_bytes")
    _write_bytes(raw / "videos/train" / sc / "vehicle_view" / cv, b"camv_bytes")

    # Overhead caption references c1, c2 AND one missing video c_missing
    _write_json(
        raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
        {
            "id": 100,
            "overhead_videos": [c1, c2, f"{sc}_Camera4_1.mp4"],
            "event_phase": [
                {"labels": ["0"], "caption_pedestrian": "p0", "caption_vehicle": "v0", "start_time": "0.0", "end_time": "2.0"},
                {"labels": ["1"], "caption_pedestrian": "p1", "caption_vehicle": "v1", "start_time": "2.0", "end_time": "5.0"},
            ],
        },
    )
    # Vehicle-view caption (no 'id' key)
    _write_json(
        raw / "annotations/caption/train" / sc / "vehicle_view" / f"{sc}_caption.json",
        {
            "vehicle_view": [cv],
            "event_phase": [
                {"labels": ["0"], "caption_pedestrian": "vp0", "caption_vehicle": "vv0", "start_time": "0.0", "end_time": "2.0"},
            ],
        },
    )
    # Both VQA schemas
    _write_json(
        raw / "annotations/vqa/train" / sc / "overhead_view" / f"{sc}.json",
        [{"id": 100, "overhead_videos": [c1, c2], "event_phase": [
            {"labels": ["avoidance"], "start_time": "2.0", "end_time": "5.0", "conversations": [
                {"question": "Q1?", "a": "A", "b": "B", "correct": "a"},
                {"question": "Q2?", "a": "A", "b": "B", "correct": "b"},
            ]}
        ]}],
    )
    _write_json(
        raw / "annotations/vqa/train" / sc / "environment" / f"{sc}.json",
        [{"id": 100, "overhead_videos": [c1, c2], "environment": [
            {"question": "Weather?", "a": "Clear", "b": "Rain", "correct": "a"},
        ]}],
    )
    # BBox: non-empty for c1, empty for c2, missing for cv
    _write_json(
        raw / "annotations/bbox_annotated/pedestrian/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1_bbox.json",
        {"annotations": [{"image_id": 0, "bbox": [10, 20, 30, 40], "auto-generated": False, "phase_number": "0"}]},
    )
    _write_json(
        raw / "annotations/bbox_annotated/pedestrian/train" / sc / "overhead_view" / f"{sc}_192.168.0.12_3_bbox.json",
        {"annotations": []},
    )
    _write_json(
        raw / "annotations/bbox_annotated/vehicle/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1_bbox.json",
        {"annotations": [{"image_id": 0, "bbox": [5, 5, 100, 50], "auto-generated": False, "phase_number": "0"}]},
    )

    # Nested normal_trimmed scenario with missing vehicle caption + typo bbox
    nid = "20231013_114328_normal_192.168.0.28_2_event_2"
    _write_bytes(raw / "videos/train/normal_trimmed" / nid / "overhead_view" / f"{nid}.mp4", b"norm_ov")
    _write_bytes(raw / "videos/train/normal_trimmed" / nid / "vehicle_view" / f"{nid}_vehicle_view.mp4", b"norm_vh")
    _write_json(
        raw / "annotations/caption/train/normal_trimmed" / nid / "overhead_view" / f"{nid}_caption.json",
        {"id": 200, "overhead_videos": [f"{nid}.mp4"], "event_phase": [
            {"labels": ["0"], "caption_pedestrian": "np", "caption_vehicle": "nv", "start_time": "0.0", "end_time": "3.0"},
        ]},
    )
    _write_json(
        raw / "annotations/bbox_annotated/pedestrian/train/normal_trimmed" / nid / "overhead_view" / f"{nid}_vehile_view_bbox.json",
        {"annotations": [{"image_id": 0, "bbox": [400, 200, 120, 380], "auto-generated": False, "phase_number": "0"}]},
    )

    # Val split (disjoint)
    vsc = "20230707_18_CY23_T1"
    _write_bytes(raw / "videos/val" / vsc / "overhead_view" / f"{vsc}_192.168.0.11_1.mp4", b"val_cam1")
    _write_json(
        raw / "annotations/caption/val" / vsc / "overhead_view" / f"{vsc}_caption.json",
        {"id": 300, "overhead_videos": [f"{vsc}_192.168.0.11_1.mp4"], "event_phase": [
            {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "2.0"},
        ]},
    )


class TestStage1ASourceIndex(unittest.TestCase):
    def test_01_stable_scenario_and_video_keys(self) -> None:
        sk1 = make_scenario_key("train", "normal_trimmed/abc")
        sk2 = make_scenario_key("train", "abc")
        self.assertNotEqual(sk1, sk2)
        self.assertEqual(make_video_key(sk1, "overhead_view", "cam1"), "vid::train/normal_trimmed/abc/overhead_view/cam1")

    def test_02_full_synthetic_index_linking_and_no_qa_multiplication(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            _build_synthetic_repo(raw)
            res = build_source_index(raw_root=raw, out_dir=out, probe_videos=False, decode_mode="none")
            self.assertEqual(res["split_integrity"]["foreign_key_error_count"], 0)
            self.assertEqual(res["split_integrity"]["duplicate_key_total"], 0)

            sc_rows = _read_csv(out / "scenarios.csv")
            self.assertEqual(len(sc_rows), 3)
            self.assertTrue(any(r["scene_kind"] == "normal_trimmed" and "normal_trimmed/" in r["scenario_key"] for r in sc_rows))

            # Multiple cameras linked from single overhead caption + 1 missing ref
            links = _read_csv(out / "annotation_video_links.csv")
            missing_links = [lk for lk in links if lk["link_status"] == "MISSING_VIDEO_REF"]
            self.assertEqual(len(missing_links), 1)
            self.assertEqual(missing_links[0]["native_video_ref"], "20230707_12_SN17_T1_Camera4_1.mp4")

            # Vehicle-view caption parsed without id; missing normal vehicle caption flagged
            ann_rows = _read_csv(out / "annotations.csv")
            vh_caps = [a for a in ann_rows if a["family"] == "caption" and a["view_group"] == "vehicle_view"]
            self.assertEqual(len(vh_caps), 1)
            self.assertEqual(vh_caps[0]["native_scenario_ref"], "")
            self.assertEqual(vh_caps[0]["parse_ok"], "True")

            # No QA multiplication across 2 overhead cameras (2 conv + 1 env = 3 total)
            qa_rows = _read_jsonl(out / "vqa_pairs.jsonl")
            self.assertEqual(len(qa_rows), 3)
            self.assertEqual(sum(1 for q in qa_rows if q["qa_family"] == "event_phase_conversation"), 2)
            self.assertEqual(sum(1 for q in qa_rows if q["qa_family"] == "environment"), 1)

            # BBox statuses: nonempty, empty, missing, not_applicable, ambiguous typo
            bb_rows = _read_csv(out / "bbox_mappings.csv")
            statuses = {b["mapping_status"] for b in bb_rows}
            self.assertIn(BBOX_PRESENT_NONEMPTY, statuses)
            self.assertIn(BBOX_PRESENT_EMPTY, statuses)
            self.assertIn(BBOX_MISSING, statuses)
            self.assertIn(BBOX_NOT_APPLICABLE, statuses)
            self.assertIn(BBOX_AMBIGUOUS, statuses)

            # No semantic label columns generated
            for tbl in ("scenarios.csv", "videos.csv", "windows.csv", "annotations.csv"):
                cols = list(_read_csv(out / tbl)[0].keys())
                self.assertNotIn("stance", cols)
                self.assertNotIn("incident_type", cols)

            # Missing caption video stays discoverable in videos.csv and logged in quarantine.csv
            q_rows = _read_csv(out / "quarantine.csv")
            self.assertTrue(any(q["issue_code"] == "MISSING_TEMPORAL_ANNOTATION" for q in q_rows))
            self.assertTrue(any(q["issue_code"] == "MISSING_REFERENCED_VIDEO" for q in q_rows))
            self.assertTrue(any(q["issue_code"] == "AMBIGUOUS_TYPO_BBOX" for q in q_rows))

    def test_03_temporal_window_classifications(self) -> None:
        cases = [
            # Valid within display interval
            (dict(ann_start=0.0, ann_end=4.0, video_start=0.0, video_display_end=4.0, last_frame_ts=3.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_VALID),
            # Completely after video end
            (dict(ann_start=15.5, ann_end=21.2, video_start=0.0, video_display_end=11.967, last_frame_ts=11.933, frame_interval_sec=0.033333, decode_status="ok"), STATUS_INVALID_AFTER_END),
            # Completely before video start
            (dict(ann_start=0.0, ann_end=1.0, video_start=2.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_INVALID_BEFORE_START),
            # Partial end
            (dict(ann_start=4.0, ann_end=15.0, video_start=0.0, video_display_end=11.967, last_frame_ts=11.933, frame_interval_sec=0.033333, decode_status="ok"), STATUS_PARTIAL_END),
            # Partial start
            (dict(ann_start=0.0, ann_end=4.0, video_start=1.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_PARTIAL_START),
            # Partial both
            (dict(ann_start=0.0, ann_end=6.0, video_start=1.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_PARTIAL_BOTH),
            # Nonpositive duration
            (dict(ann_start=3.0, ann_end=3.0, video_start=0.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_INVALID_NONPOSITIVE),
            # Missing timestamp
            (dict(ann_start=None, ann_end=3.0, video_start=0.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok"), STATUS_MISSING_TEMPORAL),
            # Unresolved origin
            (dict(ann_start=0.0, ann_end=2.0, video_start=0.0, video_display_end=5.0, last_frame_ts=4.967, frame_interval_sec=0.033333, decode_status="ok", origin_resolved=False), STATUS_UNRESOLVED_ORIGIN),
            # Decode failure
            (dict(ann_start=0.0, ann_end=2.0, video_start=None, video_display_end=None, last_frame_ts=None, frame_interval_sec=None, decode_status="failed"), STATUS_DECODE_FAILURE),
        ]
        for kwargs, expected in cases:
            out = classify_temporal_window(**kwargs)
            self.assertEqual(out["temporal_status"], expected, f"Failed for {kwargs}")

    def test_04_final_frame_display_interval_and_vfr(self) -> None:
        # Constant 30fps
        cfr = analyze_decoded_timestamps([0.0, 0.033333, 0.066667], [0.0, 0.033333, 0.066667], [0.033333, 0.033333, 0.033333], 0)
        self.assertFalse(cfr["is_vfr_detected"])
        self.assertAlmostEqual(cfr["estimated_display_end_ts"], 0.1, places=5)

        # Variable frame rate (VFR)
        vfr = analyze_decoded_timestamps([0.0, 0.033, 0.100, 0.120], [0.0, 0.033, 0.100, 0.120], [0.033, 0.067, 0.020, 0.050], 0)
        self.assertTrue(vfr["is_vfr_detected"])
        self.assertAlmostEqual(vfr["estimated_display_end_ts"], 0.170, places=5)

        # When VFR is detected, approx_missing_frames stays None (not defensible via CFR division)
        w = classify_temporal_window(
            ann_start=0.0, ann_end=0.30, video_start=0.0, video_display_end=0.17,
            last_frame_ts=0.12, frame_interval_sec=0.033, decode_status="ok", is_vfr=True,
        )
        self.assertEqual(w["temporal_status"], STATUS_PARTIAL_END)
        self.assertIsNone(w["approx_missing_frames"])

    def test_05_real_ffmpeg_synthetic_video_decode(self) -> None:
        ffmpeg = shutil.which("ffmpeg")
        ffprobe = shutil.which("ffprobe")
        if not ffmpeg or not ffprobe:
            self.skipTest("ffmpeg/ffprobe unavailable")
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "tiny.mp4"
            cmd = [
                ffmpeg, "-v", "quiet", "-y",
                "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.5:r=10",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4),
            ]
            subprocess.run(cmd, check=True)
            dec = decode_frame_timestamps(mp4, ffprobe, "10/1")
            self.assertTrue(dec["ok"])
            self.assertEqual(dec["decoded_frame_count"], 5)
            self.assertAlmostEqual(dec["first_frame_ts"], 0.0, places=4)
            self.assertAlmostEqual(dec["estimated_display_end_ts"], 0.5, places=3)

    def test_06_cross_split_exact_sha256_duplicate_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            dup = b"exact-same-payload-bytes"
            _write_bytes(raw / "videos/train/20230707_12_SN17_T1/overhead_view/20230707_12_SN17_T1_192.168.0.11_1.mp4", dup)
            _write_bytes(raw / "videos/val/20230707_18_CY23_T1/overhead_view/20230707_18_CY23_T1_192.168.0.11_1.mp4", dup)
            res = build_source_index(raw_root=raw, out_dir=out, probe_videos=False, decode_mode="none")
            self.assertEqual(len(res["split_integrity"]["cross_split_exact_sha256_duplicates"]), 1)

    def test_07_deterministic_reproducibility_and_write_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out1 = Path(td) / "out1"
            out2 = Path(td) / "out2"
            _build_synthetic_repo(raw)
            snap_before = _snapshot(raw)
            build_source_index(raw_root=raw, out_dir=out1, probe_videos=False, decode_mode="none")
            build_source_index(raw_root=raw, out_dir=out2, probe_videos=False, decode_mode="none")
            snap_after = _snapshot(raw)
            self.assertEqual(snap_before, snap_after)
            for fname in DETERMINISTIC_OUTPUT_FILES:
                self.assertEqual(
                    sha256_file_streaming(out1 / fname),
                    sha256_file_streaming(out2 / fname),
                    f"Non-deterministic output in {fname}",
                )
            with self.assertRaises(FileExistsError):
                build_source_index(raw_root=raw, out_dir=out1, probe_videos=False, decode_mode="none")

    def test_08_caption_and_vqa_detailed_parsers(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            cp = d / "veh_cap.json"
            _write_json(cp, {"vehicle_view": ["v.mp4"], "event_phase": [
                {"labels": ["0"], "caption_pedestrian": "a", "caption_vehicle": "b", "start_time": "1.0", "end_time": "0.5"},
            ]})
            cres = parse_caption_detailed(cp)
            self.assertTrue(cres["ok"])
            self.assertIn("phase_0_nonpositive_duration", cres["warnings"])

            vp = d / "vqa.json"
            _write_json(vp, [{"id": 1, "overhead_videos": ["v.mp4"], "environment": [
                {"question": "Q?", "a": "1", "b": "2", "correct": "z"},
            ]}])
            vres = parse_vqa_detailed(vp)
            self.assertEqual(vres["invalid_qa_count"], 1)
            self.assertFalse(vres["qa_items"][0]["parse_ok"])

    def test_09_duplicate_native_overhead_video_ref_deduplicated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_8_SN46_T1"
            c1 = f"{sc}_192.168.0.12_2.mp4"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / c1, b"vid")
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                {
                    "id": 10,
                    "overhead_videos": [c1, c1],
                    "event_phase": [
                        {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "1.0"},
                    ],
                },
            )
            res = build_source_index(raw_root=raw, out_dir=out, probe_videos=False, decode_mode="none")
            self.assertEqual(res["split_integrity"]["duplicate_key_total"], 0)
            self.assertEqual(len(_read_csv(out / "windows.csv")), 1)
            links = _read_csv(out / "annotation_video_links.csv")
            self.assertEqual(sum(1 for lk in links if lk["link_status"] == "DUPLICATE_NATIVE_REF"), 1)
            self.assertEqual(sum(1 for lk in links if lk["link_status"] == "MATCHED"), 1)


if __name__ == "__main__":
    unittest.main()
