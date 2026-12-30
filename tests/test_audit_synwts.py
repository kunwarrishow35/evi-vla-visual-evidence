"""Synthetic unit tests for Stage 0 SynWTS dataset audit and fixtures."""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.fixtures import validate_demo_fixtures  # noqa: E402
from evi_vla.data.inventory import (  # noqa: E402
    audit_synwts,
    classify_relative_path,
    is_lfs_pointer,
    parse_bbox_file,
    parse_caption_file,
    parse_vqa_file,
)


def _write_json(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _snapshot_tree(root: Path) -> dict[str, tuple[int, str]]:
    snap: dict[str, tuple[int, str]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            snap[p.relative_to(root).as_posix()] = (p.stat().st_size, digest)
    return snap


def _make_caption(videos: list[str], phases: list[dict[str, object]], key: str = "overhead_videos") -> dict[str, object]:
    doc: dict[str, object] = {key: videos, "event_phase": phases}
    if key == "overhead_videos":
        doc["id"] = 1
    return doc


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


class TestSynWTSAudit(unittest.TestCase):
    def test_01_direct_staged_scenario_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"vid1")
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                _make_caption([f"{sc}_192.168.0.11_1.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "2.0"}
                ]),
            )
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertEqual(summary["normal_investigation_by_split"]["train"]["recursive_staged_scenarios"], 1)
            self.assertEqual(summary["normal_investigation_by_split"]["train"]["recursive_normal_scenarios"], 0)
            self.assertEqual(summary["normal_investigation_by_split"]["train"]["recursive_unresolved_scenarios"], 0)

    def test_02_nested_normal_trimmed_discovery(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            norm_id = "20231013_101813_normal_192.168.0.11_1_event_1"
            _write_bytes(raw / "videos/train/normal_trimmed" / norm_id / "overhead_view" / f"{norm_id}.mp4", b"norm")
            _write_bytes(raw / "videos/train/normal_trimmed" / norm_id / "vehicle_view" / f"{norm_id}_vehicle_view.mp4", b"normv")
            _write_json(
                raw / "annotations/caption/train/normal_trimmed" / norm_id / "overhead_view" / f"{norm_id}_caption.json",
                _make_caption([f"{norm_id}.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "3.0"}
                ]),
            )
            summary = audit_synwts(raw, out, probe_videos=False)
            ns = summary["normal_investigation_by_split"]["train"]
            self.assertEqual(ns["immediate_dir_count"], 1)
            self.assertEqual(ns["immediate_staged_matches"], 0)
            self.assertEqual(ns["recursive_normal_scenarios"], 1)
            self.assertEqual(ns["recursive_staged_scenarios"], 0)

    def test_03_multiple_cameras_one_scenario(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"c1")
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.12_3.mp4", b"c2")
            _write_bytes(raw / "videos/train" / sc / "vehicle_view" / f"{sc}_vehicle_view.mp4", b"cv")
            audit_synwts(raw, out, probe_videos=False)
            sc_rows = _read_csv(out / "scenarios.csv")
            self.assertEqual(len(sc_rows), 1)
            self.assertEqual(int(sc_rows[0]["video_count"]), 3)
            self.assertEqual(int(sc_rows[0]["camera_count"]), 3)
            self.assertEqual(int(sc_rows[0]["overhead_videos"]), 2)
            self.assertEqual(int(sc_rows[0]["vehicle_videos"]), 1)

    def test_04_identical_leaf_names_different_parents(self) -> None:
        c1 = classify_relative_path(("20230707_12_SN17_T1", "overhead_view", "20230707_12_SN17_T1_192.168.0.11_1.mp4"))
        c2 = classify_relative_path(("normal_trimmed", "20230707_12_SN17_T1", "overhead_view", "20230707_12_SN17_T1_192.168.0.11_1.mp4"))
        self.assertNotEqual(c1["canonical_scenario_key"], c2["canonical_scenario_key"])
        self.assertEqual(c1["original_scenario_id"], c2["original_scenario_id"])
        self.assertEqual(c1["scenario_kind"], "staged")
        self.assertEqual(c2["scenario_kind"], "normal_trimmed")

        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            leaf = "shared_leaf_name"
            _write_bytes(raw / "videos/train" / "parent_a" / leaf / "overhead_view" / f"{leaf}_192.168.0.11_1.mp4", b"a")
            _write_bytes(raw / "videos/train" / "parent_b" / leaf / "overhead_view" / f"{leaf}_192.168.0.11_1.mp4", b"b")
            audit_synwts(raw, out, probe_videos=False)
            sc_rows = _read_csv(out / "scenarios.csv")
            self.assertEqual(len(sc_rows), 2)
            self.assertEqual({r["canonical_scenario_key"] for r in sc_rows}, {"parent_a/shared_leaf_name", "parent_b/shared_leaf_name"})
            self.assertEqual({r["scenario_kind"] for r in sc_rows}, {"unresolved"})

    def test_05_missing_optional_vqa_not_corrupt(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            (raw / "videos/val").mkdir(parents=True, exist_ok=True)
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"v")
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                _make_caption([f"{sc}_192.168.0.11_1.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "1.0"}
                ]),
            )
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertEqual(summary["issue_counts_by_severity"].get("CRITICAL", 0), 0)
            self.assertEqual(summary["issue_counts_by_category"].get("invalid_vqa_entry", 0), 0)
            vid_rows = _read_csv(out / "videos.csv")
            self.assertEqual(vid_rows[0]["vqa_assoc"], "none_optional")

    def test_06_malformed_json_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"v")
            bad = raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json"
            bad.parent.mkdir(parents=True, exist_ok=True)
            bad.write_text("{not valid json", encoding="utf-8")
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertEqual(summary["annotation_schema_summary"]["caption"]["errors"], 1)
            self.assertGreaterEqual(summary["issue_counts_by_category"].get("invalid_annotation_json", 0), 1)

    def test_07_missing_referenced_video_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                _make_caption([f"{sc}_missing_cam.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "1.0"}
                ]),
            )
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertGreaterEqual(summary["issue_counts_by_category"].get("missing_video_reference", 0), 1)
            self.assertEqual(summary["reconciliation"]["train"]["orphan_caption_files"], 1)

    def test_08_zero_byte_and_lfs_pointer_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc1 = "20230707_12_SN17_T1"
            sc2 = "20230707_15_SY4_T1"
            lfs_body = b"version https://git-lfs.github.com/spec/v1\noid sha256:0000\nsize 12345\n"
            _write_bytes(raw / "videos/train" / sc1 / "overhead_view" / f"{sc1}_192.168.0.11_1.mp4", b"")
            lfs_p = raw / "videos/train" / sc2 / "overhead_view" / f"{sc2}_192.168.0.11_1.mp4"
            _write_bytes(lfs_p, lfs_body)
            self.assertTrue(is_lfs_pointer(lfs_p))
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertEqual(summary["reconciliation"]["train"]["zero_byte_videos"], 1)
            self.assertEqual(summary["reconciliation"]["train"]["lfs_pointer_videos"], 1)
            self.assertGreaterEqual(summary["issue_counts_by_category"].get("zero_byte_video", 0), 1)
            self.assertGreaterEqual(summary["issue_counts_by_category"].get("git_lfs_pointer", 0), 1)

    def test_09_duplicate_canonical_keys_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            # Two files with identical scenario, view, and derived camera_id (.mp4 vs .mov)
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"v1")
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mov", b"v2")
            summary = audit_synwts(raw, out, probe_videos=False)
            self.assertEqual(summary["split_overlap_summary"]["within_split_duplicate_keys"], 1)
            self.assertGreaterEqual(summary["issue_counts_by_category"].get("duplicate_video_canonical_key", 0), 1)

    def test_10_cross_split_overlap_and_exact_duplicate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            payload = b"identical-video-bytes-123456"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", payload)
            _write_bytes(raw / "videos/val" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", payload)
            summary = audit_synwts(raw, out, probe_videos=False)
            ov = summary["split_overlap_summary"]
            self.assertEqual(ov["canonical_key_overlap_count"], 1)
            self.assertEqual(ov["leaf_id_overlap_count"], 1)
            self.assertEqual(ov["exact_sha256_duplicate_pairs"], 1)

    def test_11_invalid_timestamp_windows_detected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230922_17_SN47_T1"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.12_2.mp4", b"fake")
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                _make_caption([f"{sc}_192.168.0.12_2.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "4.0"},
                    {"labels": ["1"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "4.0", "end_time": "15.0"},
                    {"labels": ["2"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "15.6", "end_time": "21.0"},
                    {"labels": ["3"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "22.0", "end_time": "18.0"},
                ]),
            )
            fake_meta = {
                "ok": True, "error": "", "codec": "h264", "width": 1920, "height": 1080,
                "r_frame_rate": "30/1", "avg_frame_rate": "30/1", "start_time": 0.0,
                "duration_sec": 11.96, "nb_frames": 359,
            }
            fake_dec = {
                "ok": True, "error": "", "decoded_frame_count": 359,
                "first_best_effort_time": 0.0, "last_best_effort_time": 11.933,
                "last_non_na_pts_time": 11.867, "na_pts_frame_count": 2,
            }
            with (
                mock.patch("evi_vla.data.inventory.shutil.which", return_value="ffprobe"),
                mock.patch("evi_vla.data.inventory.probe_video_metadata", return_value=fake_meta),
                mock.patch("evi_vla.data.inventory.probe_decoded_frame_timestamps", return_value=fake_dec),
            ):
                audit_synwts(raw, out, probe_videos=True)

            ts_rows = {r["phase_label"]: r["window_status"] for r in _read_csv(out / "timestamp_anomalies.csv")}
            self.assertEqual(ts_rows["0"], "valid")
            self.assertEqual(ts_rows["1"], "partial_extends_past_video_end")
            self.assertEqual(ts_rows["2"], "invalid_starts_after_video_end")
            self.assertEqual(ts_rows["3"], "invalid_start_gt_end")

    def test_12_qa_pair_counting_observed_schemas(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            p_ep = d / "ep.json"
            _write_json(p_ep, [{
                "id": 1,
                "overhead_videos": ["v.mp4"],
                "event_phase": [
                    {
                        "start_time": "0.0", "end_time": "1.0", "labels": ["avoidance"],
                        "conversations": [
                            {"question": "Q1?", "a": "x", "b": "y", "correct": "a"},
                            {"question": "Q2?", "a": "x", "b": "y", "c": "z", "correct": "c"},
                            {"question": "Bad?", "a": "x", "b": "y", "correct": "z"},
                        ],
                    }
                ],
            }])
            res_ep = parse_vqa_file(p_ep)
            self.assertTrue(res_ep["ok"])
            self.assertEqual(res_ep["conversation_entries"], 3)
            self.assertEqual(res_ep["valid_qa_pairs"], 2)
            self.assertEqual(res_ep["invalid_qa_pairs"], 1)

            p_env = d / "env.json"
            _write_json(p_env, [{
                "id": 1,
                "overhead_videos": ["v.mp4"],
                "environment": [
                    {"question": "Weather?", "a": "Clear", "b": "Rain", "correct": "a"},
                    {"question": "Road?", "a": "Dry", "b": "Wet", "c": "Snow", "correct": "a"},
                ],
            }])
            res_env = parse_vqa_file(p_env)
            self.assertTrue(res_env["ok"])
            self.assertEqual(res_env["environment_entries"], 2)
            self.assertEqual(res_env["valid_qa_pairs"], 2)
            self.assertEqual(res_env["invalid_qa_pairs"], 0)

    def test_13_refuses_existing_output_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            raw.mkdir()
            (raw / "videos/train").mkdir(parents=True)
            out.mkdir()
            with self.assertRaises(FileExistsError):
                audit_synwts(raw, out, probe_videos=False)

    def test_14_raw_dataset_write_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td) / "raw"
            out = Path(td) / "out"
            sc = "20230707_12_SN17_T1"
            _write_bytes(raw / "videos/train" / sc / "overhead_view" / f"{sc}_192.168.0.11_1.mp4", b"data")
            _write_json(
                raw / "annotations/caption/train" / sc / "overhead_view" / f"{sc}_caption.json",
                _make_caption([f"{sc}_192.168.0.11_1.mp4"], [
                    {"labels": ["0"], "caption_pedestrian": "p", "caption_vehicle": "v", "start_time": "0.0", "end_time": "1.0"}
                ]),
            )
            before = _snapshot_tree(raw)
            audit_synwts(raw, out, probe_videos=False)
            after = _snapshot_tree(raw)
            self.assertEqual(before, after)

    def test_15_fictional_records_and_sidecar_validation(self) -> None:
        demo_dir = REPO_ROOT / "tools" / "reference" / "EVI_VLA_V4_Tools"
        rec_path = demo_dir / "demo_records.jsonl"
        side_path = demo_dir / "demo_sidecar.jsonl"
        res = validate_demo_fixtures(rec_path, side_path)
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["records_count"], 3)
        self.assertEqual(res["sidecars_count"], 3)
        self.assertTrue(res["checks"]["all_sidecars_ineligible_for_fusion"])
        self.assertTrue(res["checks"]["unknown_preserved_without_conversion"])

        # Negative mutation test: flip eligible_for_fusion to True & corrupt a pair
        with tempfile.TemporaryDirectory() as td:
            bad_rec = Path(td) / "rec.jsonl"
            bad_side = Path(td) / "side.jsonl"
            recs = [json.loads(ln) for ln in rec_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            sides = [json.loads(ln) for ln in side_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            recs[0]["incident_type"] = "no_incident"  # supports + no_incident is invalid
            sides[0]["eligible_for_fusion"] = True
            bad_rec.write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
            bad_side.write_text("\n".join(json.dumps(s) for s in sides) + "\n", encoding="utf-8")
            bad_res = validate_demo_fixtures(bad_rec, bad_side)
            self.assertEqual(bad_res["status"], "FAIL")
            self.assertFalse(bad_res["checks"]["stance_incident_type_consistent"])
            self.assertFalse(bad_res["checks"]["all_sidecars_ineligible_for_fusion"])

    def test_16_bbox_and_caption_edge_cases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bpath = d / "b.json"
            _write_json(bpath, {"annotations": [
                {"image_id": 0, "bbox": [10, 20, 0, 50], "auto-generated": True, "phase_number": "0"},
                {"image_id": 1, "bbox": [10, 20, 30, 40], "auto-generated": False, "phase_number": "0"},
            ]})
            bres = parse_bbox_file(bpath)
            self.assertTrue(bres["ok"])
            self.assertEqual(bres["zero_or_invalid_boxes"], 1)
            self.assertEqual(bres["auto_generated_count"], 1)

            cpath = d / "c.json"
            _write_json(cpath, {
                "vehicle_view": ["v.mp4"],
                "event_phase": [
                    {"labels": ["0"], "caption_pedestrian": "a", "caption_vehicle": "b", "start_time": "0", "end_time": "1"},
                    {"labels": ["0"], "caption_pedestrian": "a", "caption_vehicle": "b", "start_time": "1", "end_time": "2"},
                ],
            })
            cres = parse_caption_file(cpath)
            self.assertTrue(cres["ok"])
            self.assertEqual(cres["repeated_phase_labels"], ["0"])


if __name__ == "__main__":
    unittest.main()
