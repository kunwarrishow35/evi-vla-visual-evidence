"""Automated synthetic tests for Stage 2A.1 leakage audit modules."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.audits.leakage.annotation_overlap import audit_annotation_overlaps  # noqa: E402
from evi_vla.audits.leakage.graph_and_panels import build_dependency_graph  # noqa: E402
from evi_vla.audits.leakage.identifier_audit import audit_raw_caption_ids  # noqa: E402
from evi_vla.audits.leakage.lineage import build_source_lineage, parse_scenario_components  # noqa: E402
from evi_vla.audits.leakage.visual_similarity import calibrate_synthetic_thresholds, compute_frame_descriptors, compute_ssim_gray  # noqa: E402


class TestLeakageAuditTooling(unittest.TestCase):
    def test_01_caption_id_type_coercion_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)
            p1 = raw / "annotations/caption/train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_0/overhead_view/a_caption.json"
            p2 = raw / "annotations/caption/val/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1/overhead_view/b_caption.json"
            p1.parent.mkdir(parents=True)
            p2.parent.mkdir(parents=True)
            p1.write_text(json.dumps({"id": 1752, "overhead_videos": ["a.mp4"], "event_phase": []}), encoding="utf-8")
            p2.write_text(json.dumps({"id": "1752", "overhead_videos": ["b.mp4"], "event_phase": []}), encoding="utf-8")

            assign = {
                "train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_0": {"research_split": "FIT"},
                "val/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1": {"research_split": "LOCKED_VALIDATION"},
            }
            recs, shared, summary = audit_raw_caption_ids(
                raw_root=raw, scenario_assignments=assign, window_counts_by_sc={}, native_phase_counts_by_sc={},
            )
            self.assertEqual(len(recs), 2)
            self.assertEqual(len(summary["coercion_or_case_collisions"]), 1)
            self.assertEqual(summary["cross_official_train_val_shared_ids"], 1)
            self.assertEqual(len(shared), 2)

    def test_02_lineage_bijection_and_session_parsing(self) -> None:
        comp = parse_scenario_components("20231013_101824_normal_192.168.0.17_4_event_0", "normal_trimmed")
        self.assertEqual(comp["session_prefix"], "20231013_101824_normal")
        self.assertEqual(comp["camera_component"], "192.168.0.17_4")
        self.assertEqual(comp["event_suffix"], "event_0")

        recs = [
            {"scenario_key": "train/normal_trimmed/20231013_101824_normal_192.168.0.17_4_event_0", "official_split": "train", "research_split": "FIT", "scene_kind": "normal_trimmed", "raw_id_value": "u1", "raw_id_json_type": "str"},
            {"scenario_key": "val/normal_trimmed/20231013_101824_normal_192.168.0.17_4_event_1", "official_split": "val", "research_split": "LOCKED_VALIDATION", "scene_kind": "normal_trimmed", "raw_id_value": "u1", "raw_id_json_type": "str"},
            {"scenario_key": "train/normal_trimmed/20231013_101824_normal_192.168.0.11_1_event_0", "official_split": "train", "research_split": "FIT", "scene_kind": "normal_trimmed", "raw_id_value": "u2", "raw_id_json_type": "str"},
        ]
        assign = {r["scenario_key"]: {"official_split": r["official_split"], "research_split": r["research_split"]} for r in recs}
        lrows, xwalk, lsum = build_source_lineage(caption_id_records=recs, scenario_assignments=assign)
        self.assertTrue(lsum["caption_id_to_session_camera_bijection_holds"])
        self.assertEqual(lsum["normal_trimmed_unique_session_prefixes"], 1)
        self.assertEqual(xwalk[0]["official_train_count"], 2)
        self.assertEqual(xwalk[0]["official_val_count"], 1)

    def test_03_dependency_graph_confidence_levels(self) -> None:
        lrows = [
            {"scenario_key": "train/a", "scene_kind": "normal_trimmed", "caption_id": "u1", "session_prefix": "s1"},
            {"scenario_key": "val/b", "scene_kind": "normal_trimmed", "caption_id": "u1", "session_prefix": "s1"},
            {"scenario_key": "train/c", "scene_kind": "normal_trimmed", "caption_id": "u2", "session_prefix": "s1"},
        ]
        assign = {
            "train/a": {"research_split": "FIT"},
            "val/b": {"research_split": "LOCKED_VALIDATION"},
            "train/c": {"research_split": "DEVELOPMENT"},
        }
        edges, comps, gsum = build_dependency_graph(
            lineage_rows=lrows, exact_video_sha_pairs=[], scenario_assignments=assign,
            window_counts_by_sc={"train/a": 5, "val/b": 5, "train/c": 5},
        )
        # CONFIRMED has 3 isolated components (no exact hash match)
        self.assertEqual(gsum["CONFIRMED"]["components_crossing_research_splits"], 0)
        # STRONGLY_SUPPORTED merges a and b (1 crossing component)
        self.assertEqual(gsum["STRONGLY_SUPPORTED"]["components_crossing_research_splits"], 1)
        self.assertEqual(gsum["STRONGLY_SUPPORTED"]["total_components"], 2)
        # POSSIBLE merges all 3 into 1 component
        self.assertEqual(gsum["POSSIBLE"]["total_components"], 1)
        self.assertEqual(gsum["POSSIBLE"]["max_component_size"], 3)

    def test_04_synthetic_visual_similarity_calibration(self) -> None:
        cal = calibrate_synthetic_thresholds()
        m = cal["synthetic_measurements"]
        self.assertEqual(m["identical"]["dhash_hamming"], 0)
        self.assertEqual(m["identical"]["phash_hamming"], 0)
        self.assertAlmostEqual(m["identical"]["cosine_sim"], 1.0, places=4)
        self.assertAlmostEqual(m["identical"]["ssim"], 1.0, places=4)
        self.assertGreater(m["brightness_plus10"]["cosine_sim"], 0.99)
        self.assertLess(m["unrelated"]["cosine_sim"], 0.5)

    def test_05_identical_pixels_reencoded_jpeg(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rng = np.random.default_rng(7)
            yy, xx = np.mgrid[0:252, 0:448]
            grad = ((xx / 448.0 * 140) + (yy / 252.0 * 90)).astype(np.uint8)
            arr = np.clip((rng.integers(0, 256, size=(252, 448, 3), dtype=np.uint8) // 3) + grad[:, :, None], 0, 255).astype(np.uint8)
            im = Image.fromarray(arr, mode="RGB")
            p1 = Path(td) / "q95.jpg"
            p2 = Path(td) / "q75.jpg"
            im.save(p1, format="JPEG", quality=95)
            im.save(p2, format="JPEG", quality=75)
            with Image.open(p1) as i1, Image.open(p2) as i2:
                d1, h1, v1 = compute_frame_descriptors(i1)
                d2, h2, v2 = compute_frame_descriptors(i2)
                s = compute_ssim_gray(np.asarray(i1.convert("L"), dtype=np.float32), np.asarray(i2.convert("L"), dtype=np.float32))
            self.assertLessEqual(int(np.sum(d1 != d2)), 2)
            self.assertGreater(float(np.dot(v1, v2)), 0.995)
            self.assertGreater(s, 0.95)

    def test_06_annotation_overlap_generic_template_no_val_answer_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)
            p_tr = raw / "annotations/vqa/train/s1/overhead_view/s1.json"
            p_va = raw / "annotations/vqa/val/s2/overhead_view/s2.json"
            p_tr.parent.mkdir(parents=True)
            p_va.parent.mkdir(parents=True)
            p_tr.write_text(json.dumps([{"id": 1, "event_phase": [{"conversations": [{"question": "What is weather?", "a": "Clear", "correct": "a"}]}]}]), encoding="utf-8")
            p_va.write_text(json.dumps([{"id": 2, "event_phase": [{"conversations": [{"question": "What is weather?", "a": "SECRET_VAL_ANSWER", "correct": "a"}]}]}]), encoding="utf-8")
            assign = {"train/s1": {"research_split": "FIT"}, "val/s2": {"research_split": "LOCKED_VALIDATION"}}
            findings, summary = audit_annotation_overlaps(raw_root=raw, scenario_assignments=assign)
            self.assertEqual(summary["cross_split_shared_vqa_question_templates"], 1)
            self.assertNotIn("SECRET_VAL_ANSWER", json.dumps(findings))
            self.assertNotIn("SECRET_VAL_ANSWER", json.dumps(summary))


if __name__ == "__main__":
    unittest.main()
