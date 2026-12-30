"""Synthetic regression tests for Stage 2B model inputs, hygiene, and baseline."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.model_inputs.baseline import (  # noqa: E402
    fit_template_majority,
    predict_template_majority,
)
from evi_vla.model_inputs.prompting import (  # noqa: E402
    ModelInputError,
    load_inputs_jsonl,
    render_prompt,
    verify_images_readable,
)


class TestStage2BModelInputs(unittest.TestCase):
    def test_01_pure_prompt_renderer_answer_independent(self) -> None:
        rec = {
            "sample_id": "s_001",
            "frames": [f"frames/c_abc/frame_0{i}.jpg" for i in range(1, 9)],
            "question": "What is vehicle's field of view?",
            "choices": [
                {"key": "A", "text": "Pedestrian is not visible"},
                {"key": "B", "text": "Pedestrian is visible"},
            ],
            "task_type": "native_vqa",
        }
        p1 = render_prompt(rec)
        # Ensure sample_id and frame paths never enter rendered prompt
        self.assertNotIn("s_001", p1)
        self.assertNotIn("c_abc", p1)
        self.assertNotIn("frame_01", p1)
        self.assertIn("A. Pedestrian is not visible", p1)
        self.assertIn("B. Pedestrian is visible", p1)
        self.assertIn("Return only the letter.", p1)
        # Question-only mode omits frame prefix
        p_txt = render_prompt(rec, include_frames=False)
        self.assertNotIn("Watch these", p_txt)
        self.assertIn("What is vehicle's field of view?", p_txt)

    def test_02_rejects_private_or_answer_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.jsonl"
            p.write_text(json.dumps({
                "sample_id": "s_1", "frames": [], "question": "Q?",
                "choices": [{"key": "A", "text": "x"}, {"key": "B", "text": "y"}],
                "correct": "A",
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p)

    def test_03_rejects_revealing_path_or_duplicate_choices(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "rev.jsonl"
            p1.write_text(json.dumps({
                "sample_id": "s_1",
                "frames": ["frames/20230929_SN38/frame_01.jpg"],
                "question": "Q?",
                "choices": [{"key": "A", "text": "x"}, {"key": "B", "text": "y"}],
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p1)

            p2 = Path(td) / "dup.jsonl"
            p2.write_text(json.dumps({
                "sample_id": "s_2", "frames": [], "question": "Q?",
                "choices": [{"key": "A", "text": "Same"}, {"key": "B", "text": "same"}],
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p2)

    def test_04_rejects_embedded_assistant_turn_and_dup_id(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "turn.jsonl"
            p.write_text(json.dumps({
                "sample_id": "s_1", "frames": [], "question": "Q? Assistant: A",
                "choices": [{"key": "A", "text": "x"}, {"key": "B", "text": "y"}],
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p)

            p2 = Path(td) / "dupid.jsonl"
            row = json.dumps({"sample_id": "s_1", "frames": [], "question": "Q?", "choices": None})
            p2.write_text(row + "\n" + row + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p2)

    def test_05_rejects_wrong_frame_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f.jsonl"
            p.write_text(json.dumps({
                "sample_id": "s_1", "frames": ["frames/c_1/frame_01.jpg", "frames/c_1/frame_02.jpg"],
                "question": "Q?", "choices": None,
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ModelInputError):
                load_inputs_jsonl(p)

    def test_06_fit_only_template_majority_semantic_remapping(self) -> None:
        fit_in = [
            {"sample_id": "f1", "question": "Q1", "choices": [{"key": "A", "text": "Visible"}, {"key": "B", "text": "Not visible"}]},
            {"sample_id": "f2", "question": "Q1", "choices": [{"key": "A", "text": "Not visible"}, {"key": "B", "text": "Visible"}]},
            {"sample_id": "f3", "question": "Q1", "choices": [{"key": "A", "text": "Visible"}, {"key": "B", "text": "Not visible"}]},
        ]
        fit_ref = [
            {"sample_id": "f1", "normalized_answer_key": "A", "normalized_answer_text": "Visible"},
            {"sample_id": "f2", "normalized_answer_key": "B", "normalized_answer_text": "Visible"},
            {"sample_id": "f3", "normalized_answer_key": "B", "normalized_answer_text": "Not visible"},
        ]
        model = fit_template_majority(fit_in, fit_ref)
        self.assertEqual(model["Q1"]["majority_answer_text_lower"], "visible")
        # In DEV, "Visible" is at key B -> remaps to B (not blindly A!)
        dev_in = [
            {"sample_id": "d1", "question": "Q1", "choices": [{"key": "A", "text": "Not visible"}, {"key": "B", "text": "Visible"}]},
            {"sample_id": "d2", "question": "UNSEEN", "choices": [{"key": "A", "text": "Yes"}, {"key": "B", "text": "No"}]},
            {"sample_id": "d3", "question": "Q1", "choices": [{"key": "A", "text": "Other1"}, {"key": "B", "text": "Other2"}]},
        ]
        dev_ref = [
            {"sample_id": "d1", "normalized_answer_key": "B", "normalized_answer_text": "Visible"},
            {"sample_id": "d2", "normalized_answer_key": "A", "normalized_answer_text": "Yes"},
            {"sample_id": "d3", "normalized_answer_key": "A", "normalized_answer_text": "Other1"},
        ]
        pred = predict_template_majority(model, dev_in, dev_ref)
        self.assertEqual(pred["covered"], 1)
        self.assertEqual(pred["abstained"], 2)
        self.assertEqual(pred["unseen_template"], 1)
        self.assertEqual(pred["text_missing_in_choices"], 1)
        self.assertEqual(pred["predictions"][0]["pred_key"], "B")
        self.assertTrue(pred["predictions"][0]["correct"])

    def test_07_verify_images_readable_and_missing(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "frames/c_1").mkdir(parents=True)
            Image.new("RGB", (448, 252), (10, 20, 30)).save(d / "frames/c_1/frame_01.jpg")
            ok = verify_images_readable([{"sample_id": "s1", "frames": ["frames/c_1/frame_01.jpg"]}], frame_pack_root=d)
            self.assertEqual(ok, 1)
            with self.assertRaises(ModelInputError):
                verify_images_readable([{"sample_id": "s1", "frames": ["frames/c_1/missing.jpg"]}], frame_pack_root=d)

    def test_08_builder_rejects_sealed_roles(self) -> None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("b2b", REPO_ROOT / "scripts/build_native_vqa_inputs.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # Ensure sealed roles are never allowed in builder helper
        self.assertFalse(mod.is_role_allowed("CALIBRATION"))
        self.assertFalse(mod.is_role_allowed("LOCKED_VALIDATION"))
        self.assertTrue(mod.is_role_allowed("FIT"))
        self.assertTrue(mod.is_role_allowed("DEVELOPMENT"))


if __name__ == "__main__":
    unittest.main()
