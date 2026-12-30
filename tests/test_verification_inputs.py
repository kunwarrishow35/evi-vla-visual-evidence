"""Automated tests for Stage 2D (Prompt 10B) verification inputs and adapters."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.verification.evidence_adapter import (  # noqa: E402
    make_sensor_unavailable_record,
    make_synthetic_evidence_fixtures,
    map_choice_to_stance,
)
from evi_vla.verification.hypotheses import get_hypothesis  # noqa: E402
from evi_vla.verification.input_builder import (  # noqa: E402
    VerificationInputError,
    load_verification_inputs_jsonl,
)
from evi_vla.verification.prediction_schema import get_research_prediction_schema  # noqa: E402
from evi_vla.verification.prompts import (  # noqa: E402
    ANSWER_MAPPING,
    VERIFICATION_SYSTEM_PROMPT,
    VERIFICATION_USER_PROMPT,
    check_prompt_text_clean,
    render_verification_messages,
)


class TestStage2DVerificationInputs(unittest.TestCase):
    def test_01_hypothesis_registry_and_abc_mapping(self) -> None:
        h = get_hypothesis("pedestrian_vehicle_conflict")
        self.assertIn("pedestrian and vehicle in conflict", h.claim_text)
        with self.assertRaises(ValueError):
            get_hypothesis("unsupported_fake_type")
        self.assertEqual(ANSWER_MAPPING, {"A": "supports", "B": "contradicts", "C": "not_visible"})
        self.assertEqual(map_choice_to_stance("a"), "supports")
        self.assertEqual(map_choice_to_stance("B"), "contradicts")
        self.assertEqual(map_choice_to_stance("c"), "not_visible")
        with self.assertRaises(ValueError):
            map_choice_to_stance("D")

    def test_02_prompt_hygiene_blocks_leaks_and_sample_id(self) -> None:
        check_prompt_text_clean(VERIFICATION_SYSTEM_PROMPT + "\n" + VERIFICATION_USER_PROMPT, sample_id="vp8_abc123")
        with self.assertRaises(ValueError):
            check_prompt_text_clean("Scenario 20230929_SN38 staged", sample_id="x")
        with self.assertRaises(ValueError):
            check_prompt_text_clean("Check vp8_abc123 now", sample_id="vp8_abc123")

    def test_03_text_only_control_removes_frames(self) -> None:
        rec = {
            "sample_id": "vp8_1",
            "task_type": "hypothesis_verification",
            "prompt_version": "verification_prompt_v1",
            "system_prompt": VERIFICATION_SYSTEM_PROMPT,
            "user_prompt": VERIFICATION_USER_PROMPT,
            "frames": [f"outputs/stage1b/run_001/frames/c_1/frame_0{i}.jpg" for i in range(1, 9)],
            "allowed_choices": ["A", "B", "C"],
            "hypothesis_id": "pedestrian_vehicle_conflict",
            "choices": None,
        }
        m_vid = render_verification_messages(rec, include_frames=True)
        m_txt = render_verification_messages(rec, include_frames=False)
        self.assertEqual(len(m_vid["frames"]), 8)
        self.assertEqual(m_txt["frames"], [])
        self.assertIn("No visual frames are supplied.", m_txt["user"])
        self.assertEqual(m_vid["system"], m_txt["system"])

    def test_04_loader_rejects_private_key_and_wrong_frame_count(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "bad1.jsonl"
            p1.write_text(json.dumps({
                "sample_id": "s1", "task_type": "hypothesis_verification",
                "prompt_version": "v1", "system_prompt": "S", "user_prompt": "U",
                "frames": ["f"] * 8, "allowed_choices": ["A", "B", "C"],
                "hypothesis_id": "pedestrian_vehicle_conflict", "choices": None,
                "ground_truth_stance": "supports",
            }) + "\n", encoding="utf-8")
            with self.assertRaises(VerificationInputError):
                load_verification_inputs_jsonl(p1)

            p2 = Path(td) / "bad2.jsonl"
            p2.write_text(json.dumps({
                "sample_id": "s1", "task_type": "hypothesis_verification",
                "prompt_version": "v1", "system_prompt": "S", "user_prompt": "U",
                "frames": ["f"] * 4, "allowed_choices": ["A", "B", "C"],
                "hypothesis_id": "pedestrian_vehicle_conflict", "choices": None,
            }) + "\n", encoding="utf-8")
            with self.assertRaises(VerificationInputError):
                load_verification_inputs_jsonl(p2)

    def test_05_sensor_unavailable_distinct_from_not_visible(self) -> None:
        rec = make_sensor_unavailable_record(
            incident_id="inc_1", camera_id="cam_1", t_start=0.0, t_end=4.0,
            hypothesis_id="pedestrian_vehicle_conflict", reason="stream offline",
        )
        self.assertEqual(rec["sensor_status"], "unavailable")
        self.assertIsNone(rec["stance"])
        self.assertIsNone(rec["confidence"])
        self.assertEqual(rec["objects"], [])

    def test_06_synthetic_fixtures_ineligible_and_raw_schema_separated(self) -> None:
        fixtures = make_synthetic_evidence_fixtures()
        self.assertEqual(len(fixtures), 4)
        for fx in fixtures:
            self.assertTrue(fx["synthetic"])
            self.assertFalse(fx["eligible_for_fusion"])
            self.assertIsNone(fx["confidence"])
            self.assertIsNone(fx["quality"]["blur"])
            self.assertEqual(fx["objects"], [])
        schema = get_research_prediction_schema()
        self.assertIn("raw_candidate_logits", schema["required_fields"])
        self.assertIn("post_processing", schema["required_fields"])
        self.assertIsNone(schema["post_processing_placeholders"]["calibrated_confidence"])


if __name__ == "__main__":
    unittest.main()
