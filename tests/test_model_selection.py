"""Automated tests for Stage 3D model selection preparation, review app, and packaging."""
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

from evi_vla.model_selection.metrics import (  # noqa: E402
    compute_metrics_schema_summary,
    score_native_vqa_predictions,
    score_verification_predictions,
)
from evi_vla.model_selection.packaging import (  # noqa: E402
    build_inference_archive,
    build_private_archive,
    write_sha256sums,
)
from evi_vla.model_selection.review_app import (  # noqa: E402
    SimplifiedReviewStore,
    export_reviews_and_disagreements,
)
from evi_vla.model_selection.selection import (  # noqa: E402
    get_frozen_verification_prompts,
    select_fresh_track_b_windows,
    select_track_a_native_vqa,
)


class TestStage3DModelSelection(unittest.TestCase):
    def test_01_track_a_selection_dev_only_and_deterministic(self) -> None:
        inputs = []
        refs = {}
        lin = {}
        tmpls = ["Q1?", "Q2?", "Q3?", "Q4?"]
        for sc_i in range(15):
            for t_i, q in enumerate(tmpls):
                sid = f"nv_{sc_i:02d}_{t_i}"
                inputs.append({"sample_id": sid, "question": q, "choices": [{"key": "A", "text": "x"}, {"key": "B", "text": "y"}]})
                refs[sid] = {"sample_id": sid, "normalized_answer_key": "A", "normalized_answer_text": "x"}
                lin[sid] = {"role": "DEVELOPMENT", "scenario_key": f"sc_{sc_i:02d}", "question_template": q, "opaque_case_id": f"c_{sc_i:02d}_{t_i}"}

        sel1 = select_track_a_native_vqa(dev_inputs=inputs, dev_refs=refs, lineage_by_id=lin, target=48, seed=42)
        sel2 = select_track_a_native_vqa(dev_inputs=inputs, dev_refs=refs, lineage_by_id=lin, target=48, seed=42)
        self.assertEqual([r["sample_id"] for r in sel1], [r["sample_id"] for r in sel2])
        self.assertEqual(len(sel1), 48)
        self.assertEqual(len({lin[r["sample_id"]]["scenario_key"] for r in sel1}), 15)

        # Reject non-DEVELOPMENT leak
        bad_lin = dict(lin)
        bad_lin["nv_00_0"] = {**bad_lin["nv_00_0"], "role": "LOCKED_VALIDATION"}
        with self.assertRaises(ValueError):
            select_track_a_native_vqa(dev_inputs=inputs, dev_refs=refs, lineage_by_id=bad_lin, target=48, seed=42)

    def test_02_track_b_excludes_quarantined_and_balances_views(self) -> None:
        scs = [{"scenario_key": f"s_{i}", "scene_kind": "staged" if i < 4 else "normal_trimmed"} for i in range(12)]
        wins = []
        for i in range(12):
            # Scenario 0 forced overhead-only
            wins.append({"scenario_key": f"s_{i}", "window_key": f"w_{i}_ov", "view_type": "overhead_view", "research_split": "DEVELOPMENT", "extraction_status": "EXTRACTED"})
            if i > 0:
                wins.append({"scenario_key": f"s_{i}", "window_key": f"w_{i}_vv", "view_type": "vehicle_view", "research_split": "DEVELOPMENT", "extraction_status": "EXTRACTED"})
            # Add quarantined window that MUST be ignored
            wins.append({"scenario_key": f"s_{i}", "window_key": f"w_{i}_q", "view_type": "vehicle_view", "research_split": "DEVELOPMENT", "extraction_status": "QUARANTINED_PARTIAL"})

        picked = select_fresh_track_b_windows(dev_scenarios=scs, dev_extracted_windows=wins, used_scenario_keys=set(), target_overhead=6, target_vehicle=6, seed=42)
        self.assertEqual(len(picked), 12)
        self.assertTrue(all(w["extraction_status"] == "EXTRACTED" for w in picked))
        self.assertEqual(sum(1 for w in picked if w["view_type"] == "overhead_view"), 6)
        self.assertEqual(sum(1 for w in picked if w["view_type"] == "vehicle_view"), 6)

    def test_03_frozen_prompts_match_stage2d_and_3c(self) -> None:
        prompts = get_frozen_verification_prompts()
        self.assertEqual(set(prompts.keys()), {"V0_original", "P1_concise"})
        self.assertIn("Return only A, B, or C.", prompts["V0_original"]["user_prompt"])
        self.assertIn("Is a pedestrian-vehicle conflict visible during this", prompts["P1_concise"]["user_prompt"])
        for p in prompts.values():
            self.assertEqual(len(p["sha256"]), 64)

    def test_04_blind_review_low_first_gating_resume_and_disagreement(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "frames/low/c1").mkdir(parents=True)
            (root / "frames/high/c1").mkdir(parents=True)
            for i in range(1, 9):
                Image.new("RGB", (448, 252), (10, 20, 30)).save(root / f"frames/low/c1/frame_{i:02d}.jpg")
                Image.new("RGB", (896, 504), (10, 20, 30)).save(root / f"frames/high/c1/frame_{i:02d}.jpg")

            manifest = {
                "low_first_gating": True,
                "items": [
                    {"case_key": "rev__s1__LOW", "review_id": "rv_low1", "sample_id": "s1", "resolution": "LOW", "frames": [f"frames/low/c1/frame_{i:02d}.jpg" for i in range(1, 9)]},
                    {"case_key": "rev__s1__HIGH", "review_id": "rv_high1", "sample_id": "s1", "resolution": "HIGH", "frames": [f"frames/high/c1/frame_{i:02d}.jpg" for i in range(1, 9)]},
                ],
            }
            mp = root / "review/review_manifest.json"
            mp.parent.mkdir(parents=True)
            mp.write_text(json.dumps(manifest), encoding="utf-8")
            rev_a = root / "review/submissions/reviewer_A"
            rev_b = root / "review/submissions/reviewer_B"

            store_a = SimplifiedReviewStore(mp, root, rev_a, "A")
            # HIGH must be gated before LOW is saved
            pub1 = store_a.list_accessible_public_items()
            self.assertEqual([x["review_id"] for x in pub1], ["rv_low1"])
            with self.assertRaises(PermissionError):
                store_a.resolve_frame_path("rv_high1", 0)
            with self.assertRaises(PermissionError):
                store_a.save_judgment(review_id="rv_high1", stance="supports", unresolved=False)

            # Save LOW -> HIGH becomes unlocked & resolution-specific
            store_a.save_judgment(review_id="rv_low1", stance="not_visible", unresolved=False, observation="too small")
            pub2 = store_a.list_accessible_public_items()
            self.assertEqual({x["review_id"] for x in pub2}, {"rv_low1", "rv_high1"})
            # Ensure blind public item leaks zero resolution/sample_id/path fields
            for item in pub2:
                self.assertEqual(set(item.keys()), {"review_id", "saved", "record"})

            store_a.save_judgment(review_id="rv_high1", stance="supports", unresolved=False, observation="clear conflict")

            # Reviewer B disagrees on LOW, agrees on HIGH
            store_b = SimplifiedReviewStore(mp, root, rev_b, "B")
            store_b.save_judgment(review_id="rv_low1", stance="contradicts", unresolved=False)
            store_b.save_judgment(review_id="rv_high1", stance="supports", unresolved=False)

            exp = export_reviews_and_disagreements(mp, root / "review/submissions")
            self.assertEqual(exp["status"], "PARTIAL")
            self.assertEqual(exp["disagreement_case_keys"], ["rev__s1__LOW"])
            self.assertEqual(len(exp["labels"]), 1)
            self.assertEqual(exp["labels"][0]["resolution"], "HIGH")
            self.assertEqual(exp["labels"][0]["stance"], "supports")

    def test_05_metrics_absent_class_and_unresolved_handling(self) -> None:
        v_res = score_verification_predictions(
            predictions=[
                {"case_key": "k1", "predicted_stance": "supports"},
                {"case_key": "k2", "predicted_stance": "not_visible"},
            ],
            verified_labels=[
                {"case_key": "k1", "stance": "supports", "unresolved": False},
                {"case_key": "k2", "stance": None, "unresolved": True},
            ],
            resolution="HIGH",
        )
        self.assertEqual(v_res["status"], "SCORED")
        self.assertEqual(v_res["n_verified"], 1)
        self.assertEqual(v_res["unresolved_excluded"], 1)
        self.assertTrue(v_res["absent_class_warning"])
        self.assertIsNone(v_res["per_class"]["contradicts"]["f1"])

        pend = score_verification_predictions(
            predictions=[{"case_key": "k1", "predicted_stance": "supports"}],
            verified_labels=[{"case_key": "k1", "stance": None, "unresolved": True}],
        )
        self.assertEqual(pend["status"], "LABELS_PENDING")

        a_res = score_native_vqa_predictions(
            visual_preds=[{"sample_id": "s1", "predicted_letter": "B"}],
            text_only_preds=[{"sample_id": "s1", "predicted_letter": "A"}],
            references=[{"sample_id": "s1", "normalized_answer_key": "B", "normalized_answer_text": "yes", "question_template": "Q?", "choices": [{"key": "A", "text": "no"}, {"key": "B", "text": "yes"}]}],
            fit_majority_model={"Q?": {"majority_answer_text_lower": "yes"}},
        )
        self.assertEqual(a_res["visual_accuracy"], 1.0)
        self.assertEqual(a_res["text_only_accuracy"], 0.0)
        self.assertEqual(a_res["visual_minus_text_pp"], 100.0)
        self.assertEqual(a_res["fit_template_majority_baseline"]["correct"], 1)
        self.assertIn("peak_allocated_mib", compute_metrics_schema_summary())

    def test_06_packaging_round_trip_and_private_rebuild(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for sub in ("inputs", "private", "review/submissions", "frames/low/c1", "frames/high/c1", "release"):
                (root / sub).mkdir(parents=True)
            for i in range(1, 9):
                Image.new("RGB", (448, 252), (1, 2, 3)).save(root / f"frames/low/c1/frame_{i:02d}.jpg")
                Image.new("RGB", (896, 504), (1, 2, 3)).save(root / f"frames/high/c1/frame_{i:02d}.jpg")
            lows = [f"frames/low/c1/frame_{i:02d}.jpg" for i in range(1, 9)]
            highs = [f"frames/high/c1/frame_{i:02d}.jpg" for i in range(1, 9)]
            (root / "inputs/track_a_native_vqa_48.jsonl").write_text(json.dumps({"sample_id": "msa_1", "task_type": "native_vqa", "system_prompt": "S", "user_prompt_visual": "U", "user_prompt_text_only": "U", "question": "Q", "choices": [], "allowed_choices": ["A"], "frames_low": lows, "frames_high": highs}) + "\n", encoding="utf-8")
            (root / "inputs/track_b_verification_24.jsonl").write_text(json.dumps({"sample_id": "msb_1", "task_type": "hypothesis_verification", "hypothesis_id": "pedestrian_vehicle_conflict", "allowed_choices": ["A", "B", "C"], "answer_mapping": {"A": "supports", "B": "contradicts", "C": "not_visible"}, "prompts": {}, "frames_low": lows, "frames_high": highs}) + "\n", encoding="utf-8")
            (root / "inputs/verification_prompts.json").write_text("{}", encoding="utf-8")
            for fn in ("track_a_references.jsonl", "track_a_lineage.csv", "track_b_lineage.csv", "frame_correspondence.csv", "fit_template_majority_model.json", "selection_summary.json"):
                (root / f"private/{fn}").write_text("{}\n", encoding="utf-8")
            (root / "review/review_manifest.json").write_text(json.dumps({"low_first_gating": True, "items": [{"case_key": "rev__msb_1__LOW", "review_id": "rv_1", "sample_id": "msb_1", "resolution": "LOW", "frames": lows}]}), encoding="utf-8")

            inf = build_inference_archive(root, root / "release")
            priv1 = build_private_archive(root, root / "release")
            self.assertEqual(priv1["human_review_status"], "PENDING")
            self.assertEqual(inf["verified"]["internal_checksums_ok"], inf["entries"] - 1)

            # Save a real judgment and confirm private archive rebuilds independently without touching inference ZIP
            st = SimplifiedReviewStore(root / "review/review_manifest.json", root, root / "review/submissions/reviewer_A", "A")
            st.save_judgment(review_id="rv_1", stance="supports", unresolved=False)
            priv2 = build_private_archive(root, root / "release")
            self.assertEqual(priv2["human_review_status"], "COMPLETE")
            self.assertNotEqual(priv1["sha256"], priv2["sha256"])
            sums = write_sha256sums(root / "release")
            self.assertTrue(sums.is_file())


if __name__ == "__main__":
    unittest.main()
