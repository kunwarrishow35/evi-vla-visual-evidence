"""Focused tests for Prompt 14B Qwen3-VL-4B spatiotemporal v2 (T1–T7) & Notebook 04."""
from __future__ import annotations

import ast
import contextlib
import json
import py_compile
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.qwen3_spatiotemporal import runtime as qrt  # noqa: E402
from evi_vla.qwen3_spatiotemporal.t7_sampling import select_interaction_centered_16_frames  # noqa: E402


class TestQwen3Spatiotemporal(unittest.TestCase):
    def test_01_t7_allocation_4_8_4_and_redistribution(self) -> None:
        pts_long = [i / 30.0 for i in range(360)]  # 12.0s @ 30fps
        res = select_interaction_centered_16_frames(
            frame_timestamps=pts_long, source_start=0.0, source_end=12.0, anchor_sec=6.0
        )
        self.assertTrue(res["ok"])
        self.assertEqual(res["quotas"], {"early": 4, "dense": 8, "late": 4})
        self.assertEqual(len(res["indices"]), 16)
        self.assertEqual(len(set(res["indices"])), 16)
        self.assertFalse(res["redistributed"])
        self.assertTrue(all(res["indices"][i] < res["indices"][i + 1] for i in range(15)))

        # Early anchor -> early region empty -> redistributes cleanly to dense/late
        res_early = select_interaction_centered_16_frames(
            frame_timestamps=pts_long, source_start=0.0, source_end=12.0, anchor_sec=1.0
        )
        self.assertTrue(res_early["ok"])
        self.assertEqual(res_early["quotas"]["early"], 0)
        self.assertEqual(sum(res_early["quotas"].values()), 16)
        self.assertTrue(res_early["redistributed"])
        self.assertEqual(len(set(res_early["indices"])), 16)

    def test_02_video_metadata_preserves_nonuniform_timestamps(self) -> None:
        rel_pts = [0.0, 1.5, 3.0, 4.5, 5.0, 5.2, 5.4, 5.6, 5.8, 6.0, 6.2, 6.4, 7.5, 9.0, 10.5, 12.0]
        vm = qrt.build_video_metadata({"num_frames": 16, "source_fps": 30.0}, rel_pts_sec=rel_pts)
        idx = vm["frames_indices"]
        self.assertEqual(len(idx), 16)
        self.assertTrue(all(idx[i] < idx[i + 1] for i in range(15)))
        # Non-uniform spacing MUST be reflected (early gap >> dense gap)
        self.assertGreater(idx[1] - idx[0], (idx[5] - idx[4]) * 3)

    def test_03_quant_config_and_score_logits_nan_rejection(self) -> None:
        captured: dict[str, Any] = {}

        class _FakeBnB:
            def __init__(self, **kw: Any) -> None:
                captured.update(kw)

        _ = qrt.build_qwen3_bnb_config(types.SimpleNamespace(float16="FP16"), _FakeBnB)
        self.assertTrue(captured["load_in_4bit"])
        self.assertEqual(captured["bnb_4bit_quant_type"], "nf4")
        self.assertTrue(captured["bnb_4bit_use_double_quant"])
        self.assertEqual(captured["bnb_4bit_compute_dtype"], "FP16")

        vec = np.full((50,), -2.0, dtype=np.float32)
        vec[10], vec[11], vec[12] = 2.0, 1.0, 0.5
        sc = qrt.score_logits(vec, {"A": 10, "B": 11, "C": 12}, ["A", "B", "C"])
        self.assertEqual(sc["predicted_stance"], "supports")
        vec_nan = vec.copy()
        vec_nan[10] = np.nan
        with self.assertRaises(ValueError):
            qrt.score_logits(vec_nan, {"A": 10, "B": 11, "C": 12}, ["A", "B", "C"])

    def test_04_oom_recovery_and_resume_fingerprint_guard(self) -> None:
        class _OomModel:
            config = types.SimpleNamespace(
                video_token_id=151656,
                vision_config=types.SimpleNamespace(patch_size=16, spatial_merge_size=2, temporal_patch_size=2),
            )

            def __call__(self, **kw: Any) -> Any:
                raise RuntimeError("CUDA out of memory.")

        class _FakeProc:
            tokenizer = types.SimpleNamespace(convert_tokens_to_ids=lambda s: 151656)

            def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
                return "prompt"

            def __call__(self, text: Any, videos: Any = None, **kw: Any) -> dict[str, Any]:
                return {
                    "input_ids": np.array([[1] + [151656] * (4 * 16 * 28 // 4)], dtype=np.int64),
                    "video_grid_thw": np.array([[4, 16, 28]], dtype=np.int64),
                }

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "frames").mkdir()
            frels = []
            for i in range(8):
                rel = f"frames/f_{i}.jpg"
                Image.new("RGB", (448, 252), (5, 5, 5)).save(root / rel)
                frels.append(rel)
            rec = {
                "input_id": "tq_1", "case_opaque_id": "ec_1", "config_id": "T6",
                "num_frames": 8, "resolution": [448, 252], "frames": frels,
                "temporal_metadata": {"num_frames": 8, "source_fps": 30.0, "effective_sampling_fps": 2.0, "distinct_source_indices": 8},
                "system_prompt": "S", "user_prompt": "U", "allowed_choices": ["A", "B", "C"],
            }
            out = qrt.execute_call_with_oom_recovery(
                _OomModel(), _FakeProc(), rec, root, {"A": 10, "B": 11, "C": 12},
                torch_module=types.SimpleNamespace(float16=np.float16, cuda=types.SimpleNamespace(is_available=lambda: False), inference_mode=contextlib.nullcontext),
            )
            self.assertEqual(out["status"], "OOM_EXCLUDED")

            # Resume fingerprint guard
            rdir = root / "run"
            ok_rec = {**out, "status": "OK"}
            qrt.save_record(rdir, ok_rec)
            qrt.freeze_run_artifacts(rdir, {"tq_1": ok_rec}, {"run_fingerprint": "fp_A"}, ["tq_1"])
            with self.assertRaises(RuntimeError):
                qrt.load_resume_records(rdir, "fp_B")
            loaded = qrt.load_resume_records(rdir, "fp_A")
            self.assertIn("tq_1", loaded)

    def test_05_notebook04_structure_switches_and_no_subprocess(self) -> None:
        nb_p = REPO_ROOT / "notebooks/04_evi_vla_qwen3_spatiotemporal.ipynb"
        if not nb_p.is_file():
            self.skipTest("Notebook 04 not yet generated")
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 12)
        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        for c in code_cells:
            src = "".join(c["source"])
            ast.parse(src)
            compile(src, f"cell_{c['id']}", "exec")
        # Executed Notebook 04 preserves saved Colab outputs (RUN_REMAINING may be True post-run).
        # Verify default safe switches strictly on the fresh generator output!
        sys.path.insert(0, str(REPO_ROOT / "scripts"))
        import build_qwen3_spatiotemporal_notebook as _nb04_gen
        fresh_nb = _nb04_gen.build_notebook_dict("0" * 64, "0" * 64)
        fresh_code = [c for c in fresh_nb["cells"] if c["cell_type"] == "code"]
        self.assertIn("RUN_REMAINING = False", "".join(fresh_code[7]["source"]))
        self.assertIn("RUN_PRIVATE_ANALYSIS = False", "".join(fresh_code[10]["source"]))
        # No hidden inference subprocess & no legacy space folder
        self.assertNotIn("EVI VLA/", all_code)
        self.assertNotIn("run_inference", all_code)
        self.assertNotIn("C:\\", all_code)
        for marker in ("SPATIOTEMPORAL_INPUTS_OK", "QWEN3_MODEL_READY_OK", "QWEN3_PROCESSOR_PREFLIGHT_OK", "QWEN3_SMOKE_OK", "QWEN3_INFERENCE_COMPLETE", "QWEN3_SPATIOTEMPORAL_EXPERIMENT_COMPLETE"):
            self.assertIn(marker, all_code)
        # Compile new modules & scripts
        for pyf in [
            *(SRC_DIR / "evi_vla/qwen3_spatiotemporal").glob("*.py"),
            REPO_ROOT / "scripts/prepare_qwen3_spatiotemporal.py",
            REPO_ROOT / "scripts/build_qwen3_spatiotemporal_notebook.py",
        ]:
            py_compile.compile(str(pyf), doraise=True)

    def test_06_video_metadata_always_passed_via_kwargs_as_object(self) -> None:
        captured_kw: dict[str, Any] = {}

        class _KwargsOnlyProc:
            def apply_chat_template(self, msgs: Any, tokenize: bool = False, add_generation_prompt: bool = True) -> str:
                return "p"

            def __call__(self, text: Any = None, videos: Any = None, **kwargs: Any) -> dict[str, Any]:
                captured_kw.update(kwargs)
                return {"input_ids": np.array([[1]], dtype=np.int64)}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "frames").mkdir()
            frels = []
            for i in range(4):
                rel = f"frames/f_{i}.jpg"
                Image.new("RGB", (64, 64), (i, 0, 0)).save(root / rel)
                frels.append(rel)
            rec = {
                "input_id": "t_kw", "case_opaque_id": "c", "config_id": "T7",
                "num_frames": 4, "resolution": [64, 64], "frames": frels,
                "temporal_metadata": {
                    "num_frames": 4, "source_fps": 30.0, "effective_sampling_fps": 1.0,
                    "distinct_source_indices": 4, "frame_pts_sec": [0.0, 2.0, 2.2, 5.0],
                },
                "system_prompt": "S", "user_prompt": "U", "allowed_choices": ["A", "B", "C"],
            }
            qrt.prepare_inputs_for_call(_KwargsOnlyProc(), rec, root, include_frames=True)
            self.assertIn("video_metadata", captured_kw)
            self.assertNotIn("fps", captured_kw)
            self.assertFalse(captured_kw["do_sample_frames"])
            vm = captured_kw["video_metadata"][0]
            self.assertTrue(hasattr(vm, "fps") and hasattr(vm, "frames_indices"))
            self.assertEqual(vm.fps, 30.0)
            self.assertEqual(vm.frames_indices, [0, 60, 66, 150])


if __name__ == "__main__":
    unittest.main()
