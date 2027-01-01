"""Comprehensive Stage 3C tests: D0–D6 logic, resume, budget, hygiene, and Notebook 03 dry run.

All synthetic fixtures live strictly inside this test module. No real model
downloads, GPU calls, or modifications to prior notebooks/runs occur.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import math
import py_compile
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.diagnostics.collapse_analysis import (  # noqa: E402
    jensen_shannon_divergence,
    load_and_verify_baseline_predictions,
    normalized_entropy,
    run_d0_baseline_analysis,
    shannon_entropy,
)
from evi_vla.diagnostics.diagnostic_plan import (  # noqa: E402
    EXPECTED_TOTAL_DIAGNOSTIC_CALLS,
    build_diagnostic_plan,
    build_diagnostic_run_identity,
    compute_diagnostic_fingerprint,
)
from evi_vla.diagnostics.diagnostic_prompts import (  # noqa: E402
    BASELINE_SYSTEM_PROMPT,
    D2_MAPPINGS,
    build_verification_user_prompt,
    decode_semantic_label,
    remap_letter_scores_to_semantic,
)
from evi_vla.diagnostics.diagnostic_reporting import (  # noqa: E402
    analyze_d2_answer_rotation,
    write_diagnostic_outputs,
)
from evi_vla.diagnostics.diagnostic_runner import (  # noqa: E402
    compute_diagnostics_code_hash,
    evaluate_d1_reproduction,
    execute_diagnostic_call,
    load_diagnostic_resume_state,
    save_diagnostic_record,
    verify_diagnostic_token_boundaries,
)
from evi_vla.diagnostics.visual_controls import (  # noqa: E402
    build_deterministic_shuffle_permutation,
    build_donor_mapping,
    build_repeated_frame_indices,
    load_control_video_array_rgb,
    validate_frame_permutation,
)
from evi_vla.zero_shot.archive import (  # noqa: E402
    ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    EXPECTED_INFERENCE_ENTRIES,
    EXPECTED_INTERNAL_CHECKSUMS,
    INFERENCE_ZIP_NAME,
    PINNED_INFERENCE_ZIP_SHA256,
    extract_verified_zip,
    load_and_validate_inference_pack,
    sha256_file,
)

RELEASE_DIR = REPO_ROOT / "outputs" / "stage2e_colab_pack" / "run_003" / "release"
REAL_INF_ZIP = RELEASE_DIR / INFERENCE_ZIP_NAME
REAL_SUMS = RELEASE_DIR / "SHA256SUMS.txt"
CFG_PATH = REPO_ROOT / "configs" / "collapse_diagnostics_v1.json"
NB03_PATH = REPO_ROOT / "notebooks" / "03_evi_vla_collapse_diagnostics.ipynb"


class _FakeTensor:
    def __init__(self, arr: np.ndarray) -> None:
        self._arr = np.asarray(arr)

    @property
    def shape(self) -> tuple[int, ...]:
        return self._arr.shape

    @property
    def dtype(self) -> np.dtype:
        return self._arr.dtype

    def is_floating_point(self) -> bool:
        return bool(np.issubdtype(self._arr.dtype, np.floating))

    def detach(self) -> "_FakeTensor":
        return self

    def cpu(self) -> "_FakeTensor":
        return self

    def float(self) -> "_FakeTensor":
        return _FakeTensor(self._arr.astype(np.float32))

    def contiguous(self) -> "_FakeTensor":
        return _FakeTensor(np.ascontiguousarray(self._arr))

    def numpy(self) -> np.ndarray:
        return self._arr

    def tolist(self) -> Any:
        return self._arr.tolist()

    def to(self, *args: Any, **kwargs: Any) -> "_FakeTensor":
        return self

    def __getitem__(self, idx: Any) -> "_FakeTensor":
        return _FakeTensor(self._arr[idx])


class _FakeTokenizer:
    TIDS = {"A": 32, "B": 33, "C": 34, "D": 35}
    is_fast = True

    def convert_tokens_to_ids(self, tok: str) -> int:
        return 151656 if tok == "<|video_pad|>" else (151655 if tok == "<|image_pad|>" else self.TIDS.get(tok, 999))

    def decode(self, ids: list[int]) -> str:
        return f"dec:{ids}"


class _FakeVideoProcessor:
    temporal_patch_size = 2
    merge_size = 2
    is_fast = True

    def preprocess(self, videos: Any = None, fps: float = 2.0, do_sample_frames: bool = False) -> None:
        pass


class _FakeImageProcessor:
    is_fast = True


class _FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = _FakeTokenizer()
        self.video_processor = _FakeVideoProcessor()
        self.image_processor = _FakeImageProcessor()

    def apply_chat_template(self, messages: list[dict[str, Any]], tokenize: bool = False, add_generation_prompt: bool = True) -> str:
        parts = []
        for m in messages:
            c = m["content"]
            body = "".join("<|video_pad|>" if x["type"] == "video" else x["text"] for x in c) if isinstance(c, list) else str(c)
            parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(self, text: list[str], videos: list[np.ndarray] | None = None, padding: bool = False, return_tensors: str = "pt", fps: float | None = None, do_sample_frames: bool | None = None) -> dict[str, Any]:
        prompt_part, suffix = text[0].split("<|im_start|>assistant\n", 1)
        base = [100 + (ord(c) % 40) for c in prompt_part[:24]]
        out: dict[str, Any] = {}
        if videos is not None:
            arr = videos[0]
            assert arr.shape == (8, 252, 448, 3) and arr.dtype == np.uint8
            vis_toks = (4 * 4 * 6) // 4  # 24 video tokens
            ids = base + ([151656] * vis_toks) + [199]
            pv = np.array([[float(arr[i].mean()), float(arr[i].std())] for i in range(8)], dtype=np.float32)
            out["pixel_values_videos"] = _FakeTensor(pv)
            out["video_grid_thw"] = _FakeTensor(np.array([[4, 4, 6]], dtype=np.int64))
            out["second_per_grid_ts"] = _FakeTensor(np.array([[2.0 / float(fps or 2.0)]], dtype=np.float32))
        else:
            ids = base + [199]
        if suffix:
            ids.append(_FakeTokenizer.TIDS[suffix])
        out["input_ids"] = _FakeTensor(np.array([ids], dtype=np.int64))
        return out


class _FakeConfig:
    video_token_id = 151656
    image_token_id = 151655

    class vision_config:
        temporal_patch_size = 2
        spatial_merge_size = 2


class _FakeModel:
    """Always prefers token C (tid=34) slightly so baseline D1 reproduction matches cleanly."""

    def __init__(self, *, flip_d1: bool = False) -> None:
        self.config = _FakeConfig()
        self.flip_d1 = flip_d1

    def parameters(self) -> Any:
        return iter([types.SimpleNamespace(device="cpu")])

    def to(self, device: str) -> "_FakeModel":
        return self

    def eval(self) -> "_FakeModel":
        return self

    def forward(self, **kwargs: Any) -> Any:
        return self(**kwargs)

    def __call__(self, **kwargs: Any) -> Any:
        logits = np.full((1, 1, 100), -5.0, dtype=np.float32)
        if self.flip_d1:
            logits[0, 0, 32], logits[0, 0, 33], logits[0, 0, 34] = 29.0, 26.9, 28.0
        else:
            logits[0, 0, 32], logits[0, 0, 33], logits[0, 0, 34] = 27.7, 26.9, 28.1
        return types.SimpleNamespace(logits=_FakeTensor(logits))


class _DummyTorch:
    float16 = np.float16
    __version__ = "2.6.0+test"

    class version:
        cuda = "12.4"

    class cuda:
        @staticmethod
        def is_available() -> bool:
            return False

    @staticmethod
    def inference_mode() -> Any:
        return contextlib.nullcontext()

    @staticmethod
    def no_grad() -> Any:
        return contextlib.nullcontext()


def _write_synthetic_baseline_jsonl(path: Path, pack_data: dict[str, Any]) -> str:
    """Build a synthetic 49-row baseline JSONL strictly for isolated local testing."""
    rows: list[dict[str, Any]] = []
    idx = 0
    for rec in sorted(pack_data["native_vqa_records"], key=lambda r: r["sample_id"]):
        for cond, imgs in (("A", 0), ("B", 8)):
            choices = rec["allowed_choices"]
            p = 1.0 / len(choices)
            rows.append({
                "call_key": f"{cond}__{rec['sample_id']}",
                "call_index": idx,
                "condition": cond,
                "sample_id": rec["sample_id"],
                "status": "OK",
                "allowed_choices": choices,
                "raw_choice_logits": {c: 27.0 for c in choices},
                "normalized_choice_scores": {c: p for c in choices},
                "predicted_letter": choices[0],
                "prompt_token_count": 64 if imgs == 0 else 652,
                "visual_token_count": 0 if imgs == 0 else 24,
                "video_grid_thw": None if imgs == 0 else [4, 4, 6],
                "forward_sec": 0.06,
                "unconstrained_top_in_allowed": True,
            })
            idx += 1

    # C singleton + 12 D + 12 E (synthetic logits matching C winning narrowly over A)
    def _vrow(cond: str, sid: str, lvec: tuple[float, float, float], imgs: int) -> dict[str, Any]:
        nonlocal idx
        arr = np.asarray(lvec, dtype=np.float64)
        ex = np.exp(arr - np.max(arr))
        ps = ex / np.sum(ex)
        sp = sorted((float(p) for p in ps), reverse=True)
        rec = {
            "call_key": f"{cond}__{sid}",
            "call_index": idx,
            "condition": cond,
            "sample_id": sid,
            "status": "OK",
            "allowed_choices": ["A", "B", "C"],
            "raw_choice_logits": {"A": lvec[0], "B": lvec[1], "C": lvec[2]},
            "normalized_choice_scores": {"A": float(ps[0]), "B": float(ps[1]), "C": float(ps[2])},
            "top2_prob_margin": float(sp[0] - sp[1]),
            "predicted_letter": "C",
            "prompt_token_count": 25 if imgs == 0 else 49,
            "visual_token_count": 0 if imgs == 0 else 24,
            "video_grid_thw": None if imgs == 0 else [4, 4, 6],
            "forward_sec": 0.54,
            "unconstrained_top_in_allowed": True,
        }
        idx += 1
        return rec

    rows.append(_vrow("C", "shared_verification_text_only", (27.5, 26.8, 28.2), 0))
    for r in sorted(pack_data["phase8_records"], key=lambda x: x["sample_id"]):
        rows.append(_vrow("D", r["sample_id"], (27.7, 26.9, 28.1), 8))
    for r in sorted(pack_data["context4s8_records"], key=lambda x: x["sample_id"]):
        rows.append(_vrow("E", r["sample_id"], (27.7, 26.9, 28.1), 8))

    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


class TestStage3CCollapseDiagnostics(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="evi_vla_s3c_test_")
        cls.tmp = Path(cls._td.name)
        cls.pack_dir = cls.tmp / "dev_v1"
        extract_verified_zip(
            REAL_INF_ZIP,
            cls.pack_dir,
            expected_sha256=PINNED_INFERENCE_ZIP_SHA256,
            exact_allowlist=ALLOWED_INFERENCE_NONFRAME_MEMBERS,
            allow_inference_frames=True,
            expected_internal_checksums=EXPECTED_INTERNAL_CHECKSUMS,
            expected_file_count=EXPECTED_INFERENCE_ENTRIES,
            allow_reuse=False,
        )
        cls.pack_data = load_and_validate_inference_pack(cls.pack_dir)
        cls.cfg = json.loads(CFG_PATH.read_text(encoding="utf-8"))
        cls.pair_meta = cls.cfg["opaque_pair_metadata_answer_free"]
        cls.base_path = cls.tmp / "baseline_predictions.jsonl"
        cls.base_sha = _write_synthetic_baseline_jsonl(cls.base_path, cls.pack_data)
        cls.base_data = load_and_verify_baseline_predictions(cls.base_path, expected_sha256=cls.base_sha)
        cls.plan = build_diagnostic_plan(cls.pack_data, cls.pair_meta, repeat_index=3, shuffle_seed=42)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_baseline_checksum_and_corrupt_rejection(self) -> None:
        self.assertEqual(self.base_data["sha256"], self.base_sha)
        self.assertEqual(len(self.base_data["rows"]), 49)
        with self.assertRaises(ValueError):
            load_and_verify_baseline_predictions(self.base_path, expected_sha256="0" * 64)
        bad = self.tmp / "bad_base.jsonl"
        bad.write_bytes(b"{not json\n")
        with self.assertRaises(Exception):
            load_and_verify_baseline_predictions(bad)

    def test_02_semantic_rotation_and_inverse_mapping(self) -> None:
        # Check exact D2 orig prompt matches Stage 2E packed verification prompt
        orig_u = build_verification_user_prompt("orig")
        for r in self.pack_data["context4s8_records"]:
            self.assertEqual(r["system_prompt"], BASELINE_SYSTEM_PROMPT)
            self.assertEqual(r["user_prompt"], orig_u)

        # Verify bijective semantic inversion across all 3 rotations
        # rot1: A=not_visible, B=supports, C=contradicts
        p_rot1 = {"A": 0.70, "B": 0.20, "C": 0.10}
        sem1 = remap_letter_scores_to_semantic(p_rot1, "rot1")
        self.assertAlmostEqual(sem1["not_visible"], 0.70)
        self.assertAlmostEqual(sem1["supports"], 0.20)
        self.assertAlmostEqual(sem1["contradicts"], 0.10)
        self.assertEqual(decode_semantic_label("A", "rot1"), "not_visible")
        # rot2: A=contradicts, B=not_visible, C=supports
        p_rot2 = {"A": 0.15, "B": 0.65, "C": 0.20}
        sem2 = remap_letter_scores_to_semantic(p_rot2, "rot2")
        self.assertAlmostEqual(sem2["not_visible"], 0.65)
        self.assertAlmostEqual(sem2["contradicts"], 0.15)
        self.assertAlmostEqual(sem2["supports"], 0.20)
        self.assertEqual(decode_semantic_label("B", "rot2"), "not_visible")
        self.assertEqual(set(D2_MAPPINGS["rot1"].values()), {"supports", "contradicts", "not_visible"})

    def test_03_entropy_jsd_and_d0_analysis(self) -> None:
        u = [1 / 3, 1 / 3, 1 / 3]
        self.assertAlmostEqual(shannon_entropy(u), math.log(3), places=6)
        self.assertAlmostEqual(normalized_entropy(u), 1.0, places=6)
        self.assertEqual(jensen_shannon_divergence(u, u), 0.0)
        self.assertAlmostEqual(jensen_shannon_divergence([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]), math.log(2), places=6)

        d0 = run_d0_baseline_analysis(self.base_data, self.pair_meta)
        self.assertEqual(d0["paired_summaries"]["all_12"]["n_pairs"], 12)
        self.assertEqual(d0["paired_summaries"]["expanded_9"]["n_pairs"], 9)
        self.assertEqual(d0["paired_summaries"]["shortened_3"]["n_pairs"], 3)
        self.assertEqual(d0["paired_summaries"]["boundary_shifted_4_overlapping_expanded"]["n_pairs"], 4)
        self.assertEqual(d0["PHASE_8"]["class_counts"]["not_visible"], 12)
        self.assertEqual(d0["CONTEXT_4S_8"]["class_counts"]["not_visible"], 12)

    def test_04_controls_donor_repeat_shuffle_and_budget(self) -> None:
        # Exact call budget = 124
        self.assertEqual(self.plan["total_calls"], 124)
        self.assertEqual(
            self.plan["counts_by_experiment"],
            {"D1": 4, "D2": 24, "D3": 24, "D4": 48, "D5_repeat": 12, "D6": 12},
        )
        # Repeat middle frame control
        rep_idx = build_repeated_frame_indices(8, repeat_index=3)
        self.assertEqual(rep_idx, [3] * 8)
        sample_rec = self.pack_data["context4s8_records"][0]
        v_rep = load_control_video_array_rgb(self.pack_dir, sample_rec["frames"], control_mode="repeated_middle", repeat_index=3)
        self.assertEqual(v_rep["video"].shape, (8, 252, 448, 3))
        self.assertEqual(len(set(v_rep["frame_jpeg_sha256"])), 1)

        # Deterministic non-identity shuffle permutation
        perm = build_deterministic_shuffle_permutation(sample_rec["sample_id"], num_frames=8, seed=42)
        self.assertEqual(perm, build_deterministic_shuffle_permutation(sample_rec["sample_id"], num_frames=8, seed=42))
        self.assertNotEqual(perm, list(range(8)))
        with self.assertRaises(ValueError):
            validate_frame_permutation(list(range(8)))
        v_shuf = load_control_video_array_rgb(self.pack_dir, sample_rec["frames"], control_mode="shuffled", frame_permutation=perm)
        self.assertEqual(v_shuf["video"].shape, (8, 252, 448, 3))
        self.assertEqual(v_shuf["frame_indices_used"], perm)

        # Cross-scenario donor mapping (camera-matched, no self-pair, 0 extra GPU calls)
        donors = build_donor_mapping(self.pair_meta)
        self.assertEqual(len(donors), 12)
        for dm in donors:
            self.assertNotEqual(dm["pair_id"], dm["donor_pair_id"])
            self.assertEqual(dm["view_type"], dm["donor_view_type"])
            self.assertTrue(dm["reuses_baseline_E"])

        # Prompt determinism
        plan2 = build_diagnostic_plan(self.pack_data, self.pair_meta, repeat_index=3, shuffle_seed=42)
        self.assertEqual(self.plan["roster_fingerprint"], plan2["roster_fingerprint"])

    def test_05_d1_stop_go_resume_fingerprint_and_reporting(self) -> None:
        proc = _FakeProcessor()
        mdl = _FakeModel()
        tmap = verify_diagnostic_token_boundaries(proc, self.plan["calls"], self.pack_dir, model_or_config=mdl)
        ident = build_diagnostic_run_identity(
            model_id="Qwen/Qwen2.5-VL-3B-Instruct",
            model_revision="a" * 40,
            inference_zip_sha256=PINNED_INFERENCE_ZIP_SHA256,
            baseline_predictions_sha256=self.base_sha,
            prompt_hashes=self.plan["prompt_hashes"],
            renderer_code_sha256=self.pack_data["renderer_code_sha256"],
            diagnostics_code_sha256=compute_diagnostics_code_hash(SRC_DIR / "evi_vla" / "zero_shot", SRC_DIR / "evi_vla" / "diagnostics"),
            effective_settings={"fps": 2.0},
            library_versions={"transformers": "4.57.1"},
            seed=42,
            roster_fingerprint=self.plan["roster_fingerprint"],
        )
        fp = compute_diagnostic_fingerprint(ident)
        run_cfg = {"run_fingerprint": fp, "run_identity": ident}

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "diag_run"
            # Run D1 only (4 calls)
            for ck in self.plan["d1_keys"]:
                call = self.plan["calls_by_key"][ck]
                rec = execute_diagnostic_call(mdl, proc, call, self.pack_dir, tmap[ck], torch_module=_DummyTorch)
                save_diagnostic_record(rdir, rec, call)
            d1_recs = [json.loads((rdir / "records" / f"{ck}.json").read_text(encoding="utf-8")) for ck in self.plan["d1_keys"]]
            d1_ok = evaluate_d1_reproduction(d1_recs, self.base_data)
            self.assertTrue(d1_ok["passed"])
            self.assertEqual(d1_ok["marker"], "REPRODUCTION_CHECK_OK")

            # Verify D1 stops on flipped class
            flip_rec = execute_diagnostic_call(_FakeModel(flip_d1=True), proc, self.plan["calls_by_key"][self.plan["d1_keys"][0]], self.pack_dir, tmap[self.plan["d1_keys"][0]], torch_module=_DummyTorch)
            d1_bad = evaluate_d1_reproduction([flip_rec] + d1_recs[1:], self.base_data)
            self.assertFalse(d1_bad["passed"])
            self.assertIsNone(d1_bad["marker"])

            # Stray partial temp file ignored; resume skips first 4 calls
            (rdir / "records" / "partial.json.tmp").write_text("{", encoding="utf-8")
            # Write config & run remaining 120 calls
            d0 = run_d0_baseline_analysis(self.base_data, self.pair_meta)
            write_diagnostic_outputs(
                rdir, plan=self.plan, baseline_data=self.base_data, pair_metadata=self.pair_meta,
                completed={r["call_key"]: r for r in d1_recs}, d0=d0, d1_check=d1_ok,
                run_config=run_cfg, generate_plots=False,
            )
            # Fingerprint mismatch blocks incompatible resume
            bad_ident = dict(ident, seed=99)
            with self.assertRaises(RuntimeError):
                load_diagnostic_resume_state(rdir, self.plan, expected_fingerprint=compute_diagnostic_fingerprint(bad_ident), expected_identity=bad_ident)

            st = load_diagnostic_resume_state(rdir, self.plan, expected_fingerprint=fp, expected_identity=ident)
            self.assertEqual(st["completed_count"], 4)
            self.assertEqual(st["pending_count"], 120)

            completed = dict(st["completed_records"])
            for ck in st["pending_keys"]:
                call = self.plan["calls_by_key"][ck]
                rec = execute_diagnostic_call(mdl, proc, call, self.pack_dir, tmap[ck], torch_module=_DummyTorch)
                save_diagnostic_record(rdir, rec, call)
                completed[ck] = rec

            out = write_diagnostic_outputs(
                rdir, plan=self.plan, baseline_data=self.base_data, pair_metadata=self.pair_meta,
                completed=completed, d0=d0, d1_check=d1_ok, run_config=run_cfg, generate_plots=False,
            )
            self.assertIn("DIAGNOSTIC_INFERENCE_124_OK", out["markers"])
            self.assertIn("COLLAPSE_DIAGNOSTICS_COMPLETE", out["markers"])

            # Verify completed run idempotency (0 pending)
            st2 = load_diagnostic_resume_state(rdir, self.plan, expected_fingerprint=fp, expected_identity=ident)
            self.assertTrue(st2["all_complete"])
            self.assertEqual(st2["pending_count"], 0)

            # Verify private files untouched & expected outputs present
            for rel in (
                "analysis/baseline_distribution.csv",
                "analysis/paired_temporal_scores.csv",
                "analysis/answer_rotation.csv",
                "analysis/prompt_sensitivity.csv",
                "analysis/grounding_probes.csv",
                "analysis/visual_dependence.csv",
                "analysis/temporal_controls.csv",
                "reports/collapse_diagnostic_report.md",
                "diagnostic_predictions.jsonl",
                "experiment_config.json",
                "run_summary.json",
                "provenance.json",
                "checksums.sha256",
            ):
                self.assertTrue((rdir / rel).is_file(), f"Missing output {rel}")

    def test_06_notebook03_structure_compile_and_control_flow(self) -> None:
        self.assertTrue(NB03_PATH.is_file())
        nb = json.loads(NB03_PATH.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 10)
        # Saved research notebook may retain legitimate Colab execution outputs; compile & inspect all cells
        for c in code_cells:
            src = "".join(c["source"])
            ast.parse(src)
            compile(src, f"cell_{c['id']}", "exec")

        # Freshly generated Notebook 03 must ALWAYS be clean & unexecuted with RUN_REMAINING = False
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("_build_nb03_chk", REPO_ROOT / "scripts" / "build_diagnostic_notebook.py")
        assert _spec is not None and _spec.loader is not None
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        fresh_nb = _mod.build_notebook_dict()
        fresh_code_cells = [c for c in fresh_nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(fresh_code_cells), 10)
        for c in fresh_code_cells:
            self.assertIsNone(c["execution_count"])
            self.assertEqual(c["outputs"], [])
        self.assertIn("RUN_REMAINING = False", "".join(fresh_code_cells[6]["source"]))

        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        # Inspect cell logic excluding embedded JSON string payloads (EMBEDDED_ZS/DIAG/CONFIG)
        non_embedded_parts: list[str] = []
        for c in code_cells:
            src = "".join(c["source"])
            tree = ast.parse(src)
            for node in tree.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id in ("EMBEDDED_ZS", "EMBEDDED_DIAG", "EMBEDDED_CONFIG")
                    for t in node.targets
                ):
                    continue
                seg = ast.get_source_segment(src, node)
                if seg:
                    non_embedded_parts.append(seg)
        non_embedded = "\n".join(non_embedded_parts)
        for banned in ("C:\\", "Users\\kunwa", "EVI VLA/", "score_frozen_run", "Scoring_Private", "native_vqa_references", "temporal_pair_mapping.csv", "02_Private_Evaluation", "_FakeModel"):
            self.assertNotIn(banned, non_embedded, f"Forbidden token in Notebook 03 cell code: {banned!r}")
        self.assertNotIn('"scenario_key":', all_code)
        self.assertNotIn("02_Private_Evaluation", all_code)
        self.assertNotIn("score_frozen_run", all_code)
        for marker in ("DIAGNOSTIC_INPUTS_OK", "BASELINE_ANALYSIS_OK", "REPRODUCTION_CHECK_OK", "DIAGNOSTIC_INFERENCE_124_OK", "COLLAPSE_DIAGNOSTICS_COMPLETE"):
            self.assertIn(marker, all_code)

        # Compile all diagnostics python files
        for pyf in [*(SRC_DIR / "evi_vla" / "diagnostics").glob("*.py"), REPO_ROOT / "scripts" / "build_diagnostic_notebook.py"]:
            py_compile.compile(str(pyf), doraise=True)

        # Run isolated mocked Notebook 03 control-flow dry run (Cells 1-10)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fake_drive = tdp / "drive" / "MyDrive" / "EVI-VLA"
            in_dir = fake_drive / "01_Datasets" / "DEV_v1"
            in_dir.mkdir(parents=True)
            shutil.copy2(REAL_INF_ZIP, in_dir / INFERENCE_ZIP_NAME)
            shutil.copy2(REAL_SUMS, in_dir / "SHA256SUMS.txt")
            base_dir = fake_drive / "05_Experiments" / "01_Qwen25_VL_3B_ZeroShot_DEV_v1" / "run_001"
            base_dir.mkdir(parents=True)
            shutil.copy2(self.base_path, base_dir / "predictions.jsonl")
            work_dir = tdp / "work"

            saved_mods = {k: sys.modules.get(k) for k in ("torch", "transformers", "huggingface_hub")}
            saved_evi = {k: v for k, v in sys.modules.items() if k == "evi_vla" or k.startswith("evi_vla.")}
            saved_path = list(sys.path)
            sys.modules["torch"] = types.SimpleNamespace(
                __version__="2.6.0+test", float16=np.float16, version=types.SimpleNamespace(cuda="12.4"),
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    get_device_properties=lambda i: types.SimpleNamespace(name="FakeT4", major=7, minor=5),
                    mem_get_info=lambda i: (14 * 1024**3, 15 * 1024**3),
                    manual_seed_all=lambda s: None, reset_peak_memory_stats=lambda i: None,
                    synchronize=lambda i: None, max_memory_allocated=lambda i: 7000 * 1024**2,
                    max_memory_reserved=lambda i: 7500 * 1024**2,
                ),
                manual_seed=lambda s: None, inference_mode=contextlib.nullcontext, no_grad=contextlib.nullcontext,
            )  # type: ignore[assignment]
            sys.modules["transformers"] = types.SimpleNamespace(
                __version__="4.57.1",
                AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeProcessor()),
                Qwen2_5_VLForConditionalGeneration=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeModel()),
            )  # type: ignore[assignment]
            sys.modules["huggingface_hub"] = types.SimpleNamespace(HfApi=lambda: None)  # type: ignore[assignment]

            import importlib.metadata as imd
            orig_ver = imd.version
            imd.version = lambda n: "4.57.1" if n == "transformers" else ("0.0.0" if n in ("torchvision", "safetensors", "huggingface_hub", "matplotlib") else orig_ver(n))

            try:
                ns: dict[str, Any] = {}
                buf1 = io.StringIO()
                with contextlib.redirect_stdout(buf1):
                    c1 = "".join(fresh_code_cells[0]["source"]).replace(
                        'Path("/content/drive/MyDrive/EVI-VLA")', f"Path({str(fake_drive)!r})"
                    ).replace(
                        'Path("/content/evi_vla/collapse_diagnostics_dev_v1")', f"Path({str(work_dir)!r})"
                    )
                    exec(c1, ns)
                    c2 = "".join(fresh_code_cells[1]["source"]).replace(
                        'PINNED_BASELINE_PREDICTIONS_SHA256 = "bda5018a0f6fd80c191c349b7c6a3515a99d7ca9adffedfd2d85ca11bf709338"',
                        f'PINNED_BASELINE_PREDICTIONS_SHA256 = "{self.base_sha}"',
                    )
                    ns["PINNED_BASELINE_PREDICTIONS_SHA256"] = self.base_sha
                    exec(c2, ns)
                    for idx in range(2, 10):
                        exec("".join(fresh_code_cells[idx]["source"]), ns)
                out1 = buf1.getvalue()
                for m in ("DIAGNOSTIC_INPUTS_OK", "BASELINE_ANALYSIS_OK", "REPRODUCTION_CHECK_OK"):
                    self.assertIn(m, out1)
                self.assertIn("RUN_REMAINING is False (4/124 saved)", out1)
                self.assertNotIn("DIAGNOSTIC_INFERENCE_124_OK", [ln.strip() for ln in out1.splitlines()])
                self.assertNotIn("COLLAPSE_DIAGNOSTICS_COMPLETE", [ln.strip() for ln in out1.splitlines()])

                # Flip RUN_REMAINING = True -> Cells 7..10
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    c7 = "".join(code_cells[6]["source"]).replace("RUN_REMAINING = False", "RUN_REMAINING = True")
                    exec(c7, ns)
                    for idx in (7, 8, 9):
                        exec("".join(code_cells[idx]["source"]), ns)
                out2 = buf2.getvalue()
                self.assertIn("DIAGNOSTIC_INFERENCE_124_OK", out2)
                self.assertIn("COLLAPSE_DIAGNOSTICS_COMPLETE", out2)
                self.assertEqual(len(ns["COMPLETED"]), 124)
            finally:
                imd.version = orig_ver
                sys.path[:] = saved_path
                for k in list(sys.modules.keys()):
                    if k == "evi_vla" or k.startswith("evi_vla."):
                        sys.modules.pop(k, None)
                sys.modules.update(saved_evi)
                for k, v in saved_mods.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
