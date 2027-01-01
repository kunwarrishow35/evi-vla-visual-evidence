"""Comprehensive Stage 3A tests using isolated temp dirs, real run_003 ZIPs, and synthetic doubles.

All synthetic model/processor/torch doubles live strictly inside this test module —
zero mocks exist in the delivered Colab notebook or production inference modules.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import py_compile
import random
import shutil
import stat
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.zero_shot.archive import (  # noqa: E402
    ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    EXPECTED_INFERENCE_ENTRIES,
    EXPECTED_INTERNAL_CHECKSUMS,
    INFERENCE_ZIP_NAME,
    PINNED_INFERENCE_ZIP_SHA256,
    PINNED_SCORING_ZIP_SHA256,
    SCORING_ZIP_NAME,
    extract_verified_zip,
    load_and_validate_inference_pack,
    safe_copy_archive_to_local,
    sha256_bytes,
    sha256_file,
    verify_archive_hash,
)
from evi_vla.zero_shot.persistence import (  # noqa: E402
    atomic_write_json,
    check_and_load_resume_state,
    rebuild_run_artifacts,
    save_call_record,
    utc_now_iso,
    verify_frozen_predictions,
)
from evi_vla.zero_shot.plan import (  # noqa: E402
    DEFAULT_MODEL_ID,
    DEFAULT_SEED,
    NOMINAL_FPS,
    build_experiment_plan,
    build_run_identity,
    compute_run_fingerprint,
)
from evi_vla.zero_shot.qwen_runner import (  # noqa: E402
    execute_single_call,
    inspect_and_validate_inputs,
    score_next_token_logits,
    verify_all_token_boundaries,
)
from evi_vla.zero_shot.scoring import score_frozen_run  # noqa: E402

RELEASE_DIR = REPO_ROOT / "outputs" / "stage2e_colab_pack" / "run_003" / "release"
REAL_INF_ZIP = RELEASE_DIR / INFERENCE_ZIP_NAME
REAL_SCO_ZIP = RELEASE_DIR / SCORING_ZIP_NAME
REAL_SUMS = RELEASE_DIR / "SHA256SUMS.txt"
NB02_PATH = REPO_ROOT / "notebooks" / "02_evi_vla_zero_shot.ipynb"


class _FakeTensor:
    """Minimal numpy-backed tensor stand-in supporting Qwen runner operations."""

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
    CHOICE_TIDS = {"A": 32, "B": 33, "C": 34, "D": 35}
    VIDEO_TOKEN_ID = 151656
    IMAGE_TOKEN_ID = 151655

    def __init__(self, *, multi_token_letter: str | None = None, dup_letter: str | None = None) -> None:
        self.multi_token_letter = multi_token_letter
        self.dup_letter = dup_letter

    def convert_tokens_to_ids(self, tok: str) -> int:
        if tok == "<|video_pad|>":
            return self.VIDEO_TOKEN_ID
        if tok == "<|image_pad|>":
            return self.IMAGE_TOKEN_ID
        return self.CHOICE_TIDS.get(tok, 999)

    def decode(self, ids: list[int]) -> str:
        return f"decoded:{ids}"

    def encode_text(self, txt: str) -> list[int]:
        base = [100 + (ord(c) % 50) for c in txt[:24]]
        return base


class _FakeVideoProcessor:
    temporal_patch_size = 2
    merge_size = 2

    def preprocess(self, videos: Any = None, fps: float = 2.0, do_sample_frames: bool = False) -> None:
        pass


class _FakeProcessor:
    """Test-only synthetic processor mimicking Qwen2.5-VL video grid & assistant boundary."""

    def __init__(
        self,
        *,
        multi_token_letter: str | None = None,
        dup_letter: str | None = None,
        drop_frames: bool = False,
        omit_pixel_tensor: bool = False,
        bad_placeholder_count: bool = False,
        leak_visual_on_text: bool = False,
        constant_video_tensor: bool = False,
    ) -> None:
        self.tokenizer = _FakeTokenizer(multi_token_letter=multi_token_letter, dup_letter=dup_letter)
        self.video_processor = _FakeVideoProcessor()
        self.drop_frames = drop_frames
        self.omit_pixel_tensor = omit_pixel_tensor
        self.bad_placeholder_count = bad_placeholder_count
        self.leak_visual_on_text = leak_visual_on_text
        self.constant_video_tensor = constant_video_tensor

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        parts = []
        for m in messages:
            c = m["content"]
            if isinstance(c, list):
                body = "".join("<|video_pad|>" if x["type"] == "video" else x["text"] for x in c)
            else:
                body = str(c)
            parts.append(f"<|im_start|>{m['role']}\n{body}<|im_end|>\n")
        if add_generation_prompt:
            parts.append("<|im_start|>assistant\n")
        return "".join(parts)

    def __call__(
        self,
        text: list[str],
        videos: list[np.ndarray] | None = None,
        padding: bool = False,
        return_tensors: str = "pt",
        fps: float | None = None,
        do_sample_frames: bool | None = None,
    ) -> dict[str, Any]:
        s = text[0]
        marker = "<|im_start|>assistant\n"
        assert marker in s, "missing generation prompt marker"
        prompt_part, suffix = s.split(marker, 1)

        base_tokens = self.tokenizer.encode_text(prompt_part)
        out: dict[str, Any] = {}
        if videos is not None:
            arr = videos[0]
            assert arr.shape == (8, 252, 448, 3) and arr.dtype == np.uint8
            t_grid = 2 if self.drop_frames else 4  # 4 * temporal_patch_size(2) = 8 frames
            h_grid, w_grid = 4, 6  # merge_size=2 -> 4*4*6 / 4 = 24 video tokens
            vis_toks = (t_grid * h_grid * w_grid) // 4
            if self.bad_placeholder_count:
                vis_toks += 1
            ids = base_tokens + ([self.tokenizer.VIDEO_TOKEN_ID] * vis_toks) + [199]
            if not self.omit_pixel_tensor:
                if self.constant_video_tensor:
                    pv = np.zeros((1, 8), dtype=np.float32)
                else:
                    # Distinct deterministic summary per source frame sequence
                    pv = np.array(
                        [[float(arr[i].mean()), float(arr[i].std())] for i in range(8)],
                        dtype=np.float32,
                    )
                out["pixel_values_videos"] = _FakeTensor(pv)
            out["video_grid_thw"] = _FakeTensor(np.array([[t_grid, h_grid, w_grid]], dtype=np.int64))
            out["second_per_grid_ts"] = _FakeTensor(np.array([[2.0 / float(fps or 2.0)]], dtype=np.float32))
        else:
            ids = base_tokens + [199]
            if self.leak_visual_on_text:
                ids.append(self.tokenizer.VIDEO_TOKEN_ID)

        if suffix:
            if suffix == self.tokenizer.multi_token_letter:
                ids.extend([32, 33])
            elif suffix == self.tokenizer.dup_letter:
                ids.append(self.tokenizer.CHOICE_TIDS["A"])
            else:
                ids.append(self.tokenizer.CHOICE_TIDS[suffix])

        out["input_ids"] = _FakeTensor(np.array([ids], dtype=np.int64))
        return out


class _FakeConfig:
    video_token_id = 151656
    image_token_id = 151655

    class vision_config:
        temporal_patch_size = 2
        spatial_merge_size = 2


class _FakeModel:
    """Test-only deterministic forward-pass double."""

    def __init__(self, *, emit_nan: bool = False, emit_inf: bool = False, force_letter: str | None = None) -> None:
        self.config = _FakeConfig()
        self.emit_nan = emit_nan
        self.emit_inf = emit_inf
        self.force_letter = force_letter
        self.forward_calls = 0

    def parameters(self) -> Any:
        return iter([types.SimpleNamespace(device="cpu")])

    def forward(self, **kwargs: Any) -> Any:
        return self(**kwargs)

    def to(self, device: str) -> "_FakeModel":
        return self

    def eval(self) -> "_FakeModel":
        return self

    def __call__(self, **kwargs: Any) -> Any:
        self.forward_calls += 1
        logits = np.full((1, 1, 100), -5.0, dtype=np.float32)
        if self.emit_nan:
            logits[0, 0, 32] = np.nan
        elif self.emit_inf:
            logits[0, 0, 33] = np.inf
        else:
            if self.force_letter is not None:
                tid = _FakeTokenizer.CHOICE_TIDS[self.force_letter]
                logits[0, 0, tid] = 5.0
            else:
                # Deterministic pseudo-varying preference based on input token sum + media mean
                pv = kwargs.get("pixel_values_videos")
                sig = int(np.sum(kwargs["input_ids"].numpy()))
                if pv is not None:
                    sig += int(round(float(pv.numpy().sum())))
                logits[0, 0, 32] = 1.0 + (sig % 3) * 0.7
                logits[0, 0, 33] = 1.0 + ((sig + 1) % 3) * 0.7
                logits[0, 0, 34] = 1.0 + ((sig + 2) % 3) * 0.7
                logits[0, 0, 35] = 0.8 + (sig % 2) * 0.9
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


class TestStage3AZeroShot(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="evi_vla_zs_test_")
        cls.tmp = Path(cls._td.name)
        cls.pack_dir = cls.tmp / "dev_v1"
        cls.ext_info = extract_verified_zip(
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
        cls.plan = build_experiment_plan(cls.pack_data)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def _make_identity(self, *, seed: int = DEFAULT_SEED) -> tuple[dict[str, Any], str]:
        ident = build_run_identity(
            model_id=DEFAULT_MODEL_ID,
            model_revision="a" * 40,
            inference_zip_sha256=PINNED_INFERENCE_ZIP_SHA256,
            prompt_hashes=self.pack_data["prompt_hashes"],
            renderer_code_sha256=self.pack_data["renderer_code_sha256"],
            zero_shot_code_sha256="b" * 64,
            effective_settings={"nominal_fps": NOMINAL_FPS, "dtype": "float16"},
            library_versions={"transformers": "4.57.1"},
            seed=seed,
            roster_fingerprint=self.plan["roster_fingerprint"],
        )
        return ident, compute_run_fingerprint(ident)

    def _run_fake_plan(self, run_dir: Path, *, keys: list[str], model: _FakeModel | None = None) -> dict[str, Any]:
        proc = _FakeProcessor()
        mdl = model or _FakeModel()
        pre = verify_all_token_boundaries(proc, self.plan["calls"], self.pack_dir, model_or_config=mdl)
        ident, fp = self._make_identity()
        manifest = {
            "created_at_utc": utc_now_iso(),
            "run_fingerprint": fp,
            "run_identity": ident,
            "setup_overhead_sec": 0.123,
        }
        completed: dict[str, dict[str, Any]] = {}
        state = check_and_load_resume_state(run_dir, self.plan, expected_fingerprint=fp, expected_identity=ident)
        completed.update(state["completed_records"])
        new_calls = 0
        for ck in keys:
            if ck in completed:
                continue
            call = self.plan["calls_by_key"][ck]
            rec = execute_single_call(
                mdl, proc, call, self.pack_dir, pre["token_map"][ck], torch_module=_DummyTorch
            )
            save_call_record(run_dir, rec, call)
            completed[ck] = rec
            new_calls += 1
        out = rebuild_run_artifacts(run_dir, self.plan, manifest, completed, attempted_forwards=len(completed))
        out["new_calls"] = new_calls
        return out

    def test_01_real_pack_counts_hashes_and_49_plan(self) -> None:
        h = verify_archive_hash(
            REAL_INF_ZIP,
            sums_path=REAL_SUMS,
            expected_sums_name=INFERENCE_ZIP_NAME,
            pinned_sha256=PINNED_INFERENCE_ZIP_SHA256,
        )
        self.assertEqual(h["actual_sha256"], PINNED_INFERENCE_ZIP_SHA256)
        self.assertEqual(self.ext_info["entries_count"], 284)
        self.assertEqual(self.ext_info["internal_checksums_ok"], 283)
        fs = self.pack_data["frame_status"]
        self.assertEqual(fs["frame_references"], 288)
        self.assertEqual(fs["unique_images"], 272)
        self.assertEqual(fs["unique_frame_sha256"], 266)
        self.assertEqual(fs["missing"], [])
        self.assertEqual(fs["invalid"], [])

        # Plan invariants
        self.assertEqual(len(self.plan["calls"]), 49)
        self.assertEqual(len(self.plan["calls_by_key"]), 49)
        self.assertEqual(self.plan["counts_by_condition"], {"A": 12, "B": 12, "C": 1, "D": 12, "E": 12})
        self.assertEqual(len(self.plan["smoke_keys"]), 4)
        self.assertEqual(len(self.plan["remaining_keys"]), 45)
        self.assertTrue(self.plan["verification_text_only_identical_24"])

        # Variable choice counts preserved (2, 3, 4)
        a_lens = {len(c.allowed_choices) for c in self.plan["calls"] if c.condition == "A"}
        self.assertEqual(a_lens, {2, 3, 4})

        # Smoke A & B share native sample_id; smoke D & E share a display pair
        smoke_calls = [self.plan["calls_by_key"][k] for k in self.plan["smoke_keys"]]
        sa = next(c for c in smoke_calls if c.condition == "A")
        sb = next(c for c in smoke_calls if c.condition == "B")
        sd = next(c for c in smoke_calls if c.condition == "D")
        se = next(c for c in smoke_calls if c.condition == "E")
        self.assertEqual(sa.sample_id, sb.sample_id)
        self.assertEqual(sd.paired_sample_id, se.sample_id)
        self.assertEqual(se.paired_sample_id, sd.sample_id)

    def test_02_archive_safety_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # Altered archive digest
            bad = d / "altered.zip"
            bad.write_bytes(b"not a real pack")
            with self.assertRaises(ValueError):
                verify_archive_hash(bad, pinned_sha256=PINNED_INFERENCE_ZIP_SHA256)

            # Path traversal entry
            trav = d / "trav.zip"
            with zipfile.ZipFile(trav, "w") as zf:
                zf.writestr("../escape.txt", b"x")
            with self.assertRaises(ValueError):
                extract_verified_zip(
                    trav, d / "o1", expected_sha256=sha256_file(trav), expected_internal_checksums=0
                )

            # Symlink entry
            sym = d / "sym.zip"
            with zipfile.ZipFile(sym, "w") as zf:
                zi = zipfile.ZipInfo("link")
                zi.create_system = 3
                zi.external_attr = (stat.S_IFLNK | 0o777) << 16
                zf.writestr(zi, b"target")
            with self.assertRaises(ValueError):
                extract_verified_zip(sym, d / "o2", expected_sha256=sha256_file(sym), expected_internal_checksums=0)

            # Duplicate entry
            dup = d / "dup.zip"
            with zipfile.ZipFile(dup, "w") as zf:
                zf.writestr("a.txt", b"1")
                zf.writestr("a.txt", b"2")
            with self.assertRaises(ValueError):
                extract_verified_zip(dup, d / "o3", expected_sha256=sha256_file(dup), expected_internal_checksums=0)

            # Case-colliding entry
            col = d / "col.zip"
            with zipfile.ZipFile(col, "w") as zf:
                zf.writestr("Foo.txt", b"1")
                zf.writestr("foo.txt", b"2")
            with self.assertRaises(ValueError):
                extract_verified_zip(col, d / "o4", expected_sha256=sha256_file(col), expected_internal_checksums=0)

    def test_03_token_boundary_and_visual_preflight_checks(self) -> None:
        # Valid full 49-call preflight
        ok = verify_all_token_boundaries(_FakeProcessor(), self.plan["calls"], self.pack_dir, model_or_config=_FakeModel())
        self.assertTrue(ok["all_boundaries_ok"])
        self.assertEqual(ok["checked_calls"], 49)
        self.assertEqual(ok["distinct_visual_tensors"], ok["distinct_source_sequences"])

        # Multi-token boundary rejected
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(multi_token_letter="B"), self.plan["calls"][:1], self.pack_dir, model_or_config=_FakeModel())

        # Duplicate token ID rejected
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(dup_letter="B"), self.plan["calls"][:1], self.pack_dir, model_or_config=_FakeModel())

        # Dropped frames rejected
        vis_call = next(c for c in self.plan["calls"] if c.condition == "D")
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(drop_frames=True), [vis_call], self.pack_dir, model_or_config=_FakeModel())

        # Missing pixel tensor rejected
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(omit_pixel_tensor=True), [vis_call], self.pack_dir, model_or_config=_FakeModel())

        # Placeholder count mismatch rejected
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(bad_placeholder_count=True), [vis_call], self.pack_dir, model_or_config=_FakeModel())

        # Visual placeholder leak on text-only rejected
        txt_call = next(c for c in self.plan["calls"] if c.condition == "A")
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(leak_visual_on_text=True), [txt_call], self.pack_dir, model_or_config=_FakeModel())

        # Accidentally identical processed visual tensors across distinct sequences rejected
        two_vis = [c for c in self.plan["calls"] if c.condition == "D"][:2]
        with self.assertRaises(ValueError):
            verify_all_token_boundaries(_FakeProcessor(constant_video_tensor=True), two_vis, self.pack_dir, model_or_config=_FakeModel())

    def test_04_nan_inf_logits_and_numerical_scoring(self) -> None:
        tids = {"A": 32, "B": 33, "C": 34}
        good = np.full((100,), -2.0, dtype=np.float32)
        good[32], good[33], good[34] = 2.0, 1.0, 0.0
        good[99] = 9.0  # Unconstrained top token outside allowed set
        sc = score_next_token_logits(good, tids, ("A", "B", "C"))
        self.assertEqual(sc["predicted_letter"], "A")
        self.assertAlmostEqual(sum(sc["normalized_choice_scores"].values()), 1.0, places=6)
        self.assertEqual(sc["unconstrained_top_token_id"], 99)
        self.assertFalse(sc["unconstrained_top_in_allowed"])

        nan_vec = good.copy()
        nan_vec[32] = np.nan
        with self.assertRaises(ValueError):
            score_next_token_logits(nan_vec, tids, ("A", "B", "C"))

        inf_vec = good.copy()
        inf_vec[33] = np.inf
        with self.assertRaises(ValueError):
            score_next_token_logits(inf_vec, tids, ("A", "B", "C"))

    def test_05_interruption_resume_rerun_zero_calls_and_rejections(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "run_001"
            # Part 1: 4 smoke + 10 remaining = 14 calls (simulated interruption)
            first_14 = self.plan["smoke_keys"] + self.plan["remaining_keys"][:10]
            res1 = self._run_fake_plan(rdir, keys=first_14)
            self.assertFalse(res1["complete"])
            self.assertIsNone(res1["marker"])
            self.assertEqual(res1["completed_calls"], 14)

            # Stray .tmp file from partial write must be ignored safely
            (rdir / "records" / "partial.json.tmp").write_text("{broken", encoding="utf-8")

            # Scoring must reject incomplete run
            with self.assertRaises(RuntimeError):
                score_frozen_run(rdir, REAL_SCO_ZIP, sums_path=REAL_SUMS, plan=self.plan)

            # Part 2: Resume skips 14 completed keys and executes exactly 35 remaining calls
            res2 = self._run_fake_plan(rdir, keys=self.plan["smoke_keys"] + self.plan["remaining_keys"])
            self.assertTrue(res2["complete"])
            self.assertEqual(res2["marker"], "INFERENCE_49_OK")
            self.assertEqual(res2["completed_calls"], 49)
            self.assertEqual(res2["new_calls"], 35)

            # Part 3: Second full rerun executes ZERO new calls
            res3 = self._run_fake_plan(rdir, keys=self.plan["smoke_keys"] + self.plan["remaining_keys"])
            self.assertEqual(res3["new_calls"], 0)
            self.assertEqual(res3["completed_calls"], 49)
            self.assertEqual(res3["predictions_sha256"], res2["predictions_sha256"])

            # Incompatible fingerprint must block resume
            bad_id, bad_fp = self._make_identity(seed=999)
            with self.assertRaises(RuntimeError):
                check_and_load_resume_state(rdir, self.plan, expected_fingerprint=bad_fp, expected_identity=bad_id)

            # Duplicate / off-roster record file rejected
            dup_fp = rdir / "records" / "stale_copy.json"
            sample_rec = json.loads((rdir / "records" / f"{self.plan['smoke_keys'][0]}.json").read_text(encoding="utf-8"))
            dup_fp.write_text(json.dumps(sample_rec), encoding="utf-8")
            ident, fp = self._make_identity()
            with self.assertRaises(RuntimeError):
                check_and_load_resume_state(rdir, self.plan, expected_fingerprint=fp, expected_identity=ident)
            dup_fp.unlink()

    def test_06_audit_hook_private_files_untouched_during_inference(self) -> None:
        touched: list[str] = []

        def _hook(event: str, args: tuple[Any, ...]) -> None:
            if event in ("open", "os.stat", "os.listdir"):
                target = str(args[0]) if args else ""
                if "Scoring_Private" in target or "native_vqa_references" in target or "temporal_pair_mapping" in target:
                    touched.append(f"{event}:{target}")

        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "audit_run"
            sys.addaudithook(_hook)
            # Re-run planning + full fake inference; never touch private ZIP
            _ = build_experiment_plan(load_and_validate_inference_pack(self.pack_dir))
            res = self._run_fake_plan(rdir, keys=self.plan["smoke_keys"] + self.plan["remaining_keys"])
            self.assertEqual(res["marker"], "INFERENCE_49_OK")
        self.assertEqual(touched, [], f"Inference path touched private files: {touched}")

    def test_07_offline_scoring_pending_shuffled_and_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            rdir = Path(td) / "score_run"
            res = self._run_fake_plan(rdir, keys=self.plan["smoke_keys"] + self.plan["remaining_keys"], model=_FakeModel(force_letter="C"))
            self.assertEqual(res["marker"], "INFERENCE_49_OK")

            # Missing private ZIP -> SCORING_PENDING, predictions preserved
            pend = score_frozen_run(rdir, Path(td) / "missing_private.zip", plan=self.plan)
            self.assertEqual(pend["status"], "SCORING_PENDING")
            self.assertTrue((rdir / "predictions.jsonl").is_file())

            # Shuffle predictions.jsonl rows (update digest to simulate frozen shuffled order)
            preds_p = rdir / "predictions.jsonl"
            lines = [ln for ln in preds_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            rng = random.Random(123)
            rng.shuffle(lines)
            shuffled_bytes = ("\n".join(lines) + "\n").encode("utf-8")
            preds_p.write_bytes(shuffled_bytes)
            new_sha = sha256_bytes(shuffled_bytes)
            m_path = rdir / "run_manifest.json"
            manifest = json.loads(m_path.read_text(encoding="utf-8"))
            manifest["predictions_sha256"] = new_sha
            atomic_write_json(m_path, manifest)
            # Update checksums.sha256 for modified files in disposable test run
            chk_lines = [
                f"{sha256_file(rdir / fn)}  {fn}"
                for fn in ("run_manifest.json", "predictions.jsonl", "predictions.csv", "progress.json", "inference_summary.md")
            ]
            for rec_fp in sorted((rdir / "records").glob("*.json")):
                chk_lines.append(f"{sha256_file(rec_fp)}  records/{rec_fp.name}")
            (rdir / "checksums.sha256").write_text("\n".join(chk_lines) + "\n", encoding="utf-8")

            # Score against real private scoring ZIP (opaque ID join survives shuffling)
            ev = score_frozen_run(rdir, REAL_SCO_ZIP, sums_path=REAL_SUMS, plan=self.plan)
            self.assertEqual(ev["status"], "ZERO_SHOT_DEV_EVALUATION_OK")
            nv = ev["metrics"]["native_vqa"]
            vu = ev["metrics"]["verification_unscored"]
            self.assertEqual(nv["n"], 12)
            self.assertTrue(nv["vehicle_view_only_caveat"])
            self.assertIsNotNone(nv["fit_only_template_majority_baseline_dev12"])
            self.assertEqual(vu["pairs_total"], 12)
            self.assertEqual(vu["relation_counts"].get("expanded"), 9)
            self.assertEqual(vu["relation_counts"].get("shortened"), 3)
            self.assertEqual(vu["boundary_shifted_count_overlapping_expanded"], 4)
            self.assertFalse(vu["stance_labels_present"])
            self.assertTrue(vu["collapse_warnings"]["D_single_class"])
            self.assertTrue(vu["collapse_warnings"]["E_single_class"])
            # Ensure NO stance accuracy / F1 / calibration fields emitted
            vu_keys = set(vu.keys())
            for banned in ("accuracy", "f1", "stance_accuracy", "calibration", "ece"):
                self.assertNotIn(banned, vu_keys)

            eval_dir = Path(ev["evaluation_dir"])
            for fn in ("evaluation.md", "native_vqa_comparison.csv", "stance_pairs.csv", "metrics.json", "checksums.sha256"):
                self.assertTrue((eval_dir / fn).is_file())

    def test_08_notebook02_structure_cleanliness_compile_and_control_flow(self) -> None:
        self.assertTrue(NB02_PATH.is_file())
        raw = NB02_PATH.read_text(encoding="utf-8")
        nb = json.loads(raw)
        self.assertEqual(nb["nbformat"], 4)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code_cells), 9)

        # Saved research notebook may contain legitimate Colab outputs; verify compilation & structure
        for c in code_cells:
            src = "".join(c["source"])
            ast.parse(src)
            compile(src, f"cell_{c['id']}", "exec")

        # Freshly generated notebook must ALWAYS be clean & unexecuted with safe default switches
        import importlib.util as _ilu
        _spec = _ilu.spec_from_file_location("_build_nb02_chk", REPO_ROOT / "scripts" / "build_zero_shot_notebook.py")
        assert _spec is not None and _spec.loader is not None
        _mod = _ilu.module_from_spec(_spec)
        _spec.loader.exec_module(_mod)
        fresh_nb = _mod.build_notebook_dict()
        fresh_code_cells = [c for c in fresh_nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(fresh_code_cells), 9)
        for c in fresh_code_cells:
            self.assertIsNone(c["execution_count"])
            self.assertEqual(c["outputs"], [])
        self.assertIn("RUN_REMAINING = False", "".join(fresh_code_cells[6]["source"]))
        self.assertIn("RUN_SCORING = False", "".join(fresh_code_cells[8]["source"]))

        # Forbidden content checks
        all_code = "\n".join("".join(c["source"]) for c in code_cells)
        for bad in ("C:\\", "Users\\kunwa", "EVI VLA/", "EVI VLA\\", "Scoring_Private_Answers", "unittest", "_FakeModel"):
            self.assertNotIn(bad, all_code, f"Forbidden token in Notebook 02: {bad!r}")
        self.assertIn("INFERENCE_49_OK", all_code)
        self.assertIn("ZERO_SHOT_DEV_EVALUATION_OK", all_code)
        self.assertIn("SCORING_PENDING", all_code)
        self.assertIn(PINNED_INFERENCE_ZIP_SHA256, all_code)
        self.assertIn(PINNED_SCORING_ZIP_SHA256, all_code)

        # Compile all project Python files
        for pyf in [
            *(REPO_ROOT / "src" / "evi_vla" / "zero_shot").glob("*.py"),
            REPO_ROOT / "scripts" / "build_zero_shot_notebook.py",
            REPO_ROOT / "scripts" / "run_zero_shot.py",
            REPO_ROOT / "scripts" / "score_zero_shot.py",
        ]:
            py_compile.compile(str(pyf), doraise=True)

        # Execute ACTUAL Notebook 02 control flow in isolated namespace with synthetic stubs ONLY in test harness
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            fake_drive = tdp / "drive" / "MyDrive" / "EVI-VLA"
            in_dir = fake_drive / "01_Datasets" / "DEV_v1"
            in_dir.mkdir(parents=True)
            shutil.copy2(REAL_INF_ZIP, in_dir / INFERENCE_ZIP_NAME)
            shutil.copy2(REAL_SUMS, in_dir / "SHA256SUMS.txt")
            sc_dir = fake_drive / "02_Private_Evaluation" / "DEV_v1"
            sc_dir.mkdir(parents=True)
            shutil.copy2(REAL_SCO_ZIP, sc_dir / SCORING_ZIP_NAME)
            work_dir = tdp / "work"
            res_root = fake_drive / "05_Experiments" / "01_Qwen25_VL_3B_ZeroShot_DEV_v1"

            # Inject minimal synthetic torch/transformers/huggingface_hub modules for harness ONLY
            saved_mods = {k: sys.modules.get(k) for k in ("torch", "transformers", "huggingface_hub")}
            fake_torch = types.SimpleNamespace(
                __version__="2.6.0+test",
                float16=np.float16,
                version=types.SimpleNamespace(cuda="12.4"),
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    get_device_properties=lambda i: types.SimpleNamespace(name="FakeGPU", major=8, minor=6),
                    mem_get_info=lambda i: (10 * 1024**3, 16 * 1024**3),
                    manual_seed_all=lambda s: None,
                    reset_peak_memory_stats=lambda i: None,
                    synchronize=lambda i: None,
                    max_memory_allocated=lambda i: 123 * 1024**2,
                    max_memory_reserved=lambda i: 256 * 1024**2,
                ),
                manual_seed=lambda s: None,
                inference_mode=contextlib.nullcontext,
                no_grad=contextlib.nullcontext,
            )
            fake_hf = types.SimpleNamespace(
                HfApi=lambda: types.SimpleNamespace(
                    model_info=lambda mid: types.SimpleNamespace(sha="c" * 40)
                )
            )
            fake_tf = types.SimpleNamespace(
                __version__="4.57.1",
                AutoProcessor=types.SimpleNamespace(from_pretrained=lambda *a, **kw: _FakeProcessor()),
                Qwen2_5_VLForConditionalGeneration=types.SimpleNamespace(
                    from_pretrained=lambda *a, **kw: _FakeModel()
                ),
            )
            sys.modules["torch"] = fake_torch  # type: ignore[assignment]
            sys.modules["huggingface_hub"] = fake_hf  # type: ignore[assignment]
            sys.modules["transformers"] = fake_tf  # type: ignore[assignment]

            # Monkeypatch importlib.metadata.version strictly for transformers==4.57.1 check inside harness
            import importlib.metadata as imd
            orig_ver = imd.version
            imd.version = lambda n: "4.57.1" if n == "transformers" else ("0.0.0" if n in ("torchvision", "accelerate", "safetensors", "huggingface_hub") else orig_ver(n))

            try:
                ns: dict[str, Any] = {}
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    # Cell 1 (rewrite pinned drive paths to temp harness dir ONLY at runtime in test)
                    c1 = "".join(fresh_code_cells[0]["source"]).replace(
                        'Path("/content/drive/MyDrive/EVI-VLA")',
                        f'Path({str(fake_drive)!r})',
                    ).replace(
                        'Path("/content/evi_vla/zero_shot_dev_v1")',
                        f'Path({str(work_dir)!r})',
                    )
                    exec(c1, ns)
                    for idx in range(1, 9):
                        exec("".join(fresh_code_cells[idx]["source"]), ns)
                out1 = buf.getvalue()
                self.assertIn("CELL_6_SMOKE_OK", out1)
                self.assertIn("RUN_REMAINING is False (4/49 saved)", out1)
                self.assertIn("Run status: IN_PROGRESS", out1)
                self.assertNotIn("INFERENCE_49_OK", [ln.strip() for ln in out1.splitlines()])
                self.assertEqual(len(ns["COMPLETED_RECORDS"]), 4)
                self.assertIn("RUN_SCORING is False", out1)

                # Now flip RUN_REMAINING = True -> Cell 7, 8
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    c7 = "".join(code_cells[6]["source"]).replace("RUN_REMAINING = False", "RUN_REMAINING = True")
                    exec(c7, ns)
                    exec("".join(code_cells[7]["source"]), ns)
                out2 = buf2.getvalue()
                self.assertIn("INFERENCE_49_OK", out2)
                self.assertEqual(len(ns["COMPLETED_RECORDS"]), 49)

                # Now flip RUN_SCORING = True -> Cell 9
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    c9 = "".join(code_cells[8]["source"]).replace("RUN_SCORING = False", "RUN_SCORING = True")
                    exec(c9, ns)
                out3 = buf3.getvalue()
                self.assertIn("ZERO_SHOT_DEV_EVALUATION_OK", out3)

                # Simulate complete runtime reset & rerun Cells 3->8: 0 new calls, skips model load
                buf4 = io.StringIO()
                ns.pop("MODEL", None)
                ns.pop("PROCESSOR", None)
                ns.pop("_LOADED_MODEL_REV", None)
                with contextlib.redirect_stdout(buf4):
                    for idx in (2, 3, 4, 5, 6, 7):
                        exec("".join(code_cells[idx]["source"]), ns)
                out4 = buf4.getvalue()
                self.assertIn("Skipping model download/load", out4)
                self.assertIn("INFERENCE_49_OK", out4)
            finally:
                imd.version = orig_ver
                for k, v in saved_mods.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
