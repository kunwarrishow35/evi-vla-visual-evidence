"""Automated tests for Stage 2E (Prompt 10C) portable Colab packaging & safety."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.packaging.colab_pack import (  # noqa: E402
    sha256_bytes,
    verify_and_safe_extract_zip,
    write_deterministic_zip,
)


class TestStage2EColabPack(unittest.TestCase):
    def test_01_deterministic_zip_identical_sha256(self) -> None:
        entries = {"b.txt": b"hello", "a.txt": b"world"}
        with tempfile.TemporaryDirectory() as td:
            z1 = Path(td) / "z1.zip"
            z2 = Path(td) / "z2.zip"
            h1 = write_deterministic_zip(z1, entries)
            h2 = write_deterministic_zip(z2, dict(reversed(list(entries.items()))))
            self.assertEqual(h1, h2)

    def test_02_rejects_missing_zip_and_bad_sha(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                verify_and_safe_extract_zip(Path(td) / "nope.zip", Path(td) / "out")
            z = Path(td) / "ok.zip"
            write_deterministic_zip(z, {"a.txt": b"x", "metadata/checksums.sha256": f"{sha256_bytes(b'x')}  a.txt\n".encode()})
            with self.assertRaises(ValueError):
                verify_and_safe_extract_zip(z, Path(td) / "out", expected_sha256="0" * 64)

    def test_03_rejects_path_traversal_and_duplicate_entries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                write_deterministic_zip(Path(td) / "trav.zip", {"../evil.txt": b"bad"})
            # Manually craft duplicate entry ZIP
            dup = Path(td) / "dup.zip"
            with zipfile.ZipFile(dup, "w") as zf:
                zf.writestr("a.txt", b"1")
                zf.writestr("a.txt", b"2")
            with self.assertRaises(ValueError):
                verify_and_safe_extract_zip(dup, Path(td) / "out", verify_internal_checksums=False)

    def test_04_rejects_corrupt_zip_payload_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            z = Path(td) / "badchk.zip"
            write_deterministic_zip(z, {"a.txt": b"real", "metadata/checksums.sha256": f"{'0' * 64}  a.txt\n".encode()})
            with self.assertRaises(ValueError):
                verify_and_safe_extract_zip(z, Path(td) / "out", verify_internal_checksums=True)

    def test_05_safe_extract_and_standalone_runtime_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            z = d / "pack.zip"
            from evi_vla.packaging.colab_pack import STANDALONE_RUNTIME_PY
            entries = {
                "runtime/pack_runtime.py": STANDALONE_RUNTIME_PY.encode("utf-8"),
                "runtime/__init__.py": b"",
            }
            chk = "\n".join(f"{sha256_bytes(v)}  {k}" for k, v in sorted(entries.items())) + "\n"
            entries["metadata/checksums.sha256"] = chk.encode("utf-8")
            sha = write_deterministic_zip(z, entries)
            res = verify_and_safe_extract_zip(z, d / "ext", expected_sha256=sha)
            self.assertEqual(res["internal_checksums_ok"], 2)

            # Confirm bad frame count rejected by standalone runtime
            ns: dict = {}
            exec(STANDALONE_RUNTIME_PY, ns)
            bad_j = d / "bad.jsonl"
            bad_j.write_text(json.dumps({
                "sample_id": "s1", "task_type": "hypothesis_verification",
                "prompt_version": "v1", "system_prompt": "S", "user_prompt": "U",
                "frames": ["f1.jpg"], "allowed_choices": ["A", "B", "C"],
                "hypothesis_id": "pedestrian_vehicle_conflict", "choices": None,
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ns["load_pack_inputs"](bad_j)

            # Confirm private key rejected
            priv_j = d / "priv.jsonl"
            priv_j.write_text(json.dumps({
                "sample_id": "s1", "task_type": "hypothesis_verification",
                "prompt_version": "v1", "system_prompt": "S", "user_prompt": "U",
                "frames": ["f"] * 8, "allowed_choices": ["A", "B", "C"],
                "hypothesis_id": "pedestrian_vehicle_conflict", "choices": None,
                "correct_answer": "A",
            }) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ns["load_pack_inputs"](priv_j)

    def test_06_notebook_json_valid_and_no_scoring_zip_access(self) -> None:
        nb_p = REPO_ROOT / "notebooks/01_evi_vla_colab_preflight.ipynb"
        nb = json.loads(nb_p.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        code_text = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        self.assertIn("EVI_VLA_DEV_PREFLIGHT_OK", code_text)
        self.assertNotIn("Scoring_Private", code_text)
        self.assertNotIn("native_vqa_references", code_text)


if __name__ == "__main__":
    unittest.main()
