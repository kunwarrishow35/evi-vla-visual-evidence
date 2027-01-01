"""Deterministic portable Colab packaging for Stage 3E TEMPORAL_DEV_v1."""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path
from typing import Any

from evi_vla.packaging.colab_pack import (
    sha256_bytes,
    verify_and_safe_extract_zip,
    write_deterministic_zip,
)

INFERENCE_ZIP_NAME = "EVI_VLA_TEMPORAL_DEV_v1.zip"
PRIVATE_ZIP_NAME = "EVI_VLA_TEMPORAL_PRIVATE_v1.zip"
SUMS_NAME = "SHA256SUMS.txt"

STANDALONE_TEMPORAL_RUNTIME_PY = '''"""Standalone portable loader & pure prompt renderer for EVI-VLA TEMPORAL_DEV_v1."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ALLOWED_PUBLIC_KEYS = frozenset({
    "input_id", "case_opaque_id", "config_id", "num_frames",
    "resolution", "frames", "temporal_metadata", "hypothesis_id",
    "prompt_version", "system_prompt", "user_prompt", "allowed_choices",
    "answer_mapping", "is_smoke",
})

FORBIDDEN_PROMPT_TOKENS = (
    "correct_answer", "ground_truth", "staged", "normal_trimmed",
    "scenario_key", "bbox", "track_id", "caption", "192.168.",
    "phase_", "t1", "t2", "t3", "t4", "t5", "outputs/",
)


def load_config_inputs(pack_root: Path | str, config_id: str) -> list[dict[str, Any]]:
    fname = f"inputs/{config_id.lower()}.jsonl"
    p = Path(pack_root) / fname
    rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    seen: set[str] = set()
    for r in rows:
        extra = set(r) - ALLOWED_PUBLIC_KEYS
        if extra:
            raise ValueError(f"Forbidden keys in public record: {sorted(extra)}")
        iid = r["input_id"]
        if iid in seen:
            raise ValueError(f"Duplicate input_id: {iid!r}")
        seen.add(iid)
        if len(r["frames"]) != r["num_frames"]:
            raise ValueError(f"Frame count mismatch for {iid}")
    return rows


def render_public_prompt(record: dict[str, Any]) -> dict[str, Any]:
    extra = set(record) - ALLOWED_PUBLIC_KEYS
    if extra:
        raise ValueError(f"Forbidden keys in record: {sorted(extra)}")
    sys_p = record["system_prompt"]
    usr_p = record["user_prompt"]
    low = (sys_p + "\\n" + usr_p).lower()
    if record["input_id"].lower() in low or record["case_opaque_id"].lower() in low:
        raise ValueError("Opaque ID leaked into model prompt")
    return {
        "system": sys_p,
        "user": usr_p,
        "frames": list(record["frames"]),
        "allowed_choices": list(record["allowed_choices"]),
        "temporal_metadata": dict(record["temporal_metadata"]),
    }
'''


def _with_checksums(entries: dict[str, bytes]) -> dict[str, bytes]:
    chk_lines = [f"{sha256_bytes(entries[k])}  {k}" for k in sorted(entries.keys())]
    out = dict(entries)
    out["metadata/checksums.sha256"] = ("\n".join(chk_lines) + "\n").encode("utf-8")
    return out


def build_temporal_release_archives(run_dir: Path, release_dir: Path) -> dict[str, Any]:
    """Build and independently verify public & private Stage 3E archives + SHA256SUMS.txt."""
    release_dir.mkdir(parents=True, exist_ok=True)

    # 1. Public inference archive (answer-free, deduplicated frames, standalone runtime)
    pub_entries: dict[str, bytes] = {}
    unique_frames: set[str] = set()
    total_public_calls = 0

    for cid in ("T1", "T2", "T3", "T4", "T5"):
        rel_j = f"inputs/{cid.lower()}.jsonl"
        jp = run_dir / rel_j
        pub_entries[rel_j] = jp.read_bytes()
        rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        total_public_calls += len(rows)
        for r in rows:
            for frel in r["frames"]:
                if frel not in unique_frames:
                    unique_frames.add(frel)
                    fp = run_dir / frel
                    if not fp.is_file():
                        raise FileNotFoundError(f"Missing frame asset for archive: {fp}")
                    pub_entries[frel] = fp.read_bytes()

    for rel_extra in (
        "inputs/prompts.json",
        "inputs/inference_plan.json",
    ):
        pub_entries[rel_extra] = (run_dir / rel_extra).read_bytes()

    pub_entries["runtime/__init__.py"] = b""
    pub_entries["runtime/temporal_runtime.py"] = STANDALONE_TEMPORAL_RUNTIME_PY.encode("utf-8")
    pub_manifest = {
        "pack_name": "EVI_VLA_TEMPORAL_DEV_v1",
        "split_role": "DEVELOPMENT",
        "active_split_version": "v2.1",
        "total_logical_calls": total_public_calls,
        "unique_frame_files": len(unique_frames),
        "contains_private_lineage": False,
        "contains_human_reviews": False,
        "contains_stance_labels": False,
    }
    pub_entries["metadata/pack_manifest.json"] = (json.dumps(pub_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    pub_entries["README.md"] = (
        "# EVI-VLA TEMPORAL_DEV_v1\n\n"
        "Answer-free T1–T5 spatiotemporal DEVELOPMENT pack for Qwen2.5-VL-3B-Instruct.\n"
        "Zero ground-truth answers, human reviews, scenario names, or bbox metadata included.\n"
    ).encode("utf-8")
    pub_entries = _with_checksums(pub_entries)

    inf_zip = release_dir / INFERENCE_ZIP_NAME
    inf_sha = write_deterministic_zip(inf_zip, pub_entries)

    # Round-trip extraction + isolated input-only dry run proving zero private file dependency!
    with tempfile.TemporaryDirectory() as td:
        ext_pub = Path(td) / "ext_pub"
        inf_ver = verify_and_safe_extract_zip(inf_zip, ext_pub, expected_sha256=inf_sha, verify_internal_checksums=True)
        ns: dict[str, Any] = {}
        exec(STANDALONE_TEMPORAL_RUNTIME_PY, ns)
        rendered_texts: set[str] = set()
        rendered_count = 0
        for cid in ("T1", "T2", "T3", "T4", "T5"):
            for rec in ns["load_config_inputs"](ext_pub, cid):
                ren = ns["render_public_prompt"](rec)
                rendered_texts.add(ren["system"] + "\n---\n" + ren["user"])
                rendered_count += 1
        if len(rendered_texts) != 1:
            raise RuntimeError(f"Expected 1 identical prompt across all 120 calls, got {len(rendered_texts)}")

    # 2. Private archive (lineage, correspondence, diagnostics, annotation compat — NO reviews/labels!)
    priv_entries: dict[str, bytes] = {}
    for sub_dir in ("private", "diagnostics"):
        for fp in sorted((run_dir / sub_dir).rglob("*")):
            if fp.is_file():
                priv_entries[fp.relative_to(run_dir).as_posix()] = fp.read_bytes()
    priv_manifest = {
        "pack_name": "EVI_VLA_TEMPORAL_PRIVATE_v1",
        "contains_human_reviews": False,
        "contains_fabricated_labels": False,
        "note": "Do NOT mount or open inside model inference cells.",
    }
    priv_entries["metadata/private_manifest.json"] = (json.dumps(priv_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    priv_entries = _with_checksums(priv_entries)

    priv_zip = release_dir / PRIVATE_ZIP_NAME
    priv_sha = write_deterministic_zip(priv_zip, priv_entries)
    with tempfile.TemporaryDirectory() as td:
        priv_ver = verify_and_safe_extract_zip(priv_zip, Path(td) / "ext_priv", expected_sha256=priv_sha, verify_internal_checksums=True)

    # 3. SHA256SUMS.txt
    sums_p = release_dir / SUMS_NAME
    sums_p.write_bytes(f"{inf_sha}  {INFERENCE_ZIP_NAME}\n{priv_sha}  {PRIVATE_ZIP_NAME}\n".encode("utf-8"))

    return {
        "inference_zip": {
            "path": str(inf_zip),
            "sha256": inf_sha,
            "size_bytes": inf_zip.stat().st_size,
            "entries": len(pub_entries),
            "unique_frame_files": len(unique_frames),
            "standalone_rendered_calls": rendered_count,
            "verified": inf_ver,
        },
        "private_zip": {
            "path": str(priv_zip),
            "sha256": priv_sha,
            "size_bytes": priv_zip.stat().st_size,
            "entries": len(priv_entries),
            "verified": priv_ver,
        },
        "sums_file": str(sums_p),
    }
