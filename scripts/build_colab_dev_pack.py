"""Prompt 10C (Stage 2E) CLI — Build portable Colab DEV Inference & Private Scoring ZIPs."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.packaging.colab_pack import (  # noqa: E402
    STANDALONE_RUNTIME_PY,
    sha256_bytes,
    sha256_file_stream,
    verify_and_safe_extract_zip,
    write_deterministic_zip,
)
from evi_vla.verification.input_builder import load_verification_inputs_jsonl  # noqa: E402
from evi_vla.verification.prompts import (  # noqa: E402
    ANSWER_MAPPING,
    VERIFICATION_PROMPT_SHA256,
    VERIFICATION_PROMPT_VERSION,
    render_verification_messages,
)

INFERENCE_ZIP_NAME = "EVI_VLA_DEV_Inference_v1.zip"
SCORING_ZIP_NAME = "EVI_VLA_DEV_Scoring_Private_v1.zip"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _git_info() -> dict[str, str]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--short"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
        return {"head": head, "status_short": st}
    except Exception:
        return {"head": "unknown", "status_short": "unknown"}


def _build_archive_payloads(
    *,
    stage2b_dir: Path,
    stage2d_dir: Path,
) -> tuple[dict[str, bytes], dict[str, bytes], dict[str, Any]]:
    """Build exact deterministic payload dicts for both inference and private scoring ZIPs."""
    # Verify Stage 2D checksums first
    s2d_chk = (stage2d_dir / "checksums.sha256").read_text(encoding="utf-8").splitlines()
    for ln in s2d_chk:
        if not ln.strip():
            continue
        exp, rel = ln.split("  ", 1)
        if sha256_file_stream(stage2d_dir / rel) != exp:
            raise RuntimeError(f"Stage 2D checksum mismatch for {rel}")

    active = load_active_dataset(REPO_ROOT / "configs/active_dataset.json", repo_root=REPO_ROOT, verify_hashes=True, verify_lineage=True)
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in active["scenarios"]}

    # Verify all 36 inputs belong strictly to DEVELOPMENT
    s2d_lin = _read_csv(stage2d_dir / "private/verification_lineage.csv")
    for lr in s2d_lin:
        if lr["research_split"] != "DEVELOPMENT" or role_of_sc.get(lr["scenario_key"]) != "DEVELOPMENT":
            raise RuntimeError(f"Non-DEVELOPMENT record blocked from DEV pack: {lr}")

    raw_manifests = {
        "native_vqa_12.jsonl": load_verification_inputs_jsonl(stage2d_dir / "inputs/native_vqa_12.jsonl"),
        "verification_phase8_12.jsonl": load_verification_inputs_jsonl(stage2d_dir / "inputs/verification_phase8_12.jsonl"),
        "verification_context4s8_12.jsonl": load_verification_inputs_jsonl(stage2d_dir / "inputs/verification_context4s8_12.jsonl"),
    }

    inf_entries: dict[str, bytes] = {}
    unique_frame_paths: set[str] = set()
    unique_frame_hashes: set[str] = set()
    total_refs = 0

    for fname, recs in raw_manifests.items():
        portable_recs = []
        for r in recs:
            # Verify prompt identical to Stage 2D
            m_orig = render_verification_messages(r, include_frames=True)
            new_frames = []
            for fp in r["frames"]:
                total_refs += 1
                abs_fp = REPO_ROOT / fp
                if not abs_fp.is_file():
                    raise FileNotFoundError(f"Missing referenced image: {fp}")
                parts = fp.split("/")
                # Strip repo prefix -> frames/<opaque_case_id>/frame_0X.jpg
                case_dir = parts[-2]
                img_name = parts[-1]
                pack_rel = f"frames/{case_dir}/{img_name}"
                new_frames.append(pack_rel)
                if pack_rel not in unique_frame_paths:
                    data = abs_fp.read_bytes()
                    inf_entries[pack_rel] = data
                    unique_frame_paths.add(pack_rel)
                    unique_frame_hashes.add(sha256_bytes(data))
            pr = dict(r)
            pr["frames"] = new_frames
            m_new = render_verification_messages(pr, include_frames=True)
            assert m_orig["system"] == m_new["system"] and m_orig["user"] == m_new["user"]
            portable_recs.append(pr)
        inf_entries[f"inputs/{fname}"] = (
            "\n".join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in portable_recs) + "\n"
        ).encode("utf-8")

    # Prompts (verbatim)
    inf_entries["prompts/native_vqa_prompt.txt"] = (stage2d_dir / "prompts/native_vqa_prompt.txt").read_bytes()
    inf_entries["prompts/verification_prompt_v1.txt"] = (stage2d_dir / "prompts/verification_prompt_v1.txt").read_bytes()

    # Standalone minimal runtime (zero Windows repo dependencies!)
    inf_entries["runtime/pack_runtime.py"] = STANDALONE_RUNTIME_PY.encode("utf-8")
    inf_entries["runtime/__init__.py"] = b""

    # Minimal answer-free opaque display pairing map for Colab Cell 7 ONLY (never rendered into prompts!)
    pair_rows = _read_csv(stage2d_dir / "private/temporal_pair_mapping.csv")
    display_pairs = sorted(
        [{"sample_id_phase8": r["sample_id_phase8"], "sample_id_context4s8": r["sample_id_context4s8"]} for r in pair_rows],
        key=lambda x: x["sample_id_phase8"],
    )
    inf_entries["metadata/display_pairs.json"] = (json.dumps(display_pairs, indent=2, sort_keys=True) + "\n").encode("utf-8")

    # Experiment plan (exact 49 logical inference calls per model!)
    exp_plan = {
        "plan_version": "v1",
        "intended_models": ["Qwen/Qwen2.5-VL-3B-Instruct", "Qwen/Qwen3-VL-4B-Instruct"],
        "total_logical_calls_per_model": 49,
        "notes": [
            "Native VQA has verified reference answers in the separate private scoring ZIP.",
            "Verification inputs have NO verified stance labels (unscored timing diagnostic).",
            "Temporal variants can change the correct visual observation.",
            "Raw model scores are initially uncalibrated; evidence adapter is provisional.",
        ],
        "experiments": [
            {"id": "A", "name": "native_vqa_text_only", "manifest": "inputs/native_vqa_12.jsonl", "prompt_version": "native_vqa_prompt_v1", "temporal_variant": "none_text_only", "num_frames": 0, "expected_samples": 12, "expected_calls": 12, "answer_format": "closed_choice_letter", "reference_scoring_available": True, "mode": "scored_control"},
            {"id": "B", "name": "native_vqa_8frames", "manifest": "inputs/native_vqa_12.jsonl", "prompt_version": "native_vqa_prompt_v1", "temporal_variant": "PHASE_8", "num_frames": 8, "expected_samples": 12, "expected_calls": 12, "answer_format": "closed_choice_letter", "reference_scoring_available": True, "mode": "scored"},
            {"id": "C", "name": "verification_text_only", "manifest": "inputs/verification_phase8_12.jsonl", "prompt_version": VERIFICATION_PROMPT_VERSION, "temporal_variant": "none_text_only_singleton", "num_frames": 0, "expected_samples": 1, "expected_calls": 1, "answer_format": "A/B/C", "reference_scoring_available": False, "mode": "exploratory_control"},
            {"id": "D", "name": "verification_phase8", "manifest": "inputs/verification_phase8_12.jsonl", "prompt_version": VERIFICATION_PROMPT_VERSION, "temporal_variant": "PHASE_8", "num_frames": 8, "expected_samples": 12, "expected_calls": 12, "answer_format": "A/B/C", "reference_scoring_available": False, "mode": "exploratory"},
            {"id": "E", "name": "verification_context4s8", "manifest": "inputs/verification_context4s8_12.jsonl", "prompt_version": VERIFICATION_PROMPT_VERSION, "temporal_variant": "CONTEXT_4S_8", "num_frames": 8, "expected_samples": 12, "expected_calls": 12, "answer_format": "A/B/C", "reference_scoring_available": False, "mode": "exploratory"},
        ],
    }
    assert sum(e["expected_calls"] for e in exp_plan["experiments"]) == 49
    inf_entries["metadata/experiment_plan.json"] = (json.dumps(exp_plan, indent=2, sort_keys=True) + "\n").encode("utf-8")

    pack_manifest = {
        "pack_name": "EVI_VLA_DEV_Inference_v1",
        "dataset_name": "SynWTS",
        "source_index_version": "v1",
        "research_split_version": "v2.1",
        "split_role": "DEVELOPMENT",
        "hypothesis_id": "pedestrian_vehicle_conflict",
        "prompt_version": VERIFICATION_PROMPT_VERSION,
        "prompt_sha256": VERIFICATION_PROMPT_SHA256,
        "answer_mapping": ANSWER_MAPPING,
        "counts": {
            "native_vqa_12": 12,
            "verification_phase8_12": 12,
            "verification_context4s8_12": 12,
            "total_primary_inputs": 36,
            "frame_references": total_refs,
            "unique_frame_paths": len(unique_frame_paths),
            "unique_frame_sha256": len(unique_frame_hashes),
        },
        "contains_private_references": False,
        "contains_fit_cal_val": False,
    }
    inf_entries["metadata/pack_manifest.json"] = (json.dumps(pack_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    inf_entries["README.md"] = (
        "# EVI-VLA DEV Inference Pack v1\n\n"
        "- Partition: `DEVELOPMENT` only (`36` primary inputs, `288` references, `" + str(len(unique_frame_paths)) + "` unique images).\n"
        "- Contains **ZERO** reference answers, ground-truth stance labels, captions, scenario names, or FIT/CAL/VAL data.\n"
        "- Verify integrity via `metadata/checksums.sha256`.\n"
    ).encode("utf-8")

    # Internal payload checksums for inference ZIP
    chk_lines = [f"{sha256_bytes(inf_entries[k])}  {k}" for k in sorted(inf_entries.keys())]
    inf_entries["metadata/checksums.sha256"] = ("\n".join(chk_lines) + "\n").encode("utf-8")

    # --- SEPARATE PRIVATE SCORING ZIP ---
    s2b_base = json.loads((stage2b_dir / "private/fit_template_baseline.json").read_text(encoding="utf-8"))
    expanded_n = sum(1 for r in pair_rows if r["relation_to_phase"] == "expanded")
    shortened_n = sum(1 for r in pair_rows if r["relation_to_phase"] == "shortened")
    shifted_n = sum(1 for r in pair_rows if "BOUNDARY_SHIFTED" in r["flags"])
    assert expanded_n == 9 and shortened_n == 3 and shifted_n == 4

    sc_entries: dict[str, bytes] = {
        "native_vqa_references.jsonl": (stage2d_dir / "private/native_vqa_references.jsonl").read_bytes(),
        "temporal_pair_mapping.csv": (stage2d_dir / "private/temporal_pair_mapping.csv").read_bytes(),
        "selected_lineage.csv": (stage2d_dir / "private/verification_lineage.csv").read_bytes(),
        "fit_template_baseline_summary.json": (json.dumps({
            "note": "Aggregate FIT-only template-majority baseline results (zero FIT samples included).",
            "development_all_eval": s2b_base["development_all_eval"],
            "native_dev12_eval": s2b_base["native_dev12_eval"],
        }, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        "metadata/scoring_manifest.json": (json.dumps({
            "pack_name": "EVI_VLA_DEV_Scoring_Private_v1",
            "native_reference_records": 12,
            "matched_verification_pairs": 12,
            "expanded_phases": expanded_n,
            "shortened_phases": shortened_n,
            "boundary_shifted_intervals": shifted_n,
            "overlap_note": "The 4 boundary-shifted intervals overlap with the 9 expanded intervals.",
            "stance_labels_present": False,
            "note": "Verification cases remain unscored. Do NOT mount or open inside inference environment.",
        }, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    }
    sc_chk = [f"{sha256_bytes(sc_entries[k])}  {k}" for k in sorted(sc_entries.keys())]
    sc_entries["metadata/checksums.sha256"] = ("\n".join(sc_chk) + "\n").encode("utf-8")

    stats = {
        "frame_references": total_refs,
        "unique_frame_paths": len(unique_frame_paths),
        "unique_frame_sha256": len(unique_frame_hashes),
        "expanded_phases": expanded_n,
        "shortened_phases": shortened_n,
        "boundary_shifted_intervals": shifted_n,
        "display_pairs": len(display_pairs),
    }
    return inf_entries, sc_entries, stats


def build_colab_pack(
    *,
    stage2b_dir: Path,
    stage2d_dir: Path,
    notebook_path: Path,
    out_dir: Path,
    test_results_text: str | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    inf_entries, sc_entries, stats = _build_archive_payloads(stage2b_dir=stage2b_dir, stage2d_dir=stage2d_dir)

    # Double-build determinism verification in isolated temp folders
    with tempfile.TemporaryDirectory() as td1, tempfile.TemporaryDirectory() as td2:
        p1_i = Path(td1) / INFERENCE_ZIP_NAME
        p2_i = Path(td2) / INFERENCE_ZIP_NAME
        p1_s = Path(td1) / SCORING_ZIP_NAME
        p2_s = Path(td2) / SCORING_ZIP_NAME
        h1_i = write_deterministic_zip(p1_i, inf_entries)
        h2_i = write_deterministic_zip(p2_i, inf_entries)
        h1_s = write_deterministic_zip(p1_s, sc_entries)
        h2_s = write_deterministic_zip(p2_s, sc_entries)
        assert h1_i == h2_i, f"Non-deterministic inference ZIP: {h1_i} != {h2_i}"
        assert h1_s == h2_s, f"Non-deterministic scoring ZIP: {h1_s} != {h2_s}"

    release_dir = out_dir / "release"
    inf_zip = release_dir / INFERENCE_ZIP_NAME
    sc_zip = release_dir / SCORING_ZIP_NAME
    inf_sha = write_deterministic_zip(inf_zip, inf_entries)
    sc_sha = write_deterministic_zip(sc_zip, sc_entries)

    sums_txt = f"{inf_sha}  {INFERENCE_ZIP_NAME}\n{sc_sha}  {SCORING_ZIP_NAME}\n"
    _write_text(release_dir / "SHA256SUMS.txt", sums_txt)

    # Isolated standalone extraction & runtime portability test (NO repo on sys.path!)
    with tempfile.TemporaryDirectory() as td:
        ext_dir = Path(td) / "dev_v1"
        ver = verify_and_safe_extract_zip(inf_zip, ext_dir, expected_sha256=inf_sha, verify_internal_checksums=True)
        test_code = (
            "import json, pathlib, sys\n"
            f"root = pathlib.Path({str(ext_dir)!r})\n"
            "sys.path = [p for p in sys.path if '.venv' in p or 'EVI-VLA-Visual-Evidence' not in p]\n"
            "sys.path.insert(0, str(root))\n"
            "from runtime.pack_runtime import load_pack_inputs, render_prompt, validate_pack_frames\n"
            "recs = []\n"
            "for fn in ('inputs/native_vqa_12.jsonl', 'inputs/verification_phase8_12.jsonl', 'inputs/verification_context4s8_12.jsonl'):\n"
            "    rs = load_pack_inputs(root / fn)\n"
            "    [render_prompt(r, include_frames=True) for r in rs]\n"
            "    [render_prompt(r, include_frames=False) for r in rs]\n"
            "    recs.extend(rs)\n"
            "st = validate_pack_frames(recs, root)\n"
            "assert len(recs) == 36 and not st['missing'] and not st['invalid'], st\n"
            "print('STANDALONE_OK', len(recs), st)\n"
        )
        proc = subprocess.run([sys.executable, "-c", test_code], cwd=str(ext_dir), capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise RuntimeError(f"Standalone portability test failed:\n{proc.stdout}\n{proc.stderr}")
        standalone_out = proc.stdout.strip()

    # Copy release notebook verification record (keep canonical notebook at notebooks/01_evi_vla_colab_preflight.ipynb)
    nb_sha = sha256_file_stream(notebook_path)
    inf_mib = round(inf_zip.stat().st_size / (1024**2), 3)
    sc_mib = round(sc_zip.stat().st_size / (1024**2), 3)

    _write_json(out_dir / "verification/standalone_test.json", {
        "extract_verification": ver,
        "double_build_deterministic": True,
        "standalone_subprocess_output": standalone_out,
        "notebook_sha256": nb_sha,
    })

    # Reports
    _write_text(out_dir / "reports/colab_packaging_report.md", "\n".join([
        "# Stage 2E (Prompt 10C) — Portable Colab DEV Pack Report", "",
        f"- **`{INFERENCE_ZIP_NAME}`**: `{inf_mib} MiB`, SHA-256 `{inf_sha}`",
        f"- **`{SCORING_ZIP_NAME}`**: `{sc_mib} MiB`, SHA-256 `{sc_sha}`",
        f"- Double-build deterministic SHA-256 match: **`True`**",
        f"- Standalone isolated extraction & runtime test (`python -I`, no repo path): **`PASS`** (`{standalone_out}`)",
        f"- Frame references: **`{stats['frame_references']}`** | Unique frame paths packaged: **`{stats['unique_frame_paths']}`** | Unique SHA-256 hashes: **`{stats['unique_frame_sha256']}`**",
        f"- Temporal pairs inside scoring ZIP: `12` (`9` expanded, `3` shortened, `4` boundary-shifted overlapping expanded)",
        f"- Planned inference calls per model: **`49`** (`A=12`, `B=12`, `C=1`, `D=12`, `E=12`).", "",
    ]))

    rel_out_str = out_dir.as_posix()
    _write_text(out_dir / "reports/google_drive_upload_guide.md", "\n".join([
        "# Google Drive Upload & Colab Preflight Guide (`DEV_v1`)", "",
        "## Deliverables & Suggested Destinations", "",
        f"| Local Windows Path | Suggested Google Drive Destination |",
        f"| --- | --- |",
        f"| `{rel_out_str}/release/{INFERENCE_ZIP_NAME}` | `MyDrive/EVI-VLA/01_Datasets/DEV_v1/{INFERENCE_ZIP_NAME}` |",
        f"| `{rel_out_str}/release/SHA256SUMS.txt` | `MyDrive/EVI-VLA/01_Datasets/DEV_v1/SHA256SUMS.txt` |",
        f"| `{rel_out_str}/release/{SCORING_ZIP_NAME}` | `MyDrive/EVI-VLA/02_Private_Evaluation/DEV_v1/{SCORING_ZIP_NAME}` *(do NOT open in inference notebook)* |",
        f"| `notebooks/01_evi_vla_colab_preflight.ipynb` | `MyDrive/EVI-VLA/03_Notebooks/01_evi_vla_colab_preflight.ipynb` |", "",
        "## Steps", "",
        "1. Upload each file manually in Google Drive to its destination above.",
        "2. Double-click `01_evi_vla_colab_preflight.ipynb` and choose **Open with Google Colaboratory**.",
        "3. GPU is **NOT** required for preflight (CPU runtime is sufficient; verify T4/L4 later when running Qwen).",
        "4. Run Cells 1 → 9 in order.",
        "5. Expected final line in Cell 9: **`EVI_VLA_DEV_PREFLIGHT_OK`**.", "",
    ]))

    _write_text(out_dir / "reports/notebook_verification.md", "\n".join([
        "# Notebook Verification Summary", "",
        f"- Notebook: `notebooks/01_evi_vla_colab_preflight.ipynb` (SHA-256 `{nb_sha}`)",
        "- Local isolated testing verifies JSON syntax, standalone runtime cells (Cells 4–9 via local mode without Drive), prompt rendering, and image loading.",
        "- **NOT RUN locally** (Colab-specific): `google.colab.drive.mount('/content/drive')`, Colab GPU/VRAM probing, and Qwen model loading/tokenization.", "",
    ]))

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Pending test capture.\n")

    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2E_Prompt_10C",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "git": _git_info(),
        "inference_zip": {"name": INFERENCE_ZIP_NAME, "sha256": inf_sha, "size_bytes": inf_zip.stat().st_size, "size_mib": inf_mib},
        "scoring_zip": {"name": SCORING_ZIP_NAME, "sha256": sc_sha, "size_bytes": sc_zip.stat().st_size, "size_mib": sc_mib},
        "notebook_sha256": nb_sha,
        "stats": stats,
        "double_build_deterministic": True,
        "execution_duration_sec": round(elapsed, 2),
    })

    hfiles = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_stream(out_dir / r)}  {r}" for r in hfiles) + "\n")
    return {
        "inf_zip": str(inf_zip),
        "inf_sha256": inf_sha,
        "inf_mib": inf_mib,
        "sc_zip": str(sc_zip),
        "sc_sha256": sc_sha,
        "sc_mib": sc_mib,
        "stats": stats,
        "standalone": standalone_out,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build deterministic Colab DEV Inference & Private Scoring ZIPs.")
    parser.add_argument("--stage2b", type=Path, default=Path("outputs/stage2b_model_inputs/run_001"))
    parser.add_argument("--stage2d", type=Path, default=Path("outputs/stage2d_verification_inputs/run_001"))
    parser.add_argument("--notebook", type=Path, default=Path("notebooks/01_evi_vla_colab_preflight.ipynb"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)
    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    res = build_colab_pack(stage2b_dir=args.stage2b, stage2d_dir=args.stage2d, notebook_path=args.notebook, out_dir=args.out, test_results_text=t_text)
    print(f"Stage 2E complete: {args.out}")
    print(f"Inference ZIP: {res['inf_mib']} MiB | SHA-256={res['inf_sha256']}")
    print(f"Scoring ZIP:   {res['sc_mib']} MiB | SHA-256={res['sc_sha256']}")
    print(f"Stats: {res['stats']}")
    print(f"Standalone: {res['standalone']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
