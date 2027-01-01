"""Generate compact 9-cell Colab Notebook 05 for the 24 missing Stage 4B T6 predictions."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks/05_evi_vla_qwen3_t6_delta_evaluation.ipynb"
DEFAULT_S4B_RUN = REPO_ROOT / "outputs/stage4b_baseline_evaluation/run_001"


def _md(cid: str, txt: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": txt.splitlines(keepends=True)}


def _code(cid: str, code: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "id": cid, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook_dict(delta_zip_sha256: str) -> dict[str, Any]:
    cells = [
        _md(
            "hdr_00",
            "# EVI-VLA — Stage 4B: Qwen3-VL-4B `T6` Delta-24 Evaluation\n\n"
            "Runs **only the 24 missing opposite-camera `T6` (`FULL_VIDEO_16_HIGH`) calls** "
            "using the exact verified Notebook 04 configuration (`Qwen/Qwen3-VL-4B-Instruct` @ "
            "`ebb281ec70b05090aa6165b016eac8ec08e71b17`, 4-bit NF4 double-quant, FP16 compute, SDPA, Tesla T4).\n\n"
            "- Imports standalone `runtime/qwen3_runtime.py` straight from verified `EVI_VLA_T6_DELTA_DEV_v1.zip`.\n"
            "- **2 smoke calls** (1 overhead + 1 vehicle) counted inside the **24-call** budget.\n"
            "- Default switch: `RUN_REMAINING = False` (Cell 7). Live `flush=True` logs, atomic resume.",
        ),
        _md("md_01", "## Cell 1 — Runtime Configuration & GPU Check"),
        _code("c01", '''# Cell 1 — Configuration & CUDA check
from pathlib import Path
import os, platform, random, shutil, sys

DRIVE_ROOT = Path("/content/drive/MyDrive/EVI-VLA")
INPUT_DIR = DRIVE_ROOT / "01_Datasets" / "STAGE4B_T6_DELTA_v1"
DELTA_ZIP = INPUT_DIR / "EVI_VLA_T6_DELTA_DEV_v1.zip"
SUMS_FILE = INPUT_DIR / "SHA256SUMS.txt"
RESULTS_ROOT = DRIVE_ROOT / "05_Experiments" / "04_Qwen3_VL_4B_T6_Delta_DEV_v1"
WORK = Path("/content/evi_vla/stage4b_t6_delta_v1")

RUN_ID = "run_001"
RESUME = True
RUN_DIR = RESULTS_ROOT / RUN_ID
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
PROMPT_SHA256 = "74b4526627b332104d15fb30e5122563688ba392c1d25096c0fae649c9a4e5f9"
PINNED_ZIP_SHA256 = "''' + delta_zip_sha256 + '''"
SEED = 42
TRANSFORMERS_PIN = "4.57.1"
QWEN_VL_UTILS_PIN = "0.0.14"

random.seed(SEED)
os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
print("Python:", sys.version.split()[0], "| torch:", torch.__version__, "| CUDA:", torch.version.cuda, flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU unavailable. Select Runtime > Change runtime type > GPU (T4).")
props = torch.cuda.get_device_properties(0)
free_b, tot_b = torch.cuda.mem_get_info(0)
print(f"GPU: {props.name} | VRAM free={free_b/(1024**3):.2f} / total={tot_b/(1024**3):.2f} GiB", flush=True)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
'''),
        _md("md_02", "## Cell 2 — Dependencies & Google Drive Mount"),
        _code("c02", '''# Cell 2 — Install only missing/mismatched pins (preserving Colab torch/CUDA/torchvision)
import importlib.metadata, subprocess

def _ver(pkg):
    try: return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError: return "NOT_INSTALLED"

need = []
if _ver("transformers") != TRANSFORMERS_PIN: need.append(f"transformers=={TRANSFORMERS_PIN}")
if _ver("qwen-vl-utils") != QWEN_VL_UTILS_PIN: need.append(f"qwen-vl-utils=={QWEN_VL_UTILS_PIN}")
for pkg in ("bitsandbytes", "accelerate", "safetensors", "huggingface_hub"):
    if _ver(pkg) == "NOT_INSTALLED": need.append(pkg)

if need:
    already_tf = "transformers" in sys.modules
    print("Installing:", need, flush=True)
    res = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *need], capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout, res.stderr, flush=True)
        raise RuntimeError("Dependency installation failed.")
    if already_tf:
        raise RuntimeError("Restart runtime after upgrading transformers.")

for p in ("torchvision", "transformers", "qwen-vl-utils", "bitsandbytes", "accelerate", "safetensors", "huggingface_hub"):
    print(f"  {p}: {_ver(p)}", flush=True)
if _ver("torchvision") == "NOT_INSTALLED":
    raise RuntimeError("torchvision required by Qwen3VLVideoProcessor.")

if "google.colab" in sys.modules:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
'''),
        _md("md_03", "## Cell 3 — Archive Verification & Safe Extraction"),
        _code("c03", '''# Cell 3 — Verify EVI_VLA_T6_DELTA_DEV_v1.zip BEFORE importing standalone runtime
import hashlib, json, shutil, stat, tempfile, zipfile

assert DELTA_ZIP.is_file(), f"Missing delta archive: {DELTA_ZIP}"
assert SUMS_FILE.is_file(), f"Missing SHA256SUMS.txt: {SUMS_FILE}"
WORK.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

def _sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

actual_zip_sha = _sha(DELTA_ZIP)
sums_map = dict((ln.split()[1].lstrip("*"), ln.split()[0].lower()) for ln in SUMS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
assert sums_map.get(DELTA_ZIP.name) == actual_zip_sha, "SHA-256 mismatch vs SHA256SUMS.txt!"
assert actual_zip_sha == PINNED_ZIP_SHA256.lower(), f"SHA-256 mismatch vs pinned digest: {actual_zip_sha}"

LOCAL_ZIP = WORK / DELTA_ZIP.name
if not LOCAL_ZIP.is_file() or _sha(LOCAL_ZIP) != actual_zip_sha:
    shutil.copy2(DELTA_ZIP, LOCAL_ZIP)

PACK_DIR = WORK / "delta_pack"
if not (PACK_DIR / "runtime/qwen3_runtime.py").is_file():
    stage = Path(tempfile.mkdtemp(prefix=".ext_", dir=str(WORK))).resolve()
    with zipfile.ZipFile(LOCAL_ZIP, "r") as zf:
        assert zf.testzip() is None, "Corrupt ZIP"
        seen = set()
        for info in zf.infolist():
            assert not stat.S_ISLNK(info.external_attr >> 16), f"Symlink rejected: {info.filename}"
            n = info.filename
            assert n and "\\\\" not in n and not n.startswith("/") and ":" not in n and ".." not in n.split("/"), f"Unsafe path: {n}"
            assert n.lower() not in seen, f"Duplicate entry: {n}"
            seen.add(n.lower())
            if not info.is_dir():
                t = (stage / n).resolve(); t.relative_to(stage); t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(zf.read(n))
    if PACK_DIR.exists(): shutil.rmtree(PACK_DIR)
    stage.rename(PACK_DIR)

if str(PACK_DIR) not in sys.path: sys.path.insert(0, str(PACK_DIR))
for mk in list(sys.modules.keys()):
    if mk == "runtime" or mk.startswith("runtime."): del sys.modules[mk]
from runtime import qwen3_runtime as qrt

chk_ok = 0
for ln in (PACK_DIR / "metadata/checksums.sha256").read_text(encoding="utf-8").splitlines():
    if ln.strip():
        exp, rel = ln.split("  ", 1)
        assert _sha(PACK_DIR / rel) == exp, f"Checksum mismatch: {rel}"
        chk_ok += 1

DELTA_ROWS = [json.loads(ln) for ln in (PACK_DIR / "inputs/t6_delta_24.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
assert len(DELTA_ROWS) == 24 and len({r["input_id"] for r in DELTA_ROWS}) == 24
BY_ID = {r["input_id"]: r for r in DELTA_ROWS}
ORDERED_IDS = [r["input_id"] for r in DELTA_ROWS]
SMOKE_IDS = [r["input_id"] for r in DELTA_ROWS if r.get("is_smoke")]
assert len(SMOKE_IDS) == 2, f"Expected 2 smoke IDs, got {len(SMOKE_IDS)}"

ROSTER_FP = qrt.canonical_sha256([{"id": r["input_id"], "frames": r["frames"], "tm": r["temporal_metadata"]} for r in DELTA_ROWS])
RUN_IDENTITY = {
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "quantization": "4bit_nf4_double_quant_fp16_compute",
    "zip_sha256": actual_zip_sha,
    "runtime_sha256": qrt.sha256_file(PACK_DIR / "runtime/qwen3_runtime.py"),
    "prompt_sha256": PROMPT_SHA256,
    "transformers_version": _ver("transformers"),
    "qwen_vl_utils_version": _ver("qwen-vl-utils"),
    "roster_fingerprint": ROSTER_FP,
    "seed": SEED,
}
RUN_FP = qrt.canonical_sha256(RUN_IDENTITY)
COMPLETED = qrt.load_resume_records(RUN_DIR, RUN_FP) if RESUME else {}
ALL_DONE = len(COMPLETED) == len(ORDERED_IDS)
print(f"Loaded {len(DELTA_ROWS)} T6 delta inputs | internal_checksums={chk_ok} | Completed={len(COMPLETED)}/24 | Smoke={SMOKE_IDS}", flush=True)
print("STAGE4B_INPUTS_OK", flush=True)
'''),
        _md("md_04", "## Cell 4 — Model Loading (4-bit NF4, Single CUDA GPU)"),
        _code("c04", '''# Cell 4 — Load pinned Qwen3-VL-4B-Instruct (no silent CPU/disk offload)
if ALL_DONE:
    LOAD_META = json.loads((RUN_DIR / "run_manifest.json").read_text(encoding="utf-8")).get("load_meta", {})
    print("[SKIP] All 24 calls already completed on Drive.", flush=True)
elif "MODEL" in globals() and globals().get("_LOADED_REV") == MODEL_REVISION:
    print("[SKIP] Model already loaded.", flush=True)
else:
    MODEL, PROCESSOR, LOAD_META = qrt.load_qwen3_model_and_processor(MODEL_ID, revision=MODEL_REVISION, attn_implementation="sdpa")
    _LOADED_REV = MODEL_REVISION
    print(json.dumps(LOAD_META, indent=2), flush=True)
print("STAGE4B_MODEL_READY", flush=True)
'''),
        _md("md_05", "## Cell 5 — Processor, Token Boundary & Timestamp Preflight"),
        _code("c05", '''# Cell 5 — Verify choice token IDs, visual tokens, and real pair-midpoint timestamps
if ALL_DONE:
    print("[SKIP] Preflight skipped (all calls complete).", flush=True)
else:
    TIDS = qrt.verify_choice_boundaries(PROCESSOR, BY_ID[SMOKE_IDS[0]], PACK_DIR, include_frames=True)
    print("Choice token IDs:", TIDS, flush=True)
    for sid in SMOKE_IDS:
        rec = BY_ID[sid]
        inp = qrt.prepare_inputs_for_call(PROCESSOR, rec, PACK_DIR, include_frames=True)
        diag = qrt.inspect_processed_video(inp, rec, PROCESSOR, model=MODEL)
        got_ts = qrt.extract_prompt_timestamps(PROCESSOR, inp)
        exp_ts = qrt.expected_pair_midpoint_timestamps(rec["temporal_metadata"]["frame_pts_sec"], merge_size=diag["temporal_patch_size"])
        assert len(got_ts) == len(exp_ts) and all(abs(a - b) <= 0.15 for a, b in zip(got_ts, exp_ts)), f"Timestamp mismatch {sid}: {got_ts} vs {exp_ts}"
        print(f"  {sid}: proc={diag['processed_thw']} grid={diag['video_grid_thw']} vis_toks={diag['visual_token_count']} ts={got_ts}", flush=True)
print("STAGE4B_PREFLIGHT_OK", flush=True)
'''),
        _md("md_06", "## Cell 6 — Two Smoke Calls (Counted in 24-Call Budget)"),
        _code("c06", '''# Cell 6 — Run 2 representative smoke calls (1 overhead + 1 vehicle)
if not ALL_DONE:
    for sid in SMOKE_IDS:
        if sid in COMPLETED:
            print(f"[SKIP] Smoke {sid} already saved.", flush=True)
            continue
        out = qrt.execute_call_with_oom_recovery(
            MODEL, PROCESSOR, BY_ID[sid], PACK_DIR, TIDS,
            include_frames=True, supports_logits_to_keep=LOAD_META.get("supports_logits_to_keep", True),
        )
        if out["status"] != "OK":
            raise RuntimeError(f"Smoke call {sid} failed: {out}")
        qrt.save_record(RUN_DIR, out)
        COMPLETED[sid] = out
        print(f"[SMOKE] {sid} | pred={out['predicted_stance']} | toks={out['visual_token_count']} | fwd={out['forward_sec']:.2f}s | VRAM={out['peak_allocated_mib']:.0f}MiB", flush=True)
print("STAGE4B_SMOKE_OK", flush=True)
'''),
        _md("md_07", "## Cell 7 — Remaining Delta Calls (`RUN_REMAINING = False`)"),
        _code("c07", '''# Cell 7 — Single switch to finish remaining 22 calls (live flush=True logs)
RUN_REMAINING = False

if ALL_DONE:
    print("[SKIP] All 24 calls already completed.", flush=True)
elif not RUN_REMAINING:
    print(f"[PAUSED] RUN_REMAINING=False ({len(COMPLETED)}/24 saved). Set True to finish.", flush=True)
else:
    for iid in ORDERED_IDS:
        if iid in COMPLETED:
            continue
        out = qrt.execute_call_with_oom_recovery(
            MODEL, PROCESSOR, BY_ID[iid], PACK_DIR, TIDS,
            include_frames=True, supports_logits_to_keep=LOAD_META.get("supports_logits_to_keep", True),
        )
        if out["status"] != "OK":
            raise RuntimeError(f"Call {iid} failed: {out}")
        qrt.save_record(RUN_DIR, out)
        COMPLETED[iid] = out
        print(f"[{len(COMPLETED):02d}/24] {iid} | pred={out['predicted_stance']} | toks={out['visual_token_count']} | lat={out['forward_sec']:.2f}s | VRAM={out['peak_allocated_mib']:.0f}MiB", flush=True)
'''),
        _md("md_08", "## Cell 8 — Freeze `predictions_delta24.jsonl` & Checksums"),
        _code("c08", '''# Cell 8 — Freeze ordered predictions_delta24.jsonl with SHA-256
MANIFEST = qrt.freeze_run_artifacts(
    RUN_DIR, COMPLETED,
    {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "run_fingerprint": RUN_FP, "run_identity": RUN_IDENTITY, "load_meta": LOAD_META},
    ORDERED_IDS,
)
# Also write explicit predictions_delta24.jsonl copy
delta_out = RUN_DIR / "predictions_delta24.jsonl"
qrt.atomic_write_bytes(delta_out, (RUN_DIR / "predictions.jsonl").read_bytes())
delta_sha = qrt.sha256_file(delta_out)
print(f"OK={MANIFEST['completed_ok']}/24 | OOM={MANIFEST['oom_excluded']} | predictions_delta24.jsonl SHA-256={delta_sha}", flush=True)
if MANIFEST["complete"] and MANIFEST["completed_ok"] == 24:
    print("STAGE4B_DELTA_INFERENCE_COMPLETE", flush=True)
else:
    print("[PARTIAL] Run incomplete; completion marker NOT emitted.", flush=True)
'''),
        _md("md_09", "## Cell 9 — Final Summary"),
        _code("c09", '''# Cell 9 — Distribution summary & next local command
from collections import Counter
ok_rows = [r for r in COMPLETED.values() if r.get("status") == "OK"]
cnt = Counter(r["predicted_stance"] for r in ok_rows)
peak = max((r.get("peak_allocated_mib", 0.0) for r in ok_rows), default=0.0)
print(f"Completed: {len(ok_rows)}/24 | Distribution: {dict(cnt)} | Peak VRAM: {peak:.1f} MiB", flush=True)
print("Output file:", RUN_DIR / "predictions_delta24.jsonl", flush=True)
print("Download predictions_delta24.jsonl and place it in:", flush=True)
print("  outputs/stage4a_supervision/run_001/evaluation/imported_predictions/predictions_delta24.jsonl", flush=True)
'''),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    sums_p = DEFAULT_S4B_RUN / "release/SHA256SUMS.txt"
    if not sums_p.is_file():
        raise FileNotFoundError(f"Run scripts/run_stage4b.py first (missing {sums_p})")
    sm = dict((ln.split()[1].lstrip("*"), ln.split()[0].lower()) for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    nb = build_notebook_dict(sm["EVI_VLA_T6_DELTA_DEV_v1.zip"])
    raw = (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_bytes(raw)
    print(f"Wrote {OUT_NB} ({len(raw)} bytes, SHA-256={hashlib.sha256(raw).hexdigest()})")


if __name__ == "__main__":
    main()
