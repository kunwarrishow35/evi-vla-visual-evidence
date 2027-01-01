"""Generate compact, self-contained Colab Notebook 04 for Qwen3-VL-4B (T1–T7).

Imports the verified standalone ``runtime/qwen3_runtime.py`` directly from
``EVI_VLA_TEMPORAL_DEV_v2.zip`` — zero giant embedded source dumps inside cells.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_NB = REPO_ROOT / "notebooks" / "04_evi_vla_qwen3_spatiotemporal.ipynb"
DEFAULT_V2_RUN = REPO_ROOT / "outputs/stage3e_spatiotemporal_v2/run_002"


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _md(cid: str, txt: str) -> dict[str, Any]:
    return {"cell_type": "markdown", "id": cid, "metadata": {}, "source": txt.splitlines(keepends=True)}


def _code(cid: str, code: str) -> dict[str, Any]:
    return {"cell_type": "code", "execution_count": None, "id": cid, "metadata": {}, "outputs": [], "source": code.splitlines(keepends=True)}


def build_notebook_dict(inf_zip_sha256: str, priv_zip_sha256: str) -> dict[str, Any]:
    cells = [
        _md(
            "hdr_00",
            "# EVI-VLA — Qwen3-VL-4B Spatiotemporal Zero-Shot Comparison (`TEMPORAL_DEV_v2`)\n\n"
            "Official common backbone **`Qwen/Qwen3-VL-4B-Instruct`** (4-bit NF4, FP16 compute, SDPA, single Tesla T4) "
            "across **T1–T7** (`24 × 7 = 168` primary visual calls + `1` shared text-only control).\n\n"
            "- Imports standalone `runtime/qwen3_runtime.py` straight from the verified public archive (no GitHub clone).\n"
            "- Default switches: `RUN_REMAINING = False` (Cell 8), `RUN_PRIVATE_ANALYSIS = False` (Cell 11).\n"
            "- Live kernel logging (`flush=True`), atomic per-call saving, full disconnect resume (`RUN_ID = \"run_001\"`).",
        ),
        _md("md_01", "## Cell 1 — Runtime Configuration"),
        _code("c01", '''# Cell 1 — Runtime configuration & hardware diagnostics
from pathlib import Path
import os, platform, random, shutil, sys

DRIVE_ROOT = Path("/content/drive/MyDrive/EVI-VLA")
PUBLIC_DIR = DRIVE_ROOT / "01_Datasets" / "TEMPORAL_DEV_v2"
INFERENCE_ZIP = PUBLIC_DIR / "EVI_VLA_TEMPORAL_DEV_v2.zip"
SUMS_FILE = PUBLIC_DIR / "SHA256SUMS.txt"
PRIVATE_ZIP = DRIVE_ROOT / "02_Private_Evaluation" / "TEMPORAL_DEV_v2" / "EVI_VLA_TEMPORAL_PRIVATE_v2.zip"
RESULTS_ROOT = DRIVE_ROOT / "05_Experiments" / "03_Qwen3_VL_4B_Spatiotemporal_DEV_v2"
WORK = Path("/content/evi_vla/qwen3_spatiotemporal_dev_v2")

RUN_ID = "run_001"
RESUME = True
RUN_DIR = RESULTS_ROOT / RUN_ID
MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
SEED = 42
TRANSFORMERS_PIN = "4.57.1"
QWEN_VL_UTILS_PIN = "0.0.14"

PINNED_INF_SHA256 = "''' + inf_zip_sha256 + '''"
PINNED_PRIV_SHA256 = "''' + priv_zip_sha256 + '''"

random.seed(SEED)
os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

du = shutil.disk_usage("/") if os.name != "nt" else shutil.disk_usage(os.getcwd())
print("Python:", sys.version.split()[0], "| OS:", platform.platform(), f"| Disk free: {du.free/(1024**3):.1f} GiB", flush=True)
import torch
print("torch:", torch.__version__, "| CUDA:", torch.version.cuda, "| available:", torch.cuda.is_available(), flush=True)
if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU unavailable. Select Runtime > Change runtime type > GPU and rerun from Cell 1.")
props = torch.cuda.get_device_properties(0)
free_b, tot_b = torch.cuda.mem_get_info(0)
print(f"GPU: {props.name} | VRAM free={free_b/(1024**3):.2f} / total={tot_b/(1024**3):.2f} GiB", flush=True)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
'''),
        _md("md_02", "## Cell 2 — Dependencies & Google Drive Mount"),
        _code("c02", '''# Cell 2 — Minimal pinned dependencies (preserving Colab torch/CUDA) & Drive mount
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
        raise RuntimeError("transformers was already imported before upgrade. Select Runtime > Restart session and rerun from Cell 1.")

for p in ("torchvision", "transformers", "qwen-vl-utils", "bitsandbytes", "accelerate", "safetensors", "huggingface_hub"):
    print(f"  {p}: {_ver(p)}", flush=True)
if _ver("torchvision") == "NOT_INSTALLED":
    raise RuntimeError("torchvision is required by Qwen3VLVideoProcessor. Do not run without matching torch/torchvision.")

if "google.colab" in sys.modules:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")
'''),
        _md("md_03", "## Cell 3 — Public Archive Verification & Safe Extraction"),
        _code("c03", '''# Cell 3 — Verify public ZIP SHA-256 BEFORE importing standalone runtime
import hashlib, json, shutil, stat, tempfile, zipfile

assert INFERENCE_ZIP.is_file(), f"Missing public archive: {INFERENCE_ZIP}"
assert SUMS_FILE.is_file(), f"Missing SHA256SUMS.txt: {SUMS_FILE}"
WORK.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

def _sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""): h.update(ch)
    return h.hexdigest()

actual_zip_sha = _sha(INFERENCE_ZIP)
sums_map = dict((ln.split()[1].lstrip("*"), ln.split()[0].lower()) for ln in SUMS_FILE.read_text(encoding="utf-8").splitlines() if ln.strip())
assert sums_map.get(INFERENCE_ZIP.name) == actual_zip_sha, "SHA-256 mismatch vs SHA256SUMS.txt!"
assert actual_zip_sha == PINNED_INF_SHA256.lower(), f"SHA-256 mismatch vs pinned digest: {actual_zip_sha}"

LOCAL_ZIP = WORK / INFERENCE_ZIP.name
if not LOCAL_ZIP.is_file() or _sha(LOCAL_ZIP) != actual_zip_sha:
    shutil.copy2(INFERENCE_ZIP, LOCAL_ZIP)

PACK_DIR = WORK / "temporal_dev_v2"
if not (PACK_DIR / "runtime/qwen3_runtime.py").is_file():
    stage = Path(tempfile.mkdtemp(prefix=".ext_", dir=str(WORK))).resolve()
    with zipfile.ZipFile(LOCAL_ZIP, "r") as zf:
        assert zf.testzip() is None, "Corrupt ZIP entry"
        seen = set()
        for info in zf.infolist():
            assert not stat.S_ISLNK(info.external_attr >> 16), f"Symlink rejected: {info.filename}"
            n = info.filename
            assert n and "\\\\" not in n and not n.startswith("/") and ":" not in n and ".." not in n.split("/"), f"Unsafe path: {n}"
            assert n.lower() not in seen, f"Duplicate/colliding entry: {n}"
            seen.add(n.lower())
            if not info.is_dir():
                t = (stage / n).resolve(); t.relative_to(stage); t.parent.mkdir(parents=True, exist_ok=True)
                t.write_bytes(zf.read(n))
    if PACK_DIR.exists(): shutil.rmtree(PACK_DIR)
    stage.rename(PACK_DIR)

if str(PACK_DIR) not in sys.path:
    sys.path.insert(0, str(PACK_DIR))
for mk in list(sys.modules.keys()):
    if mk == "runtime" or mk.startswith("runtime."): del sys.modules[mk]

from runtime import qwen3_runtime as qrt
# Re-verify internal checksums via standalone runtime
chk_ok = 0
for ln in (PACK_DIR / "metadata/checksums.sha256").read_text(encoding="utf-8").splitlines():
    if ln.strip():
        exp, rel = ln.split("  ", 1)
        assert _sha(PACK_DIR / rel) == exp, f"Internal checksum mismatch: {rel}"
        chk_ok += 1

PACK = qrt.load_public_pack(PACK_DIR)
print(f"Verified public pack: {PACK['counts_by_config']} | total_visual={PACK['total_visual_calls']} | internal_checksums={chk_ok}", flush=True)
print("SPATIOTEMPORAL_INPUTS_OK", flush=True)
'''),
        _md("md_04", "## Cell 4 — Experiment Plan, Revision Pin & Resume State"),
        _code("c04", '''# Cell 4 — Resolve immutable Hub commit, compute fingerprint, and load resume state
from huggingface_hub import HfApi

_manifest_p = RUN_DIR / "run_manifest.json"
_saved_manifest = json.loads(_manifest_p.read_text(encoding="utf-8")) if (RESUME and _manifest_p.is_file()) else {}
_saved_rev = _saved_manifest.get("model_revision")
SAVED_EXCLUDED_CONFIGS = list(_saved_manifest.get("excluded_configs") or [])
MODEL_REVISION = _saved_rev or HfApi().model_info(MODEL_ID).sha

RUNTIME_SHA = qrt.sha256_file(PACK_DIR / "runtime/qwen3_runtime.py")
PROMPT_DOC = json.loads((PACK_DIR / "inputs/prompts.json").read_text(encoding="utf-8"))
ROSTER_FP = qrt.canonical_sha256([
    {"id": r["input_id"], "cfg": r["config_id"], "frames": r["frames"], "tm": r["temporal_metadata"]}
    for r in PACK["visual_calls"]
])
RUN_IDENTITY = {
    "model_id": MODEL_ID,
    "model_revision": MODEL_REVISION,
    "quantization": "4bit_nf4_double_quant_fp16_compute",
    "inference_zip_sha256": actual_zip_sha,
    "runtime_sha256": RUNTIME_SHA,
    "prompt_sha256": PROMPT_DOC["primary_prompt"]["sha256"],
    "transformers_version": _ver("transformers"),
    "qwen_vl_utils_version": _ver("qwen-vl-utils"),
    "roster_fingerprint": ROSTER_FP,
    "seed": SEED,
}
RUN_FP = qrt.canonical_sha256(RUN_IDENTITY)
COMPLETED = qrt.load_resume_records(RUN_DIR, RUN_FP) if RESUME else {}
ALL_VISUAL_IDS = [r["input_id"] for r in PACK["visual_calls"]]
TEXT_CTRL = PACK["text_only_control"]
ORDERED_ALL_IDS = [TEXT_CTRL["input_id"]] + ALL_VISUAL_IDS
BY_ID = {r["input_id"]: r for r in PACK["visual_calls"]}
BY_ID[TEXT_CTRL["input_id"]] = TEXT_CTRL

SMOKE_IDS = [r["input_id"] for r in PACK["visual_calls"] if r.get("is_smoke")]
PENDING_IDS = [i for i in ORDERED_ALL_IDS if i not in COMPLETED]
ALL_DONE = len(PENDING_IDS) == 0
print(f"Model: {MODEL_ID} @ {MODEL_REVISION}", flush=True)
print(f"Completed: {len(COMPLETED)}/{len(ORDERED_ALL_IDS)} | Pending: {len(PENDING_IDS)} | Smoke IDs ({len(SMOKE_IDS)}): {SMOKE_IDS}", flush=True)
print(f"Fingerprint: {RUN_FP[:16]}...", flush=True)
'''),
        _md("md_05", "## Cell 5 — Qwen3-VL-4B Model Loading (4-bit NF4)"),
        _code("c05", '''# Cell 5 — Load 4-bit NF4 Qwen3-VL-4B strictly on single CUDA GPU (skip if complete)
if ALL_DONE:
    LOAD_META = json.loads(_manifest_p.read_text(encoding="utf-8")).get("load_meta", {})
    print("[SKIP] All planned calls already complete on Drive.", flush=True)
elif "MODEL" in globals() and globals().get("_LOADED_REV") == MODEL_REVISION:
    print("[SKIP] Model already loaded in memory.", flush=True)
else:
    MODEL, PROCESSOR, LOAD_META = qrt.load_qwen3_model_and_processor(MODEL_ID, revision=MODEL_REVISION, attn_implementation="sdpa")
    _LOADED_REV = MODEL_REVISION
    print("Model load metadata:", json.dumps(LOAD_META, indent=2), flush=True)
print("QWEN3_MODEL_READY_OK", flush=True)
'''),
        _md("md_06", "## Cell 6 — Real Processor & Token-Boundary Preflight"),
        _code("c06", '''# Cell 6 — Verify single-token choice boundaries, video grids, and HIGH > LOW distinction
if ALL_DONE:
    print("[SKIP] Preflight skipped (all calls complete).", flush=True)
else:
    TIDS_VIS = qrt.verify_choice_boundaries(PROCESSOR, PACK["by_config"]["T1"][0], PACK_DIR, include_frames=True)
    TIDS_TXT = qrt.verify_choice_boundaries(PROCESSOR, TEXT_CTRL, PACK_DIR, include_frames=False)
    print("Choice token IDs (visual):", TIDS_VIS, "| (text-only):", TIDS_TXT, flush=True)

    PREFLIGHT_DIAG = {}
    for cid in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
        rec = PACK["by_config"][cid][0]
        inp = qrt.prepare_inputs_for_call(PROCESSOR, rec, PACK_DIR, include_frames=True)
        diag = qrt.inspect_processed_video(inp, rec, PROCESSOR, model=MODEL)
        PREFLIGHT_DIAG[cid] = diag
        if rec["temporal_metadata"].get("frame_pts_sec") and hasattr(PROCESSOR.tokenizer, "decode"):
            got_ts = qrt.extract_prompt_timestamps(PROCESSOR, inp)
            exp_ts = qrt.expected_pair_midpoint_timestamps(rec["temporal_metadata"]["frame_pts_sec"], merge_size=diag["temporal_patch_size"])
            assert len(got_ts) == len(exp_ts), f"{cid} timestamp count mismatch: {got_ts} vs {exp_ts}"
            assert all(abs(a - b) <= 0.15 for a, b in zip(got_ts, exp_ts)), f"{cid} timestamps ignored/wrong: got={got_ts} exp={exp_ts}"
            if cid in ("T1", "T7"):
                print(f"    {cid} prompt_timestamps={got_ts} (expected={exp_ts})", flush=True)
        print(f"  {cid}: orig={diag['orig_thw']} proc={diag['processed_thw']} grid={diag['video_grid_thw']} vis_toks={diag['visual_token_count']} prompt_toks={diag['prompt_token_count']}", flush=True)

    # Verify HIGH inputs remain meaningfully higher-resolution than LOW!
    assert PREFLIGHT_DIAG["T5"]["processed_pixels_per_frame"] > PREFLIGHT_DIAG["T1"]["processed_pixels_per_frame"], "T5 silently shrunk to T1 resolution!"
    assert PREFLIGHT_DIAG["T6"]["processed_pixels_per_frame"] > PREFLIGHT_DIAG["T3"]["processed_pixels_per_frame"], "T6 silently shrunk to T3 resolution!"
    print("Verified LOW vs HIGH distinction preserved after Qwen3 processor resizing.", flush=True)
print("QWEN3_PROCESSOR_PREFLIGHT_OK", flush=True)
'''),
        _md("md_07", "## Cell 7 — GPU Smoke Tests (T1, T2, T5, T6, T7)"),
        _code("c07", '''# Cell 7 — Execute 5 representative smoke calls (+ text-only control); handle T6 OOM gracefully
EXCLUDED_CONFIGS = list(SAVED_EXCLUDED_CONFIGS)
if not ALL_DONE:
    smoke_plan = [TEXT_CTRL["input_id"]] + SMOKE_IDS
    for iid in smoke_plan:
        if iid in COMPLETED:
            continue
        rec = BY_ID[iid]
        is_vis = (iid != TEXT_CTRL["input_id"])
        out = qrt.execute_call_with_oom_recovery(
            MODEL, PROCESSOR, rec, PACK_DIR,
            TIDS_VIS if is_vis else TIDS_TXT,
            include_frames=is_vis,
            supports_logits_to_keep=LOAD_META.get("supports_logits_to_keep", True),
        )
        if out["status"] == "OOM_EXCLUDED":
            print(f"[OOM] {rec['config_id']} {iid} exceeded VRAM. Recording exclusion without resizing.", flush=True)
            if rec["config_id"] == "T6":
                if "T6" not in EXCLUDED_CONFIGS:
                    EXCLUDED_CONFIGS.append("T6")
                qrt.save_record(RUN_DIR, out)
                COMPLETED[iid] = out
                qrt.freeze_run_artifacts(
                    RUN_DIR, COMPLETED,
                    {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "run_fingerprint": RUN_FP, "run_identity": RUN_IDENTITY, "load_meta": LOAD_META},
                    ORDERED_ALL_IDS, excluded_configs=EXCLUDED_CONFIGS,
                )
                continue
            raise RuntimeError(f"Mandatory smoke config {rec['config_id']} OOM: {out['error']}")
        qrt.save_record(RUN_DIR, out)
        COMPLETED[iid] = out
        print(f"[SMOKE] {rec['config_id']:9s} | id={iid} | pred={out['predicted_stance']} | toks={out['visual_token_count']} | fwd={out['forward_sec']:.2f}s | VRAM={out['peak_allocated_mib']:.0f}MiB", flush=True)
print("Excluded configs after smoke:", EXCLUDED_CONFIGS, flush=True)
print("QWEN3_SMOKE_OK", flush=True)
'''),
        _md("md_08", "## Cell 8 — Remaining Inference (`RUN_REMAINING = False`)"),
        _code("c08", '''# Cell 8 — Single switch to launch remaining calls (live flush=True logs, no subprocess)
RUN_REMAINING = False

if ALL_DONE:
    print("[SKIP] All calls already completed.", flush=True)
elif not RUN_REMAINING:
    print(f"[PAUSED] RUN_REMAINING=False ({len(COMPLETED)}/{len(ORDERED_ALL_IDS)} saved). Set RUN_REMAINING=True after reviewing smoke outputs.", flush=True)
else:
    for idx, iid in enumerate(ORDERED_ALL_IDS, 1):
        if iid in COMPLETED:
            continue
        rec = BY_ID[iid]
        if rec["config_id"] in EXCLUDED_CONFIGS:
            out = {"input_id": iid, "case_opaque_id": rec["case_opaque_id"], "config_id": rec["config_id"], "status": "OOM_EXCLUDED", "error": "excluded_after_smoke_oom"}
            qrt.save_record(RUN_DIR, out); COMPLETED[iid] = out
            continue
        is_vis = (iid != TEXT_CTRL["input_id"])
        out = qrt.execute_call_with_oom_recovery(
            MODEL, PROCESSOR, rec, PACK_DIR,
            TIDS_VIS if is_vis else TIDS_TXT,
            include_frames=is_vis,
            supports_logits_to_keep=LOAD_META.get("supports_logits_to_keep", True),
        )
        qrt.save_record(RUN_DIR, out)
        COMPLETED[iid] = out
        if out["status"] == "OOM_EXCLUDED":
            print(f"[{len(COMPLETED):03d}/{len(ORDERED_ALL_IDS)}] {rec['config_id']} | OOM_EXCLUDED | {iid}", flush=True)
        else:
            print(f"[{len(COMPLETED):03d}/{len(ORDERED_ALL_IDS)}] {rec['config_id']:2s} | case={rec['case_opaque_id']} | pred={out['predicted_stance']} | toks={out['visual_token_count']} | lat={out['forward_sec']:.2f}s | VRAM={out['peak_allocated_mib']:.0f}MiB", flush=True)
'''),
        _md("md_09", "## Cell 9 — Freeze Predictions & Checksums"),
        _code("c09", '''# Cell 9 — Reconstruct ordered predictions.jsonl & checksum manifest
MANIFEST = qrt.freeze_run_artifacts(
    RUN_DIR,
    COMPLETED,
    {"model_id": MODEL_ID, "model_revision": MODEL_REVISION, "run_fingerprint": RUN_FP, "run_identity": RUN_IDENTITY, "load_meta": LOAD_META},
    ORDERED_ALL_IDS,
    excluded_configs=EXCLUDED_CONFIGS,
)
print(f"OK={MANIFEST['completed_ok']} | OOM_EXCLUDED={MANIFEST['oom_excluded']} | total_planned={MANIFEST['total_planned']} | sha256={MANIFEST['predictions_sha256'][:16]}...", flush=True)
if MANIFEST["complete"]:
    print("QWEN3_INFERENCE_COMPLETE", flush=True)
else:
    print("[PARTIAL] Run not yet complete; completion marker NOT emitted.", flush=True)
'''),
        _md("md_10", "## Cell 10 — Diagnostic Comparison Across T1–T7"),
        _code("c10", '''# Cell 10 — Compact diagnostic comparison table (NO supervised accuracy/F1 without labels)
from collections import Counter
import statistics

print(f"{'CFG':4s} {'N':>3s} {'SUP':>4s} {'CON':>4s} {'NV':>4s} {'TOK':>6s} {'FWD_S':>7s} {'VRAM':>8s} {'ENT':>6s}", flush=True)
for cid in ("T1", "T2", "T3", "T4", "T5", "T6", "T7"):
    rows = [COMPLETED[r["input_id"]] for r in PACK["by_config"][cid] if r["input_id"] in COMPLETED and COMPLETED[r["input_id"]].get("status") == "OK"]
    if not rows:
        print(f"{cid:4s}   0  (no OK predictions)", flush=True); continue
    cnt = Counter(r["predicted_stance"] for r in rows)
    tok = round(statistics.fmean(r["visual_token_count"] for r in rows))
    fwd = statistics.fmean(r["forward_sec"] for r in rows)
    vram = max(r["peak_allocated_mib"] for r in rows)
    ent = statistics.fmean(r["entropy"] for r in rows)
    print(f"{cid:4s} {len(rows):3d} {cnt['supports']:4d} {cnt['contradicts']:4d} {cnt['not_visible']:4d} {tok:6d} {fwd:7.2f} {vram:8.0f} {ent:6.3f}", flush=True)

tc_res = COMPLETED.get(TEXT_CTRL["input_id"])
if tc_res and tc_res.get("status") == "OK":
    print("Text-only control:", tc_res["predicted_stance"], tc_res["normalized_choice_scores"], flush=True)
'''),
        _md("md_11", "## Cell 11 — Optional Private Subgroup Reporting (`RUN_PRIVATE_ANALYSIS = False`)"),
        _code("c11", '''# Cell 11 — Separately gated private subgroup analysis after prediction freeze
RUN_PRIVATE_ANALYSIS = False
if not RUN_PRIVATE_ANALYSIS:
    print("[PAUSED] RUN_PRIVATE_ANALYSIS=False. Set True after prediction freeze to inspect view/exposure/boundary subgroups.", flush=True)
elif not PRIVATE_ZIP.is_file():
    print("[PENDING] Private archive not found:", PRIVATE_ZIP, flush=True)
else:
    p_ext = WORK / "_private_eval"
    qrt.verify_and_extract_zip(PRIVATE_ZIP, p_ext, expected_sha256=PINNED_PRIV_SHA256, sums_path=SUMS_FILE)
    import csv
    lin = list(csv.DictReader((p_ext / "private/lineage_t1_t7.csv").open(encoding="utf-8", newline="")))
    for grp_field in ("view_type", "exposure_subset", "boundary_limited"):
        print(f"\\nSubgroup breakdown by {grp_field}:", flush=True)
        vals = sorted({r[grp_field] for r in lin})
        for v in vals:
            iids = [r["input_id"] for r in lin if r[grp_field] == v and r["input_id"] in COMPLETED and COMPLETED[r["input_id"]].get("status") == "OK"]
            cnt = Counter(COMPLETED[i]["predicted_stance"] for i in iids)
            print(f"  {v:24s} n={len(iids):3d} -> {dict(cnt)}", flush=True)
'''),
        _md("md_12", "## Cell 12 — Final Summary"),
        _code("c12", '''# Cell 12 — Final summary & honest completion marker
ok_rows = [r for r in COMPLETED.values() if r.get("status") == "OK"]
tot_fwd = sum(r.get("forward_sec", 0.0) for r in ok_rows)
peak_vram = max((r.get("peak_allocated_mib", 0.0) for r in ok_rows), default=0.0)
print("Model:", MODEL_ID, "@", MODEL_REVISION, flush=True)
print("Quantization: 4-bit NF4 double-quant, FP16 compute", flush=True)
print(f"Completed OK: {MANIFEST['completed_ok']} | OOM_EXCLUDED: {MANIFEST['oom_excluded']} | Total forward: {tot_fwd:.2f}s | Peak VRAM: {peak_vram:.1f} MiB", flush=True)
print("Results dir:", RUN_DIR, flush=True)
print("Predictions SHA-256:", MANIFEST["predictions_sha256"], flush=True)
print("Note: No supervised stance accuracy/F1/calibration reported (verified labels pending).", flush=True)
if MANIFEST["complete"]:
    print("QWEN3_SPATIOTEMPORAL_EXPERIMENT_COMPLETE", flush=True)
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
    sums_p = DEFAULT_V2_RUN / "release/SHA256SUMS.txt"
    if not sums_p.is_file():
        raise FileNotFoundError(f"Run scripts/prepare_qwen3_spatiotemporal.py first (missing {sums_p})")
    sm = dict((ln.split()[1].lstrip("*"), ln.split()[0].lower()) for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip())
    nb = build_notebook_dict(sm["EVI_VLA_TEMPORAL_DEV_v2.zip"], sm["EVI_VLA_TEMPORAL_PRIVATE_v2.zip"])
    raw_bytes = (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_bytes(raw_bytes)
    print(f"Wrote {OUT_NB} ({len(raw_bytes)} bytes, SHA-256={_sha256_bytes(raw_bytes)})")


if __name__ == "__main__":
    main()
