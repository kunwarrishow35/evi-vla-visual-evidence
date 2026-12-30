"""Reproducible generator for notebooks/02_evi_vla_zero_shot.ipynb.

Embeds the exact project-owned source files from ``src/evi_vla/zero_shot/``
programmatically (single source of truth) with zero laptop path dependencies,
zero private answers, zero raw dataset rows, and zero saved outputs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = REPO_ROOT / "src" / "evi_vla" / "zero_shot"
OUT_NOTEBOOK = REPO_ROOT / "notebooks" / "02_evi_vla_zero_shot.ipynb"

INFERENCE_MODULES = ("__init__.py", "archive.py", "plan.py", "persistence.py", "qwen_runner.py")
SCORING_MODULE = "scoring.py"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md_cell(cell_id: str, text: str) -> dict[str, Any]:
    lines = text.splitlines(keepends=True)
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": lines,
    }


def _code_cell(cell_id: str, code: str) -> dict[str, Any]:
    lines = code.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def build_notebook_dict(pkg_dir: Path = PKG_DIR) -> dict[str, Any]:
    inf_sources: dict[str, str] = {}
    for name in INFERENCE_MODULES:
        inf_sources[name] = (pkg_dir / name).read_text(encoding="utf-8")
    scoring_source = (pkg_dir / SCORING_MODULE).read_text(encoding="utf-8")

    inf_sources_json = json.dumps(inf_sources, indent=2, sort_keys=True)
    scoring_source_repr = json.dumps(scoring_source)

    code_hash_parts = [f"{n}:{_sha256_bytes(inf_sources[n].encode('utf-8'))}" for n in INFERENCE_MODULES]
    expected_zs_hash = _sha256_bytes("\n".join(code_hash_parts).encode("utf-8"))

    # Keep scoring module completely unmaterialized until Cell 9 runs with RUN_SCORING = True
    cells: list[dict[str, Any]] = [
        _md_cell(
            "hdr_00",
            "# EVI-VLA Visual Evidence — Stage 3A Zero-Shot Qwen2.5-VL-3B (`DEV_v1`)\n\n"
            "Self-contained Google Colab notebook for the first frozen single-camera zero-shot experiment "
            "(`Qwen/Qwen2.5-VL-3B-Instruct`, 49 logical predictions: `A=12`, `B=12`, `C=1`, `D=12`, `E=12`).\n\n"
            "**Execution rules:**\n"
            "- Use a fresh **GPU runtime** (`Runtime > Change runtime type > GPU`).\n"
            "- **Do NOT** run Notebook 01 first, clone GitHub, or upload extra `.py` files.\n"
            "- Default switches keep `RUN_REMAINING = False` (Cell 7) and `RUN_SCORING = False` (Cell 9) so a fresh *Run all* stops safely after the 4-call smoke check.\n"
            "- On reconnect after a runtime reset, keep `RUN_ID = \"run_001\"` and rerun from Cell 1 — validated records saved to Google Drive are skipped automatically.\n"
            "- Nominal video playback cadence is explicitly fixed at `2 fps` for all 8-frame sequences (this normalizes playback time; it does not represent true phase durations or enable physical speed estimates).\n"
            "- Conditional choice probabilities are FP32 softmax over allowed candidate letters only — **not** calibrated confidence.",
        ),
        _md_cell(
            "md_01",
            "## 1. Settings, Safe Defaults, Hardware & Dependency Checks\n\n"
            "Configure pinned Drive paths, verify CUDA GPU availability, and ensure the pinned `transformers==4.57.1` package is installed without altering Colab's compatible `torch`/`torchvision`/CUDA stack.",
        ),
        _code_cell(
            "code_01",
            '''# Cell 1 — Configuration, hardware check, and minimal idempotent dependencies
from pathlib import Path
import importlib.metadata
import os
import platform
import random
import shutil
import subprocess
import sys

# --- Authoritative pinned paths (hyphenated EVI-VLA folder) ---
DRIVE_ROOT = Path("/content/drive/MyDrive/EVI-VLA")
INPUT_DIR = DRIVE_ROOT / "01_Datasets" / "DEV_v1"
INFERENCE_ZIP = INPUT_DIR / "EVI_VLA_DEV_Inference_v1.zip"
SUMS = INPUT_DIR / "SHA256SUMS.txt"
SCORING_ZIP = DRIVE_ROOT / "02_Private_Evaluation" / "DEV_v1" / "EVI_VLA_DEV_Scoring_Private_v1.zip"
NOTEBOOK_DIR = DRIVE_ROOT / "03_Notebooks"
RESULT_ROOT = DRIVE_ROOT / "05_Experiments" / "01_Qwen25_VL_3B_ZeroShot_DEV_v1"
WORK = Path("/content/evi_vla/zero_shot_dev_v1")

# --- Experiment configuration ---
RUN_ID = "run_001"
RESUME = True
RUN_DIR = RESULT_ROOT / RUN_ID
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SEED = 42
NOMINAL_FPS = 2.0
DTYPE_NAME = "float16"
ATTN_IMPLEMENTATION = "sdpa"
TRANSFORMERS_PIN = "4.57.1"

# --- Mandatory release archive SHA-256 pins ---
PINNED_INFERENCE_ZIP_SHA256 = "14e5045e35fa9778ea97ff2700c5c75f2da3a7ad6e796470ecda9fcb14471af7"
PINNED_SCORING_ZIP_SHA256 = "02db68d14c5f8a54846b66955b78d685ab189590fcf338ab4c6e4e4aa4a6c385"

# Deterministic seeds
random.seed(SEED)

# Keep Hugging Face cache on temporary local Colab runtime (never upload weights to Drive)
os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Hardware & disk summary
du = shutil.disk_usage("/" if os.name != "nt" else os.getcwd())
print("Python:", sys.version.split()[0], "| OS:", platform.platform())
print(f"Local disk free: {du.free / (1024**3):.2f} GiB / {du.total / (1024**3):.2f} GiB")

def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"

# Check torch/CUDA BEFORE touching any packages
try:
    import torch
except ImportError as exc:
    raise RuntimeError(
        "PyTorch is not installed in this runtime. Select a standard Colab GPU runtime "
        "(Runtime > Change runtime type > GPU) and rerun from Cell 1."
    ) from exc
print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda, "| torchvision:", _pkg_ver("torchvision"))
if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA GPU is NOT available. In Colab, select Runtime > Change runtime type > GPU, "
        "save, and rerun from Cell 1 before downloading any model weights."
    )
props = torch.cuda.get_device_properties(0)
free_b, total_b = torch.cuda.mem_get_info(0)
print(
    f"GPU: {props.name} | cc={props.major}.{props.minor} | "
    f"VRAM free={free_b / (1024**3):.2f} GiB / total={total_b / (1024**3):.2f} GiB"
)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

# Idempotent minimal install (preserve Colab torch/torchvision/CUDA; no nightly, no flash-attn)
tf_before = _pkg_ver("transformers")
if tf_before != TRANSFORMERS_PIN:
    if "transformers" in sys.modules:
        print(
            f"[RESTART_REQUIRED] transformers {tf_before} is already imported in this Python process. "
            f"Run Runtime > Restart session after this install completes, then rerun from Cell 1."
        )
    print(f"Installing transformers=={TRANSFORMERS_PIN} (preserving torch/torchvision/CUDA)...")
    cmd = [
        sys.executable, "-m", "pip", "install", "--quiet",
        f"transformers=={TRANSFORMERS_PIN}",
        "safetensors",
        "huggingface_hub",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout)
        print(res.stderr)
        raise RuntimeError(
            f"Failed installing transformers=={TRANSFORMERS_PIN}. Check conflict details above."
        )
    tf_after = _pkg_ver("transformers")
    print(f"Installed transformers=={tf_after} (was {tf_before}).")
    if "transformers" in sys.modules:
        raise RuntimeError(
            "Restart session now (Runtime > Restart session) and rerun from Cell 1 so the pinned "
            f"transformers=={TRANSFORMERS_PIN} loads cleanly."
        )
else:
    print(f"transformers=={TRANSFORMERS_PIN} already installed (skipping pip install).")

for pkg in ("numpy", "PIL", "transformers", "safetensors", "huggingface_hub", "accelerate"):
    dist = "pillow" if pkg == "PIL" else pkg
    print(f"  {dist}: {_pkg_ver(dist)}")

print("CELL_1_SETUP_OK")
''',
        ),
        _md_cell(
            "md_02",
            "## 2. Drive Mount, Release Verification & Safe Local Extraction\n\n"
            "Mount Google Drive, materialize the embedded inference-only runtime package into local `/content` storage, verify `EVI_VLA_DEV_Inference_v1.zip` against `SHA256SUMS.txt` and the pinned SHA-256, and safely extract all 284 entries (283 internal checksums). **Private scoring archive is not accessed or checked here.**",
        ),
        _code_cell(
            "code_02",
            f'''# Cell 2 — Mount Drive, write embedded inference helpers, verify & extract inference ZIP
import hashlib
import json
import sys
import time

CELL2_T0 = time.perf_counter()

# Mount Google Drive only in Colab environment
if "google.colab" in sys.modules:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")

assert INFERENCE_ZIP.is_file(), f"Missing inference ZIP: {{INFERENCE_ZIP}}"
assert SUMS.is_file(), f"Missing SHA256SUMS.txt: {{SUMS}}"

WORK.mkdir(parents=True, exist_ok=True)
RESULT_ROOT.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

# Materialize single-source-of-truth inference modules into isolated runtime package
EMBEDDED_INFERENCE_MODULES = {inf_sources_json}
RUNTIME_PKG_PARENT = WORK / "_evi_vla_runtime"
RUNTIME_PKG_DIR = RUNTIME_PKG_PARENT / "zero_shot"
RUNTIME_PKG_DIR.mkdir(parents=True, exist_ok=True)
for mod_name, mod_src in EMBEDDED_INFERENCE_MODULES.items():
    mp = RUNTIME_PKG_DIR / mod_name
    mp.write_bytes(mod_src.encode("utf-8"))

if str(RUNTIME_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_PKG_PARENT))

# Clear any stale cached imports of runtime-only zero_shot package
for mkey in list(sys.modules.keys()):
    if mkey == "zero_shot" or mkey.startswith("zero_shot."):
        del sys.modules[mkey]

from zero_shot.archive import (
    ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    EXPECTED_INFERENCE_ENTRIES,
    EXPECTED_INTERNAL_CHECKSUMS,
    INFERENCE_ZIP_NAME,
    extract_verified_zip,
    safe_copy_archive_to_local,
    sha256_file,
    verify_archive_hash,
)

# Verify archive on Drive against BOTH exact SUMS entry and pinned SHA-256
hash_info = verify_archive_hash(
    INFERENCE_ZIP,
    sums_path=SUMS,
    expected_sums_name=INFERENCE_ZIP_NAME,
    pinned_sha256=PINNED_INFERENCE_ZIP_SHA256,
)
print("Inference archive verified:", hash_info["zip_name"], "| SHA-256:", hash_info["actual_sha256"])

# Copy to local runtime storage & verify before extraction/import
LOCAL_ZIP = WORK / INFERENCE_ZIP_NAME
copy_info = safe_copy_archive_to_local(
    INFERENCE_ZIP, LOCAL_ZIP, expected_sha256=hash_info["actual_sha256"]
)
print("Local ZIP ready:", copy_info["local_zip"], "| copied:", copy_info["copied"])

# Safely extract & validate exact 284-entry allowlist and 283 internal checksums
PACK_DIR = WORK / "dev_v1"
ext_info = extract_verified_zip(
    LOCAL_ZIP,
    PACK_DIR,
    expected_sha256=hash_info["actual_sha256"],
    exact_allowlist=ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    allow_inference_frames=True,
    expected_internal_checksums=EXPECTED_INTERNAL_CHECKSUMS,
    expected_file_count=EXPECTED_INFERENCE_ENTRIES,
    allow_reuse=True,
)
print(
    f"Extraction OK (reused={{ext_info['reused']}}, entries={{ext_info['entries_count']}}, "
    f"internal_checksums={{ext_info['internal_checksums_ok']}})"
)

# Compute hash of embedded inference code (excludes scoring module)
_parts = [f"{{n}}:{{sha256_file(RUNTIME_PKG_DIR / n)}}" for n in ("__init__.py", "archive.py", "plan.py", "persistence.py", "qwen_runner.py")]
ZERO_SHOT_CODE_SHA256 = hashlib.sha256("\\n".join(_parts).encode("utf-8")).hexdigest()
assert ZERO_SHOT_CODE_SHA256 == "{expected_zs_hash}", "Embedded inference module hash mismatch!"
print("Embedded inference code SHA-256:", ZERO_SHOT_CODE_SHA256)
print("CELL_2_ARCHIVE_OK")
''',
        ),
        _md_cell(
            "md_03",
            "## 3. Runtime Imports, Roster, Rendered Inputs & Resume Checks\n\n"
            "Load and validate all 36 primary inputs (288 frame references, 272 unique paths, 266 unique JPEG hashes, 12 exact `display_pairs.json` pairs), build the deterministic 49-call plan (`4` smoke + `45` remaining), and reconstruct any validated prior progress from Google Drive.",
        ),
        _code_cell(
            "code_03",
            '''# Cell 3 — Validate pack manifests, build 49-call plan, and check Drive resume state
from zero_shot.archive import load_and_validate_inference_pack
from zero_shot.persistence import (
    check_and_load_resume_state,
    rebuild_run_artifacts,
    utc_now_iso,
)
from zero_shot.plan import (
    build_experiment_plan,
    build_run_identity,
    compute_run_fingerprint,
)
from zero_shot.qwen_runner import (
    collect_runtime_info,
    resolve_immutable_revision,
)

PACK_DATA = load_and_validate_inference_pack(PACK_DIR)
PLAN = build_experiment_plan(PACK_DATA)
RT_INFO = collect_runtime_info()

print("Primary inputs:", 36, "| Frame refs:", PACK_DATA["frame_status"]["frame_references"])
print("Unique frame paths:", PACK_DATA["frame_status"]["unique_images"], "| Unique JPEG SHA-256:", PACK_DATA["frame_status"]["unique_frame_sha256"])
print("Plan counts by condition:", PLAN["counts_by_condition"], "| Total:", len(PLAN["calls"]))
print("Verification 24 text-only renderings identical:", PLAN["verification_text_only_identical_24"])
print("Deterministic 4 smoke calls:", PLAN["smoke_keys"])

# Check existing run manifest first so we reuse the pinned model revision on resume
_existing_manifest_path = RUN_DIR / "run_manifest.json"
_saved_rev = None
if RESUME and _existing_manifest_path.is_file():
    _tmp_m = json.loads(_existing_manifest_path.read_text(encoding="utf-8"))
    _saved_rev = _tmp_m.get("run_identity", {}).get("model_revision")

# Resolve immutable Hub commit (skipped if already saved in run_manifest.json)
MODEL_REVISION = resolve_immutable_revision(MODEL_ID, pinned_revision=_saved_rev)
print("Model:", MODEL_ID, "| Immutable revision:", MODEL_REVISION)

EFFECTIVE_SETTINGS = {
    "attn_implementation": ATTN_IMPLEMENTATION,
    "batch_size": 1,
    "device_mode": "single_cuda_gpu",
    "do_sample_frames": False,
    "dtype": DTYPE_NAME,
    "nominal_fps": float(NOMINAL_FPS),
    "target_transformers_version": TRANSFORMERS_PIN,
    "trust_remote_code": False,
    "use_cache": False,
}

RUN_IDENTITY = build_run_identity(
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    inference_zip_sha256=hash_info["actual_sha256"],
    prompt_hashes=PACK_DATA["prompt_hashes"],
    renderer_code_sha256=PACK_DATA["renderer_code_sha256"],
    zero_shot_code_sha256=ZERO_SHOT_CODE_SHA256,
    effective_settings=EFFECTIVE_SETTINGS,
    library_versions=RT_INFO["versions"],
    seed=SEED,
    roster_fingerprint=PLAN["roster_fingerprint"],
)
RUN_FINGERPRINT = compute_run_fingerprint(RUN_IDENTITY)

RESUME_STATE = check_and_load_resume_state(
    RUN_DIR,
    PLAN,
    expected_fingerprint=RUN_FINGERPRINT if RESUME else None,
    expected_identity=RUN_IDENTITY if RESUME else None,
)
COMPLETED_RECORDS = dict(RESUME_STATE["completed_records"])
RUN_MANIFEST = RESUME_STATE["saved_manifest"] or {
    "created_at_utc": utc_now_iso(),
    "run_fingerprint": RUN_FINGERPRINT,
    "run_identity": RUN_IDENTITY,
    "hardware": RT_INFO,
    "setup_overhead_sec": None,
    "nominal_fps_note": (
        "All 8-frame sequences use explicit nominal playback cadence 2 fps; "
        "this normalizes playback time and does not reflect true phase duration."
    ),
}
ATTEMPTED_FORWARDS = len(COMPLETED_RECORDS)
ERROR_COUNT = int(RUN_MANIFEST.get("error_count", 0))
ALL_COMPLETE = bool(RESUME_STATE["all_complete"])

print(f"Resume state: {len(COMPLETED_RECORDS)}/49 completed | {RESUME_STATE['pending_count']} pending | fingerprint={RUN_FINGERPRINT[:16]}...")
print("CELL_3_PLAN_AND_RESUME_OK")
''',
        ),
        _md_cell(
            "md_04",
            "## 4. Model & Processor Initialization (Only When Predictions Remain)\n\n"
            "Load `Qwen/Qwen2.5-VL-3B-Instruct` in FP16 onto the single CUDA GPU from its pinned immutable Hub commit, skipping downloads completely if all 49 validated records already exist or the model is already loaded in memory.",
        ),
        _code_cell(
            "code_04",
            '''# Cell 4 — Load model & processor once (skip if all 49 predictions are already complete)
from zero_shot.qwen_runner import load_qwen_model_and_processor

if ALL_COMPLETE:
    print("[SKIP] All 49 validated records already exist on Drive. Skipping model download/load.")
elif (
    "MODEL" in globals()
    and "PROCESSOR" in globals()
    and globals().get("_LOADED_MODEL_REV") == MODEL_REVISION
):
    print(f"[SKIP] Model already loaded in memory (revision={MODEL_REVISION[:12]}...).")
else:
    MODEL, PROCESSOR, LOAD_META = load_qwen_model_and_processor(
        MODEL_ID,
        MODEL_REVISION,
        dtype_name=DTYPE_NAME,
        attn_implementation=ATTN_IMPLEMENTATION,
    )
    _LOADED_MODEL_REV = MODEL_REVISION
    RUN_MANIFEST["load_meta"] = LOAD_META
    print("Model loaded:", LOAD_META)

print("CELL_4_MODEL_READY_OK")
''',
        ),
        _md_cell(
            "md_05",
            "## 5. Tokenization & Visual Preflight\n\n"
            "Verify every single rendered prompt (all 49 calls) has exact single-token distinct assistant-boundary choice IDs, correct 8-frame temporal patch grouping with zero dropped frames, exact expanded video placeholder counts, pure text-only controls with zero visual tensors, and distinct visual tensor digests across distinct JPEG sequences.",
        ),
        _code_cell(
            "code_05",
            '''# Cell 5 — Full 49-call tokenization boundary & visual tensor preflight
from zero_shot.qwen_runner import verify_all_token_boundaries

if ALL_COMPLETE:
    PREFLIGHT = None
    print("[SKIP] All 49 predictions complete; skipping preflight.")
else:
    PREFLIGHT = verify_all_token_boundaries(
        PROCESSOR,
        PLAN["calls"],
        PACK_DIR,
        model_or_config=MODEL,
        fps=NOMINAL_FPS,
    )
    RUN_MANIFEST["preflight_summary"] = {
        "checked_calls": PREFLIGHT["checked_calls"],
        "all_boundaries_ok": PREFLIGHT["all_boundaries_ok"],
        "distinct_visual_tensors": PREFLIGHT["distinct_visual_tensors"],
        "distinct_source_sequences": PREFLIGHT["distinct_source_sequences"],
    }
    if RUN_MANIFEST.get("setup_overhead_sec") is None:
        RUN_MANIFEST["setup_overhead_sec"] = round(time.perf_counter() - CELL2_T0, 3)

    # Display concise shape/token diagnostics (without dumping huge tensors)
    sample_a = next(r for r in PREFLIGHT["preflight_rows"] if r["condition"] == "A")
    sample_b = next(r for r in PREFLIGHT["preflight_rows"] if r["condition"] == "B")
    sample_c = next(r for r in PREFLIGHT["preflight_rows"] if r["condition"] == "C")
    sample_d = next(r for r in PREFLIGHT["preflight_rows"] if r["condition"] == "D")
    sample_e = next(r for r in PREFLIGHT["preflight_rows"] if r["condition"] == "E")
    print(f"Checked calls: {PREFLIGHT['checked_calls']} | Distinct visual tensors: {PREFLIGHT['distinct_visual_tensors']} / {PREFLIGHT['distinct_source_sequences']} source sequences")
    for lbl, r in (("A(text)", sample_a), ("B(8f)", sample_b), ("C(text)", sample_c), ("D(8f)", sample_d), ("E(8f)", sample_e)):
        print(
            f"  {lbl:8s} prompt_toks={r['prompt_token_count']} visual_toks={r['visual_token_count']} "
            f"grid={r['video_grid_thw']} t_patch={r['temporal_patch_size']} merge={r['spatial_merge_size']} "
            f"pv_shape={r['pixel_values_videos_shape']} second_per_grid_ts={r['second_per_grid_ts']} "
            f"choice_tids={r['choice_token_ids']}"
        )

print("CELL_5_PREFLIGHT_OK")
''',
        ),
        _md_cell(
            "md_06",
            "## 6. Four Saved Smoke Calls & Diagnostic Summary\n\n"
            "Execute exactly four deterministic smoke calls (`A` and `B` on the same native VQA case; `D` and `E` on the same temporal pair), persist each immediately to Google Drive, and print an answer-free diagnostic table to share before launching the remaining 45 calls.",
        ),
        _code_cell(
            "code_06",
            '''# Cell 6 — Execute and immediately save the 4 deterministic smoke calls
from zero_shot.persistence import record_error_entry, save_call_record
from zero_shot.qwen_runner import execute_single_call

SMOKE_RECORDS = []
if ALL_COMPLETE:
    SMOKE_RECORDS = [COMPLETED_RECORDS[ck] for ck in PLAN["smoke_keys"]]
    print("[SKIP] All 49 predictions complete; showing existing 4 smoke summaries.")
else:
    for ck in PLAN["smoke_keys"]:
        call = PLAN["calls_by_key"][ck]
        if ck in COMPLETED_RECORDS:
            rec = COMPLETED_RECORDS[ck]
            print(f"[RESUME-SKIP] smoke {ck} already saved -> {rec['predicted_letter']}")
            SMOKE_RECORDS.append(rec)
            continue
        ATTEMPTED_FORWARDS += 1
        try:
            rec = execute_single_call(
                MODEL,
                PROCESSOR,
                call,
                PACK_DIR,
                PREFLIGHT["token_map"][ck],
                fps=NOMINAL_FPS,
                supports_logits_to_keep=RUN_MANIFEST["load_meta"]["supports_logits_to_keep"],
            )
            save_call_record(RUN_DIR, rec, call)
            COMPLETED_RECORDS[ck] = rec
            SMOKE_RECORDS.append(rec)
            rebuild_run_artifacts(
                RUN_DIR, PLAN, RUN_MANIFEST, COMPLETED_RECORDS,
                attempted_forwards=ATTEMPTED_FORWARDS, error_count=ERROR_COUNT,
            )
        except Exception as exc:
            ERROR_COUNT += 1
            record_error_entry(RUN_DIR, {
                "call_key": ck,
                "condition": call.condition,
                "sample_id": call.sample_id,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            rebuild_run_artifacts(
                RUN_DIR, PLAN, RUN_MANIFEST, COMPLETED_RECORDS,
                attempted_forwards=ATTEMPTED_FORWARDS, error_count=ERROR_COUNT,
            )
            raise

# Verify smoke D and E visual tensors are distinct when JPEG sequences differ
_smoke_d = next(r for r in SMOKE_RECORDS if r["condition"] == "D")
_smoke_e = next(r for r in SMOKE_RECORDS if r["condition"] == "E")
if PREFLIGHT is not None:
    _sd_src = PREFLIGHT["source_hashes"][_smoke_d["call_key"]]
    _se_src = PREFLIGHT["source_hashes"][_smoke_e["call_key"]]
    if _sd_src != _se_src and _smoke_d["visual_tensor_digest"] == _smoke_e["visual_tensor_digest"]:
        raise RuntimeError("Smoke D and E produced identical processed visual tensors from different JPEG sequences!")

print("\\n=== SMOKE DIAGNOSTIC SUMMARY (NO GROUND TRUTH) ===")
for r in SMOKE_RECORDS:
    call = PLAN["calls_by_key"][r["call_key"]]
    print(f"\\n[{r['condition']}] {r['sample_id']} | variant={r['temporal_variant']} | images={r['image_count']}")
    print("  Allowed choices:", r["allowed_choices"], "| Predicted:", r["predicted_letter"])
    print("  Scores (conditional softmax, NOT calibrated):", {k: round(v, 4) for k, v in r["normalized_choice_scores"].items()})
    print("  Raw logits:", {k: round(v, 4) for k, v in r["raw_choice_logits"].items()})
    print(f"  Prompt toks={r['prompt_token_count']} | Visual toks={r['visual_token_count']} | Grid={r['video_grid_thw']} | PV={r['pixel_values_videos_shape']}")
    print(f"  Unconstrained top token ID={r['unconstrained_top_token_id']} (in_allowed={r['unconstrained_top_in_allowed']})")
    print(f"  Timing: proc={r['processing_sec']:.3f}s fwd={r['forward_sec']:.3f}s total={r['total_call_sec']:.3f}s | Peak VRAM alloc={r['peak_allocated_mib']:.1f} resv={r['peak_reserved_mib']:.1f} MiB")

print(f"\\nProgress saved to Drive: {len(COMPLETED_RECORDS)}/49 completed (attempted forwards={ATTEMPTED_FORWARDS}).")
print("CELL_6_SMOKE_OK")
''',
        ),
        _md_cell(
            "md_07",
            "## 7. Manual Continuation Switch & Remaining 45 Calls\n\n"
            "Set `RUN_REMAINING = True` **only after inspecting the 4 smoke outputs above**, then run from Cell 7 onwards; already-completed calls (including the 4 smoke calls) are skipped automatically and every new call is persisted to Google Drive immediately.",
        ),
        _code_cell(
            "code_07",
            '''# Cell 7 — Manual gate for remaining 45 calls (default False for safe Run all)
RUN_REMAINING = False

from zero_shot.qwen_runner import detect_collapse_warning

if ALL_COMPLETE:
    print("[SKIP] All 49 validated records already exist on Drive. Zero new calls needed.")
elif not RUN_REMAINING:
    print(
        f"[PAUSED] RUN_REMAINING is False ({len(COMPLETED_RECORDS)}/49 saved). "
        "Inspect the smoke output above. To continue, set RUN_REMAINING = True in Cell 7 and run from Cell 7 onwards."
    )
else:
    for ck in PLAN["remaining_keys"]:
        call = PLAN["calls_by_key"][ck]
        if ck in COMPLETED_RECORDS:
            continue
        ATTEMPTED_FORWARDS += 1
        try:
            rec = execute_single_call(
                MODEL,
                PROCESSOR,
                call,
                PACK_DIR,
                PREFLIGHT["token_map"][ck],
                fps=NOMINAL_FPS,
                supports_logits_to_keep=RUN_MANIFEST["load_meta"]["supports_logits_to_keep"],
            )
            save_call_record(RUN_DIR, rec, call)
            COMPLETED_RECORDS[ck] = rec
            rebuild_run_artifacts(
                RUN_DIR, PLAN, RUN_MANIFEST, COMPLETED_RECORDS,
                attempted_forwards=ATTEMPTED_FORWARDS, error_count=ERROR_COUNT,
            )
            print(
                f"[{len(COMPLETED_RECORDS):02d}/49] {call.condition} {call.sample_id} -> "
                f"{rec['predicted_letter']} (fwd={rec['forward_sec']:.3f}s, "
                f"vram={rec['peak_allocated_mib']:.0f}MiB)"
            )
        except Exception as exc:
            ERROR_COUNT += 1
            record_error_entry(RUN_DIR, {
                "call_key": ck,
                "condition": call.condition,
                "sample_id": call.sample_id,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            rebuild_run_artifacts(
                RUN_DIR, PLAN, RUN_MANIFEST, COMPLETED_RECORDS,
                attempted_forwards=ATTEMPTED_FORWARDS, error_count=ERROR_COUNT,
            )
            raise

    collapse_info = detect_collapse_warning(list(COMPLETED_RECORDS.values()))
    for cond, info in collapse_info.items():
        if info["collapsed"]:
            print(f"[WARNING] Single-class collapse detected in condition {cond}: {info['unique_predictions']} ({info['count']} calls). Stop expansion beyond this pilot.")
    print("CELL_7_LOOP_DONE")
''',
        ),
        _md_cell(
            "md_08",
            "## 8. Completeness, Frozen Predictions & Cost Summary\n\n"
            "Rebuild all aggregate Drive artifacts in stable plan order, summarize timing/memory costs, and print `INFERENCE_49_OK` **only** when all 49 unique validated records are present and `predictions.jsonl` is digest-frozen.",
        ),
        _code_cell(
            "code_08",
            '''# Cell 8 — Final completeness check, freeze predictions checksum, and cost summary
from zero_shot.persistence import verify_frozen_predictions

FINAL_BUILD = rebuild_run_artifacts(
    RUN_DIR,
    PLAN,
    RUN_MANIFEST,
    COMPLETED_RECORDS,
    attempted_forwards=ATTEMPTED_FORWARDS,
    error_count=ERROR_COUNT,
)
ALL_COMPLETE = bool(FINAL_BUILD["complete"])

tot_fwd = sum(float(r["forward_sec"]) for r in COMPLETED_RECORDS.values())
tot_wall = sum(float(r["total_call_sec"]) for r in COMPLETED_RECORDS.values())
peak_alloc = max((float(r["peak_allocated_mib"]) for r in COMPLETED_RECORDS.values()), default=0.0)
peak_resv = max((float(r["peak_reserved_mib"]) for r in COMPLETED_RECORDS.values()), default=0.0)

print("Run directory:", RUN_DIR)
print(f"Completed: {FINAL_BUILD['completed_calls']}/49 | Attempted forwards: {ATTEMPTED_FORWARDS} | Errors: {ERROR_COUNT}")
print(f"Setup overhead: {RUN_MANIFEST.get('setup_overhead_sec')} s | Forward sum: {tot_fwd:.3f} s | Call wall sum: {tot_wall:.3f} s")
print(f"Peak VRAM allocated / reserved: {peak_alloc:.2f} / {peak_resv:.2f} MiB")

if ALL_COMPLETE:
    FROZEN_CHECK = verify_frozen_predictions(RUN_DIR, plan=PLAN)
    print("Frozen predictions.jsonl SHA-256:", FROZEN_CHECK["predictions_sha256"])
    print("Checksums verified:", FROZEN_CHECK["checksums_verified"])
    print("INFERENCE_49_OK")
else:
    print(f"Run status: {FINAL_BUILD['status']} (NOT complete; do NOT score partial predictions).")
''',
        ),
        _md_cell(
            "md_09",
            "## 9. Manual Scoring Switch, Private Evaluation & Final Tables\n\n"
            "Set `RUN_SCORING = True` **only after Cell 8 prints `INFERENCE_49_OK`**, then run Cell 9 to verify the private DEV scoring archive (`SHA256SUMS.txt` + pinned SHA-256) and write separate evaluation tables under `evaluation/` (printing `SCORING_PENDING` if the private ZIP is absent, or `ZERO_SHOT_DEV_EVALUATION_OK` on success).",
        ),
        _code_cell(
            "code_09",
            f'''# Cell 9 — Strictly separate offline scoring gate (default False for safe Run all)
RUN_SCORING = False

if not RUN_SCORING:
    print("[PAUSED] RUN_SCORING is False. Set RUN_SCORING = True in Cell 9 after INFERENCE_49_OK to run private evaluation.")
elif not ALL_COMPLETE:
    print("[BLOCKED] Cannot score incomplete run. Complete all 49 calls (INFERENCE_49_OK) first.")
else:
    # Materialize scoring module strictly inside the gated scoring branch
    import importlib
    _SCORING_SRC = {scoring_source_repr}
    _scoring_file = RUNTIME_PKG_DIR / "scoring.py"
    _scoring_file.write_bytes(_SCORING_SRC.encode("utf-8"))
    importlib.invalidate_caches()
    if "zero_shot.scoring" in sys.modules:
        del sys.modules["zero_shot.scoring"]
    from zero_shot.scoring import score_frozen_run

    EVAL_RES = score_frozen_run(
        run_dir=RUN_DIR,
        scoring_zip_path=SCORING_ZIP,
        sums_path=SUMS,
        pinned_scoring_sha256=PINNED_SCORING_ZIP_SHA256,
        plan=PLAN,
    )
    if EVAL_RES["status"] == "SCORING_PENDING":
        print("SCORING_PENDING")
        print(EVAL_RES["reason"])
    else:
        nv = EVAL_RES["metrics"]["native_vqa"]
        vu = EVAL_RES["metrics"]["verification_unscored"]
        print("\\n=== NATIVE VQA (N=12, vehicle_view ONLY) ===")
        print(f"A (text only):  {{nv['condition_A_text_only']['correct']}}/12 ({{nv['condition_A_text_only']['percent']:.2f}}%)")
        print(f"B (8 frames):   {{nv['condition_B_8frames']['correct']}}/12 ({{nv['condition_B_8frames']['percent']:.2f}}%)")
        print(f"Diff (B - A):   {{nv['percentage_point_diff_B_minus_A']:+.2f}} pp")
        print("Contingency:", nv["contingency"])
        if nv.get("fit_only_template_majority_baseline_dev12"):
            print("FIT-only template baseline (dev12):", nv["fit_only_template_majority_baseline_dev12"])

        print("\\n=== VERIFICATION (UNSCORED — NO STANCE LABELS EXIST) ===")
        print("Condition C (1 shared text-only call):", vu["condition_C_singleton"]["predicted_letter"], vu["condition_C_singleton"]["predicted_stance"])
        print("Condition D (PHASE_8):", vu["condition_D_phase8_counts"])
        print("Condition E (CONTEXT_4S_8):", vu["condition_E_context4s8_counts"])
        print("Unchanged / Changed (D -> E):", vu["unchanged_pairs"], "/", vu["changed_pairs"])
        print("Intervals: expanded/shortened =", vu["relation_counts"], "| boundary_shifted (overlapping expanded) =", vu["boundary_shifted_count_overlapping_expanded"])
        print("Collapse warnings:", vu["collapse_warnings"])
        print("Evaluation saved under:", EVAL_RES["evaluation_dir"])
        print("ZERO_SHOT_DEV_EVALUATION_OK")
''',
        ),
    ]

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "gpuType": "T4",
                "provenance": [],
            },
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    nb = build_notebook_dict()
    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(nb, indent=2, ensure_ascii=False) + "\n"
    raw_bytes = raw.encode("utf-8")
    OUT_NOTEBOOK.write_bytes(raw_bytes)
    digest = _sha256_bytes(raw_bytes)
    print(f"Wrote {OUT_NOTEBOOK} ({len(raw)} bytes, SHA-256={digest})")


if __name__ == "__main__":
    main()
