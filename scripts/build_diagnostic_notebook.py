"""Reproducible generator for notebooks/03_evi_vla_collapse_diagnostics.ipynb.

Embeds the exact verified project-owned modules from ``src/evi_vla/zero_shot/``
(inference modules only — never ``scoring.py``) and ``src/evi_vla/diagnostics/``
plus the minimal answer-free opaque-ID configuration from
``configs/collapse_diagnostics_v1.json``. Single source of truth, LF-normalized,
unexecuted, zero laptop path dependencies, zero private answers.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
ZS_DIR = REPO_ROOT / "src" / "evi_vla" / "zero_shot"
DIAG_DIR = REPO_ROOT / "src" / "evi_vla" / "diagnostics"
CONFIG_PATH = REPO_ROOT / "configs" / "collapse_diagnostics_v1.json"
OUT_NOTEBOOK = REPO_ROOT / "notebooks" / "03_evi_vla_collapse_diagnostics.ipynb"

ZS_MODULES = ("__init__.py", "archive.py", "plan.py", "persistence.py", "qwen_runner.py")
DIAG_MODULES = (
    "__init__.py",
    "collapse_analysis.py",
    "diagnostic_prompts.py",
    "visual_controls.py",
    "diagnostic_plan.py",
    "diagnostic_runner.py",
    "diagnostic_reporting.py",
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _md_cell(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": text.splitlines(keepends=True),
    }


def _code_cell(cell_id: str, code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": code.splitlines(keepends=True),
    }


def build_notebook_dict() -> dict[str, Any]:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    zs_sources = {n: (ZS_DIR / n).read_text(encoding="utf-8") for n in ZS_MODULES}
    diag_sources = {n: (DIAG_DIR / n).read_text(encoding="utf-8") for n in DIAG_MODULES}

    # Compute exact LF-normalized combined code hash matching diagnostic_runner.compute_diagnostics_code_hash
    hash_parts: list[str] = []
    for n in ZS_MODULES:
        hash_parts.append(f"zero_shot/{n}:{_sha256_bytes(zs_sources[n].encode('utf-8'))}")
    for n in DIAG_MODULES:
        hash_parts.append(f"diagnostics/{n}:{_sha256_bytes(diag_sources[n].encode('utf-8'))}")
    expected_code_hash = _sha256_bytes("\n".join(hash_parts).encode("utf-8"))

    zs_json = json.dumps(zs_sources, indent=2, sort_keys=True)
    diag_json = json.dumps(diag_sources, indent=2, sort_keys=True)
    cfg_json = json.dumps(cfg, indent=2)

    cells: list[dict[str, Any]] = [
        _md_cell(
            "hdr_00",
            "# EVI-VLA Visual Evidence — Stage 3C Collapse Diagnostics (`DEV_v1`)\n\n"
            "Controlled zero-shot diagnostic suite investigating the single-class collapse observed in the "
            "completed `Qwen/Qwen2.5-VL-3B-Instruct` baseline (`49/49`, `PHASE_8=12/12 C`, `CONTEXT_4S_8=12/12 C`).\n\n"
            "**Planned new GPU call budget (max `124`):** `D0=0`, `D1=4`, `D2=24`, `D3=24`, `D4=48`, `D5_donor=0 (reuse)`, `D5_repeat=12`, `D6=12`.\n\n"
            "**Safety & usability rules:**\n"
            "- Runs directly in this Colab Python kernel with live `flush=True` progress lines (no subprocess/background workers).\n"
            "- Uses a single switch `RUN_REMAINING = False` in **Cell 7** so a fresh *Run all* pauses safely after D0 and D1 reproduction checks.\n"
            "- Reuses verified Stage 2E archive and frozen Stage 3A `predictions.jsonl` on Drive — no dataset re-upload or GitHub clone required.\n"
            "- On reconnect, keep `RUN_ID = \"run_001\"` and `RESUME = True` and rerun from Cell 1.\n"
            "- No human-verified stance or grounding labels exist — do **not** report stance accuracy, F1, calibration, or improvement claims.",
        ),
        _md_cell(
            "md_01",
            "## 1. Runtime Configuration, Drive Mount & GPU Information\n\n"
            "Configure pinned Drive paths (hyphenated `EVI-VLA`), mount Google Drive, and print GPU/VRAM/runtime diagnostics before installing or downloading anything.",
        ),
        _code_cell(
            "code_01",
            '''# Cell 1 — Configuration, Drive mount, and hardware diagnostics
from pathlib import Path
import importlib.metadata
import os
import platform
import random
import shutil
import sys

# --- Authoritative pinned Google Drive paths (hyphenated EVI-VLA) ---
DRIVE_ROOT = Path("/content/drive/MyDrive/EVI-VLA")
INFERENCE_ZIP = DRIVE_ROOT / "01_Datasets" / "DEV_v1" / "EVI_VLA_DEV_Inference_v1.zip"
SUMS = DRIVE_ROOT / "01_Datasets" / "DEV_v1" / "SHA256SUMS.txt"
BASELINE_RUN_DIR = DRIVE_ROOT / "05_Experiments" / "01_Qwen25_VL_3B_ZeroShot_DEV_v1" / "run_001"
BASELINE_PREDICTIONS = BASELINE_RUN_DIR / "predictions.jsonl"
DIAG_RESULT_ROOT = DRIVE_ROOT / "05_Experiments" / "02_Qwen25_VL_3B_Collapse_Diagnostics_DEV_v1"
NOTEBOOK_DIR = DRIVE_ROOT / "03_Notebooks"
WORK = Path("/content/evi_vla/collapse_diagnostics_dev_v1")

# --- Experiment identity & safe defaults ---
RUN_ID = "run_001"
RESUME = True
RUN_DIR = DIAG_RESULT_ROOT / RUN_ID
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MODEL_REVISION = "66285546d2b821cf421d4f5eb2576359d3770cd3"
TRANSFORMERS_PIN = "4.57.1"
DTYPE_NAME = "float16"
ATTN_IMPLEMENTATION = "sdpa"
NOMINAL_FPS = 2.0
SEED = 42
REPEAT_INDEX = 3
SHUFFLE_SEED = 42

# --- Mandatory SHA-256 pins ---
PINNED_INFERENCE_ZIP_SHA256 = "14e5045e35fa9778ea97ff2700c5c75f2da3a7ad6e796470ecda9fcb14471af7"
PINNED_BASELINE_PREDICTIONS_SHA256 = "bda5018a0f6fd80c191c349b7c6a3515a99d7ca9adffedfd2d85ca11bf709338"

random.seed(SEED)
os.environ.setdefault("HF_HOME", "/content/hf_cache")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Mount Drive when running in Google Colab
if "google.colab" in sys.modules:
    from google.colab import drive
    if not Path("/content/drive/MyDrive").is_dir():
        drive.mount("/content/drive")

du = shutil.disk_usage("/" if os.name != "nt" else os.getcwd())
print("Python:", sys.version.split()[0], "| OS:", platform.platform(), flush=True)
print(f"Local disk free: {du.free / (1024**3):.2f} GiB / {du.total / (1024**3):.2f} GiB", flush=True)

def _pkg_ver(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"

try:
    import torch
    print("torch:", torch.__version__, "| CUDA build:", torch.version.cuda, "| torchvision:", _pkg_ver("torchvision"), flush=True)
    CUDA_AVAILABLE = bool(torch.cuda.is_available())
    if CUDA_AVAILABLE:
        props = torch.cuda.get_device_properties(0)
        free_b, total_b = torch.cuda.mem_get_info(0)
        print(f"GPU: {props.name} | cc={props.major}.{props.minor} | VRAM free={free_b/(1024**3):.2f} / total={total_b/(1024**3):.2f} GiB", flush=True)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
    else:
        print("[WARNING] CUDA GPU not available. D0 (Cell 3) can run on CPU, but Cells 5-9 require Runtime > Change runtime type > GPU.", flush=True)
except ImportError:
    CUDA_AVAILABLE = False
    print("[WARNING] PyTorch not installed. Select a Colab GPU runtime for Cells 5-9.", flush=True)

print("CELL_1_SETUP_OK", flush=True)
''',
        ),
        _md_cell(
            "md_02",
            "## 2. Dependency Check, Embedded Modules, Archive & Baseline Verification\n\n"
            "Ensure `transformers==4.57.1` is available without replacing Colab's compatible `torch`/`torchvision`/CUDA stack, materialize the embedded single-source-of-truth modules, verify the Stage 2E inference ZIP, and verify the frozen Stage 3A `predictions.jsonl` checksum.",
        ),
        _code_cell(
            "code_02",
            f'''# Cell 2 — Minimal dependencies, embedded modules, inference archive & frozen baseline check
import hashlib
import importlib
import json
import subprocess

tf_before = _pkg_ver("transformers")
if tf_before != TRANSFORMERS_PIN:
    print(f"Installing transformers=={{TRANSFORMERS_PIN}} (preserving torch/torchvision/CUDA)...", flush=True)
    res = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", f"transformers=={{TRANSFORMERS_PIN}}", "safetensors", "huggingface_hub"],
        capture_output=True, text=True,
    )
    if res.returncode != 0:
        print(res.stdout, res.stderr, flush=True)
        raise RuntimeError(f"Failed installing transformers=={{TRANSFORMERS_PIN}}.")
    if "transformers" in sys.modules:
        raise RuntimeError("transformers was already imported before upgrade. Select Runtime > Restart session and rerun from Cell 1.")
    print(f"Installed transformers=={{_pkg_ver('transformers')}} (was {{tf_before}}).", flush=True)
else:
    print(f"transformers=={{TRANSFORMERS_PIN}} already installed.", flush=True)

for pkg in ("numpy", "pillow", "transformers", "safetensors", "huggingface_hub", "matplotlib"):
    print(f"  {{pkg}}: {{_pkg_ver(pkg)}}", flush=True)

assert INFERENCE_ZIP.is_file(), f"Missing inference ZIP: {{INFERENCE_ZIP}}"
assert SUMS.is_file(), f"Missing SHA256SUMS.txt: {{SUMS}}"
assert BASELINE_PREDICTIONS.is_file(), f"Missing frozen baseline predictions: {{BASELINE_PREDICTIONS}}"

WORK.mkdir(parents=True, exist_ok=True)
DIAG_RESULT_ROOT.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

# Materialize embedded single-source-of-truth packages (NO scoring.py embedded)
EMBEDDED_ZS = {zs_json}
EMBEDDED_DIAG = {diag_json}
EMBEDDED_CONFIG = json.loads({json.dumps(cfg_json)})

RUNTIME_PARENT = WORK / "_runtime"
PKG_ROOT = RUNTIME_PARENT / "evi_vla"
ZS_ROOT = PKG_ROOT / "zero_shot"
DIAG_ROOT = PKG_ROOT / "diagnostics"
ZS_ROOT.mkdir(parents=True, exist_ok=True)
DIAG_ROOT.mkdir(parents=True, exist_ok=True)
(PKG_ROOT / "__init__.py").write_bytes(b"")
for n, src in EMBEDDED_ZS.items():
    (ZS_ROOT / n).write_bytes(src.encode("utf-8"))
for n, src in EMBEDDED_DIAG.items():
    (DIAG_ROOT / n).write_bytes(src.encode("utf-8"))

if str(RUNTIME_PARENT) not in sys.path:
    sys.path.insert(0, str(RUNTIME_PARENT))
importlib.invalidate_caches()
for mk in list(sys.modules.keys()):
    if mk == "evi_vla" or mk.startswith("evi_vla."):
        del sys.modules[mk]

from evi_vla.zero_shot.archive import (
    ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    EXPECTED_INFERENCE_ENTRIES,
    EXPECTED_INTERNAL_CHECKSUMS,
    INFERENCE_ZIP_NAME,
    extract_verified_zip,
    load_and_validate_inference_pack,
    safe_copy_archive_to_local,
    verify_archive_hash,
)
from evi_vla.diagnostics.collapse_analysis import load_and_verify_baseline_predictions
from evi_vla.diagnostics.diagnostic_runner import compute_diagnostics_code_hash

DIAG_CODE_SHA256 = compute_diagnostics_code_hash(ZS_ROOT, DIAG_ROOT)
assert DIAG_CODE_SHA256 == "{expected_code_hash}", f"Embedded code hash mismatch: {{DIAG_CODE_SHA256}}"

INF_HASH_INFO = verify_archive_hash(
    INFERENCE_ZIP,
    sums_path=SUMS,
    expected_sums_name=INFERENCE_ZIP_NAME,
    pinned_sha256=PINNED_INFERENCE_ZIP_SHA256,
)
LOCAL_ZIP = WORK / INFERENCE_ZIP_NAME
safe_copy_archive_to_local(INFERENCE_ZIP, LOCAL_ZIP, expected_sha256=INF_HASH_INFO["actual_sha256"])

PACK_DIR = WORK / "dev_v1"
EXT_INFO = extract_verified_zip(
    LOCAL_ZIP,
    PACK_DIR,
    expected_sha256=INF_HASH_INFO["actual_sha256"],
    exact_allowlist=ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    allow_inference_frames=True,
    expected_internal_checksums=EXPECTED_INTERNAL_CHECKSUMS,
    expected_file_count=EXPECTED_INFERENCE_ENTRIES,
    allow_reuse=True,
)
PACK_DATA = load_and_validate_inference_pack(PACK_DIR)
BASELINE_DATA = load_and_verify_baseline_predictions(
    BASELINE_PREDICTIONS, expected_sha256=PINNED_BASELINE_PREDICTIONS_SHA256
)
PAIR_METADATA = EMBEDDED_CONFIG["opaque_pair_metadata_answer_free"]

print(f"Archive OK (entries={{EXT_INFO['entries_count']}}, checksums={{EXT_INFO['internal_checksums_ok']}}, unique_hashes={{PACK_DATA['frame_status']['unique_frame_sha256']}})", flush=True)
print(f"Frozen baseline verified: 49 calls | SHA-256={{BASELINE_DATA['sha256']}}", flush=True)
print(f"Embedded diagnostics code SHA-256: {{DIAG_CODE_SHA256}}", flush=True)
print("DIAGNOSTIC_INPUTS_OK", flush=True)
''',
        ),
        _md_cell(
            "md_03",
            "## 3. Experiment D0 — Existing Baseline Score Analysis (0 GPU Calls)\n\n"
            "Analyze the frozen Stage 3A `predictions.jsonl` without loading any model: class counts, probabilities, logits, margins, entropy, predefined margin bins, paired `D vs E` shifts (all 12, expanded 9, shortened 3, boundary-shifted 4), and comparison against the missing-evidence text-only control `C`.",
        ),
        _code_cell(
            "code_03",
            '''# Cell 3 — D0 zero-GPU baseline analysis (runs even without GPU / model weights)
from evi_vla.diagnostics.collapse_analysis import run_d0_baseline_analysis

D0_RESULT = run_d0_baseline_analysis(
    BASELINE_DATA,
    PAIR_METADATA,
    margin_bins=EMBEDDED_CONFIG["predefined_margin_bins"],
)

for name in ("text_only_control_C", "PHASE_8", "CONTEXT_4S_8"):
    blk = D0_RESULT[name]
    print(f"\\n[{name}] n={blk['n']} | classes={blk['class_counts']}", flush=True)
    print(f"  p(supports)={blk['probabilities']['supports']} | p(contradicts)={blk['probabilities']['contradicts']} | p(not_visible)={blk['probabilities']['not_visible']}", flush=True)
    print(f"  prob_margin={blk['prob_margin']} | logit_margin={blk['logit_margin']} | entropy={blk['entropy']}", flush=True)
    print(f"  margin_bins={blk['not_visible_margin_bins']}", flush=True)

print("\\nPaired D vs E summaries (note: 4 boundary-shifted overlap the 9 expanded):", flush=True)
for skey, sblk in D0_RESULT["paired_summaries"].items():
    print(f"  {skey:40s} n={sblk['n_pairs']:2d} changed={sblk['changed_class_count']} median_JSD={sblk['jsd_phase8_vs_context4s8']['median']} median_d_pNV={sblk['delta_p_not_visible']['median']}", flush=True)

print("\\nDescriptive by view:", json.dumps(D0_RESULT["descriptive_by_view"], indent=2), flush=True)
print("Note:", D0_RESULT["vs_text_only_control_C"]["caveat"], flush=True)
print("Note:", D0_RESULT["probability_caveat"], flush=True)
print("BASELINE_ANALYSIS_OK", flush=True)
''',
        ),
        _md_cell(
            "md_04",
            "## 4. Diagnostic Plan, Fingerprints, Call Budget & Resume State\n\n"
            "Build the deterministic 124-call plan (`D1=4`, `D2=24`, `D3=24`, `D4=48`, `D5_donor=0 reuse`, `D5_repeat=12`, `D6=12`), validate prompt hygiene and donor/permutation invariants, compute the run fingerprint, and reconstruct any validated completed records from Drive.",
        ),
        _code_cell(
            "code_04",
            '''# Cell 4 — Build 124-call diagnostic plan and check strict resume state
from evi_vla.diagnostics.diagnostic_plan import (
    build_diagnostic_plan,
    build_diagnostic_run_identity,
    compute_diagnostic_fingerprint,
)
from evi_vla.diagnostics.diagnostic_runner import load_diagnostic_resume_state
from evi_vla.zero_shot.persistence import utc_now_iso
from evi_vla.zero_shot.qwen_runner import collect_runtime_info

PLAN = build_diagnostic_plan(
    PACK_DATA,
    PAIR_METADATA,
    repeat_index=REPEAT_INDEX,
    shuffle_seed=SHUFFLE_SEED,
)
RT_INFO = collect_runtime_info()

EFFECTIVE_SETTINGS = {
    "attn_implementation": ATTN_IMPLEMENTATION,
    "batch_size": 1,
    "device_mode": "single_cuda_gpu",
    "do_sample_frames": False,
    "dtype": DTYPE_NAME,
    "nominal_fps": float(NOMINAL_FPS),
    "repeat_index": int(REPEAT_INDEX),
    "shuffle_seed": int(SHUFFLE_SEED),
    "target_transformers_version": TRANSFORMERS_PIN,
    "trust_remote_code": False,
    "use_cache": False,
}

RUN_IDENTITY = build_diagnostic_run_identity(
    model_id=MODEL_ID,
    model_revision=MODEL_REVISION,
    inference_zip_sha256=INF_HASH_INFO["actual_sha256"],
    baseline_predictions_sha256=BASELINE_DATA["sha256"],
    prompt_hashes=PLAN["prompt_hashes"],
    renderer_code_sha256=PACK_DATA["renderer_code_sha256"],
    diagnostics_code_sha256=DIAG_CODE_SHA256,
    effective_settings=EFFECTIVE_SETTINGS,
    library_versions=RT_INFO["versions"],
    seed=SEED,
    roster_fingerprint=PLAN["roster_fingerprint"],
)
RUN_FINGERPRINT = compute_diagnostic_fingerprint(RUN_IDENTITY)

RESUME_STATE = load_diagnostic_resume_state(
    RUN_DIR,
    PLAN,
    expected_fingerprint=RUN_FINGERPRINT if RESUME else None,
    expected_identity=RUN_IDENTITY if RESUME else None,
)
COMPLETED = dict(RESUME_STATE["completed_records"])
ALL_COMPLETE = bool(RESUME_STATE["all_complete"])
RUN_CONFIG = RESUME_STATE["saved_config"] or {
    "created_at_utc": utc_now_iso(),
    "stage": "3C",
    "run_id": RUN_ID,
    "run_fingerprint": RUN_FINGERPRINT,
    "run_identity": RUN_IDENTITY,
    "call_counts_by_experiment": PLAN["counts_by_experiment"],
    "total_planned_new_calls": PLAN["total_calls"],
    "d5_donor_reuse_extra_calls": 0,
    "reproduction_tolerances_fp16": EMBEDDED_CONFIG["reproduction_tolerances_fp16"],
    "nominal_fps_note": "Fixed nominal 2 fps reused from Stage 3A for comparability; does not preserve native phase duration.",
}

print("Planned new calls by experiment:", PLAN["counts_by_experiment"], "| Total:", PLAN["total_calls"], flush=True)
print("D5 cross-scenario donor mappings (0 extra GPU calls, baseline E reuse):", len(PLAN["donor_mapping"]), flush=True)
print(f"Resume state: {len(COMPLETED)}/{PLAN['total_calls']} completed | {RESUME_STATE['pending_count']} pending | fingerprint={RUN_FINGERPRINT[:16]}...", flush=True)
print("CELL_4_PLAN_OK", flush=True)
''',
        ),
        _md_cell(
            "md_05",
            "## 5. Frozen Qwen2.5-VL-3B Loading & Preprocessing Validation\n\n"
            "Load the exact pinned `Qwen/Qwen2.5-VL-3B-Instruct` revision in FP16 onto the single CUDA GPU, record processor fast/slow metadata, and verify single-token distinct assistant boundaries for every unique prompt template (skipped cleanly if all 124 records are already saved).",
        ),
        _code_cell(
            "code_05",
            '''# Cell 5 — Load pinned model once & verify tokenizer/preprocessing (skip if all 124 done)
from evi_vla.diagnostics.diagnostic_runner import (
    inspect_processor_metadata,
    verify_diagnostic_token_boundaries,
)
from evi_vla.zero_shot.qwen_runner import load_qwen_model_and_processor

if ALL_COMPLETE:
    TOKEN_MAP = None
    PROCESSOR_META = None
    print("[SKIP] All 124 validated diagnostic records already exist on Drive. Skipping model download/load.", flush=True)
else:
    if not CUDA_AVAILABLE:
        raise RuntimeError("CUDA GPU required for Cells 5-9. Select Runtime > Change runtime type > GPU and rerun from Cell 1.")
    if "MODEL" in globals() and "PROCESSOR" in globals() and globals().get("_LOADED_REV") == MODEL_REVISION:
        print(f"[SKIP] Model already loaded in memory (rev={MODEL_REVISION[:12]}...).", flush=True)
    else:
        MODEL, PROCESSOR, LOAD_META = load_qwen_model_and_processor(
            MODEL_ID,
            MODEL_REVISION,
            dtype_name=DTYPE_NAME,
            attn_implementation=ATTN_IMPLEMENTATION,
        )
        _LOADED_REV = MODEL_REVISION
        RUN_CONFIG["load_meta"] = LOAD_META
        print("Model loaded:", LOAD_META, flush=True)

    PROCESSOR_META = inspect_processor_metadata(PROCESSOR)
    RUN_CONFIG["processor_metadata"] = PROCESSOR_META
    print("Processor metadata:", PROCESSOR_META, flush=True)
    print("Note: nominal_fps=2.0 reused from Stage 3A (does not preserve native phase duration).", flush=True)

    TOKEN_MAP = verify_diagnostic_token_boundaries(
        PROCESSOR,
        PLAN["calls"],
        PACK_DIR,
        model_or_config=MODEL,
        fps=NOMINAL_FPS,
    )
    print(f"Token boundaries verified for all {len(TOKEN_MAP)} diagnostic calls.", flush=True)

print("CELL_5_MODEL_AND_PREPROC_OK", flush=True)
''',
        ),
        _md_cell(
            "md_06",
            "## 6. Experiment D1 — Four Baseline Reproduction Calls & Stop/Go Check\n\n"
            "Reproduce two `PHASE_8` and two `CONTEXT_4S_8` baseline calls (covering both camera views) directly in this kernel, compare against the frozen Stage 3A baseline under predefined FP16 tolerances, and stop before running D2–D6 if a semantic flip or material drift occurs.",
        ),
        _code_cell(
            "code_06",
            '''# Cell 6 — Run D1 (4 calls) directly in kernel with live logs and stop/go check
from evi_vla.diagnostics.diagnostic_runner import (
    evaluate_d1_reproduction,
    execute_diagnostic_call,
    format_live_log_line,
    save_diagnostic_record,
)

for ck in PLAN["d1_keys"]:
    if ck in COMPLETED:
        print(f"[RESUME-SKIP] {ck} -> {COMPLETED[ck]['predicted_letter']}({COMPLETED[ck]['predicted_label']})", flush=True)
        continue
    call = PLAN["calls_by_key"][ck]
    rec = execute_diagnostic_call(
        MODEL, PROCESSOR, call, PACK_DIR, TOKEN_MAP[ck],
        fps=NOMINAL_FPS, supports_logits_to_keep=RUN_CONFIG["load_meta"]["supports_logits_to_keep"],
    )
    save_diagnostic_record(RUN_DIR, rec, call)
    COMPLETED[ck] = rec
    print(format_live_log_line(len(COMPLETED), PLAN["total_calls"], rec), flush=True)

D1_RECORDS = [COMPLETED[ck] for ck in PLAN["d1_keys"]]
D1_CHECK = evaluate_d1_reproduction(
    D1_RECORDS,
    BASELINE_DATA,
    tolerances=EMBEDDED_CONFIG["reproduction_tolerances_fp16"],
)
print("\\n=== D1 REPRODUCTION CHECK ===", flush=True)
for cmp_row in D1_CHECK["comparisons"]:
    print(
        f"  {cmp_row['source_condition']} {cmp_row['sample_id']} ({cmp_row['view_type']}): "
        f"base={cmp_row['baseline_letter']} repro={cmp_row['repro_letter']} | "
        f"max_dLogit={cmp_row['max_abs_logit_diff']:.4f} max_dProb={cmp_row['max_abs_prob_diff']:.4f} | "
        f"grid_ok={cmp_row['grid_match']} | {cmp_row['drift_category']}",
        flush=True,
    )
if not D1_CHECK["passed"]:
    raise RuntimeError(f"D1 reproduction STOP/GO FAILED: {D1_CHECK['blockers']}. Resolve before running D2-D6.")
print("REPRODUCTION_CHECK_OK", flush=True)
''',
        ),
        _md_cell(
            "md_07",
            "## 7. Switch (`RUN_REMAINING`) + Experiments D2 (Rotation) & D3 (Prompt Sensitivity)\n\n"
            "Set `RUN_REMAINING = True` after confirming `REPRODUCTION_CHECK_OK` above, then run Cells 7–10 to execute D2 (`24` calls), D3 (`24` calls), D4 (`48` calls), D5 (`12` calls), and D6 (`12` calls) with live per-call logs.",
        ),
        _code_cell(
            "code_07",
            '''# Cell 7 — Single continuation switch (default False) + D2 (24 calls) & D3 (24 calls)
RUN_REMAINING = False

if not D1_CHECK["passed"]:
    print("[BLOCKED] D1 reproduction check did not pass. Skipping D2 & D3.", flush=True)
elif ALL_COMPLETE:
    print("[SKIP] All 124 diagnostic calls already saved on Drive.", flush=True)
elif not RUN_REMAINING:
    print(
        f"[PAUSED] RUN_REMAINING is False ({len(COMPLETED)}/{PLAN['total_calls']} saved). "
        "Confirm REPRODUCTION_CHECK_OK above, then set RUN_REMAINING = True in Cell 7 and run Cells 7-10.",
        flush=True,
    )
else:
    for exp_name in ("D2", "D3"):
        exp_keys = [c.call_key for c in PLAN["calls"] if c.experiment == exp_name]
        skipped = 0
        for ck in exp_keys:
            if ck in COMPLETED:
                skipped += 1
                continue
            call = PLAN["calls_by_key"][ck]
            rec = execute_diagnostic_call(
                MODEL, PROCESSOR, call, PACK_DIR, TOKEN_MAP[ck],
                fps=NOMINAL_FPS, supports_logits_to_keep=RUN_CONFIG["load_meta"]["supports_logits_to_keep"],
            )
            save_diagnostic_record(RUN_DIR, rec, call)
            COMPLETED[ck] = rec
            print(format_live_log_line(len(COMPLETED), PLAN["total_calls"], rec), flush=True)
        print(f"--- {exp_name} group complete (skipped={skipped}, total_saved={len(COMPLETED)}/{PLAN['total_calls']}) ---", flush=True)
''',
        ),
        _md_cell(
            "md_08",
            "## 8. Experiment D4 — Independent Visual Grounding Probes (48 Calls)\n\n"
            "Ask four independent yes/no/cannot-determine visual grounding questions on each of the 12 `CONTEXT_4S_8` cases directly in this kernel (no answer chaining across probes).",
        ),
        _code_cell(
            "code_08",
            '''# Cell 8 — D4 independent visual grounding probes (48 calls)
if not D1_CHECK["passed"]:
    print("[BLOCKED] D1 reproduction check did not pass. Skipping D4.", flush=True)
elif ALL_COMPLETE:
    print("[SKIP] All 124 diagnostic calls already saved on Drive.", flush=True)
elif not RUN_REMAINING:
    print("[PAUSED] RUN_REMAINING is False. Skipping D4.", flush=True)
else:
    exp_keys = [c.call_key for c in PLAN["calls"] if c.experiment == "D4"]
    skipped = 0
    for ck in exp_keys:
        if ck in COMPLETED:
            skipped += 1
            continue
        call = PLAN["calls_by_key"][ck]
        rec = execute_diagnostic_call(
            MODEL, PROCESSOR, call, PACK_DIR, TOKEN_MAP[ck],
            fps=NOMINAL_FPS, supports_logits_to_keep=RUN_CONFIG["load_meta"]["supports_logits_to_keep"],
        )
        save_diagnostic_record(RUN_DIR, rec, call)
        COMPLETED[ck] = rec
        print(format_live_log_line(len(COMPLETED), PLAN["total_calls"], rec), flush=True)
    print(f"--- D4 group complete (skipped={skipped}, total_saved={len(COMPLETED)}/{PLAN['total_calls']}) ---", flush=True)
''',
        ),
        _md_cell(
            "md_09",
            "## 9. Experiments D5 (Repeated-Frame Control) & D6 (Shuffled Motion Control)\n\n"
            "Run the 12 repeated middle-frame controls (`D5_repeat`, frame index `3` repeated 8 times; donor swaps reuse baseline `E` with 0 extra GPU calls) and 12 deterministic shuffled-frame relative closing-motion probes (`D6`, seed `42`).",
        ),
        _code_cell(
            "code_09",
            '''# Cell 9 — D5 repeated-frame (12 calls) & D6 shuffled motion (12 calls)
if not D1_CHECK["passed"]:
    print("[BLOCKED] D1 reproduction check did not pass. Skipping D5 & D6.", flush=True)
elif ALL_COMPLETE:
    print("[SKIP] All 124 diagnostic calls already saved on Drive.", flush=True)
elif not RUN_REMAINING:
    print("[PAUSED] RUN_REMAINING is False. Skipping D5 & D6.", flush=True)
else:
    for exp_name in ("D5_repeat", "D6"):
        exp_keys = [c.call_key for c in PLAN["calls"] if c.experiment == exp_name]
        skipped = 0
        for ck in exp_keys:
            if ck in COMPLETED:
                skipped += 1
                continue
            call = PLAN["calls_by_key"][ck]
            rec = execute_diagnostic_call(
                MODEL, PROCESSOR, call, PACK_DIR, TOKEN_MAP[ck],
                fps=NOMINAL_FPS, supports_logits_to_keep=RUN_CONFIG["load_meta"]["supports_logits_to_keep"],
            )
            save_diagnostic_record(RUN_DIR, rec, call)
            COMPLETED[ck] = rec
            print(format_live_log_line(len(COMPLETED), PLAN["total_calls"], rec), flush=True)
        print(f"--- {exp_name} group complete (skipped={skipped}, total_saved={len(COMPLETED)}/{PLAN['total_calls']}) ---", flush=True)
''',
        ),
        _md_cell(
            "md_10",
            "## 10. Consolidated Analysis, Inline Plots, Report & Checksums\n\n"
            "Write all CSVs, figures, `collapse_diagnostic_report.md`, `diagnostic_predictions.jsonl`, `run_summary.json`, `provenance.json`, and `checksums.sha256` safely (handles partial completion without emitting false success markers).",
        ),
        _code_cell(
            "code_10",
            '''# Cell 10 — Consolidated reporting, inline figures, and honest completion markers
from evi_vla.diagnostics.diagnostic_reporting import write_diagnostic_outputs

REPORT_OUT = write_diagnostic_outputs(
    RUN_DIR,
    plan=PLAN,
    baseline_data=BASELINE_DATA,
    pair_metadata=PAIR_METADATA,
    completed=COMPLETED,
    d0=D0_RESULT,
    d1_check=D1_CHECK if "D1_CHECK" in globals() else None,
    run_config=RUN_CONFIG,
    processor_meta=PROCESSOR_META if "PROCESSOR_META" in globals() else None,
    runtime_info=RT_INFO,
    repeat_index=REPEAT_INDEX,
    generate_plots=True,
)
SUMMARY = REPORT_OUT["run_summary"]
print("Results directory:", RUN_DIR, flush=True)
print(f"Completed: {SUMMARY['completed_calls']}/{SUMMARY['expected_calls']} | by_exp={SUMMARY['completed_by_experiment']}", flush=True)
print(f"Total forward time: {SUMMARY['total_forward_sec']} s | Peak VRAM alloc/resv: {SUMMARY['peak_allocated_mib']} / {SUMMARY['peak_reserved_mib']} MiB", flush=True)
print("\\n=== HYPOTHESIS CATEGORIZATION ===", flush=True)
for h in SUMMARY["hypotheses"]:
    print(f"  - {h['cause']}: [{h['status']}] {h['evidence']}", flush=True)

# Display saved PNG figures inline when running inside Jupyter/Colab
try:
    from IPython.display import Image as IPyImage, display
    for fn in SUMMARY["figures_saved"]:
        fp = RUN_DIR / "figures" / fn
        if fp.is_file():
            display(IPyImage(filename=str(fp)))
except Exception:
    pass

for m in REPORT_OUT["markers"]:
    print(m, flush=True)
if not SUMMARY["complete"]:
    print(f"[PARTIAL] Completed {SUMMARY['completed_calls']}/{SUMMARY['expected_calls']} calls. DIAGNOSTIC_INFERENCE_124_OK NOT emitted.", flush=True)
''',
        ),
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
    nb = build_notebook_dict()
    OUT_NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    OUT_NOTEBOOK.write_bytes(raw_bytes)
    print(f"Wrote {OUT_NOTEBOOK} ({len(raw_bytes)} bytes, SHA-256={_sha256_bytes(raw_bytes)})")


if __name__ == "__main__":
    main()
