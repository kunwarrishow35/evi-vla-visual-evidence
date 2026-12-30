"""CLI entry point for running Stage 3A Qwen2.5-VL-3B zero-shot inference (Colab/GPU)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.zero_shot.archive import (  # noqa: E402
    EXPECTED_INFERENCE_ENTRIES,
    EXPECTED_INTERNAL_CHECKSUMS,
    INFERENCE_ZIP_NAME,
    PINNED_INFERENCE_ZIP_SHA256,
    ALLOWED_INFERENCE_NONFRAME_MEMBERS,
    extract_verified_zip,
    load_and_validate_inference_pack,
    safe_copy_archive_to_local,
    sha256_file,
    verify_archive_hash,
)
from evi_vla.zero_shot.persistence import (  # noqa: E402
    check_and_load_resume_state,
    rebuild_run_artifacts,
    record_error_entry,
    save_call_record,
    utc_now_iso,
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
    TARGET_TRANSFORMERS_VERSION,
    collect_runtime_info,
    detect_collapse_warning,
    execute_single_call,
    load_qwen_model_and_processor,
    resolve_immutable_revision,
    verify_all_token_boundaries,
)


def compute_zero_shot_code_hash(pkg_dir: Path) -> str:
    """Hash canonical inference-path module bytes (never includes scoring.py)."""
    parts: list[str] = []
    for name in ("__init__.py", "archive.py", "plan.py", "persistence.py", "qwen_runner.py"):
        fp = pkg_dir / name
        parts.append(f"{name}:{sha256_file(fp)}")
    import hashlib

    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def run_inference_pipeline(
    *,
    inference_zip: Path,
    sums_path: Path | None,
    work_dir: Path,
    run_dir: Path,
    model_id: str = DEFAULT_MODEL_ID,
    seed: int = DEFAULT_SEED,
    fps: float = NOMINAL_FPS,
    dtype_name: str = "float16",
    attn_implementation: str = "sdpa",
    run_remaining: bool = False,
    resume: bool = True,
    pinned_inference_sha256: str = PINNED_INFERENCE_ZIP_SHA256,
    zero_shot_pkg_dir: Path | None = None,
) -> dict[str, Any]:
    """End-to-end inference pipeline with smoke-first gating and atomic resume."""
    t_setup = time.perf_counter()
    rt_info = collect_runtime_info()
    if not rt_info["cuda_available"]:
        raise RuntimeError(
            "CUDA GPU is unavailable. Select a GPU runtime and rerun from the beginning."
        )

    hash_info = verify_archive_hash(
        inference_zip,
        sums_path=sums_path,
        expected_sums_name=INFERENCE_ZIP_NAME,
        pinned_sha256=pinned_inference_sha256,
    )
    local_zip = work_dir / INFERENCE_ZIP_NAME
    safe_copy_archive_to_local(inference_zip, local_zip, expected_sha256=hash_info["actual_sha256"])

    pack_dir = work_dir / "dev_v1"
    extract_verified_zip(
        local_zip,
        pack_dir,
        expected_sha256=hash_info["actual_sha256"],
        exact_allowlist=ALLOWED_INFERENCE_NONFRAME_MEMBERS,
        allow_inference_frames=True,
        expected_internal_checksums=EXPECTED_INTERNAL_CHECKSUMS,
        expected_file_count=EXPECTED_INFERENCE_ENTRIES,
        allow_reuse=True,
    )

    pack_data = load_and_validate_inference_pack(pack_dir)
    plan = build_experiment_plan(pack_data)

    # Check if run already complete without loading weights
    pkg_dir = zero_shot_pkg_dir or (SRC_DIR / "evi_vla" / "zero_shot")
    zs_sha = compute_zero_shot_code_hash(pkg_dir)

    if resume and (run_dir / "run_manifest.json").is_file():
        saved_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        pinned_rev = saved_manifest.get("run_identity", {}).get("model_revision")
    else:
        pinned_rev = None

    revision = resolve_immutable_revision(model_id, pinned_revision=pinned_rev)
    effective_settings = {
        "attn_implementation": attn_implementation,
        "batch_size": 1,
        "device_mode": "single_cuda_gpu",
        "do_sample_frames": False,
        "dtype": dtype_name,
        "nominal_fps": float(fps),
        "target_transformers_version": TARGET_TRANSFORMERS_VERSION,
        "trust_remote_code": False,
        "use_cache": False,
    }
    identity = build_run_identity(
        model_id=model_id,
        model_revision=revision,
        inference_zip_sha256=hash_info["actual_sha256"],
        prompt_hashes=pack_data["prompt_hashes"],
        renderer_code_sha256=pack_data["renderer_code_sha256"],
        zero_shot_code_sha256=zs_sha,
        effective_settings=effective_settings,
        library_versions=rt_info["versions"],
        seed=seed,
        roster_fingerprint=plan["roster_fingerprint"],
    )
    fp = compute_run_fingerprint(identity)
    state = check_and_load_resume_state(
        run_dir,
        plan,
        expected_fingerprint=fp if resume else None,
        expected_identity=identity if resume else None,
    )

    run_manifest = state["saved_manifest"] or {
        "created_at_utc": utc_now_iso(),
        "run_fingerprint": fp,
        "run_identity": identity,
        "hardware": rt_info,
        "setup_overhead_sec": None,
        "nominal_fps_note": (
            "All 8-frame sequences use explicit nominal playback cadence 2 fps; "
            "this normalizes playback time and does not reflect true phase duration."
        ),
    }

    if state["all_complete"]:
        res = rebuild_run_artifacts(
            run_dir, plan, run_manifest, state["completed_records"]
        )
        print(res["marker"] or res["status"])
        return res

    model, processor, load_meta = load_qwen_model_and_processor(
        model_id, revision, dtype_name=dtype_name, attn_implementation=attn_implementation
    )
    preflight = verify_all_token_boundaries(
        processor, plan["calls"], pack_dir, model_or_config=model, fps=fps
    )
    setup_overhead_sec = round(time.perf_counter() - t_setup, 3)
    if run_manifest.get("setup_overhead_sec") is None:
        run_manifest["setup_overhead_sec"] = setup_overhead_sec
    run_manifest["load_meta"] = load_meta
    run_manifest["preflight_summary"] = {
        "checked_calls": preflight["checked_calls"],
        "distinct_visual_tensors": preflight["distinct_visual_tensors"],
        "distinct_source_sequences": preflight["distinct_source_sequences"],
    }

    completed = dict(state["completed_records"])
    attempted = len(completed)
    errors = 0

    target_keys = list(plan["smoke_keys"])
    if run_remaining:
        target_keys.extend(plan["remaining_keys"])

    for ck in target_keys:
        if ck in completed:
            continue
        call = plan["calls_by_key"][ck]
        attempted += 1
        try:
            rec = execute_single_call(
                model,
                processor,
                call,
                pack_dir,
                preflight["token_map"][ck],
                fps=fps,
                supports_logits_to_keep=load_meta["supports_logits_to_keep"],
            )
            save_call_record(run_dir, rec, call)
            completed[ck] = rec
            rebuild_run_artifacts(
                run_dir,
                plan,
                run_manifest,
                completed,
                attempted_forwards=attempted,
                error_count=errors,
            )
            print(
                f"[{len(completed):02d}/49] {call.condition} {call.sample_id} -> "
                f"{rec['predicted_letter']} (fwd={rec['forward_sec']:.3f}s)"
            )
        except Exception as exc:
            errors += 1
            record_error_entry(run_dir, {
                "call_key": ck,
                "condition": call.condition,
                "sample_id": call.sample_id,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            })
            rebuild_run_artifacts(
                run_dir,
                plan,
                run_manifest,
                completed,
                attempted_forwards=attempted,
                error_count=errors,
            )
            raise

    final = rebuild_run_artifacts(
        run_dir,
        plan,
        run_manifest,
        completed,
        attempted_forwards=attempted,
        error_count=errors,
    )
    collapse = detect_collapse_warning(list(completed.values()))
    final["collapse_warnings"] = collapse
    if final["marker"]:
        print(final["marker"])
    return final


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Stage 3A Qwen2.5-VL-3B zero-shot inference.")
    ap.add_argument("--inference-zip", type=Path, required=True)
    ap.add_argument("--sums", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--fps", type=float, default=NOMINAL_FPS)
    ap.add_argument("--run-remaining", action="store_true")
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()

    res = run_inference_pipeline(
        inference_zip=args.inference_zip,
        sums_path=args.sums,
        work_dir=args.work_dir,
        run_dir=args.run_dir,
        model_id=args.model_id,
        seed=args.seed,
        fps=args.fps,
        run_remaining=args.run_remaining,
        resume=not args.no_resume,
    )
    print(json.dumps({"status": res["status"], "completed_calls": res["completed_calls"]}))


if __name__ == "__main__":
    main()
