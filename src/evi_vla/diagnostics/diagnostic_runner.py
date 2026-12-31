"""Kernel-direct Qwen2.5-VL diagnostic runner, D1 stop/go check, and atomic resume.

Reuses ``evi_vla.zero_shot`` utilities cleanly without duplicating Stage 3A.
All heavy ML imports remain lazy so CPU-only tests require zero GPU libraries.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from evi_vla.zero_shot.persistence import (
    atomic_write_json,
    atomic_write_text,
    diff_identities,
    utc_now_iso,
)
from evi_vla.zero_shot.plan import NOMINAL_FPS
from evi_vla.zero_shot.qwen_runner import (
    _move_inputs_to_device,
    _to_int_list,
    detect_video_processor_kwargs,
    inspect_and_validate_inputs,
    score_next_token_logits,
)

from .diagnostic_plan import EXPECTED_TOTAL_DIAGNOSTIC_CALLS, DiagnosticCall
from .visual_controls import load_control_video_array_rgb

DEFAULT_FP16_TOLERANCES: dict[str, Any] = {
    "small_logit_abs_diff": 0.05,
    "material_logit_abs_diff": 0.25,
    "small_prob_abs_diff": 0.01,
    "material_prob_abs_diff": 0.05,
    "require_exact_predicted_letter": True,
    "require_exact_token_counts": True,
    "require_exact_video_grid": True,
}


def compute_diagnostics_code_hash(zero_shot_dir: Path, diagnostics_dir: Path) -> str:
    parts: list[str] = []
    for label, d, names in (
        ("zero_shot", zero_shot_dir, ("__init__.py", "archive.py", "plan.py", "persistence.py", "qwen_runner.py")),
        (
            "diagnostics",
            diagnostics_dir,
            (
                "__init__.py",
                "collapse_analysis.py",
                "diagnostic_prompts.py",
                "visual_controls.py",
                "diagnostic_plan.py",
                "diagnostic_runner.py",
                "diagnostic_reporting.py",
            ),
        ),
    ):
        for n in names:
            fp = d / n
            h = hashlib.sha256(fp.read_bytes()).hexdigest()
            parts.append(f"{label}/{n}:{h}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def inspect_processor_metadata(processor: Any) -> dict[str, Any]:
    """Capture processor class, image/video processor classes, and fast/slow configuration."""
    ip = getattr(processor, "image_processor", None)
    vp = getattr(processor, "video_processor", None)
    tok = getattr(processor, "tokenizer", None)
    return {
        "processor_class": type(processor).__name__,
        "image_processor_class": type(ip).__name__ if ip is not None else None,
        "image_processor_is_fast": getattr(ip, "is_fast", None) if ip is not None else None,
        "video_processor_class": type(vp).__name__ if vp is not None else None,
        "video_processor_is_fast": getattr(vp, "is_fast", None) if vp is not None else None,
        "tokenizer_class": type(tok).__name__ if tok is not None else None,
        "tokenizer_is_fast": getattr(tok, "is_fast", None) if tok is not None else None,
    }


def _build_messages(call: DiagnosticCall) -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": call.system_prompt},
        {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": call.user_prompt}]},
    ]


def _run_processor_for_diagnostic(
    processor: Any,
    call: DiagnosticCall,
    video_arr: Any,
    *,
    text_suffix: str = "",
    fps: float = NOMINAL_FPS,
) -> tuple[dict[str, Any], str]:
    text = processor.apply_chat_template(
        _build_messages(call), tokenize=False, add_generation_prompt=True
    )
    if text_suffix:
        text = text + text_suffix
    video_kwargs = detect_video_processor_kwargs(processor, fps=fps)
    inputs = processor(
        text=[text],
        videos=[video_arr],
        padding=False,
        return_tensors="pt",
        **video_kwargs,
    )
    return dict(inputs), text


def _make_minimal_compat_call(call: DiagnosticCall) -> Any:
    """Tiny adapter object exposing fields needed by Stage 3A ``inspect_and_validate_inputs``."""
    from types import SimpleNamespace

    return SimpleNamespace(call_key=call.call_key, include_frames=True)


def verify_diagnostic_token_boundaries(
    processor: Any,
    calls: list[DiagnosticCall],
    pack_dir: Path | str,
    *,
    model_or_config: Any = None,
    fps: float = NOMINAL_FPS,
) -> dict[str, dict[str, int]]:
    """Verify exact +1 distinct token at assistant boundary for every unique prompt template."""
    # Cache video array by sample_id for fast chronological prompt verification
    token_by_prompt: dict[tuple[str, str, tuple[str, ...]], dict[str, int]] = {}
    token_map: dict[str, dict[str, int]] = {}
    tok = getattr(processor, "tokenizer", processor)

    sample_video_cache: dict[str, Any] = {}
    for call in calls:
        pkey = (call.system_prompt, call.user_prompt, call.allowed_choices)
        if pkey in token_by_prompt:
            token_map[call.call_key] = dict(token_by_prompt[pkey])
            continue
        if call.sample_id not in sample_video_cache:
            sample_video_cache[call.sample_id] = load_control_video_array_rgb(
                pack_dir,
                call.frame_rel_paths,
                control_mode=call.control_mode,
                repeat_index=call.repeat_index if call.repeat_index is not None else 3,
                frame_permutation=list(call.frame_permutation) if call.frame_permutation is not None else None,
            )["video"]
        varr = sample_video_cache[call.sample_id]
        base_inputs, _ = _run_processor_for_diagnostic(processor, call, varr, text_suffix="", fps=fps)
        inspect_and_validate_inputs(base_inputs, _make_minimal_compat_call(call), processor, model_or_config=model_or_config)
        base_ids = _to_int_list(base_inputs["input_ids"])

        cids: dict[str, int] = {}
        seen: dict[int, str] = {}
        for ch in call.allowed_choices:
            ext_inputs, _ = _run_processor_for_diagnostic(processor, call, varr, text_suffix=ch, fps=fps)
            ext_ids = _to_int_list(ext_inputs["input_ids"])
            if len(ext_ids) != len(base_ids) + 1 or ext_ids[:-1] != base_ids:
                piece = tok.decode(ext_ids[len(base_ids):]) if hasattr(tok, "decode") else "?"
                raise ValueError(
                    f"Diagnostic token boundary FAILED for {call.call_key} choice {ch!r}: "
                    f"base_len={len(base_ids)}, ext_len={len(ext_ids)}, decoded={piece!r}"
                )
            tid = int(ext_ids[-1])
            if tid in seen:
                raise ValueError(
                    f"Duplicate choice token ID {tid} for {call.call_key}: {seen[tid]!r} vs {ch!r}"
                )
            seen[tid] = ch
            cids[ch] = tid
        token_by_prompt[pkey] = cids
        token_map[call.call_key] = dict(cids)
    return token_map


def validate_diagnostic_record(record: dict[str, Any], expected: DiagnosticCall) -> dict[str, Any]:
    """Validate one persisted diagnostic prediction record strictly against its planned call."""
    if not isinstance(record, dict):
        raise ValueError("Diagnostic record must be a JSON object")
    required = {
        "call_key", "call_index", "experiment", "variant", "pair_id", "sample_id",
        "source_condition", "control_mode", "status", "allowed_choices", "choice_token_ids",
        "raw_choice_logits", "normalized_choice_scores", "predicted_letter", "predicted_label",
        "top2_prob_margin", "top2_logit_margin", "unconstrained_top_token_id",
        "unconstrained_top_in_allowed", "image_count", "prompt_token_count",
        "visual_token_count", "processing_sec", "forward_sec", "total_call_sec",
        "peak_allocated_mib", "peak_reserved_mib",
    }
    missing = required - set(record.keys())
    if missing:
        raise ValueError(f"Missing keys in diagnostic record {expected.call_key}: {sorted(missing)}")
    if record["call_key"] != expected.call_key or record["status"] != "OK":
        raise ValueError(f"Identity/status mismatch for {expected.call_key}")
    if record["experiment"] != expected.experiment or record["variant"] != expected.variant:
        raise ValueError(f"Experiment/variant mismatch for {expected.call_key}")
    if record["sample_id"] != expected.sample_id or record["control_mode"] != expected.control_mode:
        raise ValueError(f"sample_id/control_mode mismatch for {expected.call_key}")
    if int(record["image_count"]) != 8:
        raise ValueError(f"Expected image_count=8 for {expected.call_key}, got {record['image_count']}")
    if record["predicted_letter"] not in expected.allowed_choices:
        raise ValueError(f"Invalid predicted_letter for {expected.call_key}: {record['predicted_letter']!r}")
    exp_label = expected.mapping_dict[record["predicted_letter"]]
    if record["predicted_label"] != exp_label:
        raise ValueError(f"predicted_label mismatch for {expected.call_key}: {record['predicted_label']!r} != {exp_label!r}")
    prob_sum = 0.0
    for ch in expected.allowed_choices:
        lv = float(record["raw_choice_logits"][ch])
        pv = float(record["normalized_choice_scores"][ch])
        if not math.isfinite(lv) or not math.isfinite(pv) or pv < 0.0 or pv > 1.000001:
            raise ValueError(f"Invalid logit/prob in {expected.call_key} choice {ch!r}")
        prob_sum += pv
    if abs(prob_sum - 1.0) > 1e-3:
        raise ValueError(f"Probabilities do not sum to 1 for {expected.call_key}: {prob_sum}")
    return record


def load_diagnostic_resume_state(
    run_dir: Path | str,
    plan: dict[str, Any],
    *,
    expected_fingerprint: str | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct validated progress strictly from ``records/*.json`` and reject incompatibilities."""
    rdir = Path(run_dir)
    calls_by_key: dict[str, DiagnosticCall] = plan["calls_by_key"]
    cfg_path = rdir / "experiment_config.json"
    records_dir = rdir / "records"

    saved_cfg: dict[str, Any] | None = None
    if cfg_path.is_file():
        saved_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        saved_fp = saved_cfg.get("run_fingerprint")
        if expected_fingerprint is not None and saved_fp != expected_fingerprint:
            diffs = (
                diff_identities(expected_identity or {}, saved_cfg.get("run_identity", {}))
                if expected_identity is not None
                else ["run_fingerprint"]
            )
            raise RuntimeError(
                f"Incompatible diagnostic resume blocked for {rdir}: saved fingerprint {saved_fp} != "
                f"current {expected_fingerprint}. Differing fields: {diffs}. Use a new RUN_ID."
            )

    completed: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, str]] = []
    if records_dir.is_dir():
        for fp in sorted(records_dir.iterdir()):
            if not fp.is_file() or fp.suffix != ".json" or fp.name.endswith(".tmp"):
                continue
            try:
                rec = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                rejected.append({"file": fp.name, "reason": f"json_error: {exc}"})
                continue
            ck = rec.get("call_key", "")
            if ck not in calls_by_key:
                rejected.append({"file": fp.name, "reason": f"off_roster_key: {ck}"})
                continue
            if fp.name != f"{ck}.json":
                rejected.append({"file": fp.name, "reason": f"stale_filename_for: {ck}"})
                continue
            if ck in completed:
                rejected.append({"file": fp.name, "reason": f"duplicate_key: {ck}"})
                continue
            try:
                completed[ck] = validate_diagnostic_record(rec, calls_by_key[ck])
            except Exception as exc:
                rejected.append({"file": fp.name, "reason": f"validation_error: {exc}"})

    if rejected:
        raise RuntimeError(f"Invalid/duplicate/stale diagnostic records detected in {records_dir}: {rejected}")

    pending_keys = [c.call_key for c in plan["calls"] if c.call_key not in completed]
    return {
        "saved_config": saved_cfg,
        "completed_records": completed,
        "completed_count": len(completed),
        "pending_keys": pending_keys,
        "pending_count": len(pending_keys),
        "all_complete": len(completed) == EXPECTED_TOTAL_DIAGNOSTIC_CALLS and not pending_keys,
    }


def save_diagnostic_record(run_dir: Path | str, record: dict[str, Any], call: DiagnosticCall) -> Path:
    validate_diagnostic_record(record, call)
    target = Path(run_dir) / "records" / f"{call.call_key}.json"
    atomic_write_json(target, record)
    return target


def execute_diagnostic_call(
    model: Any,
    processor: Any,
    call: DiagnosticCall,
    pack_dir: Path | str,
    choice_token_ids: dict[str, int],
    *,
    fps: float = NOMINAL_FPS,
    supports_logits_to_keep: bool = True,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Execute one independent single-turn diagnostic forward pass in the current kernel."""
    t_total_0 = time.perf_counter()
    if torch_module is None:
        import torch as torch_module  # type: ignore[no-redef]

    first_p = next(model.parameters(), None) if hasattr(model, "parameters") else None
    device = str(first_p.device) if first_p is not None and hasattr(first_p, "device") else "cpu"
    float_dtype = getattr(torch_module, "float16", None)
    use_cuda = device.startswith("cuda") and bool(
        getattr(torch_module, "cuda", None) and torch_module.cuda.is_available()
    )

    t_proc_0 = time.perf_counter()
    vinfo = load_control_video_array_rgb(
        pack_dir,
        call.frame_rel_paths,
        control_mode=call.control_mode,
        repeat_index=call.repeat_index if call.repeat_index is not None else 3,
        frame_permutation=list(call.frame_permutation) if call.frame_permutation is not None else None,
    )
    raw_inputs, _ = _run_processor_for_diagnostic(processor, call, vinfo["video"], text_suffix="", fps=fps)
    diag = inspect_and_validate_inputs(
        raw_inputs, _make_minimal_compat_call(call), processor, model_or_config=model
    )
    proc_sec = time.perf_counter() - t_proc_0

    inputs_dev = _move_inputs_to_device(raw_inputs, device, float_dtype) if use_cuda else raw_inputs
    fwd_kwargs = dict(inputs_dev)
    fwd_kwargs["use_cache"] = False
    if supports_logits_to_keep:
        fwd_kwargs["logits_to_keep"] = 1

    if use_cuda:
        torch_module.cuda.reset_peak_memory_stats(0)
        torch_module.cuda.synchronize(0)
    t_fwd_0 = time.perf_counter()
    ctx = torch_module.inference_mode() if hasattr(torch_module, "inference_mode") else torch_module.no_grad()
    with ctx:
        outputs = model(**fwd_kwargs)
    if use_cuda:
        torch_module.cuda.synchronize(0)
    fwd_sec = time.perf_counter() - t_fwd_0

    peak_alloc = float(torch_module.cuda.max_memory_allocated(0)) / (1024 ** 2) if use_cuda else 0.0
    peak_resv = float(torch_module.cuda.max_memory_reserved(0)) / (1024 ** 2) if use_cuda else 0.0

    logits = getattr(outputs, "logits", outputs["logits"] if isinstance(outputs, dict) else None)
    if logits is None:
        raise ValueError(f"Model output missing logits for {call.call_key}")
    scored = score_next_token_logits(logits[0, -1, :], choice_token_ids, call.allowed_choices)
    total_sec = time.perf_counter() - t_total_0

    return {
        "call_key": call.call_key,
        "call_index": call.call_index,
        "experiment": call.experiment,
        "variant": call.variant,
        "pair_id": call.pair_id,
        "sample_id": call.sample_id,
        "source_condition": call.source_condition,
        "view_type": call.view_type,
        "control_mode": call.control_mode,
        "frame_indices_used": vinfo["frame_indices_used"],
        "video_source_sha256": vinfo["video_source_sha256"],
        "status": "OK",
        "allowed_choices": list(call.allowed_choices),
        "letter_to_label": call.mapping_dict,
        "choice_token_ids": {k: int(v) for k, v in choice_token_ids.items()},
        **scored,
        "predicted_label": call.mapping_dict[scored["predicted_letter"]],
        "image_count": 8,
        "prompt_token_count": int(diag["prompt_token_count"]),
        "visual_token_count": int(diag["visual_token_count"]),
        "video_grid_thw": diag["video_grid_thw"],
        "pixel_values_videos_shape": diag["pixel_values_videos_shape"],
        "second_per_grid_ts": diag["second_per_grid_ts"],
        "visual_tensor_digest": diag["visual_tensor_digest"],
        "processing_sec": round(proc_sec, 6),
        "forward_sec": round(fwd_sec, 6),
        "total_call_sec": round(total_sec, 6),
        "peak_allocated_mib": round(peak_alloc, 3),
        "peak_reserved_mib": round(peak_resv, 3),
    }


def evaluate_d1_reproduction(
    d1_records: list[dict[str, Any]],
    baseline_data: dict[str, Any],
    *,
    tolerances: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare D1 reproduction calls against frozen Stage 3A baseline with FP16 tolerance tiers."""
    tols = tolerances or DEFAULT_FP16_TOLERANCES
    small_l = float(tols["small_logit_abs_diff"])
    mat_l = float(tols["material_logit_abs_diff"])
    small_p = float(tols["small_prob_abs_diff"])
    mat_p = float(tols["material_prob_abs_diff"])

    comparisons: list[dict[str, Any]] = []
    blockers: list[str] = []
    for rec in d1_records:
        bkey = (rec["source_condition"], rec["sample_id"])
        if bkey not in baseline_data["by_cond_id"]:
            blockers.append(f"Missing baseline record for {bkey}")
            continue
        base = baseline_data["by_cond_id"][bkey]
        letter_match = rec["predicted_letter"] == base["predicted_letter"]
        tok_match = (
            rec["prompt_token_count"] == base["prompt_token_count"]
            and rec["visual_token_count"] == base["visual_token_count"]
        )
        grid_match = rec.get("video_grid_thw") == base.get("video_grid_thw")
        max_l_diff = max(abs(float(rec["raw_choice_logits"][c]) - float(base["raw_choice_logits"][c])) for c in ("A", "B", "C"))
        max_p_diff = max(abs(float(rec["normalized_choice_scores"][c]) - float(base["normalized_choice_scores"][c])) for c in ("A", "B", "C"))

        if not letter_match:
            drift = "SEMANTIC_CLASS_CHANGED"
            blockers.append(f"{rec['call_key']}: predicted_letter {rec['predicted_letter']} != baseline {base['predicted_letter']}")
        elif not tok_match or not grid_match:
            drift = "PREPROCESSING_MISMATCH"
            blockers.append(f"{rec['call_key']}: token/grid mismatch vs baseline")
        elif max_l_diff > mat_l or max_p_diff > mat_p:
            drift = "MATERIAL_NUMERICAL_DRIFT"
            blockers.append(
                f"{rec['call_key']}: material drift max_logit_diff={max_l_diff:.4f}, max_prob_diff={max_p_diff:.4f}"
            )
        elif max_l_diff > small_l or max_p_diff > small_p:
            drift = "SMALL_FP16_DRIFT"
        else:
            drift = "EXACT_OR_NEGLIGIBLE"

        comparisons.append({
            "call_key": rec["call_key"],
            "source_condition": rec["source_condition"],
            "sample_id": rec["sample_id"],
            "view_type": rec.get("view_type", ""),
            "baseline_letter": base["predicted_letter"],
            "repro_letter": rec["predicted_letter"],
            "letter_match": letter_match,
            "prompt_tokens_match": rec["prompt_token_count"] == base["prompt_token_count"],
            "visual_tokens_match": rec["visual_token_count"] == base["visual_token_count"],
            "grid_match": grid_match,
            "max_abs_logit_diff": round(max_l_diff, 6),
            "max_abs_prob_diff": round(max_p_diff, 6),
            "baseline_fwd_sec": base.get("forward_sec"),
            "repro_fwd_sec": rec.get("forward_sec"),
            "drift_category": drift,
        })

    passed = (len(d1_records) == 4) and not blockers
    return {
        "passed": passed,
        "marker": "REPRODUCTION_CHECK_OK" if passed else None,
        "checked_calls": len(comparisons),
        "tolerances": tols,
        "comparisons": comparisons,
        "blockers": blockers,
    }


def format_live_log_line(done_count: int, total_count: int, rec: dict[str, Any]) -> str:
    """Format one concise single-line progress log for live Colab display."""
    return (
        f"[{done_count:03d}/{total_count:03d}] {rec['experiment']:9s} | "
        f"var={rec['variant']} | case={rec['sample_id']} | "
        f"pred={rec['predicted_letter']}({rec['predicted_label']}) | "
        f"margin={float(rec['top2_prob_margin']):.3f} | "
        f"fwd={float(rec['forward_sec']):.2f}s | "
        f"VRAM={float(rec['peak_allocated_mib']):.0f}MiB"
    )
