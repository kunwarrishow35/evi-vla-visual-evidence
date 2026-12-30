"""Atomic Drive-safe persistence, strict resume reconstruction, and prediction freezing."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .plan import (
    CONDITIONS_ORDER,
    EXPECTED_TOTAL_CALLS,
    VERIFICATION_STANCE_MAP,
    ExperimentCall,
    make_call_key,
)

FORBIDDEN_RECORD_KEYS = frozenset({
    "correct_answer",
    "ground_truth",
    "normalized_answer_key",
    "normalized_answer_text",
    "scenario_key",
    "source_sample_id",
    "scene_kind",
    "reference_answer",
})

REQUIRED_RECORD_KEYS = frozenset({
    "call_key",
    "call_index",
    "condition",
    "sample_id",
    "task_type",
    "temporal_variant",
    "include_frames",
    "status",
    "allowed_choices",
    "choice_token_ids",
    "raw_choice_logits",
    "normalized_choice_scores",
    "predicted_letter",
    "top2_prob_margin",
    "top2_logit_margin",
    "unconstrained_top_token_id",
    "unconstrained_top_in_allowed",
    "image_count",
    "prompt_token_count",
    "visual_token_count",
    "processing_sec",
    "forward_sec",
    "total_call_sec",
    "peak_allocated_mib",
    "peak_reserved_mib",
})

CSV_COLUMNS = (
    "call_index",
    "call_key",
    "condition",
    "sample_id",
    "task_type",
    "temporal_variant",
    "include_frames",
    "status",
    "allowed_choices",
    "predicted_letter",
    "predicted_stance",
    "top2_prob_margin",
    "top2_logit_margin",
    "unconstrained_top_token_id",
    "unconstrained_top_in_allowed",
    "raw_choice_logits_json",
    "normalized_choice_scores_json",
    "image_count",
    "prompt_token_count",
    "visual_token_count",
    "processing_sec",
    "forward_sec",
    "total_call_sec",
    "peak_allocated_mib",
    "peak_reserved_mib",
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(
    target: Path | str,
    payload: bytes,
    *,
    retries: int = 3,
    backoff_sec: float = 0.25,
) -> str:
    """Write ``payload`` to a sibling temp file, fsync, close, replace, and verify SHA-256."""
    dst = Path(target)
    dst.parent.mkdir(parents=True, exist_ok=True)
    expected_sha = _sha256_bytes(payload)
    last_err: Exception | None = None

    for attempt in range(1, retries + 1):
        tmp_path: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(
                prefix=f".{dst.name}.",
                suffix=".tmp",
                dir=str(dst.parent),
            )
            tmp_path = Path(tmp_name)
            with os.fdopen(fd, "wb") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, dst)
            tmp_path = None
            verify_sha = _sha256_file(dst)
            if verify_sha != expected_sha:
                raise IOError(
                    f"Read-back SHA-256 mismatch for {dst}: expected={expected_sha}, actual={verify_sha}"
                )
            return expected_sha
        except Exception as exc:
            last_err = exc
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            if attempt < retries:
                time.sleep(backoff_sec * attempt)
    raise RuntimeError(f"Failed atomic write after {retries} retries for {dst}: {last_err}") from last_err


def atomic_write_text(
    target: Path | str,
    text: str,
    *,
    retries: int = 3,
    backoff_sec: float = 0.25,
) -> str:
    return atomic_write_bytes(target, text.encode("utf-8"), retries=retries, backoff_sec=backoff_sec)


def atomic_write_json(
    target: Path | str,
    obj: Any,
    *,
    retries: int = 3,
    backoff_sec: float = 0.25,
) -> str:
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(target, text, retries=retries, backoff_sec=backoff_sec)


def validate_call_record(record: dict[str, Any], expected: ExperimentCall) -> dict[str, Any]:
    """Strictly validate one per-call prediction record against its planned ExperimentCall."""
    if not isinstance(record, dict):
        raise ValueError("Call record must be a JSON object")
    leaked = set(record.keys()) & FORBIDDEN_RECORD_KEYS
    if leaked:
        raise ValueError(f"Forbidden private keys present in record: {sorted(leaked)}")
    missing = REQUIRED_RECORD_KEYS - set(record.keys())
    if missing:
        raise ValueError(f"Missing required keys in record {expected.call_key}: {sorted(missing)}")

    if record["condition"] != expected.condition or record["sample_id"] != expected.sample_id:
        raise ValueError(
            f"Record identity mismatch: got=({record['condition']!r}, {record['sample_id']!r}), "
            f"expected=({expected.condition!r}, {expected.sample_id!r})"
        )
    if record["call_key"] != expected.call_key:
        raise ValueError(f"Record call_key mismatch: {record['call_key']!r} != {expected.call_key!r}")
    if record["status"] != "OK":
        raise ValueError(f"Non-OK record status for {expected.call_key}: {record['status']!r}")
    if list(record["allowed_choices"]) != list(expected.allowed_choices):
        raise ValueError(
            f"allowed_choices mismatch for {expected.call_key}: "
            f"{record['allowed_choices']!r} != {list(expected.allowed_choices)!r}"
        )
    expected_img_count = 8 if expected.include_frames else 0
    if int(record["image_count"]) != expected_img_count:
        raise ValueError(
            f"image_count mismatch for {expected.call_key}: {record['image_count']} != {expected_img_count}"
        )
    if record["predicted_letter"] not in expected.allowed_choices:
        raise ValueError(
            f"predicted_letter {record['predicted_letter']!r} not in allowed {expected.allowed_choices!r}"
        )

    raw_logits = record["raw_choice_logits"]
    norm_scores = record["normalized_choice_scores"]
    token_ids = record["choice_token_ids"]
    for label, d in (
        ("raw_choice_logits", raw_logits),
        ("normalized_choice_scores", norm_scores),
        ("choice_token_ids", token_ids),
    ):
        if not isinstance(d, dict) or set(d.keys()) != set(expected.allowed_choices):
            raise ValueError(f"{label} keys mismatch for {expected.call_key}")

    for ch in expected.allowed_choices:
        lv = float(raw_logits[ch])
        pv = float(norm_scores[ch])
        if not math.isfinite(lv):
            raise ValueError(f"Non-finite logit for {expected.call_key} choice {ch}: {lv!r}")
        if not math.isfinite(pv) or pv < 0.0 or pv > 1.000001:
            raise ValueError(f"Invalid normalized score for {expected.call_key} choice {ch}: {pv!r}")
        if not isinstance(token_ids[ch], int) or isinstance(token_ids[ch], bool):
            raise ValueError(f"Invalid token_id for {expected.call_key} choice {ch}: {token_ids[ch]!r}")

    prob_sum = sum(float(norm_scores[ch]) for ch in expected.allowed_choices)
    if abs(prob_sum - 1.0) > 1e-3:
        raise ValueError(f"normalized_choice_scores do not sum to 1 for {expected.call_key}: {prob_sum}")

    if not isinstance(record["unconstrained_top_token_id"], int) or isinstance(
        record["unconstrained_top_token_id"], bool
    ):
        raise ValueError(f"Invalid unconstrained_top_token_id for {expected.call_key}")
    if not isinstance(record["unconstrained_top_in_allowed"], bool):
        raise ValueError(f"Invalid unconstrained_top_in_allowed for {expected.call_key}")

    return record


def diff_identities(expected_id: dict[str, Any], saved_id: dict[str, Any]) -> list[str]:
    """Return sorted dotted field names where two run identities differ."""
    diffs: list[str] = []
    all_keys = sorted(set(expected_id.keys()) | set(saved_id.keys()))
    for k in all_keys:
        if expected_id.get(k) != saved_id.get(k):
            diffs.append(k)
    return diffs


def check_and_load_resume_state(
    run_dir: Path | str,
    plan: dict[str, Any],
    *,
    expected_fingerprint: str | None = None,
    expected_identity: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconstruct validated progress strictly from ``records/*.json`` and block incompatible resumes."""
    rdir = Path(run_dir)
    calls_by_key: dict[str, ExperimentCall] = plan["calls_by_key"]
    manifest_path = rdir / "run_manifest.json"
    records_dir = rdir / "records"

    saved_manifest: dict[str, Any] | None = None
    if manifest_path.is_file():
        saved_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        saved_fp = saved_manifest.get("run_fingerprint")
        if expected_fingerprint is not None and saved_fp != expected_fingerprint:
            diff_fields = (
                diff_identities(expected_identity or {}, saved_manifest.get("run_identity", {}))
                if expected_identity is not None
                else ["run_fingerprint"]
            )
            raise RuntimeError(
                f"Incompatible resume blocked for {rdir}: saved fingerprint {saved_fp} != "
                f"current {expected_fingerprint}. Differing fields: {diff_fields}. "
                f"Use a new RUN_ID instead of overwriting existing results."
            )

    completed: dict[str, dict[str, Any]] = {}
    rejected: list[dict[str, str]] = []
    if records_dir.is_dir():
        for fp in sorted(records_dir.iterdir()):
            if not fp.is_file():
                continue
            if fp.suffix != ".json" or fp.name.endswith(".tmp"):
                continue
            try:
                rec = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                rejected.append({"file": fp.name, "reason": f"json_decode_error: {exc}"})
                continue
            ck = rec.get("call_key")
            if not ck:
                ck = make_call_key(str(rec.get("condition", "")), str(rec.get("sample_id", "")))
            if ck not in calls_by_key:
                rejected.append({"file": fp.name, "reason": f"off_roster_key: {ck}"})
                continue
            expected_filename = f"{ck}.json"
            if fp.name != expected_filename:
                rejected.append({"file": fp.name, "reason": f"stale_or_mismatched_filename_for: {ck}"})
                continue
            if ck in completed:
                rejected.append({"file": fp.name, "reason": f"duplicate_key: {ck}"})
                continue
            try:
                validated = validate_call_record(rec, calls_by_key[ck])
            except Exception as exc:
                rejected.append({"file": fp.name, "reason": f"validation_error: {exc}"})
                continue
            completed[ck] = validated

    if rejected:
        raise RuntimeError(
            f"Found invalid/duplicate/stale/off-roster record(s) in {records_dir}: {rejected}"
        )

    pending_keys = [c.call_key for c in plan["calls"] if c.call_key not in completed]
    return {
        "run_dir": rdir,
        "saved_manifest": saved_manifest,
        "completed_records": completed,
        "completed_keys": sorted(completed.keys()),
        "pending_keys": pending_keys,
        "completed_count": len(completed),
        "pending_count": len(pending_keys),
        "all_complete": len(completed) == EXPECTED_TOTAL_CALLS and not pending_keys,
    }


def save_call_record(
    run_dir: Path | str,
    record: dict[str, Any],
    expected_call: ExperimentCall,
    *,
    retries: int = 3,
) -> Path:
    """Validate and atomically persist a single completed logical call under ``records/``."""
    validate_call_record(record, expected_call)
    target = Path(run_dir) / "records" / f"{expected_call.call_key}.json"
    atomic_write_json(target, record, retries=retries)
    return target


def record_error_entry(
    run_dir: Path | str,
    entry: dict[str, Any],
    *,
    retries: int = 3,
) -> Path:
    """Persist an error entry safely to ``errors.jsonl`` via atomic rewrite."""
    err_path = Path(run_dir) / "errors.jsonl"
    existing = err_path.read_text(encoding="utf-8") if err_path.is_file() else ""
    line = json.dumps({**entry, "recorded_at_utc": utc_now_iso()}, sort_keys=True, ensure_ascii=False)
    new_content = (existing.rstrip("\n") + "\n" if existing.strip() else "") + line + "\n"
    atomic_write_text(err_path, new_content, retries=retries)
    return err_path


def _build_csv_bytes(ordered_records: list[dict[str, Any]]) -> bytes:
    import io

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS, lineterminator="\n")
    writer.writeheader()
    for rec in ordered_records:
        stance = (
            VERIFICATION_STANCE_MAP.get(rec["predicted_letter"], "")
            if rec["task_type"] == "hypothesis_verification"
            else ""
        )
        writer.writerow({
            "call_index": rec["call_index"],
            "call_key": rec["call_key"],
            "condition": rec["condition"],
            "sample_id": rec["sample_id"],
            "task_type": rec["task_type"],
            "temporal_variant": rec["temporal_variant"],
            "include_frames": rec["include_frames"],
            "status": rec["status"],
            "allowed_choices": "|".join(rec["allowed_choices"]),
            "predicted_letter": rec["predicted_letter"],
            "predicted_stance": stance,
            "top2_prob_margin": f"{float(rec['top2_prob_margin']):.6f}",
            "top2_logit_margin": f"{float(rec['top2_logit_margin']):.6f}",
            "unconstrained_top_token_id": rec["unconstrained_top_token_id"],
            "unconstrained_top_in_allowed": rec["unconstrained_top_in_allowed"],
            "raw_choice_logits_json": json.dumps(rec["raw_choice_logits"], sort_keys=True),
            "normalized_choice_scores_json": json.dumps(rec["normalized_choice_scores"], sort_keys=True),
            "image_count": rec["image_count"],
            "prompt_token_count": rec["prompt_token_count"],
            "visual_token_count": rec["visual_token_count"],
            "processing_sec": f"{float(rec['processing_sec']):.4f}",
            "forward_sec": f"{float(rec['forward_sec']):.4f}",
            "total_call_sec": f"{float(rec['total_call_sec']):.4f}",
            "peak_allocated_mib": f"{float(rec['peak_allocated_mib']):.2f}",
            "peak_reserved_mib": f"{float(rec['peak_reserved_mib']):.2f}",
        })
    return buf.getvalue().encode("utf-8")


def _build_inference_summary_md(
    plan: dict[str, Any],
    manifest: dict[str, Any],
    ordered_records: list[dict[str, Any]],
    *,
    is_complete: bool,
    predictions_sha256: str | None,
) -> str:
    by_cond: dict[str, list[dict[str, Any]]] = {c: [] for c in CONDITIONS_ORDER}
    for r in ordered_records:
        by_cond[r["condition"]].append(r)

    total_fwd = sum(float(r["forward_sec"]) for r in ordered_records)
    total_wall = sum(float(r["total_call_sec"]) for r in ordered_records)
    max_alloc = max((float(r["peak_allocated_mib"]) for r in ordered_records), default=0.0)
    max_resv = max((float(r["peak_reserved_mib"]) for r in ordered_records), default=0.0)

    lines = [
        "# EVI-VLA Stage 3A Zero-Shot Inference Summary",
        "",
        f"- **Status**: `{'INFERENCE_49_OK' if is_complete else 'IN_PROGRESS'}`",
        f"- **Model**: `{manifest.get('run_identity', {}).get('model_id', '')}`",
        f"- **Resolved Revision**: `{manifest.get('run_identity', {}).get('model_revision', '')}`",
        f"- **Run Fingerprint**: `{manifest.get('run_fingerprint', '')}`",
        f"- **Completed Calls**: `{len(ordered_records)} / {EXPECTED_TOTAL_CALLS}`",
        f"- **Frozen Predictions SHA-256**: `{predictions_sha256 or 'NOT_FROZEN'}`",
        f"- **Total CUDA-Synced Forward Time**: `{total_fwd:.3f} s`",
        f"- **Total Call Time**: `{total_wall:.3f} s`",
        f"- **Peak Allocated / Reserved VRAM**: `{max_alloc:.2f} / {max_resv:.2f} MiB`",
        f"- **Setup Overhead**: `{manifest.get('setup_overhead_sec', 'N/A')}` s",
        "",
        "## Progress by Condition",
        "",
        "| Condition | Completed | Expected | Predicted Letter Counts | Collapse Warning |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for cond in CONDITIONS_ORDER:
        recs = by_cond[cond]
        exp = plan["counts_by_condition"][cond]
        counts: dict[str, int] = {}
        for r in recs:
            counts[r["predicted_letter"]] = counts.get(r["predicted_letter"], 0) + 1
        collapse = "YES (single class)" if cond in ("D", "E") and len(recs) >= 4 and len(counts) == 1 else "NO"
        lines.append(f"| {cond} | {len(recs)} | {exp} | {json.dumps(counts, sort_keys=True)} | {collapse} |")

    lines.extend([
        "",
        "## Notes",
        "",
        "- Conditional choice probabilities are softmax over allowed choice letters only — NOT calibrated confidence.",
        "- All 8-frame sequences use explicit nominal playback cadence `2 fps` (normalizes playback time; not true phase duration).",
        "- Condition `C` is a single shared text-only abstention sanity check (NOT 24 independent observations).",
        "- Ground-truth answers are NOT present in this inference directory.",
    ])
    return "\n".join(lines) + "\n"


def rebuild_run_artifacts(
    run_dir: Path | str,
    plan: dict[str, Any],
    run_manifest: dict[str, Any],
    completed_records: dict[str, dict[str, Any]],
    *,
    attempted_forwards: int | None = None,
    error_count: int = 0,
    retries: int = 3,
) -> dict[str, Any]:
    """Rebuild aggregate JSONL, CSV, progress, summary, manifest, and checksums in stable plan order."""
    rdir = Path(run_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    ordered_records = [
        completed_records[c.call_key] for c in plan["calls"] if c.call_key in completed_records
    ]
    expected_keys = {c.call_key for c in plan["calls"]}
    present_keys = set(completed_records.keys())
    if not present_keys.issubset(expected_keys):
        raise ValueError(f"Unexpected keys outside plan: {sorted(present_keys - expected_keys)}")

    is_complete = (len(ordered_records) == EXPECTED_TOTAL_CALLS) and (present_keys == expected_keys)
    status = "INFERENCE_49_OK" if is_complete else ("ERROR" if error_count > 0 else "IN_PROGRESS")

    # 1. predictions.jsonl (stable plan order)
    jsonl_text = "".join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ordered_records
    )
    preds_sha = atomic_write_text(rdir / "predictions.jsonl", jsonl_text, retries=retries)

    # 2. predictions.csv
    csv_bytes = _build_csv_bytes(ordered_records)
    csv_sha = atomic_write_bytes(rdir / "predictions.csv", csv_bytes, retries=retries)

    # 3. run_manifest.json
    manifest_out = dict(run_manifest)
    manifest_out["updated_at_utc"] = utc_now_iso()
    manifest_out["status"] = status
    manifest_out["complete"] = is_complete
    manifest_out["completed_calls"] = len(ordered_records)
    manifest_out["expected_calls"] = EXPECTED_TOTAL_CALLS
    manifest_out["attempted_forwards"] = (
        int(attempted_forwards) if attempted_forwards is not None else len(ordered_records)
    )
    manifest_out["error_count"] = int(error_count)
    manifest_out["predictions_sha256"] = preds_sha if is_complete else None
    manifest_out["predictions_csv_sha256"] = csv_sha if is_complete else None
    atomic_write_json(rdir / "run_manifest.json", manifest_out, retries=retries)

    # 4. progress.json
    by_cond = {
        cond: sum(1 for r in ordered_records if r["condition"] == cond)
        for cond in CONDITIONS_ORDER
    }
    progress = {
        "updated_at_utc": utc_now_iso(),
        "status": status,
        "complete": is_complete,
        "completed_calls": len(ordered_records),
        "expected_calls": EXPECTED_TOTAL_CALLS,
        "remaining_calls": EXPECTED_TOTAL_CALLS - len(ordered_records),
        "completed_by_condition": by_cond,
        "attempted_forwards": manifest_out["attempted_forwards"],
        "error_count": int(error_count),
        "run_fingerprint": manifest_out.get("run_fingerprint"),
        "predictions_sha256": preds_sha if is_complete else None,
        "marker": "INFERENCE_49_OK" if is_complete else "INCOMPLETE",
    }
    atomic_write_json(rdir / "progress.json", progress, retries=retries)

    # 5. inference_summary.md
    summary_md = _build_inference_summary_md(
        plan,
        manifest_out,
        ordered_records,
        is_complete=is_complete,
        predictions_sha256=preds_sha if is_complete else None,
    )
    atomic_write_text(rdir / "inference_summary.md", summary_md, retries=retries)

    # 6. checksums.sha256 (all persistent run artifacts except checksums.sha256 itself and evaluation/)
    chk_lines: list[str] = []
    for rel_name in (
        "run_manifest.json",
        "predictions.jsonl",
        "predictions.csv",
        "progress.json",
        "inference_summary.md",
        "errors.jsonl",
    ):
        fp = rdir / rel_name
        if fp.is_file():
            chk_lines.append(f"{_sha256_file(fp)}  {rel_name}")
    rec_dir = rdir / "records"
    if rec_dir.is_dir():
        for rec_fp in sorted(rec_dir.glob("*.json")):
            rel = f"records/{rec_fp.name}"
            chk_lines.append(f"{_sha256_file(rec_fp)}  {rel}")
    atomic_write_text(rdir / "checksums.sha256", "\n".join(chk_lines) + "\n", retries=retries)

    return {
        "status": status,
        "complete": is_complete,
        "completed_calls": len(ordered_records),
        "predictions_sha256": preds_sha,
        "marker": "INFERENCE_49_OK" if is_complete else None,
    }


def verify_frozen_predictions(run_dir: Path | str, plan: dict[str, Any] | None = None) -> dict[str, Any]:
    """Verify exact 49 unique validated records, frozen prediction digest, and checksum manifest."""
    rdir = Path(run_dir).resolve()
    manifest_p = rdir / "run_manifest.json"
    preds_p = rdir / "predictions.jsonl"
    chk_p = rdir / "checksums.sha256"
    if not manifest_p.is_file() or not preds_p.is_file() or not chk_p.is_file():
        raise RuntimeError(f"Incomplete run directory (missing manifest/predictions/checksums): {rdir}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not manifest.get("complete") or manifest.get("status") != "INFERENCE_49_OK":
        raise RuntimeError(
            f"Run is not frozen at 49 calls (status={manifest.get('status')!r}, "
            f"completed={manifest.get('completed_calls')})"
        )

    expected_sha = manifest.get("predictions_sha256")
    actual_sha = _sha256_file(preds_p)
    if not expected_sha or actual_sha != expected_sha:
        raise RuntimeError(
            f"Frozen predictions.jsonl digest mismatch: expected={expected_sha}, actual={actual_sha}"
        )

    # Verify checksums.sha256 entries
    chk_verified = 0
    for raw in chk_p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        exp, rel = line.split("  ", 1)
        fp = (rdir / rel).resolve()
        fp.relative_to(rdir)
        if not fp.is_file() or _sha256_file(fp) != exp:
            raise RuntimeError(f"Run artifact checksum mismatch for {rel}")
        chk_verified += 1

    # Load and verify predictions.jsonl has exact 49 unique valid rows
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for ln_no, raw in enumerate(preds_p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        leaked = set(obj.keys()) & FORBIDDEN_RECORD_KEYS
        if leaked:
            raise RuntimeError(f"Forbidden key(s) in predictions.jsonl line {ln_no}: {sorted(leaked)}")
        ck = obj.get("call_key") or make_call_key(str(obj.get("condition")), str(obj.get("sample_id")))
        if ck in seen:
            raise RuntimeError(f"Duplicate prediction key {ck!r} in predictions.jsonl")
        seen.add(ck)
        if plan is not None:
            if ck not in plan["calls_by_key"]:
                raise RuntimeError(f"Off-roster key {ck!r} in predictions.jsonl")
            validate_call_record(obj, plan["calls_by_key"][ck])
        rows.append(obj)

    if len(rows) != EXPECTED_TOTAL_CALLS:
        raise RuntimeError(f"Expected exactly {EXPECTED_TOTAL_CALLS} predictions, got {len(rows)}")
    if plan is not None and seen != set(plan["calls_by_key"].keys()):
        raise RuntimeError("Prediction keys do not match exact 49-call plan")

    return {
        "run_dir": str(rdir),
        "manifest": manifest,
        "predictions": rows,
        "predictions_sha256": actual_sha,
        "checksums_verified": chk_verified,
    }
