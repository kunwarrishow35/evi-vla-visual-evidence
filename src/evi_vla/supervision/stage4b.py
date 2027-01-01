"""Stage 4B: Annotation audit, matched-24 evaluation, delta-24 packaging, and combined-48 scoring."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
import statistics
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from evi_vla.packaging.colab_pack import verify_and_safe_extract_zip, write_deterministic_zip
from evi_vla.qwen3_spatiotemporal.runtime import sha256_bytes, sha256_file
from evi_vla.supervision.evaluator import EXPECTED_FROZEN_SHA256, STANCE_CLASSES, load_predictions_verified
from evi_vla.supervision.review_app_v2 import compute_agreement_and_export

MODEL_ID = "Qwen/Qwen3-VL-4B-Instruct"
MODEL_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
PROMPT_SHA256 = "74b4526627b332104d15fb30e5122563688ba392c1d25096c0fae649c9a4e5f9"
DELTA_ZIP_NAME = "EVI_VLA_T6_DELTA_DEV_v1.zip"
SUMS_NAME = "SHA256SUMS.txt"


def _read_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_json(p: Path, obj: Any) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    p.write_bytes(raw)
    return sha256_bytes(raw)


def _compute_metrics_block(rows: list[dict[str, Any]], *, weighted: bool) -> dict[str, Any]:
    """Fixed class order [supports, contradicts, not_visible], ordinary or scenario-weighted."""
    sc_n = Counter(r["scenario_key"] for r in rows)
    cm: dict[str, dict[str, float]] = {g: {p: 0.0 for p in STANCE_CLASSES} for g in STANCE_CLASSES}
    gold_w: Counter[str] = Counter()
    pred_w: Counter[str] = Counter()
    tot_w = 0.0
    ok_w = 0.0
    for r in rows:
        w = (1.0 / sc_n[r["scenario_key"]]) if weighted else 1.0
        g, p = r["gold_stance"], r["pred_stance"]
        cm[g][p] += w
        gold_w[g] += w
        pred_w[p] += w
        tot_w += w
        if g == p:
            ok_w += w

    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    recalls: list[float] = []
    absent: list[str] = []
    for c in STANCE_CLASSES:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in STANCE_CLASSES if g != c)
        sup = gold_w[c]
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = (tp / sup) if sup > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if sup > 0 else None)
        if sup == 0:
            absent.append(c)
        else:
            recalls.append(rec if rec is not None else 0.0)
            f1s.append(f1 if f1 is not None else 0.0)
        per_class[c] = {
            "support": round(sup, 4),
            "predicted": round(pred_w[c], 4),
            "precision": round(prec, 6) if prec is not None else None,
            "recall": round(rec, 6) if rec is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        }

    row_norm_cm: dict[str, dict[str, float | None]] = {}
    for g in STANCE_CLASSES:
        rsum = sum(cm[g].values())
        row_norm_cm[g] = {p: (round(cm[g][p] / rsum, 4) if rsum > 0 else None) for p in STANCE_CLASSES}

    macro_f1 = (sum(f1s) / len(STANCE_CLASSES)) if not absent and len(f1s) == len(STANCE_CLASSES) else None
    bal_acc = (sum(recalls) / len(STANCE_CLASSES)) if not absent and len(recalls) == len(STANCE_CLASSES) else None
    return {
        "weighted": weighted,
        "accuracy": round(ok_w / tot_w, 6) if tot_w > 0 else None,
        "macro_f1": round(macro_f1, 6) if macro_f1 is not None else None,
        "macro_f1_present_only": round(sum(f1s) / len(f1s), 6) if f1s else None,
        "balanced_accuracy": round(bal_acc, 6) if bal_acc is not None else None,
        "absent_gold_classes": absent,
        "per_class": per_class,
        "confusion_matrix_raw": {g: {p: round(v, 4) for p, v in d.items()} for g, d in cm.items()},
        "confusion_matrix_row_normalized": row_norm_cm,
        "reference_distribution": {c: round(gold_w[c], 4) for c in STANCE_CLASSES},
        "prediction_distribution": {c: round(pred_w[c], 4) for c in STANCE_CLASSES},
    }


def _scenario_bootstrap_ci(rows: list[dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
    by_sc: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_sc[r["scenario_key"]].append(r)
    scs = sorted(by_sc)
    if len(scs) < 4:
        return {"n_boot": 0, "ci95": None, "reason": "fewer_than_4_scenarios"}
    rng = random.Random(seed)
    vals: list[float] = []
    for _ in range(n_boot):
        draw: list[dict[str, Any]] = []
        for s in rng.choices(scs, k=len(scs)):
            draw.extend(by_sc[s])
        m = _compute_metrics_block(draw, weighted=True)
        if m["macro_f1"] is not None:
            vals.append(m["macro_f1"])
    if len(vals) < 100:
        return {"n_boot": len(vals), "ci95": None, "reason": "insufficient_valid_three_class_draws"}
    vals.sort()
    return {
        "seed": seed,
        "n_valid_draws": len(vals),
        "ci95": [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)],
    }


def audit_and_snapshot_reviews(
    *,
    stage4a_dir: Path,
    out_dir: Path,
    active_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Phase A & B & C: Read-only validation, frozen snapshot, distributions, and Reviewer B readiness."""
    manifest_p = stage4a_dir / "evaluation/review_manifest_48.json"
    lineage_p = stage4a_dir / "private/eval_panel_lineage_48.csv"
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    lineage = _read_csv(lineage_p)
    lin_by_rid = {r["review_id"]: r for r in lineage}
    expected_ids = [it["review_id"] for it in manifest["items"]]
    expected_set = set(expected_ids)

    dev_keys = {r["scenario_key"] for r in _read_csv(active_cfg["paths"]["development_manifest"])}
    assert all(r["scenario_key"] in dev_keys for r in lineage), "Non-DEVELOPMENT scenario in lineage!"

    # Snapshot Reviewer A read-only
    snap_dir = out_dir / "audit/reviewer_A_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    rev_a_dir = stage4a_dir / "review/reviewer_A"
    rev_b_dir = stage4a_dir / "review/reviewer_B"
    adj_dir = stage4a_dir / "review/adjudication"

    chk_lines: list[str] = []
    valid_a: dict[str, dict[str, Any]] = {}
    invalid_ids: list[dict[str, str]] = []
    duplicate_ids: list[str] = []
    unexpected_ids: list[str] = []
    revised_ids: list[str] = []
    mode_b_flag_ids: list[str] = []
    injected_answer_hits: list[str] = []
    required_keys = {"review_id", "reviewer", "representation", "stance", "unresolved", "saved_at_utc"}

    for fp in sorted(rev_a_dir.glob("*.json")):
        raw = fp.read_bytes()
        sha = sha256_bytes(raw)
        shutil.copy2(fp, snap_dir / fp.name)
        chk_lines.append(f"{sha}  reviewer_A_snapshot/{fp.name}")
        try:
            obj = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            invalid_ids.append({"file": fp.name, "reason": f"unreadable_json:{exc}"})
            continue
        rid = str(obj.get("review_id", ""))
        if not rid or not required_keys.issubset(obj.keys()):
            invalid_ids.append({"file": fp.name, "reason": "missing_required_schema_keys"})
            continue
        if rid not in expected_set:
            unexpected_ids.append(rid)
            continue
        if rid in valid_a:
            duplicate_ids.append(rid)
            continue
        unr = bool(obj.get("unresolved"))
        st = obj.get("stance")
        if unr:
            if st is not None:
                invalid_ids.append({"file": fp.name, "reason": f"unresolved_with_non_null_stance:{st}"})
                continue
        elif st not in STANCE_CLASSES:
            invalid_ids.append({"file": fp.name, "reason": f"invalid_stance:{st}"})
            continue
        if any(k in obj for k in ("predicted_stance", "raw_choice_logits", "normalized_choice_scores", "model_prediction")):
            injected_answer_hits.append(rid)
        if obj.get("history") or (obj.get("initial_blinded_stance") != obj.get("stance")):
            revised_ids.append(rid)
        if obj.get("full_video_revealed_absent_action"):
            mode_b_flag_ids.append(rid)
        valid_a[rid] = obj

    # Verify manifest frames & ordering
    frame_order_ok = 0
    for it in manifest["items"]:
        pts = it["frame_pts_sec"]
        if len(it["frames"]) == 16 and len(pts) == 16 and all(pts[i] < pts[i + 1] for i in range(15)):
            if all((stage4a_dir / frel).is_file() for frel in it["frames"]):
                frame_order_ok += 1

    # Snapshot checksum manifest
    (out_dir / "audit/audit_checksums.sha256").write_bytes(("\n".join(chk_lines) + "\n").encode("utf-8"))

    missing_ids = sorted(expected_set - set(valid_a))
    rev_b_files = sorted(rev_b_dir.glob("*.json")) if rev_b_dir.is_dir() else []
    adj_files = sorted(adj_dir.glob("*.json")) if adj_dir.is_dir() else []
    rev_b_ids = {p.stem for p in rev_b_files}
    double_reviewed = sorted(set(valid_a) & rev_b_ids)
    resolved_ids = sorted(rid for rid, r in valid_a.items() if not r.get("unresolved") and r.get("stance") in STANCE_CLASSES)
    unresolved_ids = sorted(rid for rid, r in valid_a.items() if r.get("unresolved"))

    audit_counts = {
        "EXPECTED_ITEMS": len(expected_ids),
        "VALID_SUBMISSIONS": len(valid_a),
        "RESOLVED_ITEMS": len(resolved_ids),
        "UNRESOLVED_ITEMS": len(unresolved_ids),
        "MISSING_ITEMS": len(missing_ids),
        "INVALID_ITEMS": len(invalid_ids),
        "DUPLICATE_ITEMS": len(duplicate_ids),
        "UNEXPECTED_ITEMS": len(unexpected_ids),
        "REVISED_ITEMS": len(revised_ids),
        "MODE_B_MISSING_ACTION_FLAGS": len(mode_b_flag_ids),
        "INDEPENDENTLY_DOUBLE_REVIEWED_ITEMS": len(double_reviewed),
    }

    # Phase B distributions
    dist_all = Counter("unresolved" if r.get("unresolved") else r["stance"] for r in valid_a.values())
    by_view: dict[str, dict[str, int]] = defaultdict(lambda: {k: 0 for k in (*STANCE_CLASSES, "unresolved")})
    by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {k: 0 for k in (*STANCE_CLASSES, "unresolved")})
    by_exp: dict[str, dict[str, int]] = defaultdict(lambda: {k: 0 for k in (*STANCE_CLASSES, "unresolved")})
    by_sc: dict[str, dict[str, str]] = defaultdict(dict)
    revisions_detail = []
    for rid, r in sorted(valid_a.items()):
        meta = lin_by_rid[rid]
        lbl = "unresolved" if r.get("unresolved") else str(r["stance"])
        by_view[meta["view_type"]][lbl] += 1
        by_kind[meta["scene_kind"]][lbl] += 1
        by_exp[meta["exposure_subset"]][lbl] += 1
        by_sc[meta["scenario_key"]][meta["view_type"]] = lbl
        if rid in revised_ids or rid in mode_b_flag_ids:
            revisions_detail.append({
                "review_id": rid,
                "view_type": meta["view_type"],
                "initial_blinded_stance": r.get("initial_blinded_stance"),
                "current_stance": lbl,
                "history_len": len(r.get("history", [])),
                "mode_b_missing_action_flag": bool(r.get("full_video_revealed_absent_action")),
                "observation": r.get("observation", ""),
            })

    cross_cam_diff = sum(1 for sc_d in by_sc.values() if len(set(sc_d.values())) > 1)
    cross_cam_same = sum(1 for sc_d in by_sc.values() if len(sc_d) == 2 and len(set(sc_d.values())) == 1)

    # Phase C: Reviewer B pending roster (first 20 manifest order + any unresolved)
    first_20 = expected_ids[:20]
    rev_b_required = sorted(set(first_20) | set(unresolved_ids), key=lambda x: expected_ids.index(x))
    rev_b_pending = [rid for rid in rev_b_required if rid not in rev_b_ids]
    rev_b_roster_p = out_dir / "audit/reviewer_B_pending_roster.json"
    _write_json(rev_b_roster_p, {
        "purpose": "Answer-free Reviewer B pending roster (first 20 + unresolved/disputed).",
        "contains_reviewer_A_answers": False,
        "contains_model_predictions": False,
        "required_count": len(rev_b_required),
        "pending_count": len(rev_b_pending),
        "pending_review_ids": rev_b_pending,
        "launch_command": r".\.venv\Scripts\python.exe scripts/run_stage4a_review.py --reviewer B --port 8768",
    })

    # Disclosed provenance note (never fabricate item-level AI assistance!)
    provenance_disclosure = {
        "panel_level_ai_assistance_disclosed": True,
        "item_level_ai_assistance_status": "unknown",
        "note": (
            "Reviewer A used external AI assistance on multiple cases and Mode B full-video playback on some cases. "
            "Do not classify Reviewer A labels as fully independent, fully blinded, human-only ground truth. "
            "Reviewer B independent second review remains pending."
        ),
    }

    agreement = compute_agreement_and_export(manifest_p, stage4a_dir / "review")
    summary = {
        "active_split_version": active_cfg.get("active_split_version") or active_cfg.get("config", {}).get("active_split_version", "v2.1"),
        "counts": audit_counts,
        "manifest_frames_and_order_ok": frame_order_ok,
        "injected_model_answer_hits": injected_answer_hits,
        "missing_ids": missing_ids,
        "invalid_ids": invalid_ids,
        "duplicate_ids": duplicate_ids,
        "unexpected_ids": unexpected_ids,
        "distribution": {k: int(dist_all[k]) for k in (*STANCE_CLASSES, "unresolved")},
        "distribution_pct": {k: round(100.0 * dist_all[k] / max(len(valid_a), 1), 2) for k in (*STANCE_CLASSES, "unresolved")},
        "by_view": {k: dict(v) for k, v in sorted(by_view.items())},
        "by_scene_kind": {k: dict(v) for k, v in sorted(by_kind.items())},
        "by_exposure_subset": {k: dict(v) for k, v in sorted(by_exp.items())},
        "cross_camera_scenarios_same_stance": cross_cam_same,
        "cross_camera_scenarios_diff_stance": cross_cam_diff,
        "revisions_and_mode_b_detail": revisions_detail,
        "reviewer_b_required_count": len(rev_b_required),
        "reviewer_b_pending_count": len(rev_b_pending),
        "agreement_summary": {k: v for k, v in agreement.items() if k != "records"},
        "provenance_disclosure": provenance_disclosure,
    }
    _write_json(out_dir / "audit/annotation_audit.json", summary)
    return {"summary": summary, "valid_a": valid_a, "lin_by_rid": lin_by_rid}


def evaluate_matched_24(
    *,
    valid_a: dict[str, dict[str, Any]],
    lin_by_rid: dict[str, dict[str, str]],
    pred_path: Path,
    out_dir: Path,
    expected_pred_sha256: str = EXPECTED_FROZEN_SHA256,
) -> dict[str, Any]:
    """Phase D & I: Verify original 169 predictions, score matched-24 T6, build error table."""
    actual_sha = sha256_file(pred_path)
    all_preds = load_predictions_verified(pred_path, expected_sha256=expected_pred_sha256)
    ok_total = sum(1 for r in all_preds.values() if r.get("status") == "OK")
    t6_preds = {k: v for k, v in all_preds.items() if v.get("config_id") == "T6" and v.get("status") == "OK"}
    txt_ctrl = {k: v for k, v in all_preds.items() if v.get("config_id") == "TEXT_ONLY" and v.get("status") == "OK"}
    if ok_total != 169 or len(t6_preds) != 24 or len(txt_ctrl) != 1:
        raise ValueError(f"Unexpected prediction counts: ok_total={ok_total}, t6={len(t6_preds)}, text_only={len(txt_ctrl)}")

    joined: list[dict[str, Any]] = []
    unresolved_skipped = 0
    error_rows: list[dict[str, Any]] = []
    margins_ok: list[float] = []
    margins_err: list[float] = []

    for rid, meta in sorted(lin_by_rid.items()):
        if meta["has_frozen_qwen3_pred"] != "True":
            continue
        iid = meta["input_id"]
        if iid not in t6_preds:
            raise ValueError(f"Expected frozen T6 prediction missing for {iid}")
        pr = t6_preds[iid]
        rev = valid_a.get(rid)
        if rev is None:
            continue
        if rev.get("unresolved") or rev.get("stance") not in STANCE_CLASSES:
            unresolved_skipped += 1
            error_rows.append({
                "opaque_case_id": meta["case_opaque_id"],
                "view_type": meta["view_type"],
                "reference_stance": "unresolved",
                "predicted_stance": pr["predicted_stance"],
                "choice_score": round(float(pr["normalized_choice_scores"][pr["predicted_letter"]]), 4),
                "prediction_margin": round(float(pr["prob_margin"]), 4),
                "error_category": "excluded_unresolved_reference",
                "review_status": "unresolved_provisional_A",
            })
            continue

        gold = str(rev["stance"])
        pred = str(pr["predicted_stance"])
        score = float(pr["normalized_choice_scores"][pr["predicted_letter"]])
        margin = float(pr["prob_margin"])
        if gold == pred:
            margins_ok.append(margin)
            ecat = "correct"
        else:
            margins_err.append(margin)
            if pred == "not_visible":
                ecat = f"abstention_miss_{gold}"
            elif pred == "supports":
                ecat = f"false_supports_on_{gold}"
            elif pred == "contradicts":
                ecat = f"false_contradicts_on_{gold}"
            else:
                ecat = f"{gold}_as_{pred}"
        joined.append({
            "review_id": rid,
            "input_id": iid,
            "opaque_case_id": meta["case_opaque_id"],
            "scenario_key": meta["scenario_key"],
            "view_type": meta["view_type"],
            "exposure_subset": meta["exposure_subset"],
            "gold_stance": gold,
            "pred_stance": pred,
            "choice_score": round(score, 4),
            "prediction_margin": round(margin, 4),
        })
        error_rows.append({
            "opaque_case_id": meta["case_opaque_id"],
            "view_type": meta["view_type"],
            "reference_stance": gold,
            "predicted_stance": pred,
            "choice_score": round(score, 4),
            "prediction_margin": round(margin, 4),
            "error_category": ecat,
            "review_status": "provisional_A_ai_assisted_disclosed",
        })

    sc_weighted = _compute_metrics_block(joined, weighted=True)
    unweighted = _compute_metrics_block(joined, weighted=False)
    by_view = {
        vt: _compute_metrics_block([r for r in joined if r["view_type"] == vt], weighted=False)
        for vt in sorted({r["view_type"] for r in joined})
    }
    by_exp = {
        ex: _compute_metrics_block([r for r in joined if r["exposure_subset"] == ex], weighted=False)
        for ex in sorted({r["exposure_subset"] for r in joined})
    }

    false_sup = sum(1 for r in joined if r["gold_stance"] != "supports" and r["pred_stance"] == "supports")
    false_con = sum(1 for r in joined if r["gold_stance"] != "contradicts" and r["pred_stance"] == "contradicts")
    inc_nv = sum(1 for r in joined if r["gold_stance"] != "not_visible" and r["pred_stance"] == "not_visible")
    correct_n = sum(1 for r in joined if r["gold_stance"] == r["pred_stance"])

    res = {
        "evaluation_label": "PROVISIONAL_REVIEWER_A_MATCHED24",
        "prediction_file_sha256": actual_sha,
        "original_ok_total": ok_total,
        "original_t6_count": len(t6_preds),
        "text_only_control_prediction": next(iter(txt_ctrl.values()))["predicted_stance"],
        "eligible_matched_items": len(joined),
        "distinct_scenarios": len({r["scenario_key"] for r in joined}),
        "unresolved_excluded": unresolved_skipped,
        "correct_count": correct_n,
        "incorrect_count": len(joined) - correct_n,
        "false_supports_count": false_sup,
        "false_contradicts_count": false_con,
        "incorrect_not_visible_count": inc_nv,
        "primary_scenario_weighted": sc_weighted,
        "unweighted_camera_level": unweighted,
        "by_view_unweighted": by_view,
        "by_exposure_unweighted": by_exp,
        "score_margin_descriptive_uncalibrated": {
            "correct_mean_margin": round(statistics.fmean(margins_ok), 4) if margins_ok else None,
            "incorrect_mean_margin": round(statistics.fmean(margins_err), 4) if margins_err else None,
            "note": "Uncalibrated conditional choice probability margins; descriptive only, no threshold tuned.",
        },
        "error_category_counts": dict(Counter(r["error_category"] for r in error_rows)),
        "error_table": error_rows,
        "caveat": (
            "PROVISIONAL single-reviewer (panel-level AI assistance disclosed, Reviewer B pending) on matched 24/48 cases only. "
            "Do NOT extrapolate to all 48 cases and do NOT treat as official G1 pass."
        ),
    }
    _write_json(out_dir / "evaluation/matched24_provisional.json", res)
    with (out_dir / "evaluation/matched24_error_table.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(error_rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(error_rows)
    return res


def build_delta24_release(
    *,
    stage4a_dir: Path,
    out_dir: Path,
    runtime_py_path: Path,
    existing_pred_path: Path,
) -> dict[str, Any]:
    """Phase E: Build compact leak-free EVI_VLA_T6_DELTA_DEV_v1.zip for the 24 missing T6 calls."""
    existing_preds = load_predictions_verified(existing_pred_path, EXPECTED_FROZEN_SHA256)
    existing_t6_ids = {k for k, v in existing_preds.items() if v.get("config_id") == "T6"}
    lin = _read_csv(stage4a_dir / "private/eval_panel_lineage_48.csv")
    lin_by_iid = {r["input_id"]: r for r in lin}
    missing_rows = [r for r in lin if r["input_id"] not in existing_t6_ids]
    assert len(missing_rows) == 24, f"Expected exactly 24 missing T6 calls, got {len(missing_rows)}"

    delta_raw = [
        json.loads(ln)
        for ln in (stage4a_dir / "evaluation/inference_delta_24.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(delta_raw) == 24
    delta_ids = {r["input_id"] for r in delta_raw}
    assert delta_ids == {r["input_id"] for r in missing_rows}
    assert delta_ids.isdisjoint(existing_t6_ids)

    # Pick 2 deterministic smoke calls: 1 overhead_view + 1 vehicle_view (NO label peeking!)
    ov_smoke = sorted([r["input_id"] for r in missing_rows if r["view_type"] == "overhead_view"])[0]
    vv_smoke = sorted([r["input_id"] for r in missing_rows if r["view_type"] == "vehicle_view"])[0]
    smoke_ids = {ov_smoke, vv_smoke}

    entries: dict[str, bytes] = {}
    clean_rows: list[dict[str, Any]] = []
    allowed_keys = {
        "input_id", "case_opaque_id", "config_id", "num_frames", "resolution",
        "frames", "temporal_metadata", "hypothesis_id", "prompt_version",
        "system_prompt", "user_prompt", "allowed_choices", "answer_mapping", "is_smoke",
    }
    for r in sorted(delta_raw, key=lambda x: x["input_id"]):
        # Remap frames to clean portable ZIP paths frames/T6/<case_opaque_id>/frame_XX.jpg
        new_frels = []
        for slot, old_rel in enumerate(r["frames"], 1):
            src_fp = stage4a_dir / old_rel
            if not src_fp.is_file():
                raise FileNotFoundError(f"Missing delta frame: {src_fp}")
            z_rel = f"frames/T6/{r['case_opaque_id']}/frame_{slot:02d}.jpg"
            entries[z_rel] = src_fp.read_bytes()
            new_frels.append(z_rel)
        cr = {k: r[k] for k in allowed_keys if k in r}
        cr["frames"] = new_frels
        cr["is_smoke"] = (r["input_id"] in smoke_ids)
        assert cr["config_id"] == "T6" and cr["num_frames"] == 16 and cr["resolution"] == [896, 504]
        clean_rows.append(cr)

    # Public manifest layout compatible with standalone runtime/qwen3_runtime.py
    t6_bytes = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in clean_rows).encode("utf-8")
    # Also verify prompt SHA-256 matches frozen P1_concise
    p_sys, p_usr = clean_rows[0]["system_prompt"], clean_rows[0]["user_prompt"]
    p_sha = sha256_bytes((p_sys + "\n---\n" + p_usr).encode("utf-8"))
    entries["inputs/t6_delta_24.jsonl"] = t6_bytes
    entries["inputs/prompts.json"] = (json.dumps({
        "primary_prompt": {
            "prompt_id": "P1_concise",
            "sha256": PROMPT_SHA256,
            "system_prompt": p_sys,
            "user_prompt": p_usr,
        }
    }, indent=2, sort_keys=True) + "\n").encode("utf-8")
    entries["inputs/experiment_plan.json"] = (json.dumps({
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "config_id": "T6",
        "representation": "FULL_VIDEO_16_HIGH",
        "num_frames": 16,
        "resolution": [896, 504],
        "prompt_id": "P1_concise",
        "prompt_sha256": PROMPT_SHA256,
        "total_calls": 24,
        "smoke_input_ids": sorted(smoke_ids),
    }, indent=2, sort_keys=True) + "\n").encode("utf-8")
    entries["runtime/__init__.py"] = b""
    entries["runtime/qwen3_runtime.py"] = runtime_py_path.read_bytes()
    entries["README.md"] = (
        "# EVI-VLA Stage 4B — T6 Delta 24\n\n"
        "Answer-free 24 opposite-camera FULL_VIDEO_16_HIGH inputs for Qwen/Qwen3-VL-4B-Instruct.\n"
        "Includes standalone runtime/qwen3_runtime.py. Zero labels, predictions, or private lineage.\n"
    ).encode("utf-8")
    chk_lines = [f"{sha256_bytes(entries[k])}  {k}" for k in sorted(entries)]
    entries["metadata/checksums.sha256"] = ("\n".join(chk_lines) + "\n").encode("utf-8")

    # Leakage scan across all JSON/JSONL/MD entries
    for k, raw in entries.items():
        if not k.endswith((".json", ".jsonl", ".md")):
            continue
        txt = raw.decode("utf-8")
        for bad in ("staged", "normal_trimmed", "overhead_view", "vehicle_view", "reviewer_", "predicted_stance", "2023", "SN", "FIT", "CALIBRATION", "LOCKED_VALIDATION", "C:\\"):
            if bad in txt:
                raise RuntimeError(f"Leakage hit {bad!r} in delta archive entry {k}")

    rel_dir = out_dir / "release"
    rel_dir.mkdir(parents=True, exist_ok=True)
    zp = rel_dir / DELTA_ZIP_NAME
    zsha = write_deterministic_zip(zp, entries)
    sums_p = rel_dir / SUMS_NAME
    sums_p.write_bytes(f"{zsha}  {DELTA_ZIP_NAME}\n".encode("utf-8"))

    # Round-trip extraction & isolated import check
    with tempfile.TemporaryDirectory() as td:
        ext = Path(td) / "ext"
        ver = verify_and_safe_extract_zip(zp, ext, expected_sha256=zsha, verify_internal_checksums=True)
        ns: dict[str, Any] = {}
        exec((ext / "runtime/qwen3_runtime.py").read_text(encoding="utf-8"), ns)
        loaded_rows = [json.loads(ln) for ln in (ext / "inputs/t6_delta_24.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(loaded_rows) == 24
        for lr in loaded_rows:
            assert len(lr["frames"]) == 16
            for frel in lr["frames"]:
                assert (ext / frel).is_file()

    return {
        "zip_path": str(zp),
        "zip_sha256": zsha,
        "size_bytes": zp.stat().st_size,
        "entries": len(entries),
        "internal_checksums_verified": ver["internal_checksums_ok"],
        "sums_path": str(sums_p),
        "smoke_input_ids": sorted(smoke_ids),
        "total_calls": 24,
        "prompt_text_internal_sha_note": p_sha[:16],
    }


def evaluate_combined_48(
    *,
    lineage_csv: Path,
    reviews_root: Path,
    original_pred_path: Path,
    delta_pred_path: Path,
    expected_orig_sha256: str = EXPECTED_FROZEN_SHA256,
    expected_delta_sha256: str | None = None,
    nonvisual_control_f1: float | None = None,
    swapped_video_f1: float | None = None,
) -> dict[str, Any]:
    """Phase G: Combined 48-item evaluator enforcing exact disjointness & 48/48 coverage."""
    orig_all = load_predictions_verified(original_pred_path, expected_sha256=expected_orig_sha256)
    orig_t6 = {k: v for k, v in orig_all.items() if v.get("config_id") == "T6" and v.get("status") == "OK"}
    delta_all = load_predictions_verified(delta_pred_path, expected_sha256=expected_delta_sha256)
    delta_t6 = {k: v for k, v in delta_all.items() if v.get("config_id") == "T6" and v.get("status") == "OK"}

    overlap = set(orig_t6) & set(delta_t6)
    if overlap:
        raise ValueError(f"Overlapping input_ids between original and delta predictions: {sorted(overlap)[:5]}")
    combined = {**orig_t6, **delta_t6}

    lin = _read_csv(lineage_csv)
    expected_iids = {r["input_id"] for r in lin}
    if set(combined) != expected_iids or len(expected_iids) != 48:
        missing = sorted(expected_iids - set(combined))
        extra = sorted(set(combined) - expected_iids)
        raise ValueError(f"Combined 48 coverage mismatch: missing={len(missing)}, extra={len(extra)}")

    agreement = compute_agreement_and_export(lineage_csv.parent.parent / "evaluation/review_manifest_48.json", reviews_root)
    recs_by_rid = {r["review_id"]: r for r in agreement["records"]}

    joined: list[dict[str, Any]] = []
    unresolved_excluded = 0
    for meta in sorted(lin, key=lambda x: x["review_id"]):
        rid = meta["review_id"]
        lbl = recs_by_rid.get(rid)
        if lbl is None:
            continue
        if lbl.get("unresolved") or lbl.get("stance") not in STANCE_CLASSES:
            unresolved_excluded += 1
            continue
        pr = combined[meta["input_id"]]
        joined.append({
            "review_id": rid,
            "input_id": meta["input_id"],
            "scenario_key": meta["scenario_key"],
            "view_type": meta["view_type"],
            "exposure_subset": meta["exposure_subset"],
            "gold_stance": lbl["stance"],
            "pred_stance": pr["predicted_stance"],
            "label_source": lbl["label_source"],
        })

    sc_w = _compute_metrics_block(joined, weighted=True)
    unw = _compute_metrics_block(joined, weighted=False)
    ci = _scenario_bootstrap_ci(joined)
    by_view = {
        vt: _compute_metrics_block([r for r in joined if r["view_type"] == vt], weighted=False)
        for vt in sorted({r["view_type"] for r in joined})
    }
    official_ready = bool(agreement["human_adjudication_complete"]) and len(joined) + unresolved_excluded == 48
    if official_ready and nonvisual_control_f1 is not None and swapped_video_f1 is not None and sc_w["macro_f1"] is not None:
        g_nv = round(sc_w["macro_f1"] - nonvisual_control_f1, 6)
        g_sw = round(sc_w["macro_f1"] - swapped_video_f1, 6)
        g1 = {"status": "PASS" if (g_nv >= 0.05 and g_sw >= 0.10) else "FAIL", "gain_vs_nonvisual": g_nv, "gain_vs_swapped": g_sw}
    else:
        g1 = {"status": "PENDING_G1_PREREQUISITES", "official_double_review_complete": bool(agreement["human_adjudication_complete"])}

    return {
        "evaluation_label": "OFFICIAL_COMBINED_48" if official_ready else "PROVISIONAL_COMBINED_48",
        "combined_predictions_count": len(combined),
        "eligible_evaluated": len(joined),
        "unresolved_excluded": unresolved_excluded,
        "distinct_scenarios": len({r["scenario_key"] for r in joined}),
        "primary_scenario_weighted": sc_w,
        "unweighted_camera_level": unw,
        "scenario_cluster_bootstrap_95": ci,
        "by_view_unweighted": by_view,
        "g1_gate": g1,
    }
