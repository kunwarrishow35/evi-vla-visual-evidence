"""Offline evaluator & G1 image-use gate for frozen Qwen3 predictions vs reviewed labels."""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

STANCE_CLASSES: tuple[str, ...] = ("supports", "contradicts", "not_visible")
EXPECTED_FROZEN_SHA256 = "8d98dd6b42ad9bb24e4fc9fe040e4d0128a342818a3b18f0532bc1290dc6834a"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _confusion_and_metrics(
    rows: list[dict[str, Any]],
    *,
    weighted: bool = False,
) -> dict[str, Any]:
    """Compute ordinary or scenario-weighted (1 / n_eligible_in_scenario) stance metrics."""
    sc_counts = Counter(r["scenario_key"] for r in rows)
    cm: dict[str, dict[str, float]] = {g: {p: 0.0 for p in STANCE_CLASSES} for g in STANCE_CLASSES}
    gold_w: Counter[str] = Counter()
    pred_w: Counter[str] = Counter()
    total_w = 0.0
    correct_w = 0.0
    for r in rows:
        w = (1.0 / sc_counts[r["scenario_key"]]) if weighted else 1.0
        g, p = r["gold_stance"], r["pred_stance"]
        cm[g][p] += w
        gold_w[g] += w
        pred_w[p] += w
        total_w += w
        if g == p:
            correct_w += w

    per_class: dict[str, dict[str, Any]] = {}
    f1s: list[float] = []
    absent: list[str] = []
    for c in STANCE_CLASSES:
        tp = cm[c][c]
        fp = sum(cm[g][c] for g in STANCE_CLASSES if g != c)
        fn = sum(cm[c][p] for p in STANCE_CLASSES if p != c)
        sup = gold_w[c]
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = (tp / sup) if sup > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if sup > 0 else None)
        if sup == 0:
            absent.append(c)
        elif f1 is not None:
            f1s.append(f1)
        per_class[c] = {
            "support": round(sup, 4),
            "predicted": round(pred_w[c], 4),
            "precision": round(prec, 6) if prec is not None else None,
            "recall": round(rec, 6) if rec is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        }
    macro_f1_all = (sum(f1s) / len(STANCE_CLASSES)) if not absent and len(f1s) == len(STANCE_CLASSES) else None
    macro_f1_present = (sum(f1s) / len(f1s)) if f1s else None
    return {
        "weighted": weighted,
        "accuracy": round(correct_w / total_w, 6) if total_w > 0 else None,
        "macro_f1_fixed3": round(macro_f1_all, 6) if macro_f1_all is not None else None,
        "macro_f1_present": round(macro_f1_present, 6) if macro_f1_present is not None else None,
        "absent_gold_classes": absent,
        "per_class": per_class,
        "confusion_matrix": {g: {p: round(v, 4) for p, v in d.items()} for g, d in cm.items()},
    }


def _scenario_bootstrap_macro_f1_ci(rows: list[dict[str, Any]], *, n_boot: int = 2000, seed: int = 42) -> dict[str, Any]:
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
        m = _confusion_and_metrics(draw, weighted=True)
        if m["macro_f1_fixed3"] is not None:
            vals.append(m["macro_f1_fixed3"])
    if len(vals) < 100:
        return {"n_boot": len(vals), "ci95": None, "reason": "insufficient_valid_three_class_draws"}
    vals.sort()
    return {
        "n_boot": len(vals),
        "ci95": [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals))], 4)],
    }


def load_predictions_verified(pred_path: Path, expected_sha256: str | None = EXPECTED_FROZEN_SHA256) -> dict[str, dict[str, Any]]:
    """Verify SHA-256 and reject duplicate input_id entries."""
    actual = sha256_file(pred_path)
    if expected_sha256 and actual.lower() != expected_sha256.lower():
        raise ValueError(f"Prediction SHA-256 mismatch: expected={expected_sha256}, actual={actual}")
    out: dict[str, dict[str, Any]] = {}
    for ln in pred_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        iid = str(obj["input_id"])
        if iid in out:
            raise ValueError(f"Duplicate input_id in predictions: {iid!r}")
        out[iid] = obj
    return out


def evaluate_predictions_against_reviews(
    *,
    lineage_csv: Path,
    reviews_root: Path,
    predictions_path: Path | None,
    expected_pred_sha256: str | None = EXPECTED_FROZEN_SHA256,
    nonvisual_control_f1: float | None = None,
    swapped_video_f1: float | None = None,
    config_filter: str = "T6",
) -> dict[str, Any]:
    """Evaluate frozen Qwen3 predictions strictly on resolved human-reviewed labels."""
    lineage = list(csv.DictReader(lineage_csv.open(encoding="utf-8", newline="")))
    seen_rids: set[str] = set()
    lin_by_rid: dict[str, dict[str, str]] = {}
    for row in lineage:
        rid = row["review_id"]
        if rid in seen_rids:
            raise ValueError(f"Duplicate review_id in lineage: {rid!r}")
        seen_rids.add(rid)
        lin_by_rid[rid] = row

    # Collect finalized human labels (adjudication > consensus A+B > single reviewer A/B marked provisional)
    by_r: dict[str, dict[str, dict[str, Any]]] = {"A": {}, "B": {}, "adjudication": {}}
    for key, sub in (("A", "reviewer_A"), ("B", "reviewer_B"), ("adjudication", "adjudication")):
        d = reviews_root / sub
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.json")):
            obj = json.loads(p.read_text(encoding="utf-8"))
            rid = str(obj.get("review_id", ""))
            if not rid:
                continue
            if rid in by_r[key]:
                raise ValueError(f"Duplicate review record for {rid} in {sub}")
            by_r[key][rid] = obj

    labels: dict[str, dict[str, Any]] = {}
    unresolved_excluded = 0
    for rid in sorted(lin_by_rid):
        ra, rb, adj = by_r["A"].get(rid), by_r["B"].get(rid), by_r["adjudication"].get(rid)
        chosen = None
        if adj is not None:
            chosen = {**adj, "label_source": "adjudication"}
        elif ra is not None and rb is not None:
            sa = "__UNR__" if ra.get("unresolved") else ra.get("stance")
            sb = "__UNR__" if rb.get("unresolved") else rb.get("stance")
            if sa == sb:
                chosen = {**ra, "label_source": "consensus_AB"}
        elif ra is not None:
            chosen = {**ra, "label_source": "provisional_A_only"}
        elif rb is not None:
            chosen = {**rb, "label_source": "provisional_B_only"}
        if chosen is None:
            continue
        if chosen.get("unresolved") or chosen.get("stance") not in STANCE_CLASSES:
            unresolved_excluded += 1
            continue
        labels[rid] = chosen

    if not labels:
        return {
            "status": "EVALUATION_PENDING_HUMAN_LABELS",
            "total_panel_items": len(lin_by_rid),
            "reviewed_resolved": 0,
            "unresolved_excluded": unresolved_excluded,
            "predictions_present": bool(predictions_path and predictions_path.is_file()),
            "expected_pred_sha256": expected_pred_sha256,
            "g1_gate": {"status": "PENDING_LABELS_AND_CONTROLS"},
        }

    if predictions_path is None or not predictions_path.is_file():
        return {
            "status": "EVALUATION_PENDING_PREDICTIONS_FILE",
            "total_panel_items": len(lin_by_rid),
            "reviewed_resolved": len(labels),
            "unresolved_excluded": unresolved_excluded,
            "expected_pred_sha256": expected_pred_sha256,
        }

    preds = load_predictions_verified(predictions_path, expected_pred_sha256)
    joined: list[dict[str, Any]] = []
    missing_preds: list[str] = []
    for rid, lbl in sorted(labels.items()):
        meta = lin_by_rid[rid]
        iid = meta["input_id"]
        if iid not in preds:
            missing_preds.append(iid)
            continue
        pr = preds[iid]
        if pr.get("status") != "OK":
            continue
        if pr.get("config_id") and config_filter and pr["config_id"] != config_filter:
            raise ValueError(f"Config mismatch for {iid}: got {pr['config_id']} != {config_filter}")
        p_stance = pr.get("predicted_stance")
        if p_stance not in STANCE_CLASSES:
            raise ValueError(f"Invalid predicted_stance for {iid}: {p_stance!r}")
        joined.append({
            "review_id": rid,
            "input_id": iid,
            "scenario_key": meta["scenario_key"],
            "view_type": meta["view_type"],
            "gold_stance": lbl["stance"],
            "pred_stance": p_stance,
            "label_source": lbl["label_source"],
        })

    if not joined:
        return {
            "status": "EVALUATION_PENDING_MATCHING_PREDICTIONS",
            "reviewed_resolved": len(labels),
            "missing_prediction_input_ids": missing_preds,
        }

    ordinary = _confusion_and_metrics(joined, weighted=False)
    weighted = _confusion_and_metrics(joined, weighted=True)
    ci = _scenario_bootstrap_macro_f1_ci(joined)
    per_view = {
        vt: _confusion_and_metrics([r for r in joined if r["view_type"] == vt], weighted=False)
        for vt in sorted({r["view_type"] for r in joined})
    }
    n = len(joined)
    non_sup = sum(1 for r in joined if r["gold_stance"] != "supports")
    non_con = sum(1 for r in joined if r["gold_stance"] != "contradicts")
    false_sup = sum(1 for r in joined if r["gold_stance"] != "supports" and r["pred_stance"] == "supports")
    false_con = sum(1 for r in joined if r["gold_stance"] != "contradicts" and r["pred_stance"] == "contradicts")

    # G1 image-use gate (Roadmap p. 11)
    model_f1 = weighted["macro_f1_fixed3"]
    if len(labels) < 48 or model_f1 is None or nonvisual_control_f1 is None or swapped_video_f1 is None:
        g1 = {
            "status": "PENDING_G1_PREREQUISITES",
            "reviewed_resolved": len(labels),
            "required_reviewed_items": 48,
            "model_scenario_weighted_macro_f1": model_f1,
            "nonvisual_control_f1": nonvisual_control_f1,
            "swapped_video_f1": swapped_video_f1,
            "min_gain_vs_nonvisual": 0.05,
            "min_gain_vs_swapped": 0.10,
        }
    else:
        g_nv = round(model_f1 - nonvisual_control_f1, 6)
        g_sw = round(model_f1 - swapped_video_f1, 6)
        g1 = {
            "status": "PASS" if (g_nv >= 0.05 and g_sw >= 0.10) else "FAIL",
            "model_scenario_weighted_macro_f1": model_f1,
            "nonvisual_control_f1": nonvisual_control_f1,
            "gain_vs_nonvisual": g_nv,
            "swapped_video_f1": swapped_video_f1,
            "gain_vs_swapped": g_sw,
        }

    return {
        "status": "EVALUATED",
        "total_panel_items": len(lin_by_rid),
        "reviewed_resolved": len(labels),
        "evaluated_joined": n,
        "unresolved_excluded": unresolved_excluded,
        "missing_prediction_count": len(missing_preds),
        "distinct_scenarios_evaluated": len({r["scenario_key"] for r in joined}),
        "coverage_of_panel": round(n / len(lin_by_rid), 6),
        "label_source_counts": dict(Counter(r["label_source"] for r in joined)),
        "ordinary_metrics": ordinary,
        "scenario_weighted_metrics": weighted,
        "scenario_bootstrap_macro_f1": ci,
        "false_supports_count": false_sup,
        "false_supports_rate": round(false_sup / non_sup, 6) if non_sup else None,
        "false_contradicts_count": false_con,
        "false_contradicts_rate": round(false_con / non_con, 6) if non_con else None,
        "per_view_metrics": per_view,
        "g1_gate": g1,
    }
