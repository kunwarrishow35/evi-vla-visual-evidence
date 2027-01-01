"""Future scoring interfaces for Track A (Native VQA) and Track B (Verification).

Never fabricates labels or reports accuracy/F1 without authentic predictions
and verified reference labels. Handles absent classes transparently.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

STANCE_CLASSES: tuple[str, ...] = ("supports", "contradicts", "not_visible")


def score_native_vqa_predictions(
    *,
    visual_preds: list[dict[str, Any]],
    text_only_preds: list[dict[str, Any]],
    references: list[dict[str, Any]],
    fit_majority_model: dict[str, Any] | None = None,
    metadata_by_id: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Track A Native VQA metrics strictly joined by opaque ``sample_id``."""
    ref_map = {r["sample_id"]: r for r in references}
    vis_map = {p["sample_id"]: p for p in visual_preds}
    txt_map = {p["sample_id"]: p for p in text_only_preds}
    if set(ref_map) != set(vis_map) or set(ref_map) != set(txt_map):
        raise ValueError(
            f"Native VQA ID mismatch: refs={len(ref_map)}, vis={len(vis_map)}, txt={len(txt_map)}"
        )

    n = len(ref_map)
    vis_ok = txt_ok = both_ok = vis_only = txt_only = both_wrong = 0
    fit_cov = fit_ok = 0
    per_tmpl: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "vis_ok": 0, "txt_ok": 0})
    per_view: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "vis_ok": 0, "txt_ok": 0})
    per_sc: dict[str, dict[str, int]] = defaultdict(lambda: {"n": 0, "vis_ok": 0, "txt_ok": 0})

    for sid in sorted(ref_map):
        ref = ref_map[sid]
        gold = str(ref["normalized_answer_key"]).upper()
        pv = str(vis_map[sid]["predicted_letter"]).upper()
        pt = str(txt_map[sid]["predicted_letter"]).upper()
        ok_v = pv == gold
        ok_t = pt == gold
        vis_ok += int(ok_v)
        txt_ok += int(ok_t)
        if ok_v and ok_t:
            both_ok += 1
        elif ok_v:
            vis_only += 1
        elif ok_t:
            txt_only += 1
        else:
            both_wrong += 1

        meta = (metadata_by_id or {}).get(sid, {})
        tmpl = meta.get("question_template") or ref.get("question_template", "unknown")
        view = meta.get("view_type", "unknown")
        sc = meta.get("scenario_key", "unknown")
        for bucket in (per_tmpl[tmpl], per_view[view], per_sc[sc]):
            bucket["n"] += 1
            bucket["vis_ok"] += int(ok_v)
            bucket["txt_ok"] += int(ok_t)

        if fit_majority_model is not None and tmpl in fit_majority_model:
            maj_txt = str(fit_majority_model[tmpl].get("majority_answer_text_lower", "")).strip().lower()
            choice_texts = [str(c.get("text", "")).strip().lower() for c in ref.get("choices", [])]
            if choice_texts and maj_txt in choice_texts:
                fit_cov += 1
                if maj_txt == str(ref.get("normalized_answer_text", "")).strip().lower():
                    fit_ok += 1

    sc_vis_accs = [b["vis_ok"] / b["n"] for b in per_sc.values() if b["n"] > 0]
    sc_txt_accs = [b["txt_ok"] / b["n"] for b in per_sc.values() if b["n"] > 0]
    return {
        "n": n,
        "visual_accuracy": round(vis_ok / n, 6) if n else None,
        "text_only_accuracy": round(txt_ok / n, 6) if n else None,
        "visual_correct": vis_ok,
        "text_only_correct": txt_ok,
        "visual_minus_text_pp": round(100.0 * (vis_ok - txt_ok) / n, 2) if n else None,
        "contingency": {
            "both_correct": both_ok,
            "visual_only_correct": vis_only,
            "text_only_correct": txt_only,
            "both_wrong": both_wrong,
        },
        "fit_template_majority_baseline": (
            {
                "total": n,
                "covered": fit_cov,
                "correct": fit_ok,
                "accuracy_over_all": round(fit_ok / n, 6) if n else None,
                "accuracy_over_covered": round(fit_ok / fit_cov, 6) if fit_cov else None,
            }
            if fit_majority_model is not None
            else None
        ),
        "per_template": {
            k: {**v, "vis_acc": round(v["vis_ok"] / v["n"], 6), "txt_acc": round(v["txt_ok"] / v["n"], 6)}
            for k, v in sorted(per_tmpl.items())
        },
        "per_view": {
            k: {**v, "vis_acc": round(v["vis_ok"] / v["n"], 6), "txt_acc": round(v["txt_ok"] / v["n"], 6)}
            for k, v in sorted(per_view.items())
        },
        "scenario_macro_visual_accuracy": round(sum(sc_vis_accs) / len(sc_vis_accs), 6) if sc_vis_accs else None,
        "scenario_macro_text_accuracy": round(sum(sc_txt_accs) / len(sc_txt_accs), 6) if sc_txt_accs else None,
        "distinct_scenarios": len(per_sc),
    }


def score_verification_predictions(
    *,
    predictions: list[dict[str, Any]],
    verified_labels: list[dict[str, Any]],
    metadata_by_id: dict[str, dict[str, Any]] | None = None,
    resolution: str | None = None,
    label_mode: str = "resolution_specific",
) -> dict[str, Any]:
    """Compute Track B verification metrics strictly on resolved, human-verified labels.

    Unresolved records are explicitly excluded from the verified denominator.
    Absent gold classes have precision/recall/F1 reported as ``None`` and flagged.
    """
    eligible_refs: dict[str, dict[str, Any]] = {}
    unresolved_excluded = 0
    for lbl in verified_labels:
        if lbl.get("unresolved") or lbl.get("stance") not in STANCE_CLASSES:
            unresolved_excluded += 1
            continue
        eligible_refs[lbl["case_key"]] = lbl

    if not eligible_refs:
        return {
            "status": "LABELS_PENDING",
            "n_verified": 0,
            "unresolved_excluded": unresolved_excluded,
            "resolution": resolution,
            "label_mode": label_mode,
        }

    pred_map = {p["case_key"]: p for p in predictions}
    shared_keys = sorted(set(eligible_refs) & set(pred_map))
    if not shared_keys:
        raise ValueError("No overlapping case_key between predictions and verified labels")

    cm: dict[str, dict[str, int]] = {g: {p: 0 for p in STANCE_CLASSES} for g in STANCE_CLASSES}
    gold_support: Counter[str] = Counter()
    pred_counts: Counter[str] = Counter()
    by_view: dict[str, list[tuple[str, str]]] = defaultdict(list)
    correct = 0

    for ck in shared_keys:
        g = eligible_refs[ck]["stance"]
        p = pred_map[ck]["predicted_stance"]
        if p not in STANCE_CLASSES:
            raise ValueError(f"Invalid predicted_stance {p!r} for {ck}")
        cm[g][p] += 1
        gold_support[g] += 1
        pred_counts[p] += 1
        correct += int(g == p)
        vt = (metadata_by_id or {}).get(ck, {}).get("view_type", "unknown")
        by_view[vt].append((g, p))

    n = len(shared_keys)
    per_class: dict[str, dict[str, Any]] = {}
    f1s_present: list[float] = []
    absent_classes: list[str] = []
    for cls in STANCE_CLASSES:
        tp = cm[cls][cls]
        fp = sum(cm[g][cls] for g in STANCE_CLASSES if g != cls)
        fn = sum(cm[cls][p] for p in STANCE_CLASSES if p != cls)
        sup = gold_support[cls]
        prec = (tp / (tp + fp)) if (tp + fp) > 0 else None
        rec = (tp / sup) if sup > 0 else None
        f1 = (2 * prec * rec / (prec + rec)) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if sup > 0 else None)
        if sup == 0:
            absent_classes.append(cls)
        elif f1 is not None:
            f1s_present.append(f1)
        per_class[cls] = {
            "support": int(sup),
            "predicted_count": int(pred_counts[cls]),
            "precision": round(prec, 6) if prec is not None else None,
            "recall": round(rec, 6) if rec is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        }

    non_sup = n - gold_support["supports"]
    non_con = n - gold_support["contradicts"]
    false_sup = sum(cm[g]["supports"] for g in STANCE_CLASSES if g != "supports")
    false_con = sum(cm[g]["contradicts"] for g in STANCE_CLASSES if g != "contradicts")
    decisive_n = pred_counts["supports"] + pred_counts["contradicts"]

    return {
        "status": "SCORED",
        "resolution": resolution,
        "label_mode": label_mode,
        "n_verified": n,
        "unresolved_excluded": unresolved_excluded,
        "accuracy": round(correct / n, 6),
        "macro_f1_present_classes": round(sum(f1s_present) / len(f1s_present), 6) if f1s_present else None,
        "absent_gold_classes": absent_classes,
        "absent_class_warning": bool(absent_classes),
        "per_class": per_class,
        "confusion_matrix": cm,
        "support_counts": {k: int(gold_support[k]) for k in STANCE_CLASSES},
        "not_visible_prediction_rate": round(pred_counts["not_visible"] / n, 6),
        "false_supports_rate": round(false_sup / non_sup, 6) if non_sup > 0 else None,
        "false_contradicts_rate": round(false_con / non_con, 6) if non_con > 0 else None,
        "decisive_prediction_coverage": round(decisive_n / n, 6),
        "per_view": {
            vt: {"n": len(pairs), "accuracy": round(sum(1 for g, p in pairs if g == p) / len(pairs), 6)}
            for vt, pairs in sorted(by_view.items())
        },
    }


def compute_metrics_schema_summary(
    *,
    model_load_sec: float | None = None,
    forward_sec_list: list[float] | None = None,
    total_call_sec_list: list[float] | None = None,
    peak_allocated_mib: float | None = None,
    peak_reserved_mib: float | None = None,
    processed_resolution: str | None = None,
    effective_visual_tokens: int | None = None,
) -> dict[str, Any]:
    fwds = forward_sec_list or []
    tots = total_call_sec_list or []
    return {
        "model_load_sec": model_load_sec,
        "mean_forward_sec": round(sum(fwds) / len(fwds), 6) if fwds else None,
        "total_forward_sec": round(sum(fwds), 6) if fwds else None,
        "mean_total_call_sec": round(sum(tots) / len(tots), 6) if tots else None,
        "peak_allocated_mib": peak_allocated_mib,
        "peak_reserved_mib": peak_reserved_mib,
        "processed_resolution": processed_resolution,
        "effective_visual_tokens": effective_visual_tokens,
    }
