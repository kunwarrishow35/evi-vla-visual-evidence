"""Pure CPU FIT-only template-majority baseline for closed-choice native VQA.

Strictly fits on FIT reference answers ONLY. Never fits on DEVELOPMENT,
CALIBRATION, or LOCKED_VALIDATION. Remaps the FIT majority *semantic answer text*
to the current sample's choice letter where uniquely present; otherwise abstains.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any


def fit_template_majority(
    fit_inputs: list[dict[str, Any]],
    fit_references: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Build deterministic FIT-only majority answer text table keyed by question template."""
    ref_by_id = {r["sample_id"]: r for r in fit_references}
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for inp in fit_inputs:
        ref = ref_by_id.get(inp["sample_id"])
        if not ref or not inp.get("choices"):
            continue
        ans_text = str(ref.get("normalized_answer_text", "")).strip()
        if not ans_text:
            continue
        counts[inp["question"].strip()][ans_text.lower()] += 1

    model: dict[str, dict[str, Any]] = {}
    for q, ctr in sorted(counts.items()):
        total = sum(ctr.values())
        # Deterministic tie-break: highest count, then lexicographically smallest answer text
        best_text, best_cnt = sorted(ctr.items(), key=lambda x: (-x[1], x[0]))[0]
        tied = sum(1 for _, c in ctr.items() if c == best_cnt) > 1
        model[q] = {
            "majority_answer_text_lower": best_text,
            "majority_count": best_cnt,
            "total_fit_count": total,
            "fit_share": round(best_cnt / total, 4),
            "tie_broken": tied,
            "top_3": ctr.most_common(3),
        }
    return model


def predict_template_majority(
    model: dict[str, dict[str, Any]],
    inputs: list[dict[str, Any]],
    references: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Predict on inputs via FIT majority semantic text remapped to current choices."""
    ref_by_id = {r["sample_id"]: r for r in references} if references else {}
    preds = []
    covered = 0
    abstained = 0
    unseen_template = 0
    text_missing_in_choices = 0
    correct = 0
    scored = 0

    for inp in inputs:
        q = inp["question"].strip()
        choices = inp.get("choices") or []
        entry = model.get(q)
        pred_key: str | None = None
        reason = ""
        if entry is None:
            unseen_template += 1
            abstained += 1
            reason = "unseen_template_in_fit"
        else:
            target_t = entry["majority_answer_text_lower"]
            hits = [ch["key"] for ch in choices if str(ch["text"]).strip().lower() == target_t]
            if len(hits) == 1:
                pred_key = hits[0]
                covered += 1
                reason = "semantic_text_match"
            else:
                text_missing_in_choices += 1
                abstained += 1
                reason = "majority_text_not_in_choices" if not hits else "ambiguous_choice_match"
        rec: dict[str, Any] = {"sample_id": inp["sample_id"], "pred_key": pred_key, "reason": reason}
        if inp["sample_id"] in ref_by_id:
            scored += 1
            gold = ref_by_id[inp["sample_id"]]["normalized_answer_key"]
            rec["correct"] = (pred_key == gold)
            if pred_key == gold:
                correct += 1
        preds.append(rec)

    return {
        "total": len(inputs),
        "covered": covered,
        "abstained": abstained,
        "unseen_template": unseen_template,
        "text_missing_in_choices": text_missing_in_choices,
        "coverage_rate": round(covered / len(inputs), 4) if inputs else 0.0,
        "accuracy_over_all": round(correct / scored, 4) if scored else None,
        "accuracy_over_covered": round(correct / covered, 4) if covered else None,
        "predictions": preds,
    }
