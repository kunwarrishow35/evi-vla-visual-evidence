"""Inter-reviewer agreement, Cohen's kappa, and adjudication routing (pure stdlib)."""
from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Any

from .schema import ALLOWED_STANCE_TYPE_PAIRS, EVIDENCE_FIELDS

STANCES = ("supports", "contradicts", "not_visible")


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> tuple[float | None, str]:
    """Compute Cohen's kappa; explicitly returns (None, reason) when undefined."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Label lists must have equal length")
    n = len(labels_a)
    if n == 0:
        return None, "undefined_zero_joint_cases"
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    all_lbls = set(ca) | set(cb)
    pe = sum((ca[c] / n) * (cb[c] / n) for c in all_lbls)
    if abs(1.0 - pe) < 1e-12:
        return None, "undefined_perfect_chance_agreement_pe_equals_1"
    return round((po - pe) / (1.0 - pe), 6), "ok"


def compare_submissions(
    reviews_a: dict[str, dict[str, Any]],
    reviews_b: dict[str, dict[str, Any]],
    panel_case_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Compare independent Reviewer A and B final submissions without mutating them."""
    all_cases = sorted(set(panel_case_ids or []) | set(reviews_a) | set(reviews_b))
    missing_a = sorted(c for c in all_cases if c not in reviews_a)
    missing_b = sorted(c for c in all_cases if c not in reviews_b)
    unresolved = sorted(
        c for c in all_cases
        if reviews_a.get(c, {}).get("review_status") in ("unresolved", "needs_adjudication")
        or reviews_b.get(c, {}).get("review_status") in ("unresolved", "needs_adjudication")
    )
    joint_cases = sorted(
        c for c in all_cases
        if c in reviews_a and c in reviews_b
        and reviews_a[c].get("review_status") == "submitted"
        and reviews_b[c].get("review_status") == "submitted"
    )

    if not joint_cases:
        return {
            "joint_reviewed_count": 0,
            "missing_reviewer_a": missing_a,
            "missing_reviewer_b": missing_b,
            "unresolved_or_flagged_cases": unresolved,
            "raw_stance_agreement": None,
            "raw_incident_type_agreement": None,
            "stance_cohens_kappa": None,
            "stance_kappa_status": "undefined_zero_joint_cases",
            "type_cohens_kappa": None,
            "type_kappa_status": "undefined_zero_joint_cases",
            "stance_confusion_a_then_b": {},
            "disputed_evidence_fields": {},
            "adjudication_queue": [],
        }

    sa = [str(reviews_a[c]["stance"]) for c in joint_cases]
    sb = [str(reviews_b[c]["stance"]) for c in joint_cases]
    ta = [str(reviews_a[c]["incident_type"]) for c in joint_cases]
    tb = [str(reviews_b[c]["incident_type"]) for c in joint_cases]

    raw_s = sum(1 for a, b in zip(sa, sb) if a == b) / len(joint_cases)
    raw_t = sum(1 for a, b in zip(ta, tb) if a == b) / len(joint_cases)
    k_s, k_s_stat = cohens_kappa(sa, sb)
    k_t, k_t_stat = cohens_kappa(ta, tb)

    cm: dict[str, dict[str, int]] = {s1: {s2: 0 for s2 in STANCES} for s1 in STANCES}
    for a, b in zip(sa, sb):
        if a in cm and b in cm[a]:
            cm[a][b] += 1

    disputed_ev: dict[str, int] = {}
    for f in EVIDENCE_FIELDS:
        disputed_ev[f] = sum(1 for c in joint_cases if str(reviews_a[c].get(f, "")) != str(reviews_b[c].get(f, "")))

    adj_queue: list[dict[str, Any]] = []
    for c in joint_cases:
        ra, rb = reviews_a[c], reviews_b[c]
        diff_s = ra["stance"] != rb["stance"]
        diff_t = ra["incident_type"] != rb["incident_type"]
        high_stakes = ra["incident_type"] in ("collision", "near_miss") or rb["incident_type"] in ("collision", "near_miss")
        if diff_s or diff_t:
            adj_queue.append({
                "case_id": c,
                "reason": "disputed_contact_or_near_miss" if high_stakes else "stance_or_type_disagreement",
                "reviewer_a": f"{ra['stance']}/{ra['incident_type']}",
                "reviewer_b": f"{rb['stance']}/{rb['incident_type']}",
                "priority": "HIGH" if high_stakes else "NORMAL",
            })

    return {
        "joint_reviewed_count": len(joint_cases),
        "missing_reviewer_a": missing_a,
        "missing_reviewer_b": missing_b,
        "unresolved_or_flagged_cases": unresolved,
        "raw_stance_agreement": round(raw_s, 6),
        "raw_incident_type_agreement": round(raw_t, 6),
        "stance_cohens_kappa": k_s,
        "stance_kappa_status": k_s_stat,
        "type_cohens_kappa": k_t,
        "type_kappa_status": k_t_stat,
        "stance_confusion_a_then_b": cm,
        "disputed_evidence_fields": disputed_ev,
        "adjudication_queue": adj_queue,
    }


def export_score_py_gold_csv(
    adjudicated_records: list[dict[str, Any]],
    private_case_mapping: dict[str, dict[str, str]],
    dest_path: Path,
) -> int:
    """Export finalized adjudicated records compatible with reference score.py.

    Refuses unresolved rows or illegal stance/type pairs. Never mutates inputs.
    """
    rows: list[dict[str, str]] = []
    for rec in sorted(adjudicated_records, key=lambda r: str(r["case_id"])):
        cid = str(rec["case_id"])
        status = str(rec.get("review_status", ""))
        if status != "submitted":
            raise ValueError(f"Cannot export non-finalized case {cid} (status={status})")
        s = str(rec["stance"])
        t = str(rec["incident_type"])
        if t not in ALLOWED_STANCE_TYPE_PAIRS.get(s, set()):
            raise ValueError(f"Illegal stance/type pair for {cid}: {s}/{t}")
        meta = private_case_mapping[cid]
        rows.append({
            "case_id": cid,
            "scenario_id": meta["scenario_key"],
            "view": meta["view_type"],
            "stance": s,
            "incident_type": t,
        })
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    with dest_path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case_id", "scenario_id", "view", "stance", "incident_type"])
        w.writeheader()
        w.writerows(rows)
    return len(rows)
