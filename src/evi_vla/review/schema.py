"""Fixed Stage 2A blind review rubric schema and strict submission validation."""
from __future__ import annotations

from typing import Any

RUBRIC_VERSION = "v1"
FIXED_CLAIM = "This camera shows a pedestrian and vehicle in conflict during the supplied interval."

EVIDENCE_FIELDS = (
    "ped_visible",
    "vehicle_or_ego_context",
    "interaction_visible",
    "closing",
    "avoidance",
    "visible_contact",
    "visible_clearance",
)

ALLOWED_EVIDENCE_VALUES = {"yes", "no", "unclear", "NA"}

ALLOWED_STANCE_TYPE_PAIRS: dict[str, set[str]] = {
    "supports": {"collision", "near_miss", "pedestrian_vehicle_conflict"},
    "contradicts": {"no_incident"},
    "not_visible": {"unknown"},
}

ALLOWED_REVIEW_STATUSES = {"draft", "submitted", "needs_adjudication", "unresolved"}

# Fields allowed in blind frontend responses — strictly no private/identifying metadata!
BLIND_PUBLIC_FIELDS = (
    "case_id",
    "panel_order",
    "relative_times_sec",
    "frame_numbers",
    "frame_urls",
)


def empty_review_record(case_id: str, reviewer: str) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "reviewer": reviewer,
        "rubric_version": RUBRIC_VERSION,
        "review_status": "draft",
        "ped_visible": "",
        "vehicle_or_ego_context": "",
        "interaction_visible": "",
        "closing": "",
        "avoidance": "",
        "visible_contact": "",
        "visible_clearance": "",
        "stance": "",
        "incident_type": "",
        "evidence_frames": [],
        "reason": "",
    }


def validate_review_record(rec: dict[str, Any], require_complete: bool = False) -> list[str]:
    """Validate a review record; never infers labels from evidence fields."""
    errors: list[str] = []
    if not str(rec.get("case_id", "")).strip():
        errors.append("missing_case_id")
    if not str(rec.get("reviewer", "")).strip():
        errors.append("missing_reviewer")

    status = str(rec.get("review_status", "draft"))
    if status not in ALLOWED_REVIEW_STATUSES:
        errors.append(f"invalid_review_status:{status}")

    ev_frames = rec.get("evidence_frames", [])
    if not isinstance(ev_frames, list) or not all(isinstance(x, int) and not isinstance(x, bool) and 1 <= x <= 8 for x in ev_frames):
        errors.append("evidence_frames_must_be_ints_1_to_8")
        ev_frames = []

    has_affirmative = False
    for f in EVIDENCE_FIELDS:
        val = str(rec.get(f, "")).strip()
        if not val:
            if require_complete:
                errors.append(f"missing_evidence_field:{f}")
        elif val not in ALLOWED_EVIDENCE_VALUES:
            errors.append(f"invalid_evidence_value:{f}={val}")
        elif val == "yes":
            has_affirmative = True

    stance = str(rec.get("stance", "")).strip()
    inc_type = str(rec.get("incident_type", "")).strip()
    if stance or inc_type:
        if stance not in ALLOWED_STANCE_TYPE_PAIRS:
            errors.append(f"invalid_stance:{stance}")
        elif inc_type not in ALLOWED_STANCE_TYPE_PAIRS[stance]:
            errors.append(f"invalid_stance_type_pair:{stance}/{inc_type}")
    elif require_complete:
        errors.append("missing_stance_and_incident_type")

    reason = str(rec.get("reason", "")).strip()
    if require_complete:
        if not reason:
            errors.append("missing_reason")
        if (has_affirmative or stance == "supports") and len(ev_frames) < 1:
            errors.append("affirmative_decision_requires_at_least_one_evidence_frame")
        # Temporal claims require >=2 distinct frames when marked yes
        if any(str(rec.get(f, "")).strip() == "yes" for f in ("closing", "avoidance")) and len(set(ev_frames)) < 2:
            errors.append("temporal_motion_claim_requires_at_least_two_evidence_frames")

    return errors
