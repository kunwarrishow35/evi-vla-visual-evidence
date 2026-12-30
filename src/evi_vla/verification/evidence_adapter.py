"""Provisional downstream evidence adapter specification & synthetic fixture helpers."""
from __future__ import annotations

from typing import Any

from .prompts import ANSWER_MAPPING


def get_provisional_evidence_adapter_schema() -> dict[str, Any]:
    return {
        "schema_name": "provisional_evidence_adapter_v1",
        "status": "PROVISIONAL_LOCAL_ADAPTER",
        "note": "Authoritative teammate evidence/schema.py not present in this repository. Do not emit production-compatible records while required measurements remain unavailable.",
        "fields": {
            "incident_id": "string — supplied upstream (never inferred by VLM)",
            "dataset": "string — e.g. 'synwts'",
            "camera_id": "string — supplied upstream camera identifier",
            "t_start": "float — requested interval start (sec)",
            "t_end": "float — requested interval end (sec)",
            "incident_type": "string — supplied candidate hypothesis in verification mode",
            "stance": "enum['supports','contradicts','not_visible'] | null when sensor_status!='ok'",
            "observation": "string | null — concrete visual evidence description",
            "confidence": "float | null — null when unmeasured/uncalibrated",
            "quality": {"blur": "float | null", "occlusion": "float | null"},
            "sensor_status": "enum['ok','unavailable']",
            "objects": "list — empty [] when no object/tracker source is available",
            "model": "string — exact model identifier",
        },
        "sensor_failure_rule": "Missing/unreadable camera MUST route as sensor_status='unavailable' with stance=null (NOT stance='not_visible').",
    }


def make_sensor_unavailable_record(
    *,
    incident_id: str,
    camera_id: str,
    t_start: float,
    t_end: float,
    hypothesis_id: str,
    reason: str,
    dataset: str = "synwts",
) -> dict[str, Any]:
    """Handle missing/unreadable cameras outside the VLM — never emits a model stance."""
    return {
        "incident_id": incident_id,
        "dataset": dataset,
        "camera_id": camera_id,
        "t_start": t_start,
        "t_end": t_end,
        "incident_type": hypothesis_id,
        "stance": None,
        "observation": f"Sensor unavailable: {reason}",
        "confidence": None,
        "quality": {"blur": None, "occlusion": None},
        "sensor_status": "unavailable",
        "objects": [],
        "model": "none_sensor_routing",
    }


def map_choice_to_stance(choice_key: str) -> str:
    k = choice_key.strip().upper()
    if k not in ANSWER_MAPPING:
        raise ValueError(f"Invalid verification choice key {choice_key!r}; expected A, B, or C")
    return ANSWER_MAPPING[k]


def make_synthetic_evidence_fixtures() -> list[dict[str, Any]]:
    """Synthetic schema-testing fixtures ONLY — explicitly ineligible for fusion."""
    return [
        {
            "synthetic": True,
            "eligible_for_fusion": False,
            "incident_id": "synthetic_case_supports_01",
            "dataset": "synwts",
            "camera_id": "synthetic_cam_01",
            "t_start": 1.0,
            "t_end": 5.0,
            "incident_type": "pedestrian_vehicle_conflict",
            "stance": "supports",
            "observation": "Synthetic example: visible converging pedestrian and vehicle paths.",
            "confidence": None,
            "quality": {"blur": None, "occlusion": None},
            "sensor_status": "ok",
            "objects": [],
            "model": "synthetic_fixture_only",
        },
        {
            "synthetic": True,
            "eligible_for_fusion": False,
            "incident_id": "synthetic_case_contradicts_02",
            "dataset": "synwts",
            "camera_id": "synthetic_cam_01",
            "t_start": 1.0,
            "t_end": 5.0,
            "incident_type": "pedestrian_vehicle_conflict",
            "stance": "contradicts",
            "observation": "Synthetic example: clear view showing safe separation.",
            "confidence": None,
            "quality": {"blur": None, "occlusion": None},
            "sensor_status": "ok",
            "objects": [],
            "model": "synthetic_fixture_only",
        },
        {
            "synthetic": True,
            "eligible_for_fusion": False,
            "incident_id": "synthetic_case_not_visible_03",
            "dataset": "synwts",
            "camera_id": "synthetic_cam_01",
            "t_start": 1.0,
            "t_end": 5.0,
            "incident_type": "pedestrian_vehicle_conflict",
            "stance": "not_visible",
            "observation": "Synthetic example: crossing occluded throughout interval.",
            "confidence": None,
            "quality": {"blur": None, "occlusion": None},
            "sensor_status": "ok",
            "objects": [],
            "model": "synthetic_fixture_only",
        },
        {
            "synthetic": True,
            "eligible_for_fusion": False,
            **make_sensor_unavailable_record(
                incident_id="synthetic_case_sensor_down_04",
                camera_id="synthetic_cam_02",
                t_start=1.0,
                t_end=5.0,
                hypothesis_id="pedestrian_vehicle_conflict",
                reason="camera stream unreadable",
            ),
        },
    ]
