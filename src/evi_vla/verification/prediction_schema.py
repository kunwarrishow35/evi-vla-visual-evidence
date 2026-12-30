"""Research prediction schema separating raw model scores from future post-processing."""
from __future__ import annotations

from typing import Any


def get_research_prediction_schema() -> dict[str, Any]:
    return {
        "schema_name": "evi_vla_research_prediction_v1",
        "schema_version": "1.0",
        "status": "PROVISIONAL_PRE_INFERENCE",
        "description": "Separates raw model outputs/logits from future calibrated confidence and post-processing. Never overwrite raw predictions.",
        "required_fields": [
            "sample_id",
            "prompt_version",
            "temporal_variant",
            "model_version",
            "processing_status",
            "allowed_choices",
            "raw_candidate_logits",
            "raw_normalized_scores",
            "raw_prediction_key",
            "raw_predicted_stance",
            "tokenizer_single_token_verified",
            "visual_token_count",
            "resized_frame_dimensions",
            "inference_latency_sec",
            "peak_gpu_memory_mib",
            "calibration_status",
            "post_processing",
        ],
        "calibration_status_values": ["uncalibrated", "calibrated_from_calibration_split_only"],
        "note": "Normalized raw logits over A/B/C are diagnostic scores, NOT calibrated confidence.",
        "post_processing_placeholders": {
            "calibrated_confidence": None,
            "calibration_temperature": None,
            "evidence_consistency_check": None,
            "abstention_decision": None,
            "post_processed_prediction_key": None,
            "post_processed_stance": None,
        },
    }
