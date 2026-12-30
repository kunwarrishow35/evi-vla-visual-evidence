"""Reusable candidate-hypothesis interface for per-camera visual evidence verification."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CandidateHypothesis:
    hypothesis_id: str
    claim_text: str
    description: str


PRIMARY_HYPOTHESIS = CandidateHypothesis(
    hypothesis_id="pedestrian_vehicle_conflict",
    claim_text="This camera shows a pedestrian and vehicle in conflict during the supplied interval.",
    description="Fixed primary baseline hypothesis applied identically to every case regardless of outcome.",
)

SUPPORTED_HYPOTHESES: dict[str, CandidateHypothesis] = {
    PRIMARY_HYPOTHESIS.hypothesis_id: PRIMARY_HYPOTHESIS,
}


def get_hypothesis(hypothesis_id: str) -> CandidateHypothesis:
    """Resolve a registered candidate hypothesis without inventing unsupported enum values."""
    if hypothesis_id not in SUPPORTED_HYPOTHESES:
        raise ValueError(
            f"Unsupported hypothesis_id {hypothesis_id!r}; registered: {sorted(SUPPORTED_HYPOTHESES)}"
        )
    return SUPPORTED_HYPOTHESES[hypothesis_id]
