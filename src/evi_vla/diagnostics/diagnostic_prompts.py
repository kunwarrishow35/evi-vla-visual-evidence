"""Exact prompts, option rotations, and grounding probes for Stage 3C diagnostics."""
from __future__ import annotations

import hashlib
from typing import Any

SEMANTIC_ORDER: tuple[str, ...] = ("supports", "contradicts", "not_visible")
LETTERS_3: tuple[str, ...] = ("A", "B", "C")
GROUNDING_ORDER: tuple[str, ...] = ("yes", "no", "cannot_determine")

# Exact Stage 2D/2E baseline verification system & user text (verbatim)
BASELINE_SYSTEM_PROMPT = (
    "You are a visual evidence verifier examining traffic\n"
    "camera footage. Base your decision only on the supplied\n"
    "visual evidence. Do not assume events outside the\n"
    "observed interval."
)

SEMANTIC_OPTION_TEXT: dict[str, str] = {
    "supports": "The visible evidence supports the hypothesis.",
    "contradicts": (
        "The relevant interaction is sufficiently visible\n"
        "and the evidence contradicts the hypothesis."
    ),
    "not_visible": (
        "The available visual evidence is insufficient to\n"
        "determine whether the hypothesis is true."
    ),
}

# Experiment D2 — Answer letter and position rotations (same wording, hypothesis, system prompt)
D2_MAPPINGS: dict[str, dict[str, str]] = {
    "orig": {"A": "supports", "B": "contradicts", "C": "not_visible"},
    "rot1": {"A": "not_visible", "B": "supports", "C": "contradicts"},
    "rot2": {"A": "contradicts", "B": "not_visible", "C": "supports"},
}


def build_verification_user_prompt(mapping_id: str) -> str:
    """Build verification user prompt with semantic options placed in the requested letter slots."""
    if mapping_id not in D2_MAPPINGS:
        raise ValueError(f"Unknown D2 mapping_id: {mapping_id!r}")
    l2s = D2_MAPPINGS[mapping_id]
    return (
        "Watch the supplied single-camera frames in chronological\n"
        "order.\n\n"
        "Candidate hypothesis:\n"
        "This camera shows a pedestrian and vehicle in conflict\n"
        "during the supplied interval.\n\n"
        "Choose exactly one answer:\n\n"
        f"A — {SEMANTIC_OPTION_TEXT[l2s['A']]}\n\n"
        f"B — {SEMANTIC_OPTION_TEXT[l2s['B']]}\n\n"
        f"C — {SEMANTIC_OPTION_TEXT[l2s['C']]}\n\n"
        "Return only A, B, or C."
    )


def remap_letter_scores_to_semantic(
    letter_scores: dict[str, float],
    mapping_id: str,
) -> dict[str, float]:
    """Invert a D2 letter-keyed dict into canonical semantic order."""
    if mapping_id not in D2_MAPPINGS:
        raise ValueError(f"Unknown D2 mapping_id: {mapping_id!r}")
    l2s = D2_MAPPINGS[mapping_id]
    out: dict[str, float] = {}
    for letter in LETTERS_3:
        if letter not in letter_scores:
            raise ValueError(f"Missing letter {letter!r} in scores for mapping {mapping_id!r}")
        out[l2s[letter]] = float(letter_scores[letter])
    return {sem: out[sem] for sem in SEMANTIC_ORDER}


def decode_semantic_label(letter: str, mapping_id: str) -> str:
    if mapping_id not in D2_MAPPINGS:
        raise ValueError(f"Unknown D2 mapping_id: {mapping_id!r}")
    if letter not in D2_MAPPINGS[mapping_id]:
        raise ValueError(f"Invalid choice letter {letter!r} for mapping {mapping_id!r}")
    return D2_MAPPINGS[mapping_id][letter]


# Experiment D3 — Prompt sensitivity variants (fixed mapping A=supports, B=contradicts, C=not_visible)
D3_PROMPTS: dict[str, dict[str, str]] = {
    "P1": {
        "name": "concise_verification",
        "system": (
            "You are examining traffic-camera footage. Use only the\n"
            "visible frames."
        ),
        "user": (
            "Is a pedestrian-vehicle conflict visible during this\n"
            "interval?\n\n"
            "A. A conflict is clearly visible.\n"
            "B. The interaction is clearly visible and shows no conflict.\n"
            "C. The interaction cannot be judged from this camera.\n\n"
            "Return only A, B, or C."
        ),
    },
    "P2": {
        "name": "evidence_criteria",
        "system": (
            "You are a visual evidence verifier. Use only the supplied\n"
            "camera frames in chronological order."
        ),
        "user": (
            "Evaluate the following claim:\n\n"
            "This camera shows a pedestrian and vehicle in conflict\n"
            "during the supplied interval.\n\n"
            "A. Visible evidence shows a conflict, such as contact or\n"
            "a clearly dangerous interaction requiring avoidance.\n\n"
            "B. The relevant interaction is sufficiently visible and\n"
            "shows safe separation or passage without conflict.\n\n"
            "C. Visibility, timing or visual detail is insufficient\n"
            "to determine whether a conflict occurred.\n\n"
            "Base your answer on the observed interval.\n\n"
            "Return only A, B, or C."
        ),
    },
}

# Experiment D4 — Independent visual grounding probes
GROUNDING_SYSTEM_PROMPT = (
    "You are a visual evidence verifier examining traffic\n"
    "camera footage. Base your decision only on the supplied\n"
    "frames. Choose B (No) only when the relevant evidence is\n"
    "sufficiently visible and clearly negative. Choose C when\n"
    "the available evidence is unobservable or insufficient."
)

GROUNDING_CHOICE_MAP: dict[str, str] = {
    "A": "yes",
    "B": "no",
    "C": "cannot_determine",
}

D4_PROBES: dict[str, dict[str, str]] = {
    "pedestrian_presence": {
        "question": "Is at least one pedestrian visible in the supplied frames?",
    },
    "vehicle_or_ego_context": {
        "question": (
            "Is a vehicle visible, or is there clear visual evidence\n"
            "that the camera is mounted on a vehicle?"
        ),
    },
    "relative_closing_motion": {
        "question": (
            "Do the visible pedestrian and vehicle move closer to\n"
            "one another during the supplied interval?"
        ),
    },
    "avoidance": {
        "question": (
            "Is there visible evidence of braking, stopping, swerving,\n"
            "or a pedestrian changing movement to avoid a conflict?"
        ),
    },
}


def build_grounding_user_prompt(probe_id: str) -> str:
    if probe_id not in D4_PROBES:
        raise ValueError(f"Unknown D4 probe_id: {probe_id!r}")
    q = D4_PROBES[probe_id]["question"]
    return (
        "Examine the supplied single-camera frames.\n\n"
        f"{q}\n\n"
        "A. Yes\n"
        "B. No\n"
        "C. Cannot determine from the supplied frames\n\n"
        "Return only A, B, or C."
    )


def prompt_text_sha256(system_prompt: str, user_prompt: str) -> str:
    return hashlib.sha256((system_prompt + "\n---\n" + user_prompt).encode("utf-8")).hexdigest()


def all_diagnostic_prompt_hashes() -> dict[str, str]:
    out: dict[str, str] = {}
    for mid in ("orig", "rot1", "rot2"):
        out[f"D2_{mid}"] = prompt_text_sha256(BASELINE_SYSTEM_PROMPT, build_verification_user_prompt(mid))
    for pid, pspec in sorted(D3_PROMPTS.items()):
        out[f"D3_{pid}"] = prompt_text_sha256(pspec["system"], pspec["user"])
    for gid in sorted(D4_PROBES.keys()):
        out[f"D4_{gid}"] = prompt_text_sha256(GROUNDING_SYSTEM_PROMPT, build_grounding_user_prompt(gid))
    return out
