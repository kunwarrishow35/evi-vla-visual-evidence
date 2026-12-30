"""Fixed hypothesis-conditioned VLM verification prompts, mapping, and pure renderers."""
from __future__ import annotations

import hashlib
from typing import Any

VERIFICATION_PROMPT_VERSION = "verification_prompt_v1"

VERIFICATION_SYSTEM_PROMPT = (
    "You are a visual evidence verifier examining traffic\n"
    "camera footage. Base your decision only on the supplied\n"
    "visual evidence. Do not assume events outside the\n"
    "observed interval."
)

VERIFICATION_USER_PROMPT = (
    "Watch the supplied single-camera frames in chronological\n"
    "order.\n\n"
    "Candidate hypothesis:\n"
    "This camera shows a pedestrian and vehicle in conflict\n"
    "during the supplied interval.\n\n"
    "Choose exactly one answer:\n\n"
    "A — The visible evidence supports the hypothesis.\n\n"
    "B — The relevant interaction is sufficiently visible\n"
    "and the evidence contradicts the hypothesis.\n\n"
    "C — The available visual evidence is insufficient to\n"
    "determine whether the hypothesis is true.\n\n"
    "Return only A, B, or C."
)

VERIFICATION_TEXT_ONLY_USER_PROMPT = (
    "No visual frames are supplied.\n\n"
    "Candidate hypothesis:\n"
    "This camera shows a pedestrian and vehicle in conflict\n"
    "during the supplied interval.\n\n"
    "Choose exactly one answer:\n\n"
    "A — The visible evidence supports the hypothesis.\n\n"
    "B — The relevant interaction is sufficiently visible\n"
    "and the evidence contradicts the hypothesis.\n\n"
    "C — The available visual evidence is insufficient to\n"
    "determine whether the hypothesis is true.\n\n"
    "Return only A, B, or C."
)

ROADMAP_LEGACY_STANCE_PROMPT = (
    "Watch this single camera in time order. Is there a visible pedestrian-vehicle "
    "conflict in this interval? Choose A for clear conflict, B for a clear view "
    "showing no conflict, or C if the interaction cannot be judged from this view. "
    "Return only the letter."
)

ANSWER_MAPPING: dict[str, str] = {
    "A": "supports",
    "B": "contradicts",
    "C": "not_visible",
}

ALLOWED_MODEL_INPUT_KEYS = frozenset({
    "sample_id",
    "task_type",
    "prompt_version",
    "system_prompt",
    "user_prompt",
    "frames",
    "allowed_choices",
    "hypothesis_id",
    "choices",
})

FORBIDDEN_PROMPT_LEAK_TOKENS = (
    "correct_answer", "ground_truth", "staged", "normal_trimmed",
    "phase_", "20230707", "20230728", "20230922", "20230929", "20231006", "20231013",
    "192.168.", "frame_01.jpg", "outputs/", "c_", "cx_", "tp_", "vf_",
    "caption", "bbox", "track_id", "locked_validation", "calibration",
)


def prompt_sha256(system_prompt: str, user_prompt: str) -> str:
    payload = f"SYSTEM:\n{system_prompt}\n\nUSER:\n{user_prompt}\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


VERIFICATION_PROMPT_SHA256 = prompt_sha256(VERIFICATION_SYSTEM_PROMPT, VERIFICATION_USER_PROMPT)


def render_verification_messages(record: dict[str, Any], *, include_frames: bool = True) -> dict[str, Any]:
    """Pure renderer returning model-visible chat messages ONLY (never IDs or paths as text)."""
    extra = set(record.keys()) - ALLOWED_MODEL_INPUT_KEYS
    if extra:
        raise ValueError(f"Forbidden keys present in verification input record: {sorted(extra)}")
    user_text = record["user_prompt"] if include_frames else VERIFICATION_TEXT_ONLY_USER_PROMPT
    if record.get("task_type") == "native_vqa_sanity" and not include_frames:
        # Strip leading visual instruction for question-only control
        lines = user_text.splitlines()
        if lines and lines[0].lower().startswith("watch "):
            user_text = "\n".join(lines[1:]).lstrip()
    check_prompt_text_clean(record["system_prompt"] + "\n" + user_text, sample_id=record.get("sample_id", ""))
    return {
        "system": record["system_prompt"],
        "user": user_text,
        "frames": list(record["frames"]) if include_frames else [],
        "allowed_choices": list(record["allowed_choices"]),
    }


def check_prompt_text_clean(text: str, *, sample_id: str = "") -> None:
    low = text.lower()
    for tok in FORBIDDEN_PROMPT_LEAK_TOKENS:
        if tok in low:
            raise ValueError(f"Forbidden leakage token {tok!r} detected in rendered prompt text")
    if sample_id and sample_id in text:
        raise ValueError(f"Opaque sample_id {sample_id!r} leaked into rendered prompt text")
