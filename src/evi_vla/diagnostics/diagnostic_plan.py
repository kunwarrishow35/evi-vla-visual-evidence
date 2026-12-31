"""Deterministic 124-call Stage 3C diagnostic experiment plan and fingerprinting."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

from .diagnostic_prompts import (
    BASELINE_SYSTEM_PROMPT,
    D2_MAPPINGS,
    D3_PROMPTS,
    D4_PROBES,
    GROUNDING_CHOICE_MAP,
    GROUNDING_SYSTEM_PROMPT,
    LETTERS_3,
    all_diagnostic_prompt_hashes,
    build_grounding_user_prompt,
    build_verification_user_prompt,
)
from .visual_controls import (
    build_deterministic_shuffle_permutation,
    build_donor_mapping,
    build_repeated_frame_indices,
)

EXPECTED_TOTAL_DIAGNOSTIC_CALLS = 124
EXPECTED_COUNTS_BY_EXP: dict[str, int] = {
    "D1": 4,
    "D2": 24,
    "D3": 24,
    "D4": 48,
    "D5_repeat": 12,
    "D6": 12,
}

# Prompt hygiene tokens that must never appear in model-visible text
FORBIDDEN_MODEL_TEXT_TOKENS = (
    "correct_answer",
    "ground_truth",
    "scenario_key",
    "pair_id",
    "pr_",
    "vp8_",
    "vc4_",
    "nvq_",
    "staged",
    "normal_trimmed",
    "192.168.",
    "outputs/",
    "frame_0",
    "caption",
    "bbox",
    "track_id",
)


@dataclass(frozen=True)
class DiagnosticCall:
    call_index: int
    experiment: str          # D1, D2, D3, D4, D5_repeat, D6
    variant: str             # orig, rot1, rot2, P1, P2, probe_id, repeat_idx3, shuffle_motion
    pair_id: str
    sample_id: str
    source_condition: str    # D (PHASE_8) or E (CONTEXT_4S_8)
    view_type: str           # diagnostic metadata ONLY — never exposed to model
    system_prompt: str
    user_prompt: str
    frame_rel_paths: tuple[str, ...]
    allowed_choices: tuple[str, ...]
    letter_to_label: tuple[tuple[str, str], ...]
    control_mode: str        # chronological | repeated_middle | shuffled
    repeat_index: int | None
    frame_permutation: tuple[int, ...] | None

    @property
    def call_key(self) -> str:
        return f"{self.experiment}__{self.variant}__{self.sample_id}"

    @property
    def mapping_dict(self) -> dict[str, str]:
        return dict(self.letter_to_label)

    def to_fingerprint_dict(self) -> dict[str, Any]:
        return {
            "experiment": self.experiment,
            "variant": self.variant,
            "sample_id": self.sample_id,
            "source_condition": self.source_condition,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "frame_rel_paths": list(self.frame_rel_paths),
            "allowed_choices": list(self.allowed_choices),
            "letter_to_label": list(self.letter_to_label),
            "control_mode": self.control_mode,
            "repeat_index": self.repeat_index,
            "frame_permutation": list(self.frame_permutation) if self.frame_permutation is not None else None,
        }


def _canonical_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _assert_prompt_hygiene(call: DiagnosticCall) -> None:
    combined = (call.system_prompt + "\n" + call.user_prompt).lower()
    for tok in FORBIDDEN_MODEL_TEXT_TOKENS:
        if tok in combined:
            raise ValueError(f"Forbidden leakage token {tok!r} in model prompt for {call.call_key}")
    if call.sample_id.lower() in combined or call.pair_id.lower() in combined:
        raise ValueError(f"Opaque ID leaked into model prompt for {call.call_key}")
    if call.view_type and call.view_type.lower() in combined:
        raise ValueError(f"Camera view metadata leaked into model prompt for {call.call_key}")


def select_d1_reproduction_pairs(pair_metadata: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministically select 1 overhead + 1 vehicle pair (2 PHASE_8 + 2 CONTEXT_4S_8 = 4 calls)."""
    overheads = sorted([m for m in pair_metadata if m.get("view_type") == "overhead_view"], key=lambda r: r["pair_id"])
    vehicles = sorted([m for m in pair_metadata if m.get("view_type") == "vehicle_view"], key=lambda r: r["pair_id"])
    if overheads and vehicles:
        return [overheads[0], vehicles[0]]
    ordered = sorted(pair_metadata, key=lambda r: r["pair_id"])
    if len(ordered) < 2:
        raise ValueError("Need at least 2 pairs for D1 reproduction check")
    return ordered[:2]


def build_diagnostic_plan(
    pack_data: dict[str, Any],
    pair_metadata: list[dict[str, Any]],
    *,
    repeat_index: int = 3,
    shuffle_seed: int = 42,
) -> dict[str, Any]:
    """Build exact 124-call Stage 3C diagnostic plan (D1=4, D2=24, D3=24, D4=48, D5=12, D6=12)."""
    if len(pair_metadata) != 12:
        raise ValueError(f"Expected 12 pair metadata entries, got {len(pair_metadata)}")

    p8_by_id = {r["sample_id"]: r for r in pack_data["phase8_records"]}
    c4_by_id = {r["sample_id"]: r for r in pack_data["context4s8_records"]}
    orig_user = build_verification_user_prompt("orig")

    # Verify byte-exact match between D2 "orig" prompt and Stage 2E packed verification prompt
    for rec in list(p8_by_id.values()) + list(c4_by_id.values()):
        if rec["system_prompt"] != BASELINE_SYSTEM_PROMPT:
            raise ValueError(f"Baseline system prompt mismatch in pack for {rec['sample_id']}")
        if rec["user_prompt"] != orig_user:
            raise ValueError(f"Baseline user prompt mismatch in pack for {rec['sample_id']}")

    # Verify pair_metadata matches display_pairs.json exactly
    pack_pairs = {(p["sample_id_phase8"], p["sample_id_context4s8"]) for p in pack_data["display_pairs"]}
    meta_pairs = {(m["sample_id_phase8"], m["sample_id_context4s8"]) for m in pair_metadata}
    if pack_pairs != meta_pairs:
        raise ValueError("Opaque pair metadata does not exactly match pack display_pairs.json")

    ordered_meta = sorted(pair_metadata, key=lambda r: r["pair_id"])
    orig_map = tuple((k, D2_MAPPINGS["orig"][k]) for k in LETTERS_3)
    ground_map = tuple((k, GROUNDING_CHOICE_MAP[k]) for k in LETTERS_3)

    calls: list[DiagnosticCall] = []
    idx = 0

    def _add(**kw: Any) -> None:
        nonlocal idx
        c = DiagnosticCall(call_index=idx, **kw)
        _assert_prompt_hygiene(c)
        calls.append(c)
        idx += 1

    # D1 — 4 baseline reproduction calls (2 PHASE_8 + 2 CONTEXT_4S_8 covering both camera types)
    d1_pairs = select_d1_reproduction_pairs(ordered_meta)
    for m in d1_pairs:
        rec_d = p8_by_id[m["sample_id_phase8"]]
        _add(
            experiment="D1",
            variant="repro_phase8",
            pair_id=m["pair_id"],
            sample_id=rec_d["sample_id"],
            source_condition="D",
            view_type=m["view_type"],
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=orig_user,
            frame_rel_paths=tuple(rec_d["frames"]),
            allowed_choices=LETTERS_3,
            letter_to_label=orig_map,
            control_mode="chronological",
            repeat_index=None,
            frame_permutation=None,
        )
    for m in d1_pairs:
        rec_e = c4_by_id[m["sample_id_context4s8"]]
        _add(
            experiment="D1",
            variant="repro_context4s8",
            pair_id=m["pair_id"],
            sample_id=rec_e["sample_id"],
            source_condition="E",
            view_type=m["view_type"],
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=orig_user,
            frame_rel_paths=tuple(rec_e["frames"]),
            allowed_choices=LETTERS_3,
            letter_to_label=orig_map,
            control_mode="chronological",
            repeat_index=None,
            frame_permutation=None,
        )

    # D2 — 24 answer letter/position rotations on all 12 CONTEXT_4S_8 (orig reused from baseline)
    for rot_id in ("rot1", "rot2"):
        rot_user = build_verification_user_prompt(rot_id)
        rot_map = tuple((k, D2_MAPPINGS[rot_id][k]) for k in LETTERS_3)
        for m in ordered_meta:
            rec_e = c4_by_id[m["sample_id_context4s8"]]
            _add(
                experiment="D2",
                variant=rot_id,
                pair_id=m["pair_id"],
                sample_id=rec_e["sample_id"],
                source_condition="E",
                view_type=m["view_type"],
                system_prompt=BASELINE_SYSTEM_PROMPT,
                user_prompt=rot_user,
                frame_rel_paths=tuple(rec_e["frames"]),
                allowed_choices=LETTERS_3,
                letter_to_label=rot_map,
                control_mode="chronological",
                repeat_index=None,
                frame_permutation=None,
            )

    # D3 — 24 prompt sensitivity calls (P1, P2) on all 12 CONTEXT_4S_8
    for p_id in ("P1", "P2"):
        pspec = D3_PROMPTS[p_id]
        for m in ordered_meta:
            rec_e = c4_by_id[m["sample_id_context4s8"]]
            _add(
                experiment="D3",
                variant=p_id,
                pair_id=m["pair_id"],
                sample_id=rec_e["sample_id"],
                source_condition="E",
                view_type=m["view_type"],
                system_prompt=pspec["system"],
                user_prompt=pspec["user"],
                frame_rel_paths=tuple(rec_e["frames"]),
                allowed_choices=LETTERS_3,
                letter_to_label=orig_map,
                control_mode="chronological",
                repeat_index=None,
                frame_permutation=None,
            )

    # D4 — 48 independent visual grounding probes (4 probes x 12 CONTEXT_4S_8)
    for probe_id in ("pedestrian_presence", "vehicle_or_ego_context", "relative_closing_motion", "avoidance"):
        p_user = build_grounding_user_prompt(probe_id)
        for m in ordered_meta:
            rec_e = c4_by_id[m["sample_id_context4s8"]]
            _add(
                experiment="D4",
                variant=probe_id,
                pair_id=m["pair_id"],
                sample_id=rec_e["sample_id"],
                source_condition="E",
                view_type=m["view_type"],
                system_prompt=GROUNDING_SYSTEM_PROMPT,
                user_prompt=p_user,
                frame_rel_paths=tuple(rec_e["frames"]),
                allowed_choices=LETTERS_3,
                letter_to_label=ground_map,
                control_mode="chronological",
                repeat_index=None,
                frame_permutation=None,
            )

    # D5 — Donor mapping (0 extra GPU calls, exact reuse of baseline E) + 12 repeated-frame calls
    donor_mapping = build_donor_mapping(ordered_meta)
    _ = build_repeated_frame_indices(8, repeat_index=repeat_index)
    for m in ordered_meta:
        rec_e = c4_by_id[m["sample_id_context4s8"]]
        _add(
            experiment="D5_repeat",
            variant=f"repeat_idx{int(repeat_index)}",
            pair_id=m["pair_id"],
            sample_id=rec_e["sample_id"],
            source_condition="E",
            view_type=m["view_type"],
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=orig_user,
            frame_rel_paths=tuple(rec_e["frames"]),
            allowed_choices=LETTERS_3,
            letter_to_label=orig_map,
            control_mode="repeated_middle",
            repeat_index=int(repeat_index),
            frame_permutation=None,
        )

    # D6 — 12 shuffled-frame relative closing-motion probes (seed=42, identity rejected)
    motion_user = build_grounding_user_prompt("relative_closing_motion")
    shuffle_permutations: dict[str, list[int]] = {}
    for m in ordered_meta:
        rec_e = c4_by_id[m["sample_id_context4s8"]]
        perm = build_deterministic_shuffle_permutation(rec_e["sample_id"], num_frames=8, seed=shuffle_seed)
        shuffle_permutations[rec_e["sample_id"]] = perm
        _add(
            experiment="D6",
            variant="shuffled_motion",
            pair_id=m["pair_id"],
            sample_id=rec_e["sample_id"],
            source_condition="E",
            view_type=m["view_type"],
            system_prompt=GROUNDING_SYSTEM_PROMPT,
            user_prompt=motion_user,
            frame_rel_paths=tuple(rec_e["frames"]),
            allowed_choices=LETTERS_3,
            letter_to_label=ground_map,
            control_mode="shuffled",
            repeat_index=None,
            frame_permutation=tuple(perm),
        )

    # Verify exact call budget & uniqueness
    counts: dict[str, int] = {}
    keys = [c.call_key for c in calls]
    if len(calls) != EXPECTED_TOTAL_DIAGNOSTIC_CALLS or len(set(keys)) != EXPECTED_TOTAL_DIAGNOSTIC_CALLS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_DIAGNOSTIC_CALLS} unique calls, got {len(calls)} / {len(set(keys))}")
    for c in calls:
        counts[c.experiment] = counts.get(c.experiment, 0) + 1
    if counts != EXPECTED_COUNTS_BY_EXP:
        raise ValueError(f"Unexpected call counts by experiment: {counts} != {EXPECTED_COUNTS_BY_EXP}")

    roster_fp = _canonical_sha256([c.to_fingerprint_dict() for c in calls])
    return {
        "calls": calls,
        "calls_by_key": {c.call_key: c for c in calls},
        "counts_by_experiment": counts,
        "total_calls": len(calls),
        "d1_keys": [c.call_key for c in calls if c.experiment == "D1"],
        "remaining_keys": [c.call_key for c in calls if c.experiment != "D1"],
        "donor_mapping": donor_mapping,
        "shuffle_permutations": shuffle_permutations,
        "prompt_hashes": all_diagnostic_prompt_hashes(),
        "roster_fingerprint": roster_fp,
    }


def build_diagnostic_run_identity(
    *,
    model_id: str,
    model_revision: str,
    inference_zip_sha256: str,
    baseline_predictions_sha256: str,
    prompt_hashes: dict[str, str],
    renderer_code_sha256: str,
    diagnostics_code_sha256: str,
    effective_settings: dict[str, Any],
    library_versions: dict[str, str],
    seed: int,
    roster_fingerprint: str,
) -> dict[str, Any]:
    return {
        "model_id": model_id,
        "model_revision": model_revision,
        "inference_zip_sha256": inference_zip_sha256.lower(),
        "baseline_predictions_sha256": baseline_predictions_sha256.lower(),
        "prompt_hashes": dict(sorted(prompt_hashes.items())),
        "renderer_code_sha256": renderer_code_sha256.lower(),
        "diagnostics_code_sha256": diagnostics_code_sha256.lower(),
        "effective_settings": dict(sorted(effective_settings.items())),
        "library_versions": dict(sorted(library_versions.items())),
        "seed": int(seed),
        "roster_fingerprint": roster_fingerprint,
    }


def compute_diagnostic_fingerprint(identity: dict[str, Any]) -> str:
    return _canonical_sha256(identity)
