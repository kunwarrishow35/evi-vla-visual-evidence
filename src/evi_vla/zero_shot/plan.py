"""Deterministic 49-call Stage 3A experiment plan and run-identity fingerprinting."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any, Callable

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_SEED = 42
NOMINAL_FPS = 2.0
EXPECTED_TOTAL_CALLS = 49
EXPECTED_SMOKE_CALLS = 4
EXPECTED_REMAINING_CALLS = 45
SHARED_TEXT_ONLY_SAMPLE_ID = "shared_verification_text_only"

VERIFICATION_STANCE_MAP: dict[str, str] = {
    "A": "supports",
    "B": "contradicts",
    "C": "not_visible",
}

CONDITIONS_ORDER = ("A", "B", "C", "D", "E")


@dataclass(frozen=True)
class ExperimentCall:
    call_index: int
    condition: str
    sample_id: str
    task_type: str
    temporal_variant: str
    include_frames: bool
    prompt_version: str
    system_prompt: str
    user_prompt: str
    frame_rel_paths: tuple[str, ...]
    allowed_choices: tuple[str, ...]
    hypothesis_id: str | None
    choices: tuple[dict[str, str], ...] | None
    paired_sample_id: str | None
    is_smoke: bool

    @property
    def call_key(self) -> str:
        return make_call_key(self.condition, self.sample_id)

    def to_fingerprint_dict(self) -> dict[str, Any]:
        return {
            "condition": self.condition,
            "sample_id": self.sample_id,
            "task_type": self.task_type,
            "temporal_variant": self.temporal_variant,
            "include_frames": self.include_frames,
            "prompt_version": self.prompt_version,
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
            "frame_rel_paths": list(self.frame_rel_paths),
            "allowed_choices": list(self.allowed_choices),
            "hypothesis_id": self.hypothesis_id,
        }


def make_call_key(condition: str, sample_id: str) -> str:
    return f"{condition}__{sample_id}"


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def extract_native_question_text(user_prompt: str) -> str:
    """Extract the question line from a native VQA prompt without accessing private files."""
    lines = [ln.strip() for ln in user_prompt.splitlines() if ln.strip()]
    for ln in lines:
        low = ln.lower()
        if low.startswith("watch ") or low.startswith("no visual frames"):
            continue
        if len(ln) >= 2 and ln[1] in (".", ")") and ln[0].isalpha():
            break
        return ln
    return lines[0] if lines else ""


def _validate_choices(allowed_choices: list[str], choices: list[dict[str, str]] | None, sample_id: str) -> None:
    if not isinstance(allowed_choices, list) or len(allowed_choices) < 2:
        raise ValueError(f"Invalid allowed_choices for {sample_id}: {allowed_choices!r}")
    if len(set(allowed_choices)) != len(allowed_choices):
        raise ValueError(f"Duplicate allowed_choices for {sample_id}: {allowed_choices!r}")
    if choices is not None:
        if len(choices) != len(allowed_choices):
            raise ValueError(f"choices length mismatch for {sample_id}")
        keys = [c.get("key") for c in choices]
        if keys != allowed_choices:
            raise ValueError(f"choices keys {keys!r} != allowed_choices {allowed_choices!r} for {sample_id}")


def build_experiment_plan(
    pack_data: dict[str, Any],
    render_prompt_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build and verify the exact 49-call plan (A=12, B=12, C=1, D=12, E=12; smoke=4, remaining=45)."""
    rt = pack_data.get("runtime")
    if render_prompt_fn is None:
        if rt is None:
            raise ValueError("Either render_prompt_fn or pack_data['runtime'] must be supplied")
        render_prompt_fn = rt.render_prompt

    native_recs = sorted(pack_data["native_vqa_records"], key=lambda r: r["sample_id"])
    phase8_recs = sorted(pack_data["phase8_records"], key=lambda r: r["sample_id"])
    ctx4s8_recs = sorted(pack_data["context4s8_records"], key=lambda r: r["sample_id"])
    display_pairs = sorted(
        pack_data["display_pairs"],
        key=lambda p: (p["sample_id_phase8"], p["sample_id_context4s8"]),
    )

    if len(native_recs) != 12 or len(phase8_recs) != 12 or len(ctx4s8_recs) != 12:
        raise ValueError("Expected 12 records each for native_vqa, phase8, and context4s8")
    if len(display_pairs) != 12:
        raise ValueError(f"Expected 12 display pairs, got {len(display_pairs)}")

    # Build explicit pair maps from display_pairs.json (never row order)
    p8_to_c4 = {p["sample_id_phase8"]: p["sample_id_context4s8"] for p in display_pairs}
    c4_to_p8 = {p["sample_id_context4s8"]: p["sample_id_phase8"] for p in display_pairs}

    # Verify all 24 text-only verification renderings are strictly identical
    text_only_renderings: list[tuple[str, str, tuple[str, ...]]] = []
    for rec in phase8_recs + ctx4s8_recs:
        ren = render_prompt_fn(rec, include_frames=False)
        if ren["frames"]:
            raise ValueError(f"Text-only verification rendering unexpectedly kept frames: {rec['sample_id']}")
        text_only_renderings.append((ren["system"], ren["user"], tuple(ren["allowed_choices"])))
    if len(set(text_only_renderings)) != 1:
        raise ValueError(
            f"Verification text-only renderings are not identical across all 24 inputs "
            f"({len(set(text_only_renderings))} distinct variants)"
        )
    shared_sys, shared_user, shared_choices = text_only_renderings[0]
    if shared_choices != ("A", "B", "C"):
        raise ValueError(f"Unexpected verification allowed_choices: {shared_choices!r}")

    # Verify all 24 visual verification renderings share identical system & user text
    vis_texts: set[tuple[str, str, tuple[str, ...]]] = set()
    for rec in phase8_recs + ctx4s8_recs:
        ren = render_prompt_fn(rec, include_frames=True)
        vis_texts.add((ren["system"], ren["user"], tuple(ren["allowed_choices"])))
    if len(vis_texts) != 1:
        raise ValueError("Visual verification prompt text differs across PHASE_8/CONTEXT_4S_8 inputs")

    # Deterministic smoke selection: first sorted native ID, first sorted temporal pair
    smoke_native_id = native_recs[0]["sample_id"]
    smoke_pair = display_pairs[0]
    smoke_p8_id = smoke_pair["sample_id_phase8"]
    smoke_c4_id = smoke_pair["sample_id_context4s8"]
    smoke_keys = frozenset({
        make_call_key("A", smoke_native_id),
        make_call_key("B", smoke_native_id),
        make_call_key("D", smoke_p8_id),
        make_call_key("E", smoke_c4_id),
    })

    calls: list[ExperimentCall] = []
    idx = 0

    # Condition A: 12 native VQA text-only
    for rec in native_recs:
        _validate_choices(rec["allowed_choices"], rec.get("choices"), rec["sample_id"])
        ren = render_prompt_fn(rec, include_frames=False)
        if ren["frames"]:
            raise ValueError(f"Condition A must have zero frames: {rec['sample_id']}")
        key = make_call_key("A", rec["sample_id"])
        calls.append(ExperimentCall(
            call_index=idx,
            condition="A",
            sample_id=rec["sample_id"],
            task_type=rec["task_type"],
            temporal_variant="none_text_only",
            include_frames=False,
            prompt_version=rec["prompt_version"],
            system_prompt=ren["system"],
            user_prompt=ren["user"],
            frame_rel_paths=(),
            allowed_choices=tuple(ren["allowed_choices"]),
            hypothesis_id=rec.get("hypothesis_id"),
            choices=tuple(rec["choices"]) if rec.get("choices") is not None else None,
            paired_sample_id=None,
            is_smoke=key in smoke_keys,
        ))
        idx += 1

    # Condition B: 12 native VQA 8-frame visual
    for rec in native_recs:
        ren = render_prompt_fn(rec, include_frames=True)
        if len(ren["frames"]) != 8:
            raise ValueError(f"Condition B must have 8 frames: {rec['sample_id']}")
        # Verify A and B share identical question and option text/order
        ren_a = render_prompt_fn(rec, include_frames=False)
        if ren["allowed_choices"] != ren_a["allowed_choices"]:
            raise ValueError(f"A/B allowed_choices mismatch for {rec['sample_id']}")
        if extract_native_question_text(ren["user"]) != extract_native_question_text(ren_a["user"]):
            raise ValueError(f"A/B question mismatch for {rec['sample_id']}")
        key = make_call_key("B", rec["sample_id"])
        calls.append(ExperimentCall(
            call_index=idx,
            condition="B",
            sample_id=rec["sample_id"],
            task_type=rec["task_type"],
            temporal_variant="PHASE_8",
            include_frames=True,
            prompt_version=rec["prompt_version"],
            system_prompt=ren["system"],
            user_prompt=ren["user"],
            frame_rel_paths=tuple(ren["frames"]),
            allowed_choices=tuple(ren["allowed_choices"]),
            hypothesis_id=rec.get("hypothesis_id"),
            choices=tuple(rec["choices"]) if rec.get("choices") is not None else None,
            paired_sample_id=None,
            is_smoke=key in smoke_keys,
        ))
        idx += 1

    # Condition C: 1 shared verification text-only control
    calls.append(ExperimentCall(
        call_index=idx,
        condition="C",
        sample_id=SHARED_TEXT_ONLY_SAMPLE_ID,
        task_type="hypothesis_verification",
        temporal_variant="none_text_only_singleton",
        include_frames=False,
        prompt_version=phase8_recs[0]["prompt_version"],
        system_prompt=shared_sys,
        user_prompt=shared_user,
        frame_rel_paths=(),
        allowed_choices=shared_choices,
        hypothesis_id=phase8_recs[0].get("hypothesis_id"),
        choices=None,
        paired_sample_id=None,
        is_smoke=False,
    ))
    idx += 1

    # Condition D: 12 PHASE_8 verification calls
    for rec in phase8_recs:
        ren = render_prompt_fn(rec, include_frames=True)
        if len(ren["frames"]) != 8:
            raise ValueError(f"Condition D must have 8 frames: {rec['sample_id']}")
        key = make_call_key("D", rec["sample_id"])
        calls.append(ExperimentCall(
            call_index=idx,
            condition="D",
            sample_id=rec["sample_id"],
            task_type=rec["task_type"],
            temporal_variant="PHASE_8",
            include_frames=True,
            prompt_version=rec["prompt_version"],
            system_prompt=ren["system"],
            user_prompt=ren["user"],
            frame_rel_paths=tuple(ren["frames"]),
            allowed_choices=tuple(ren["allowed_choices"]),
            hypothesis_id=rec.get("hypothesis_id"),
            choices=None,
            paired_sample_id=p8_to_c4[rec["sample_id"]],
            is_smoke=key in smoke_keys,
        ))
        idx += 1

    # Condition E: 12 CONTEXT_4S_8 verification calls
    for rec in ctx4s8_recs:
        ren = render_prompt_fn(rec, include_frames=True)
        if len(ren["frames"]) != 8:
            raise ValueError(f"Condition E must have 8 frames: {rec['sample_id']}")
        key = make_call_key("E", rec["sample_id"])
        calls.append(ExperimentCall(
            call_index=idx,
            condition="E",
            sample_id=rec["sample_id"],
            task_type=rec["task_type"],
            temporal_variant="CONTEXT_4S_8",
            include_frames=True,
            prompt_version=rec["prompt_version"],
            system_prompt=ren["system"],
            user_prompt=ren["user"],
            frame_rel_paths=tuple(ren["frames"]),
            allowed_choices=tuple(ren["allowed_choices"]),
            hypothesis_id=rec.get("hypothesis_id"),
            choices=None,
            paired_sample_id=c4_to_p8[rec["sample_id"]],
            is_smoke=key in smoke_keys,
        ))
        idx += 1

    # Final structural invariants
    all_keys = [c.call_key for c in calls]
    if len(calls) != EXPECTED_TOTAL_CALLS or len(set(all_keys)) != EXPECTED_TOTAL_CALLS:
        raise ValueError(f"Expected {EXPECTED_TOTAL_CALLS} unique calls, got {len(calls)} / {len(set(all_keys))}")
    smoke_list = [c for c in calls if c.is_smoke]
    rem_list = [c for c in calls if not c.is_smoke]
    if len(smoke_list) != EXPECTED_SMOKE_CALLS or len(rem_list) != EXPECTED_REMAINING_CALLS:
        raise ValueError(f"Expected 4 smoke + 45 remaining calls, got {len(smoke_list)} + {len(rem_list)}")

    counts_by_condition = {
        cond: sum(1 for c in calls if c.condition == cond) for cond in CONDITIONS_ORDER
    }
    if counts_by_condition != {"A": 12, "B": 12, "C": 1, "D": 12, "E": 12}:
        raise ValueError(f"Unexpected condition counts: {counts_by_condition}")

    roster_fingerprint = canonical_json_sha256([c.to_fingerprint_dict() for c in calls])
    return {
        "calls": calls,
        "calls_by_key": {c.call_key: c for c in calls},
        "smoke_keys": [c.call_key for c in smoke_list],
        "remaining_keys": [c.call_key for c in rem_list],
        "counts_by_condition": counts_by_condition,
        "verification_text_only_identical_24": True,
        "roster_fingerprint": roster_fingerprint,
        "smoke_selection": {
            "native_sample_id": smoke_native_id,
            "pair_phase8_id": smoke_p8_id,
            "pair_context4s8_id": smoke_c4_id,
        },
        "display_pairs": display_pairs,
    }


def build_run_identity(
    *,
    model_id: str,
    model_revision: str,
    inference_zip_sha256: str,
    prompt_hashes: dict[str, str],
    renderer_code_sha256: str,
    zero_shot_code_sha256: str,
    effective_settings: dict[str, Any],
    library_versions: dict[str, str],
    seed: int,
    roster_fingerprint: str,
) -> dict[str, Any]:
    """Build deterministic semantic run identity (excludes timestamps, local paths, switches, outputs)."""
    return {
        "model_id": model_id,
        "model_revision": model_revision,
        "inference_zip_sha256": inference_zip_sha256.lower(),
        "prompt_hashes": dict(sorted(prompt_hashes.items())),
        "renderer_code_sha256": renderer_code_sha256.lower(),
        "zero_shot_code_sha256": zero_shot_code_sha256.lower(),
        "effective_settings": dict(sorted(effective_settings.items())),
        "library_versions": dict(sorted(library_versions.items())),
        "seed": int(seed),
        "roster_fingerprint": roster_fingerprint,
    }


def compute_run_fingerprint(identity: dict[str, Any]) -> str:
    return canonical_json_sha256(identity)


def call_to_summary_dict(call: ExperimentCall) -> dict[str, Any]:
    return asdict(call)
