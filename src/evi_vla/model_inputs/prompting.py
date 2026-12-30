"""Strict model-input loader, pure prompt renderer, and leakage guard.

Operates strictly on public ``inputs.jsonl`` files and never opens or reads
private reference/lineage files. Changing only reference answers MUST leave
rendered prompts byte-identical.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

ALLOWED_INPUT_KEYS = frozenset({"sample_id", "frames", "question", "choices", "task_type"})
FORBIDDEN_LEAK_SUBSTRINGS = (
    "correct", "ground_truth", "caption", "staged", "normal_trimmed",
    "phase_", "20230707", "20230728", "20230922", "20230929", "20231006", "20231013",
    "192.168.", "assistant:", "<|im_start|>assistant",
)


class ModelInputError(RuntimeError):
    """Raised when a model-input JSONL violates hygiene or structural rules."""


def load_inputs_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Load and validate an inputs.jsonl file strictly (no extra private keys allowed)."""
    p = Path(path)
    if not p.is_file():
        raise ModelInputError(f"Input JSONL not found: {p}")
    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if not isinstance(obj, dict):
            raise ModelInputError(f"Line {lineno}: expected JSON object")
        extra = set(obj.keys()) - ALLOWED_INPUT_KEYS
        if extra:
            raise ModelInputError(f"Line {lineno}: forbidden/unexpected key(s) in model input: {sorted(extra)}")
        sid = obj.get("sample_id")
        if not isinstance(sid, str) or not sid:
            raise ModelInputError(f"Line {lineno}: missing/invalid sample_id")
        if sid in seen_ids:
            raise ModelInputError(f"Line {lineno}: duplicate sample_id {sid!r}")
        seen_ids.add(sid)

        q = obj.get("question")
        if not isinstance(q, str) or not q.strip():
            raise ModelInputError(f"Line {lineno}: missing/empty question")

        frames = obj.get("frames")
        if not isinstance(frames, list) or (len(frames) not in (0, 1, 8)):
            raise ModelInputError(f"Line {lineno}: frames must be a list of length 0 (text-only), 1 (middle), or 8")
        for fp in frames:
            if not isinstance(fp, str):
                raise ModelInputError(f"Line {lineno}: frame path must be string")
            low = fp.lower()
            for tok in FORBIDDEN_LEAK_SUBSTRINGS:
                if tok in low:
                    raise ModelInputError(f"Line {lineno}: revealing token {tok!r} in frame path {fp!r}")

        choices = obj.get("choices")
        if choices is not None:
            if not isinstance(choices, list) or len(choices) < 2:
                raise ModelInputError(f"Line {lineno}: choices must be null or list of >=2 items")
            letters = []
            texts = []
            for ch in choices:
                if not isinstance(ch, dict) or set(ch.keys()) != {"key", "text"}:
                    raise ModelInputError(f"Line {lineno}: each choice must have exactly {{'key', 'text'}}")
                letters.append(str(ch["key"]))
                texts.append(str(ch["text"]))
            if len(set(letters)) != len(letters):
                raise ModelInputError(f"Line {lineno}: duplicate choice keys {letters}")
            if len({t.strip().lower() for t in texts}) != len(texts):
                raise ModelInputError(f"Line {lineno}: duplicate choice texts {texts}")

        # Scan question text for accidental embedded assistant turn / answer marker
        q_low = q.lower()
        for bad in ("assistant:", "<|im_start|>assistant", "[correct]", "correct answer:"):
            if bad in q_low:
                raise ModelInputError(f"Line {lineno}: answer marker/turn {bad!r} found in question")
        records.append(obj)
    return records


def render_prompt(record: dict[str, Any], *, include_frames: bool = True) -> str:
    """Pure prompt renderer: emits ONLY question + choices (never sample_id or frame paths)."""
    extra = set(record.keys()) - ALLOWED_INPUT_KEYS
    if extra:
        raise ModelInputError(f"Cannot render record with forbidden keys: {sorted(extra)}")
    parts: list[str] = []
    if include_frames and record.get("frames"):
        n = len(record["frames"])
        prefix = "Watch this single camera frame." if n == 1 else f"Watch these {n} ordered frames from a single camera."
        parts.append(prefix)
    parts.append(record["question"].strip())
    choices = record.get("choices")
    if choices:
        for ch in choices:
            parts.append(f"{ch['key']}. {ch['text']}")
        parts.append("Return only the letter.")
    return "\n".join(parts)


def verify_images_readable(records: list[dict[str, Any]], *, frame_pack_root: Path) -> int:
    """Open and verify every referenced image file in ``records`` without reading private files."""
    opened = 0
    for rec in records:
        for rel in rec.get("frames", []):
            fp = frame_pack_root / rel
            if not fp.is_file():
                raise ModelInputError(f"Referenced frame missing on disk: {rel}")
            with Image.open(fp) as im:
                im.verify()
            opened += 1
    return opened
