"""Strict model-input JSONL loader and portable frame verifier for Stage 2D."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from .prompts import ALLOWED_MODEL_INPUT_KEYS, render_verification_messages


class VerificationInputError(RuntimeError):
    """Raised when a Stage 2D verification input JSONL violates hygiene/lineage rules."""


def load_verification_inputs_jsonl(path: Path | str) -> list[dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise VerificationInputError(f"Verification input JSONL not found: {p}")
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for lineno, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not ln.strip():
            continue
        obj = json.loads(ln)
        if not isinstance(obj, dict):
            raise VerificationInputError(f"Line {lineno}: expected JSON object")
        extra = set(obj.keys()) - ALLOWED_MODEL_INPUT_KEYS
        if extra:
            raise VerificationInputError(f"Line {lineno}: forbidden private key(s) {sorted(extra)}")
        sid = obj.get("sample_id")
        if not sid or not isinstance(sid, str):
            raise VerificationInputError(f"Line {lineno}: missing/invalid sample_id")
        if sid in seen_ids:
            raise VerificationInputError(f"Line {lineno}: duplicate sample_id {sid!r}")
        seen_ids.add(sid)
        frames = obj.get("frames")
        if not isinstance(frames, list) or len(frames) != 8:
            raise VerificationInputError(f"Line {lineno}: expected exactly 8 ordered frames")
        # Render-time hygiene check (raises on leaked metadata/sample_id)
        render_verification_messages(obj, include_frames=True)
        rows.append(obj)
    return rows


def verify_portable_frames_readable(records: list[dict[str, Any]], *, repo_root: Path) -> int:
    opened = 0
    for rec in records:
        for rel in rec["frames"]:
            fp = repo_root / rel
            if not fp.is_file():
                raise VerificationInputError(f"Frame missing on disk: {rel}")
            with Image.open(fp) as im:
                im.verify()
            opened += 1
    return opened
