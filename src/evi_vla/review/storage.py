"""Atomic per-reviewer persistence with immutable submitted snapshots."""
from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .schema import empty_review_record, validate_review_record


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp_", suffix=".json", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


class ReviewStore:
    """Manages isolated drafts and immutable submitted snapshots for one reviewer."""

    def __init__(self, reviewer_dir: Path, reviewer: str) -> None:
        self.reviewer_dir = reviewer_dir
        self.reviewer = reviewer
        self.drafts_dir = reviewer_dir / "drafts"
        self.submitted_dir = reviewer_dir / "submitted"
        self.drafts_dir.mkdir(parents=True, exist_ok=True)
        self.submitted_dir.mkdir(parents=True, exist_ok=True)

    def _draft_path(self, case_id: str) -> Path:
        return self.drafts_dir / f"{case_id}.json"

    def _latest_submitted(self, case_id: str) -> Path | None:
        matches = sorted(self.submitted_dir.glob(f"{case_id}_v*.json"))
        return matches[-1] if matches else None

    def load(self, case_id: str) -> dict[str, Any]:
        dp = self._draft_path(case_id)
        if dp.is_file():
            return json.loads(dp.read_text(encoding="utf-8"))
        sp = self._latest_submitted(case_id)
        if sp is not None:
            return json.loads(sp.read_text(encoding="utf-8"))
        return empty_review_record(case_id, self.reviewer)

    def save_draft(self, record: dict[str, Any]) -> dict[str, Any]:
        rec = dict(record)
        rec["reviewer"] = self.reviewer
        if rec.get("review_status") == "submitted":
            rec["review_status"] = "draft"
        errs = validate_review_record(rec, require_complete=False)
        if errs:
            raise ValueError(f"Invalid draft: {errs}")
        rec["saved_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        _atomic_write_json(self._draft_path(rec["case_id"]), rec)
        return rec

    def submit(self, record: dict[str, Any]) -> tuple[dict[str, Any], Path]:
        rec = dict(record)
        rec["reviewer"] = self.reviewer
        status = str(rec.get("review_status", "submitted"))
        if status == "draft":
            status = "submitted"
        rec["review_status"] = status
        require_complete = status == "submitted"
        errs = validate_review_record(rec, require_complete=require_complete)
        if errs:
            raise ValueError(f"Cannot submit invalid review: {errs}")

        case_id = rec["case_id"]
        existing = sorted(self.submitted_dir.glob(f"{case_id}_v*.json"))
        next_ver = len(existing) + 1
        snap_path = self.submitted_dir / f"{case_id}_v{next_ver:03d}.json"
        if snap_path.exists():
            raise FileExistsError(f"Refusing to overwrite immutable snapshot: {snap_path}")

        rec["snapshot_version"] = next_ver
        rec["submitted_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        # Exclusive write for immutable snapshot
        with snap_path.open("x", encoding="utf-8", newline="\n") as fh:
            json.dump(rec, fh, indent=2, ensure_ascii=False, sort_keys=True)
            fh.write("\n")
        # Also mirror latest draft pointer for resume display
        _atomic_write_json(self._draft_path(case_id), rec)
        return rec, snap_path

    def list_latest_submitted(self) -> dict[str, dict[str, Any]]:
        by_case: dict[str, list[Path]] = {}
        for p in sorted(self.submitted_dir.glob("*_v*.json")):
            cid = p.name.rsplit("_v", 1)[0]
            by_case.setdefault(cid, []).append(p)
        return {cid: json.loads(paths[-1].read_text(encoding="utf-8")) for cid, paths in sorted(by_case.items())}

    def status_summary(self, case_ids: list[str]) -> dict[str, str]:
        out: dict[str, str] = {}
        for cid in case_ids:
            rec = self.load(cid)
            out[cid] = str(rec.get("review_status", "draft")) if (self._draft_path(cid).is_file() or self._latest_submitted(cid)) else "not_started"
        return out
