"""Nonsemantic annotation text-hash & template overlap audit (never prints val answers)."""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

WS_RE = re.compile(r"\s+")


def _norm_hash(text: str) -> str:
    norm = WS_RE.sub(" ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]


def audit_annotation_overlaps(
    *,
    raw_root: Path,
    scenario_assignments: dict[str, dict[str, str]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Hash caption texts & VQA question strings across splits without leaking val answers."""
    cap_ped_hashes: dict[str, set[str]] = defaultdict(set)
    cap_veh_hashes: dict[str, set[str]] = defaultdict(set)
    cap_ped_scs: dict[str, set[str]] = defaultdict(set)
    cap_veh_scs: dict[str, set[str]] = defaultdict(set)

    vqa_q_splits: dict[str, set[str]] = defaultdict(set)
    vqa_q_scs: dict[str, set[str]] = defaultdict(set)
    total_cap_phases = 0
    total_vqa_q = 0

    for off_sp in ("train", "val"):
        # Captions
        c_root = raw_root / "annotations" / "caption" / off_sp
        if c_root.is_dir():
            for p in sorted(c_root.rglob("*_caption.json")):
                rel = p.relative_to(c_root).as_posix()
                parts = rel.split("/")
                view = "overhead_view" if "overhead_view" in parts else "vehicle_view"
                v_idx = parts.index(view)
                sk = f"{off_sp}/" + "/".join(parts[:v_idx])
                rsp = scenario_assignments.get(sk, {}).get("research_split", "UNKNOWN")
                d = json.loads(p.read_text(encoding="utf-8-sig"))
                for ep in d.get("event_phase", []):
                    total_cap_phases += 1
                    hp = _norm_hash(str(ep.get("caption_pedestrian", "")))
                    hv = _norm_hash(str(ep.get("caption_vehicle", "")))
                    cap_ped_hashes[hp].add(rsp)
                    cap_veh_hashes[hv].add(rsp)
                    cap_ped_scs[hp].add(sk)
                    cap_veh_scs[hv].add(sk)

        # VQA questions only (answers NOT printed or hashed into reports!)
        v_root = raw_root / "annotations" / "vqa" / off_sp
        if v_root.is_dir():
            for p in sorted(v_root.rglob("*.json")):
                rel = p.relative_to(v_root).as_posix()
                parts = rel.split("/")
                view = next((x for x in ("overhead_view", "vehicle_view", "environment") if x in parts), "")
                if not view:
                    continue
                v_idx = parts.index(view)
                sk = f"{off_sp}/" + "/".join(parts[:v_idx])
                rsp = scenario_assignments.get(sk, {}).get("research_split", "UNKNOWN")
                entries = json.loads(p.read_text(encoding="utf-8-sig"))
                for entry in (entries if isinstance(entries, list) else [entries]):
                    for ep in entry.get("event_phase", []):
                        for q in ep.get("conversations", []):
                            total_vqa_q += 1
                            qh = _norm_hash(str(q.get("question", "")))
                            vqa_q_splits[qh].add(rsp)
                            vqa_q_scs[qh].add(sk)
                    for q in entry.get("environment", []):
                        total_vqa_q += 1
                        qh = _norm_hash(str(q.get("question", "")))
                        vqa_q_splits[qh].add(rsp)
                        vqa_q_scs[qh].add(sk)

    findings: list[dict[str, Any]] = []
    cross_ped_caps = 0
    cross_veh_caps = 0
    cross_vqa_templates = 0

    for h, sps in sorted(cap_ped_hashes.items()):
        if len(sps) > 1:
            cross_ped_caps += 1
            if cross_ped_caps <= 200:
                findings.append({
                    "finding_type": "SHARED_PEDESTRIAN_CAPTION_TEXT_HASH",
                    "text_sha256_prefix": h,
                    "research_splits": "|".join(sorted(sps)),
                    "scenario_count": len(cap_ped_scs[h]),
                    "classification": "GENERIC_TEMPLATE_OR_SHARED_DESCRIPTION",
                })
    for h, sps in sorted(cap_veh_hashes.items()):
        if len(sps) > 1:
            cross_veh_caps += 1
            if cross_veh_caps <= 200:
                findings.append({
                    "finding_type": "SHARED_VEHICLE_CAPTION_TEXT_HASH",
                    "text_sha256_prefix": h,
                    "research_splits": "|".join(sorted(sps)),
                    "scenario_count": len(cap_veh_scs[h]),
                    "classification": "GENERIC_TEMPLATE_OR_SHARED_DESCRIPTION",
                })
    for h, sps in sorted(vqa_q_splits.items()):
        if len(sps) > 1:
            cross_vqa_templates += 1
            if cross_vqa_templates <= 200:
                findings.append({
                    "finding_type": "SHARED_VQA_QUESTION_TEMPLATE_HASH",
                    "text_sha256_prefix": h,
                    "research_splits": "|".join(sorted(sps)),
                    "scenario_count": len(vqa_q_scs[h]),
                    "classification": "EXPECTED_SHARED_QUESTION_TEMPLATE",
                })

    summary = {
        "total_caption_phase_entries": total_cap_phases,
        "unique_pedestrian_caption_hashes": len(cap_ped_hashes),
        "unique_vehicle_caption_hashes": len(cap_veh_hashes),
        "cross_split_shared_ped_caption_hashes": cross_ped_caps,
        "cross_split_shared_veh_caption_hashes": cross_veh_caps,
        "total_vqa_question_entries": total_vqa_q,
        "unique_vqa_question_templates": len(vqa_q_splits),
        "cross_split_shared_vqa_question_templates": cross_vqa_templates,
        "note": "No validation answer keys or raw validation texts were exported. Repeated generic question templates are expected in SynWTS multiple-choice VQA.",
    }
    return findings, summary
