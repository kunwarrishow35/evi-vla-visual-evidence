"""Experiment D0 — Zero-GPU statistical analysis of the frozen Stage 3A baseline."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from .diagnostic_prompts import SEMANTIC_ORDER, decode_semantic_label

DEFAULT_MARGIN_BINS: dict[str, Any] = {
    "barely_wins_max_prob_margin": 0.20,
    "moderate_max_prob_margin": 0.50,
    "barely_wins_max_logit_margin": 0.50,
    "dominant_min_prob": 0.70,
    "note": "Predefined descriptive diagnostic bins only — NOT production thresholds.",
}


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_and_verify_baseline_predictions(
    predictions_path: Path | str,
    *,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load frozen Stage 3A ``predictions.jsonl`` and verify checksum and 49-call structure."""
    p = Path(predictions_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing frozen baseline predictions: {p}")
    actual_sha = sha256_file(p).lower()
    if expected_sha256 and actual_sha != expected_sha256.lower():
        raise ValueError(
            f"Baseline predictions.jsonl SHA-256 mismatch: expected={expected_sha256.lower()}, actual={actual_sha}"
        )

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for ln_no, raw in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        ck = obj.get("call_key") or f"{obj.get('condition')}__{obj.get('sample_id')}"
        if ck in seen_keys:
            raise ValueError(f"Duplicate baseline call_key {ck!r} on line {ln_no}")
        seen_keys.add(ck)
        if obj.get("status") != "OK":
            raise ValueError(f"Non-OK baseline record {ck!r}: {obj.get('status')!r}")
        for ch in obj["allowed_choices"]:
            lv = float(obj["raw_choice_logits"][ch])
            pv = float(obj["normalized_choice_scores"][ch])
            if not math.isfinite(lv) or not math.isfinite(pv):
                raise ValueError(f"Non-finite baseline score in {ck!r} choice {ch!r}")
        rows.append(obj)

    if len(rows) != 49:
        raise ValueError(f"Expected 49 baseline prediction rows, got {len(rows)}")
    cond_counts = Counter(r["condition"] for r in rows)
    expected_counts = {"A": 12, "B": 12, "C": 1, "D": 12, "E": 12}
    if dict(cond_counts) != expected_counts:
        raise ValueError(f"Unexpected baseline condition counts: {dict(cond_counts)} != {expected_counts}")

    by_cond_id = {(r["condition"], r["sample_id"]): r for r in rows}
    return {
        "path": str(p),
        "sha256": actual_sha,
        "rows": rows,
        "by_cond_id": by_cond_id,
        "by_call_key": {r.get("call_key") or f"{r['condition']}__{r['sample_id']}": r for r in rows},
        "counts_by_condition": dict(sorted(cond_counts.items())),
    }


def shannon_entropy(probs: list[float] | tuple[float, ...], *, base: float = math.e) -> float:
    """Compute Shannon entropy of a non-negative discrete distribution."""
    total = sum(float(p) for p in probs)
    if total <= 0.0:
        raise ValueError("Probability vector must sum to a positive value")
    norm = [float(p) / total for p in probs]
    ent = 0.0
    for p in norm:
        if p > 0.0:
            ent -= p * math.log(p, base)
    return float(max(0.0, ent))


def normalized_entropy(probs: list[float] | tuple[float, ...]) -> float:
    """Shannon entropy normalized to [0, 1] by ``log(K)``."""
    k = len(probs)
    if k <= 1:
        return 0.0
    return shannon_entropy(probs, base=math.e) / math.log(k)


def jensen_shannon_divergence(p: list[float] | tuple[float, ...], q: list[float] | tuple[float, ...]) -> float:
    """Compute Jensen-Shannon divergence (natural log, bounded in ``[0, ln(2)]``)."""
    if len(p) != len(q) or len(p) == 0:
        raise ValueError("Distributions must have identical non-zero length")
    ps = [float(x) for x in p]
    qs = [float(x) for x in q]
    sp = sum(ps)
    sq = sum(qs)
    if sp <= 0.0 or sq <= 0.0:
        raise ValueError("Distributions must have positive sums")
    ps = [x / sp for x in ps]
    qs = [x / sq for x in qs]
    ms = [0.5 * (a + b) for a, b in zip(ps, qs)]

    def _kl(a_list: list[float], m_list: list[float]) -> float:
        s = 0.0
        for a, m in zip(a_list, m_list):
            if a > 0.0 and m > 0.0:
                s += a * math.log(a / m)
        return s

    jsd = 0.5 * _kl(ps, ms) + 0.5 * _kl(qs, ms)
    # Clamp tiny floating-point noise on identical distributions
    if jsd < 1e-15:
        return 0.0
    return float(jsd)


def summarize_numeric(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"mean": None, "median": None, "min": None, "max": None}
    return {
        "mean": round(float(statistics.fmean(values)), 6),
        "median": round(float(statistics.median(values)), 6),
        "min": round(float(min(values)), 6),
        "max": round(float(max(values)), 6),
    }


def _semantic_probs_from_baseline(rec: dict[str, Any]) -> list[float]:
    ns = rec["normalized_choice_scores"]
    return [float(ns["A"]), float(ns["B"]), float(ns["C"])]


def _winner_runnerup_margins(rec: dict[str, Any]) -> tuple[float, float]:
    probs = sorted((float(rec["normalized_choice_scores"][c]) for c in ("A", "B", "C")), reverse=True)
    logits = sorted((float(rec["raw_choice_logits"][c]) for c in ("A", "B", "C")), reverse=True)
    return (probs[0] - probs[1], logits[0] - logits[1])


def analyze_condition_distribution(
    records: list[dict[str, Any]],
    *,
    margin_bins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute D0 descriptive distribution statistics for one verification condition."""
    bins = margin_bins or DEFAULT_MARGIN_BINS
    barely_p = float(bins["barely_wins_max_prob_margin"])
    mod_p = float(bins["moderate_max_prob_margin"])
    barely_l = float(bins["barely_wins_max_logit_margin"])
    dom_p = float(bins["dominant_min_prob"])

    class_counts = Counter(decode_semantic_label(r["predicted_letter"], "orig") for r in records)
    p_sup = [float(r["normalized_choice_scores"]["A"]) for r in records]
    p_con = [float(r["normalized_choice_scores"]["B"]) for r in records]
    p_nv = [float(r["normalized_choice_scores"]["C"]) for r in records]
    l_sup = [float(r["raw_choice_logits"]["A"]) for r in records]
    l_con = [float(r["raw_choice_logits"]["B"]) for r in records]
    l_nv = [float(r["raw_choice_logits"]["C"]) for r in records]

    p_margins: list[float] = []
    l_margins: list[float] = []
    ents: list[float] = []
    norm_ents: list[float] = []

    nv_barely = nv_moderate = nv_dominant = 0
    per_example: list[dict[str, Any]] = []
    for r in sorted(records, key=lambda x: x["sample_id"]):
        vec = _semantic_probs_from_baseline(r)
        pm, lm = _winner_runnerup_margins(r)
        ent = shannon_entropy(vec)
        nent = normalized_entropy(vec)
        p_margins.append(pm)
        l_margins.append(lm)
        ents.append(ent)
        norm_ents.append(nent)

        sem = decode_semantic_label(r["predicted_letter"], "orig")
        pc = float(r["normalized_choice_scores"]["C"])
        if sem == "not_visible":
            if pm < barely_p:
                nv_barely += 1
            elif pm < mod_p:
                nv_moderate += 1
            if pc >= dom_p:
                nv_dominant += 1

        per_example.append({
            "sample_id": r["sample_id"],
            "condition": r["condition"],
            "predicted_letter": r["predicted_letter"],
            "predicted_stance": sem,
            "logit_A_supports": round(float(r["raw_choice_logits"]["A"]), 6),
            "logit_B_contradicts": round(float(r["raw_choice_logits"]["B"]), 6),
            "logit_C_not_visible": round(float(r["raw_choice_logits"]["C"]), 6),
            "prob_A_supports": round(float(r["normalized_choice_scores"]["A"]), 6),
            "prob_B_contradicts": round(float(r["normalized_choice_scores"]["B"]), 6),
            "prob_C_not_visible": round(float(r["normalized_choice_scores"]["C"]), 6),
            "prob_margin": round(pm, 6),
            "logit_margin": round(lm, 6),
            "entropy": round(ent, 6),
            "normalized_entropy": round(nent, 6),
            "unconstrained_top_in_allowed": bool(r.get("unconstrained_top_in_allowed", True)),
        })

    return {
        "n": len(records),
        "class_counts": {k: int(class_counts.get(k, 0)) for k in SEMANTIC_ORDER},
        "probabilities": {
            "supports": summarize_numeric(p_sup),
            "contradicts": summarize_numeric(p_con),
            "not_visible": summarize_numeric(p_nv),
        },
        "raw_logits": {
            "supports": summarize_numeric(l_sup),
            "contradicts": summarize_numeric(l_con),
            "not_visible": summarize_numeric(l_nv),
        },
        "prob_margin": summarize_numeric(p_margins),
        "logit_margin": summarize_numeric(l_margins),
        "entropy": summarize_numeric(ents),
        "normalized_entropy": summarize_numeric(norm_ents),
        "not_visible_margin_bins": {
            "barely_wins_prob_margin_lt": barely_p,
            "barely_wins_count": nv_barely,
            "moderate_prob_margin_between": [barely_p, mod_p],
            "moderate_count": nv_moderate,
            "strongly_dominant_prob_ge": dom_p,
            "strongly_dominant_count": nv_dominant,
            "barely_wins_logit_margin_lt": barely_l,
            "barely_wins_logit_count": sum(1 for lm, r in zip(l_margins, records) if lm < barely_l),
        },
        "per_example": per_example,
    }


def _summarize_pair_subset(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    return {
        "subset": label,
        "n_pairs": len(rows),
        "changed_class_count": sum(1 for r in rows if r["class_changed"]),
        "delta_p_supports": summarize_numeric([r["delta_p_supports"] for r in rows]),
        "delta_p_contradicts": summarize_numeric([r["delta_p_contradicts"] for r in rows]),
        "delta_p_not_visible": summarize_numeric([r["delta_p_not_visible"] for r in rows]),
        "delta_entropy": summarize_numeric([r["delta_entropy"] for r in rows]),
        "delta_prob_margin": summarize_numeric([r["delta_prob_margin"] for r in rows]),
        "jsd_phase8_vs_context4s8": summarize_numeric([r["jsd"] for r in rows]),
    }


def run_d0_baseline_analysis(
    baseline_data: dict[str, Any],
    pair_metadata: list[dict[str, Any]],
    *,
    margin_bins: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run complete zero-GPU Experiment D0 analysis on frozen Stage 3A predictions."""
    by_cond_id = baseline_data["by_cond_id"]
    c_rec = next(r for r in baseline_data["rows"] if r["condition"] == "C")
    d_recs = [r for r in baseline_data["rows"] if r["condition"] == "D"]
    e_recs = [r for r in baseline_data["rows"] if r["condition"] == "E"]

    dist_c = analyze_condition_distribution([c_rec], margin_bins=margin_bins)
    dist_d = analyze_condition_distribution(d_recs, margin_bins=margin_bins)
    dist_e = analyze_condition_distribution(e_recs, margin_bins=margin_bins)

    c_vec = _semantic_probs_from_baseline(c_rec)
    c_ent = shannon_entropy(c_vec)

    pair_rows: list[dict[str, Any]] = []
    for meta in sorted(pair_metadata, key=lambda x: x["pair_id"]):
        p8_id = meta["sample_id_phase8"]
        c4_id = meta["sample_id_context4s8"]
        if ("D", p8_id) not in by_cond_id or ("E", c4_id) not in by_cond_id:
            raise ValueError(f"Missing baseline pair records for {meta['pair_id']}")
        rd = by_cond_id[("D", p8_id)]
        re_ = by_cond_id[("E", c4_id)]
        vd = _semantic_probs_from_baseline(rd)
        ve = _semantic_probs_from_baseline(re_)
        pm_d, lm_d = _winner_runnerup_margins(rd)
        pm_e, lm_e = _winner_runnerup_margins(re_)
        ent_d = shannon_entropy(vd)
        ent_e = shannon_entropy(ve)
        pair_rows.append({
            "pair_id": meta["pair_id"],
            "sample_id_phase8": p8_id,
            "sample_id_context4s8": c4_id,
            "view_type": meta.get("view_type", "unknown"),
            "relation_to_phase": meta.get("relation_to_phase", "unknown"),
            "boundary_shifted": bool(meta.get("boundary_shifted", False)),
            "D_pred_stance": decode_semantic_label(rd["predicted_letter"], "orig"),
            "E_pred_stance": decode_semantic_label(re_["predicted_letter"], "orig"),
            "class_changed": rd["predicted_letter"] != re_["predicted_letter"],
            "D_p_supports": round(vd[0], 6),
            "D_p_contradicts": round(vd[1], 6),
            "D_p_not_visible": round(vd[2], 6),
            "E_p_supports": round(ve[0], 6),
            "E_p_contradicts": round(ve[1], 6),
            "E_p_not_visible": round(ve[2], 6),
            "delta_p_supports": round(ve[0] - vd[0], 6),
            "delta_p_contradicts": round(ve[1] - vd[1], 6),
            "delta_p_not_visible": round(ve[2] - vd[2], 6),
            "D_entropy": round(ent_d, 6),
            "E_entropy": round(ent_e, 6),
            "delta_entropy": round(ent_e - ent_d, 6),
            "D_prob_margin": round(pm_d, 6),
            "E_prob_margin": round(pm_e, 6),
            "delta_prob_margin": round(pm_e - pm_d, 6),
            "D_logit_margin": round(lm_d, 6),
            "E_logit_margin": round(lm_e, 6),
            "jsd": round(jensen_shannon_divergence(vd, ve), 6),
            "jsd_D_vs_text_control_C": round(jensen_shannon_divergence(vd, c_vec), 6),
            "jsd_E_vs_text_control_C": round(jensen_shannon_divergence(ve, c_vec), 6),
            "delta_E_p_nv_minus_C": round(ve[2] - c_vec[2], 6),
            "delta_E_ent_minus_C": round(ent_e - c_ent, 6),
        })

    expanded_rows = [r for r in pair_rows if r["relation_to_phase"] == "expanded"]
    shortened_rows = [r for r in pair_rows if r["relation_to_phase"] == "shortened"]
    shifted_rows = [r for r in pair_rows if r["boundary_shifted"]]

    # Camera-type descriptive breakdown
    by_view: dict[str, Any] = {}
    for vt in sorted({r["view_type"] for r in pair_rows}):
        sub = [r for r in pair_rows if r["view_type"] == vt]
        by_view[vt] = {
            "n_pairs": len(sub),
            "D_p_not_visible": summarize_numeric([r["D_p_not_visible"] for r in sub]),
            "E_p_not_visible": summarize_numeric([r["E_p_not_visible"] for r in sub]),
            "D_prob_margin": summarize_numeric([r["D_prob_margin"] for r in sub]),
            "E_prob_margin": summarize_numeric([r["E_prob_margin"] for r in sub]),
            "jsd_D_vs_E": summarize_numeric([r["jsd"] for r in sub]),
        }

    return {
        "baseline_sha256": baseline_data["sha256"],
        "margin_bins_used": margin_bins or DEFAULT_MARGIN_BINS,
        "text_only_control_C": dist_c,
        "PHASE_8": dist_d,
        "CONTEXT_4S_8": dist_e,
        "paired_temporal_rows": pair_rows,
        "paired_summaries": {
            "all_12": _summarize_pair_subset(pair_rows, "all_12"),
            "expanded_9": _summarize_pair_subset(expanded_rows, "expanded_9"),
            "shortened_3": _summarize_pair_subset(shortened_rows, "shortened_3"),
            "boundary_shifted_4_overlapping_expanded": _summarize_pair_subset(
                shifted_rows, "boundary_shifted_4_overlapping_expanded"
            ),
        },
        "vs_text_only_control_C": {
            "jsd_D_vs_C": summarize_numeric([r["jsd_D_vs_text_control_C"] for r in pair_rows]),
            "jsd_E_vs_C": summarize_numeric([r["jsd_E_vs_text_control_C"] for r in pair_rows]),
            "caveat": (
                "The shared text-only prompt explicitly states that visual frames are absent. "
                "It is a missing-evidence control and does not isolate all effects of visual input."
            ),
        },
        "descriptive_by_view": by_view,
        "baseline_distribution_rows": dist_c["per_example"] + dist_d["per_example"] + dist_e["per_example"],
        "probability_caveat": (
            "Conditional letter probabilities are FP32 softmax over allowed choices only — "
            "NOT calibrated confidence."
        ),
    }
