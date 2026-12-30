"""Strictly separate offline evaluation for frozen Stage 3A predictions.

NEVER import this module from the inference path. Only run after the 49-call gate
passes (``INFERENCE_49_OK``) and the user explicitly enables evaluation.
"""
from __future__ import annotations

import csv
import io
import json
import tempfile
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from .archive import (
    ALLOWED_SCORING_MEMBERS,
    PINNED_SCORING_ZIP_SHA256,
    SCORING_ZIP_NAME,
    extract_verified_zip,
    verify_archive_hash,
)
from .persistence import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_text,
    verify_frozen_predictions,
)
from .plan import (
    VERIFICATION_STANCE_MAP,
    extract_native_question_text,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _csv_bytes(rows: list[dict[str, Any]], fieldnames: list[str]) -> bytes:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    return buf.getvalue().encode("utf-8")


def _sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def score_frozen_run(
    run_dir: Path | str,
    scoring_zip_path: Path | str,
    *,
    sums_path: Path | str | None = None,
    pinned_scoring_sha256: str = PINNED_SCORING_ZIP_SHA256,
    plan: dict[str, Any] | None = None,
    output_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Evaluate frozen 49-call predictions against the private DEV scoring ZIP.

    If ``scoring_zip_path`` is missing, returns ``SCORING_PENDING`` without mutating predictions.
    """
    rdir = Path(run_dir).resolve()
    # 1. Enforce frozen 49-call gate BEFORE touching private archive
    frozen = verify_frozen_predictions(rdir, plan=plan)

    szip = Path(scoring_zip_path)
    if not szip.is_file():
        return {
            "status": "SCORING_PENDING",
            "reason": f"Private scoring archive not found: {szip}",
            "predictions_sha256": frozen["predictions_sha256"],
            "run_dir": str(rdir),
        }

    # 2. Verify private scoring ZIP hash (SUMS entry if present + pinned SHA-256)
    hash_info = verify_archive_hash(
        szip,
        sums_path=sums_path,
        expected_sums_name=SCORING_ZIP_NAME,
        pinned_sha256=pinned_scoring_sha256,
    )

    preds_by_cond_id: dict[tuple[str, str], dict[str, Any]] = {}
    for row in frozen["predictions"]:
        preds_by_cond_id[(row["condition"], row["sample_id"])] = row

    eval_dir = Path(output_dir).resolve() if output_dir else (rdir / "evaluation")

    with tempfile.TemporaryDirectory(prefix="evi_vla_score_") as td:
        ext_dir = Path(td) / "private_scoring"
        extract_verified_zip(
            szip,
            ext_dir,
            expected_sha256=hash_info["actual_sha256"],
            exact_allowlist=ALLOWED_SCORING_MEMBERS,
            allow_inference_frames=False,
            expected_internal_checksums=len(ALLOWED_SCORING_MEMBERS) - 1,
            expected_file_count=len(ALLOWED_SCORING_MEMBERS),
            allow_reuse=False,
        )

        refs = _read_jsonl(ext_dir / "native_vqa_references.jsonl")
        pair_rows = _read_csv(ext_dir / "temporal_pair_mapping.csv")
        lineage_rows = _read_csv(ext_dir / "selected_lineage.csv")
        baseline_summary = json.loads(
            (ext_dir / "fit_template_baseline_summary.json").read_text(encoding="utf-8")
        )
        scoring_manifest = json.loads(
            (ext_dir / "metadata/scoring_manifest.json").read_text(encoding="utf-8")
        )

    # 3. Score Native VQA (A vs B) strictly by opaque sample_id (never row order)
    ref_by_id: dict[str, dict[str, Any]] = {}
    for r in refs:
        sid = r["sample_id"]
        if sid in ref_by_id:
            raise ValueError(f"Duplicate reference sample_id: {sid!r}")
        if r.get("scoring_format") != "closed_choice_single_letter":
            raise ValueError(f"Unsupported scoring_format for {sid}: {r.get('scoring_format')!r}")
        ref_by_id[sid] = r

    a_ids = {sid for (cond, sid) in preds_by_cond_id if cond == "A"}
    b_ids = {sid for (cond, sid) in preds_by_cond_id if cond == "B"}
    ref_ids = set(ref_by_id.keys())
    if a_ids != ref_ids or b_ids != ref_ids or len(ref_ids) != 12:
        raise ValueError(
            f"Native VQA ID mismatch: ref={len(ref_ids)}, A_diff={sorted(a_ids ^ ref_ids)}, "
            f"B_diff={sorted(b_ids ^ ref_ids)}"
        )

    lineage_by_id = {r["sample_id"]: r for r in lineage_rows}

    native_cmp_rows: list[dict[str, Any]] = []
    both_correct = text_only_correct = visual_only_correct = both_wrong = flips = 0
    a_correct_n = b_correct_n = 0
    per_template: dict[str, dict[str, Any]] = {}

    for sid in sorted(ref_ids):
        ref = ref_by_id[sid]
        pa = preds_by_cond_id[("A", sid)]
        pb = preds_by_cond_id[("B", sid)]
        gold = str(ref["normalized_answer_key"]).upper()

        # Verify option mapping consistency against actual record allowed_choices / choices text
        if gold not in pa["allowed_choices"] or gold not in pb["allowed_choices"]:
            raise ValueError(
                f"Gold key {gold!r} not in allowed_choices for {sid}: "
                f"A={pa['allowed_choices']}, B={pb['allowed_choices']}"
            )
        if plan is not None:
            call_b = plan["calls_by_key"].get(f"B__{sid}")
            if call_b and call_b.choices is not None:
                opt_map = {c["key"]: c["text"] for c in call_b.choices}
                if opt_map.get(gold) != ref.get("normalized_answer_text"):
                    raise ValueError(
                        f"Option text mismatch for {sid} key {gold!r}: "
                        f"pack={opt_map.get(gold)!r} != ref={ref.get('normalized_answer_text')!r}"
                    )
            tmpl = extract_native_question_text(call_b.user_prompt) if call_b else "UNKNOWN"
        else:
            tmpl = ref.get("question_template", "UNAVAILABLE_WITHOUT_PLAN")

        pred_a = pa["predicted_letter"]
        pred_b = pb["predicted_letter"]
        ok_a = pred_a == gold
        ok_b = pred_b == gold
        flipped = pred_a != pred_b

        if ok_a:
            a_correct_n += 1
        if ok_b:
            b_correct_n += 1
        if ok_a and ok_b:
            both_correct += 1
        elif ok_a and not ok_b:
            text_only_correct += 1
        elif not ok_a and ok_b:
            visual_only_correct += 1
        else:
            both_wrong += 1
        if flipped:
            flips += 1

        t_bucket = per_template.setdefault(
            tmpl, {"n": 0, "A_correct": 0, "B_correct": 0, "flips": 0}
        )
        t_bucket["n"] += 1
        t_bucket["A_correct"] += int(ok_a)
        t_bucket["B_correct"] += int(ok_b)
        t_bucket["flips"] += int(flipped)

        lin = lineage_by_id.get(sid, {})
        native_cmp_rows.append({
            "sample_id": sid,
            "view_type": lin.get("view_type", ""),
            "scene_kind": lin.get("scene_kind", ""),
            "num_choices": len(pa["allowed_choices"]),
            "question_template": tmpl,
            "gold_key": gold,
            "gold_text": ref.get("normalized_answer_text", ""),
            "pred_A_text_only": pred_a,
            "correct_A": ok_a,
            "pred_B_8frames": pred_b,
            "correct_B": ok_b,
            "flipped_A_to_B": flipped,
            "score_A_gold": f"{float(pa['normalized_choice_scores'][gold]):.6f}",
            "score_B_gold": f"{float(pb['normalized_choice_scores'][gold]):.6f}",
            "unconstrained_A_in_allowed": pa["unconstrained_top_in_allowed"],
            "unconstrained_B_in_allowed": pb["unconstrained_top_in_allowed"],
        })

    n_native = len(ref_ids)
    a_pct = round(100.0 * a_correct_n / n_native, 2)
    b_pct = round(100.0 * b_correct_n / n_native, 2)
    pp_diff = round(b_pct - a_pct, 2)
    fit_base_12 = baseline_summary.get("native_dev12_eval")

    native_views = sorted({r["view_type"] for r in native_cmp_rows if r["view_type"]})
    vehicle_only_caveat = native_views == ["vehicle_view"]

    # 4. Unscored Verification Pair Summary (C singleton, D vs E paired via temporal_pair_mapping.csv)
    c_matches = [v for (cond, _), v in preds_by_cond_id.items() if cond == "C"]
    if len(c_matches) != 1:
        raise ValueError(f"Expected exactly 1 Condition C prediction, got {len(c_matches)}")
    c_pred = c_matches[0]
    c_summary = {
        "sample_id": c_pred["sample_id"],
        "predicted_letter": c_pred["predicted_letter"],
        "predicted_stance": VERIFICATION_STANCE_MAP[c_pred["predicted_letter"]],
        "normalized_choice_scores": c_pred["normalized_choice_scores"],
        "raw_choice_logits": c_pred["raw_choice_logits"],
        "note": "Single shared text-only abstention sanity check (NOT 24 independent observations).",
    }

    if len(pair_rows) != 12:
        raise ValueError(f"Expected 12 rows in temporal_pair_mapping.csv, got {len(pair_rows)}")
    d_ids_seen: set[str] = set()
    e_ids_seen: set[str] = set()
    stance_pair_rows: list[dict[str, Any]] = []
    d_counts: Counter[str] = Counter()
    e_counts: Counter[str] = Counter()
    transitions: dict[str, dict[str, int]] = {
        k: {m: 0 for m in ("A", "B", "C")} for k in ("A", "B", "C")
    }
    by_view: dict[str, dict[str, Any]] = {}
    relation_counts: Counter[str] = Counter()
    boundary_shifted_count = 0
    changed_count = unchanged_count = 0

    for pr in sorted(pair_rows, key=lambda x: x["pair_id"]):
        p8_id = pr["sample_id_phase8"]
        c4_id = pr["sample_id_context4s8"]
        if ("D", p8_id) not in preds_by_cond_id or ("E", c4_id) not in preds_by_cond_id:
            raise ValueError(f"Missing paired prediction for {pr['pair_id']}: D={p8_id}, E={c4_id}")
        if p8_id in d_ids_seen or c4_id in e_ids_seen:
            raise ValueError(f"Duplicate pair ID in temporal_pair_mapping.csv: {pr['pair_id']}")
        d_ids_seen.add(p8_id)
        e_ids_seen.add(c4_id)

        pd = preds_by_cond_id[("D", p8_id)]
        pe = preds_by_cond_id[("E", c4_id)]
        ld = pd["predicted_letter"]
        le = pe["predicted_letter"]
        d_counts[ld] += 1
        e_counts[le] += 1
        transitions[ld][le] += 1
        is_changed = ld != le
        if is_changed:
            changed_count += 1
        else:
            unchanged_count += 1

        rel = pr.get("relation_to_phase", "")
        relation_counts[rel] += 1
        flags = pr.get("flags", "")
        is_shifted = "BOUNDARY_SHIFTED" in flags
        if is_shifted:
            boundary_shifted_count += 1

        vt = pr.get("view_type", "unknown")
        vb = by_view.setdefault(
            vt,
            {"n": 0, "D_counts": {"A": 0, "B": 0, "C": 0}, "E_counts": {"A": 0, "B": 0, "C": 0}, "changed": 0},
        )
        vb["n"] += 1
        vb["D_counts"][ld] += 1
        vb["E_counts"][le] += 1
        vb["changed"] += int(is_changed)

        stance_pair_rows.append({
            "pair_id": pr["pair_id"],
            "sample_id_phase8": p8_id,
            "sample_id_context4s8": c4_id,
            "view_type": vt,
            "scene_kind": pr.get("scene_kind", ""),
            "relation_to_phase": rel,
            "boundary_shifted": is_shifted,
            "flags": flags,
            "pred_D_letter": ld,
            "pred_D_stance": VERIFICATION_STANCE_MAP[ld],
            "pred_E_letter": le,
            "pred_E_stance": VERIFICATION_STANCE_MAP[le],
            "changed_D_to_E": is_changed,
            "D_score_A": f"{float(pd['normalized_choice_scores']['A']):.6f}",
            "D_score_B": f"{float(pd['normalized_choice_scores']['B']):.6f}",
            "D_score_C": f"{float(pd['normalized_choice_scores']['C']):.6f}",
            "E_score_A": f"{float(pe['normalized_choice_scores']['A']):.6f}",
            "E_score_B": f"{float(pe['normalized_choice_scores']['B']):.6f}",
            "E_score_C": f"{float(pe['normalized_choice_scores']['C']):.6f}",
        })

    expected_d_ids = {sid for (cond, sid) in preds_by_cond_id if cond == "D"}
    expected_e_ids = {sid for (cond, sid) in preds_by_cond_id if cond == "E"}
    if d_ids_seen != expected_d_ids or e_ids_seen != expected_e_ids:
        raise ValueError("temporal_pair_mapping.csv does not cover all D/E predictions exactly")

    collapse_d = len(d_counts) == 1
    collapse_e = len(e_counts) == 1

    # 5. Assemble structured metrics JSON (NO stance accuracy/F1/calibration!)
    metrics = {
        "status": "ZERO_SHOT_DEV_EVALUATION_OK",
        "predictions_sha256": frozen["predictions_sha256"],
        "scoring_zip_sha256": hash_info["actual_sha256"],
        "model_id": frozen["manifest"].get("run_identity", {}).get("model_id"),
        "model_revision": frozen["manifest"].get("run_identity", {}).get("model_revision"),
        "native_vqa": {
            "n": n_native,
            "condition_A_text_only": {"correct": a_correct_n, "total": n_native, "percent": a_pct},
            "condition_B_8frames": {"correct": b_correct_n, "total": n_native, "percent": b_pct},
            "percentage_point_diff_B_minus_A": pp_diff,
            "contingency": {
                "both_correct": both_correct,
                "text_only_correct": text_only_correct,
                "visual_only_correct": visual_only_correct,
                "both_wrong": both_wrong,
                "prediction_flips_A_to_B": flips,
            },
            "per_template": dict(sorted(per_template.items())),
            "fit_only_template_majority_baseline_dev12": fit_base_12,
            "views_represented": native_views,
            "vehicle_view_only_caveat": vehicle_only_caveat,
        },
        "verification_unscored": {
            "condition_C_singleton": c_summary,
            "pairs_total": 12,
            "relation_counts": dict(sorted(relation_counts.items())),
            "boundary_shifted_count_overlapping_expanded": boundary_shifted_count,
            "scoring_manifest_counts": {
                "expanded_phases": scoring_manifest.get("expanded_phases"),
                "shortened_phases": scoring_manifest.get("shortened_phases"),
                "boundary_shifted_intervals": scoring_manifest.get("boundary_shifted_intervals"),
            },
            "condition_D_phase8_counts": {k: int(d_counts.get(k, 0)) for k in ("A", "B", "C")},
            "condition_E_context4s8_counts": {k: int(e_counts.get(k, 0)) for k in ("A", "B", "C")},
            "transition_matrix_D_to_E": transitions,
            "unchanged_pairs": unchanged_count,
            "changed_pairs": changed_count,
            "per_view_breakdown": dict(sorted(by_view.items())),
            "collapse_warnings": {"D_single_class": collapse_d, "E_single_class": collapse_e},
            "stance_labels_present": False,
            "caveat": (
                "No human-verified stance labels exist. Do NOT report stance accuracy, F1, "
                "calibration, or improvement claims. Changing the temporal window can change "
                "the visible evidence and the correct stance."
            ),
        },
    }

    # 6. Write outputs cleanly under evaluation/ (never mutating raw predictions)
    eval_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_bytes(
        eval_dir / "native_vqa_comparison.csv",
        _csv_bytes(native_cmp_rows, list(native_cmp_rows[0].keys())),
    )
    atomic_write_bytes(
        eval_dir / "stance_pairs.csv",
        _csv_bytes(stance_pair_rows, list(stance_pair_rows[0].keys())),
    )
    atomic_write_json(eval_dir / "metrics.json", metrics)

    md_lines = [
        "# EVI-VLA Stage 3A Zero-Shot DEV Evaluation",
        "",
        f"- **Status**: `ZERO_SHOT_DEV_EVALUATION_OK`",
        f"- **Model**: `{metrics['model_id']}` (revision `{metrics['model_revision']}`)",
        f"- **Predictions SHA-256**: `{metrics['predictions_sha256']}`",
        f"- **Scoring ZIP SHA-256**: `{metrics['scoring_zip_sha256']}`",
        "",
        "## Native VQA (Scored Diagnostic, N = 12)",
        "",
        "| Condition | Correct | Percent |",
        "| --- | ---: | ---: |",
        f"| A — Text Only | {a_correct_n}/12 | {a_pct:.2f}% |",
        f"| B — 8 Frames (`PHASE_8`) | {b_correct_n}/12 | {b_pct:.2f}% |",
        f"| Difference (B − A) | {b_correct_n - a_correct_n:+d} | {pp_diff:+.2f} pp |",
    ]
    if fit_base_12 is not None:
        cov = fit_base_12.get("covered")
        tot = fit_base_12.get("total")
        acc_all = round(100.0 * float(fit_base_12.get("accuracy_over_all", 0.0)), 2)
        acc_cov = round(100.0 * float(fit_base_12.get("accuracy_over_covered", 0.0)), 2)
        md_lines.append(
            f"| FIT-only template-majority baseline (`native_dev12`) | {round(float(fit_base_12.get('accuracy_over_all', 0.0)) * tot)}/{tot} | {acc_all:.2f}% ({cov}/{tot} covered; {acc_cov:.2f}% over covered) |"
        )
    md_lines.extend([
        "",
        f"- Contingency: both correct=`{both_correct}`, text-only=`{text_only_correct}`, visual-only=`{visual_only_correct}`, both wrong=`{both_wrong}`, flips=`{flips}`",
        f"- **View Caveat**: {'All 12 native VQA cases use `vehicle_view` only.' if vehicle_only_caveat else f'Views: {native_views}'}",
        "",
        "### Per-Template Native VQA",
        "",
        "| Question Template | N | A Correct | B Correct | Flips |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for tmpl, st in sorted(per_template.items()):
        md_lines.append(f"| {tmpl} | {st['n']} | {st['A_correct']} | {st['B_correct']} | {st['flips']} |")

    md_lines.extend([
        "",
        "## Hypothesis Verification (Unscored Temporal Diagnostic)",
        "",
        "> **No human-verified stance labels exist.** No stance accuracy, F1, calibration, or claims of improvement are reported.",
        "",
        f"- **Condition C (shared text-only sanity check, 1 call)**: `{c_summary['predicted_letter']}` (`{c_summary['predicted_stance']}`), scores={json.dumps(c_summary['normalized_choice_scores'], sort_keys=True)}",
        f"- **Condition D (`PHASE_8`, 12 calls)**: A/supports=`{d_counts.get('A', 0)}`, B/contradicts=`{d_counts.get('B', 0)}`, C/not_visible=`{d_counts.get('C', 0)}` | collapse=`{collapse_d}`",
        f"- **Condition E (`CONTEXT_4S_8`, 12 calls)**: A/supports=`{e_counts.get('A', 0)}`, B/contradicts=`{e_counts.get('B', 0)}`, C/not_visible=`{e_counts.get('C', 0)}` | collapse=`{collapse_e}`",
        f"- **Unchanged / Changed (`D → E`)**: `{unchanged_count}` unchanged / `{changed_count}` changed",
        f"- **Interval breakdown**: expanded=`{relation_counts.get('expanded', 0)}`, shortened=`{relation_counts.get('shortened', 0)}`, boundary-shifted=`{boundary_shifted_count}` (overlapping the expanded intervals)",
        "",
        "### Transition Matrix (`D → E`)",
        "",
        "| D \\ E | A (supports) | B (contradicts) | C (not_visible) |",
        "| --- | ---: | ---: | ---: |",
    ])
    for dk in ("A", "B", "C"):
        md_lines.append(
            f"| {dk} ({VERIFICATION_STANCE_MAP[dk]}) | {transitions[dk]['A']} | {transitions[dk]['B']} | {transitions[dk]['C']} |"
        )

    md_lines.extend([
        "",
        "### Per-View Breakdown",
        "",
        "| View | N | D (A/B/C) | E (A/B/C) | Changed |",
        "| --- | ---: | --- | --- | ---: |",
    ])
    for vt, vb in sorted(by_view.items()):
        dc = f"{vb['D_counts']['A']}/{vb['D_counts']['B']}/{vb['D_counts']['C']}"
        ec = f"{vb['E_counts']['A']}/{vb['E_counts']['B']}/{vb['E_counts']['C']}"
        md_lines.append(f"| {vt} | {vb['n']} | {dc} | {ec} | {vb['changed']} |")

    atomic_write_text(eval_dir / "evaluation.md", "\n".join(md_lines) + "\n")

    chk_lines = [
        f"{_sha256_file(eval_dir / fn)}  {fn}"
        for fn in ("evaluation.md", "metrics.json", "native_vqa_comparison.csv", "stance_pairs.csv")
    ]
    atomic_write_text(eval_dir / "checksums.sha256", "\n".join(chk_lines) + "\n")

    return {
        "status": "ZERO_SHOT_DEV_EVALUATION_OK",
        "evaluation_dir": str(eval_dir),
        "metrics": metrics,
        "native_vqa_comparison": native_cmp_rows,
        "stance_pairs": stance_pair_rows,
    }
