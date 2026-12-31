"""Stage 3C analysis tables, plots, consolidated Markdown report, and checksums."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path
from typing import Any

from evi_vla.zero_shot.persistence import atomic_write_bytes, atomic_write_json, atomic_write_text, utc_now_iso

from .collapse_analysis import (
    jensen_shannon_divergence,
    normalized_entropy,
    shannon_entropy,
    summarize_numeric,
)
from .diagnostic_plan import EXPECTED_TOTAL_DIAGNOSTIC_CALLS
from .diagnostic_prompts import (
    GROUNDING_ORDER,
    LETTERS_3,
    SEMANTIC_ORDER,
    decode_semantic_label,
    remap_letter_scores_to_semantic,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    if not rows and not fieldnames:
        atomic_write_text(path, "")
        return
    cols = fieldnames or list(rows[0].keys())
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(r)
    atomic_write_bytes(path, buf.getvalue().encode("utf-8"))


def analyze_d2_answer_rotation(
    baseline_data: dict[str, Any],
    completed: dict[str, dict[str, Any]],
    pair_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    letter_freq: dict[str, Counter[str]] = {m: Counter() for m in ("orig", "rot1", "rot2")}
    semantic_freq: dict[str, Counter[str]] = {m: Counter() for m in ("orig", "rot1", "rot2")}
    sem_consistent = letter_consistent = follows_letter = follows_meaning = 0
    complete_cases = 0

    for meta in sorted(pair_metadata, key=lambda x: x["pair_id"]):
        sid = meta["sample_id_context4s8"]
        base_e = baseline_data["by_cond_id"][("E", sid)]
        r1 = completed.get(f"D2__rot1__{sid}")
        r2 = completed.get(f"D2__rot2__{sid}")
        variants = [("orig", base_e)] + ([("rot1", r1)] if r1 else []) + ([("rot2", r2)] if r2 else [])

        case_letters: list[str] = []
        case_sems: list[str] = []
        for mid, rec in variants:
            raw_l = rec["predicted_letter"]
            sem = decode_semantic_label(raw_l, mid)
            sem_p = remap_letter_scores_to_semantic(rec["normalized_choice_scores"], mid)
            letter_freq[mid][raw_l] += 1
            semantic_freq[mid][sem] += 1
            case_letters.append(raw_l)
            case_sems.append(sem)
            rows.append({
                "pair_id": meta["pair_id"],
                "sample_id": sid,
                "view_type": meta["view_type"],
                "mapping_id": mid,
                "raw_predicted_letter": raw_l,
                "decoded_semantic_class": sem,
                "raw_logit_A": round(float(rec["raw_choice_logits"]["A"]), 6),
                "raw_logit_B": round(float(rec["raw_choice_logits"]["B"]), 6),
                "raw_logit_C": round(float(rec["raw_choice_logits"]["C"]), 6),
                "letter_prob_A": round(float(rec["normalized_choice_scores"]["A"]), 6),
                "letter_prob_B": round(float(rec["normalized_choice_scores"]["B"]), 6),
                "letter_prob_C": round(float(rec["normalized_choice_scores"]["C"]), 6),
                "sem_prob_supports": round(sem_p["supports"], 6),
                "sem_prob_contradicts": round(sem_p["contradicts"], 6),
                "sem_prob_not_visible": round(sem_p["not_visible"], 6),
                "delta_sem_p_nv_vs_orig": round(
                    sem_p["not_visible"] - float(base_e["normalized_choice_scores"]["C"]), 6
                ),
            })

        if len(variants) == 3:
            complete_cases += 1
            is_sem = len(set(case_sems)) == 1
            is_let = len(set(case_letters)) == 1
            sem_consistent += int(is_sem)
            letter_consistent += int(is_let)
            if is_let and not is_sem:
                follows_letter += 1
            elif is_sem and not is_let:
                follows_meaning += 1

    return {
        "complete_cases": complete_cases,
        "semantic_consistent_all_3": sem_consistent,
        "letter_consistent_all_3": letter_consistent,
        "follows_letter_or_position": follows_letter,
        "follows_semantic_meaning": follows_meaning,
        "letter_frequencies": {m: {k: int(letter_freq[m].get(k, 0)) for k in LETTERS_3} for m in ("orig", "rot1", "rot2")},
        "semantic_frequencies": {m: {k: int(semantic_freq[m].get(k, 0)) for k in SEMANTIC_ORDER} for m in ("orig", "rot1", "rot2")},
        "rows": rows,
        "note": "Rotating semantic options changes both letter label and displayed position; this test does not separate letter from position.",
    }


def analyze_d3_prompt_sensitivity(
    baseline_data: dict[str, Any],
    completed: dict[str, dict[str, Any]],
    pair_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for variant in ("orig", "P1", "P2"):
        sem_counts: Counter[str] = Counter()
        agree_orig = changed_orig = 0
        ents: list[float] = []
        margins: list[float] = []
        ptoks: list[int] = []
        vtoks: list[int] = []
        n = 0
        for meta in sorted(pair_metadata, key=lambda x: x["pair_id"]):
            sid = meta["sample_id_context4s8"]
            base_e = baseline_data["by_cond_id"][("E", sid)]
            rec = base_e if variant == "orig" else completed.get(f"D3__{variant}__{sid}")
            if rec is None:
                continue
            n += 1
            sem = decode_semantic_label(rec["predicted_letter"], "orig")
            base_sem = decode_semantic_label(base_e["predicted_letter"], "orig")
            probs = [float(rec["normalized_choice_scores"][k]) for k in LETTERS_3]
            ent = shannon_entropy(probs)
            sp = sorted(probs, reverse=True)
            pm = float(rec["top2_prob_margin"]) if "top2_prob_margin" in rec else float(sp[0] - sp[1])
            sem_counts[sem] += 1
            agree_orig += int(sem == base_sem)
            changed_orig += int(sem != base_sem)
            ents.append(ent)
            margins.append(pm)
            ptoks.append(int(rec["prompt_token_count"]))
            vtoks.append(int(rec["visual_token_count"]))
            rows.append({
                "pair_id": meta["pair_id"],
                "sample_id": sid,
                "view_type": meta["view_type"],
                "prompt_variant": variant,
                "predicted_letter": rec["predicted_letter"],
                "predicted_stance": sem,
                "changed_vs_orig": sem != base_sem,
                "prob_supports": round(probs[0], 6),
                "prob_contradicts": round(probs[1], 6),
                "prob_not_visible": round(probs[2], 6),
                "prob_margin": round(pm, 6),
                "entropy": round(ent, 6),
                "normalized_entropy": round(normalized_entropy(probs), 6),
                "prompt_token_count": int(rec["prompt_token_count"]),
                "visual_token_count": int(rec["visual_token_count"]),
            })
        summary[variant] = {
            "n": n,
            "class_counts": {k: int(sem_counts.get(k, 0)) for k in SEMANTIC_ORDER},
            "agreement_vs_orig": agree_orig,
            "changed_vs_orig": changed_orig,
            "entropy": summarize_numeric(ents),
            "prob_margin": summarize_numeric(margins),
            "prompt_tokens": summarize_numeric([float(x) for x in ptoks]),
            "visual_tokens": summarize_numeric([float(x) for x in vtoks]),
        }
    return {"summary": summary, "rows": rows}


def analyze_d4_grounding_probes(
    completed: dict[str, dict[str, Any]],
    pair_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    probes = ("pedestrian_presence", "vehicle_or_ego_context", "relative_closing_motion", "avoidance")
    rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for gid in probes:
        counts: Counter[str] = Counter()
        ents: list[float] = []
        p_yes: list[float] = []
        p_no: list[float] = []
        p_cd: list[float] = []
        by_view: dict[str, Counter[str]] = {}
        n = 0
        for meta in sorted(pair_metadata, key=lambda x: x["pair_id"]):
            sid = meta["sample_id_context4s8"]
            rec = completed.get(f"D4__{gid}__{sid}")
            if rec is None:
                continue
            n += 1
            lbl = rec["predicted_label"]
            counts[lbl] += 1
            by_view.setdefault(meta["view_type"], Counter())[lbl] += 1
            probs = [float(rec["normalized_choice_scores"][k]) for k in LETTERS_3]
            ent = shannon_entropy(probs)
            ents.append(ent)
            p_yes.append(probs[0])
            p_no.append(probs[1])
            p_cd.append(probs[2])
            rows.append({
                "pair_id": meta["pair_id"],
                "sample_id": sid,
                "view_type": meta["view_type"],
                "probe_id": gid,
                "predicted_letter": rec["predicted_letter"],
                "predicted_label": lbl,
                "prob_yes": round(probs[0], 6),
                "prob_no": round(probs[1], 6),
                "prob_cannot_determine": round(probs[2], 6),
                "prob_margin": round(float(rec["top2_prob_margin"]), 6),
                "entropy": round(ent, 6),
            })
        summary[gid] = {
            "n": n,
            "counts": {k: int(counts.get(k, 0)) for k in GROUNDING_ORDER},
            "collapsed_single_class": n >= 4 and len(counts) == 1,
            "prob_yes": summarize_numeric(p_yes),
            "prob_no": summarize_numeric(p_no),
            "prob_cannot_determine": summarize_numeric(p_cd),
            "entropy": summarize_numeric(ents),
            "by_view": {
                vt: {k: int(c.get(k, 0)) for k in GROUNDING_ORDER}
                for vt, c in sorted(by_view.items())
            },
        }
    return {"summary": summary, "rows": rows, "note": "Unscored behavioural diagnostics (no verified grounding labels)."}


def analyze_d5_visual_dependence(
    baseline_data: dict[str, Any],
    completed: dict[str, dict[str, Any]],
    donor_mapping: list[dict[str, Any]],
    *,
    repeat_index: int = 3,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    donor_jsds: list[float] = []
    rep_jsds: list[float] = []
    donor_changed = rep_changed = 0
    rep_n = 0

    for dm in donor_mapping:
        sid = dm["sample_id_context4s8"]
        dsid = dm["donor_sample_id_context4s8"]
        base_e = baseline_data["by_cond_id"][("E", sid)]
        donor_e = baseline_data["by_cond_id"][("E", dsid)]
        vb = [float(base_e["normalized_choice_scores"][k]) for k in LETTERS_3]
        vd = [float(donor_e["normalized_choice_scores"][k]) for k in LETTERS_3]
        d_jsd = jensen_shannon_divergence(vb, vd)
        d_chg = base_e["predicted_letter"] != donor_e["predicted_letter"]
        donor_jsds.append(d_jsd)
        donor_changed += int(d_chg)

        rows.append({
            "pair_id": dm["pair_id"],
            "sample_id": sid,
            "view_type": dm["view_type"],
            "control_type": "donor_swap_reused_baseline_E",
            "donor_pair_id": dm["donor_pair_id"],
            "donor_sample_id": dsid,
            "base_letter": base_e["predicted_letter"],
            "control_letter": donor_e["predicted_letter"],
            "class_changed": d_chg,
            "delta_p_supports": round(vd[0] - vb[0], 6),
            "delta_p_contradicts": round(vd[1] - vb[1], 6),
            "delta_p_not_visible": round(vd[2] - vb[2], 6),
            "jsd": round(d_jsd, 6),
        })

        rep_rec = completed.get(f"D5_repeat__repeat_idx{int(repeat_index)}__{sid}")
        if rep_rec is not None:
            rep_n += 1
            vr = [float(rep_rec["normalized_choice_scores"][k]) for k in LETTERS_3]
            r_jsd = jensen_shannon_divergence(vb, vr)
            r_chg = base_e["predicted_letter"] != rep_rec["predicted_letter"]
            rep_jsds.append(r_jsd)
            rep_changed += int(r_chg)
            rows.append({
                "pair_id": dm["pair_id"],
                "sample_id": sid,
                "view_type": dm["view_type"],
                "control_type": f"repeated_frame_idx{int(repeat_index)}",
                "donor_pair_id": "",
                "donor_sample_id": "",
                "base_letter": base_e["predicted_letter"],
                "control_letter": rep_rec["predicted_letter"],
                "class_changed": r_chg,
                "delta_p_supports": round(vr[0] - vb[0], 6),
                "delta_p_contradicts": round(vr[1] - vb[1], 6),
                "delta_p_not_visible": round(vr[2] - vb[2], 6),
                "jsd": round(r_jsd, 6),
            })

    return {
        "donor_reuse": {
            "n_pairs": len(donor_mapping),
            "changed_count": donor_changed,
            "jsd": summarize_numeric(donor_jsds),
            "extra_gpu_calls": 0,
        },
        "repeated_frame": {
            "n": rep_n,
            "repeat_index": int(repeat_index),
            "changed_count": rep_changed,
            "jsd": summarize_numeric(rep_jsds),
        },
        "rows": rows,
    }


def analyze_d6_temporal_order(
    completed: dict[str, dict[str, Any]],
    pair_metadata: list[dict[str, Any]],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    jsds: list[float] = []
    ent_deltas: list[float] = []
    changed = 0
    for meta in sorted(pair_metadata, key=lambda x: x["pair_id"]):
        sid = meta["sample_id_context4s8"]
        chrono = completed.get(f"D4__relative_closing_motion__{sid}")
        shuf = completed.get(f"D6__shuffled_motion__{sid}")
        if chrono is None or shuf is None:
            continue
        vc = [float(chrono["normalized_choice_scores"][k]) for k in LETTERS_3]
        vs = [float(shuf["normalized_choice_scores"][k]) for k in LETTERS_3]
        ec = shannon_entropy(vc)
        es = shannon_entropy(vs)
        jsd = jensen_shannon_divergence(vc, vs)
        chg = chrono["predicted_letter"] != shuf["predicted_letter"]
        jsds.append(jsd)
        ent_deltas.append(es - ec)
        changed += int(chg)
        rows.append({
            "pair_id": meta["pair_id"],
            "sample_id": sid,
            "view_type": meta["view_type"],
            "chrono_letter": chrono["predicted_letter"],
            "chrono_label": chrono["predicted_label"],
            "shuffled_letter": shuf["predicted_letter"],
            "shuffled_label": shuf["predicted_label"],
            "answer_changed": chg,
            "delta_p_yes": round(vs[0] - vc[0], 6),
            "delta_p_no": round(vs[1] - vc[1], 6),
            "delta_p_cannot_determine": round(vs[2] - vc[2], 6),
            "chrono_entropy": round(ec, 6),
            "shuffled_entropy": round(es, 6),
            "delta_entropy": round(es - ec, 6),
            "jsd": round(jsd, 6),
            "frame_permutation": json.dumps(shuf.get("frame_indices_used", [])),
        })
    return {
        "n": len(rows),
        "answer_changed_count": changed,
        "jsd": summarize_numeric(jsds),
        "delta_entropy": summarize_numeric(ent_deltas),
        "rows": rows,
        "note": "Changed predictions after shuffling do not automatically prove correct temporal reasoning; shuffling creates physically implausible clips.",
    }


def _generate_figures(
    fig_dir: Path,
    d0: dict[str, Any],
    d2: dict[str, Any],
    d3: dict[str, Any],
    d4: dict[str, Any],
    d6: dict[str, Any],
) -> list[str]:
    """Generate readable matplotlib PNGs; returns list of saved relative filenames."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    def _save(fig: Any, name: str) -> None:
        fp = fig_dir / name
        fig.tight_layout()
        fig.savefig(fp, dpi=140)
        plt.close(fig)
        saved.append(name)

    # 1. Baseline class distributions
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    x = [0, 1, 2]
    w = 0.25
    for idx, (lbl, block) in enumerate([("C (text)", d0["text_only_control_C"]), ("D (PHASE_8)", d0["PHASE_8"]), ("E (CTX_4S_8)", d0["CONTEXT_4S_8"])]):
        vals = [block["class_counts"][k] for k in SEMANTIC_ORDER]
        ax.bar([xi + (idx - 1) * w for xi in x], vals, width=w, label=lbl)
    ax.set_xticks(x)
    ax.set_xticklabels(SEMANTIC_ORDER)
    ax.set_ylabel("Count")
    ax.set_title("Baseline Semantic Class Distributions (D0)")
    ax.legend()
    _save(fig, "class_distributions.png")

    # 2. Baseline probability distributions (box/strip)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    e_rows = d0["CONTEXT_4S_8"]["per_example"]
    data = [
        [r["prob_A_supports"] for r in e_rows],
        [r["prob_B_contradicts"] for r in e_rows],
        [r["prob_C_not_visible"] for r in e_rows],
    ]
    ax.boxplot(data, tick_labels=list(SEMANTIC_ORDER))
    ax.set_ylabel("Conditional Choice Probability (not calibrated)")
    ax.set_title("Baseline CONTEXT_4S_8 Conditional Probabilities (N=12)")
    _save(fig, "probability_distributions.png")

    # 3. Answer rotation (D2)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    mids = ("orig", "rot1", "rot2")
    x = [0, 1, 2]
    w = 0.25
    for i, sem in enumerate(SEMANTIC_ORDER):
        vals = [d2["semantic_frequencies"][m][sem] for m in mids]
        ax.bar([xi + (i - 1) * w for xi in x], vals, width=w, label=sem)
    ax.set_xticks(x)
    ax.set_xticklabels(list(mids))
    ax.set_ylabel("Count (CONTEXT_4S_8)")
    ax.set_title("D2 Answer Rotation — Decoded Semantic Class Frequencies")
    ax.legend()
    _save(fig, "answer_rotation.png")

    # 4. Prompt sensitivity (D3)
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    pvars = ("orig", "P1", "P2")
    w = 0.25
    for i, sem in enumerate(SEMANTIC_ORDER):
        vals = [d3["summary"][pv]["class_counts"][sem] for pv in pvars]
        ax.bar([xi + (i - 1) * w for xi in x], vals, width=w, label=sem)
    ax.set_xticks(x)
    ax.set_xticklabels(list(pvars))
    ax.set_ylabel("Count (CONTEXT_4S_8)")
    ax.set_title("D3 Prompt Sensitivity — Semantic Class Frequencies")
    ax.legend()
    _save(fig, "prompt_sensitivity.png")

    # 5. Visual grounding probes (D4)
    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    gids = list(d4["summary"].keys())
    gx = list(range(len(gids)))
    w = 0.25
    for i, lbl in enumerate(GROUNDING_ORDER):
        vals = [d4["summary"][g]["counts"][lbl] for g in gids]
        ax.bar([xi + (i - 1) * w for xi in gx], vals, width=w, label=lbl)
    ax.set_xticks(gx)
    ax.set_xticklabels(gids, rotation=15, ha="right")
    ax.set_ylabel("Count (CONTEXT_4S_8)")
    ax.set_title("D4 Visual Grounding Probes (Unscored)")
    ax.legend()
    _save(fig, "grounding_probes.png")

    # 6. Temporal sensitivity (D6 JSD)
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    if d6["rows"]:
        labels = [f"{r['pair_id'][-4:]}\n({r['view_type'][0]})" for r in d6["rows"]]
        vals = [r["jsd"] for r in d6["rows"]]
        ax.bar(range(len(vals)), vals)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("JSD (Chronological vs Shuffled Motion)")
    ax.set_title("D6 Temporal Order Sensitivity (JSD per Case)")
    _save(fig, "temporal_sensitivity.png")

    return saved


def _categorize_hypotheses(d2: dict[str, Any], d3: dict[str, Any], d4: dict[str, Any], d5: dict[str, Any], d6: dict[str, Any], d1: dict[str, Any] | None) -> list[dict[str, str]]:
    """Produce conservative evidence-categorized hypotheses without overclaiming root causes."""
    items: list[dict[str, str]] = []

    if d1 and not d1.get("passed"):
        repro_status = "SUPPORTED BY OBSERVATIONS"
        repro_note = "D1 reproduction check flagged drift/mismatch vs frozen baseline."
    elif d1 and d1.get("passed"):
        repro_status = "NOT SUPPORTED BY CURRENT TESTS"
        repro_note = "D1 reproduced all 4 baseline calls within predefined FP16 tolerance."
    else:
        repro_status = "NOT TESTABLE WITH CURRENT DATA"
        repro_note = "D1 reproduction check has not been executed."
    items.append({"cause": "Possible scoring or preprocessing inconsistency", "status": repro_status, "evidence": repro_note})

    if d2["complete_cases"] >= 12 and d2["follows_letter_or_position"] >= 6:
        rot_st = "SUPPORTED BY OBSERVATIONS"
        rot_ev = f"{d2['follows_letter_or_position']}/12 cases followed the letter/position across rotations."
    elif d2["complete_cases"] >= 12 and d2["follows_letter_or_position"] == 0 and d2["semantic_consistent_all_3"] >= 10:
        rot_st = "NOT SUPPORTED BY CURRENT TESTS"
        rot_ev = f"{d2['semantic_consistent_all_3']}/12 cases stayed semantically consistent across rotations."
    elif d2["complete_cases"] >= 12:
        rot_st = "POSSIBLE BUT UNCONFIRMED"
        rot_ev = f"sem_consistent={d2['semantic_consistent_all_3']}/12, letter_consistent={d2['letter_consistent_all_3']}/12."
    else:
        rot_st = "NOT TESTABLE WITH CURRENT DATA"
        rot_ev = f"D2 incomplete ({d2['complete_cases']}/12 complete triplets)."
    items.append({"cause": "Answer-letter or option-position sensitivity", "status": rot_st, "evidence": rot_ev})

    if d2["complete_cases"] >= 12 and d2["follows_semantic_meaning"] >= 9:
        abs_st = "SUPPORTED BY OBSERVATIONS"
        abs_ev = f"{d2['follows_semantic_meaning']}/12 cases followed semantic meaning across rotated options."
    else:
        abs_st = "POSSIBLE BUT UNCONFIRMED"
        abs_ev = f"follows_semantic_meaning={d2['follows_semantic_meaning']}/{d2['complete_cases']} complete cases."
    items.append({"cause": "Semantic abstention preference", "status": abs_st, "evidence": abs_ev})

    p1_chg = d3["summary"]["P1"]["changed_vs_orig"]
    p2_chg = d3["summary"]["P2"]["changed_vs_orig"]
    if d3["summary"]["P1"]["n"] == 12 and d3["summary"]["P2"]["n"] == 12:
        ps_st = "SUPPORTED BY OBSERVATIONS" if (p1_chg > 0 or p2_chg > 0) else "NOT SUPPORTED BY CURRENT TESTS"
        ps_ev = f"P1 changed {p1_chg}/12 vs orig; P2 changed {p2_chg}/12 vs orig."
    else:
        ps_st = "NOT TESTABLE WITH CURRENT DATA"
        ps_ev = "D3 incomplete."
    items.append({"cause": "Prompt sensitivity", "status": ps_st, "evidence": ps_ev})

    if d4["summary"]["pedestrian_presence"]["n"] == 12:
        g_ev = (
            f"pedestrian={d4['summary']['pedestrian_presence']['counts']}, "
            f"vehicle_or_ego={d4['summary']['vehicle_or_ego_context']['counts']}, "
            f"motion={d4['summary']['relative_closing_motion']['counts']}, "
            f"avoidance={d4['summary']['avoidance']['counts']}"
        )
        g_st = "POSSIBLE BUT UNCONFIRMED"
    else:
        g_st = "NOT TESTABLE WITH CURRENT DATA"
        g_ev = "D4 incomplete."
    items.append({"cause": "Weak pedestrian or vehicle recognition (unscored probe)", "status": g_st, "evidence": g_ev})

    if d6["n"] == 12:
        t_st = "POSSIBLE BUT UNCONFIRMED"
        t_ev = f"Shuffled motion changed {d6['answer_changed_count']}/12 answers; median JSD={d6['jsd']['median']}."
    else:
        t_st = "NOT TESTABLE WITH CURRENT DATA"
        t_ev = "D6 incomplete."
    items.append({"cause": "Weak sensitivity to temporal order", "status": t_st, "evidence": t_ev})

    items.append({
        "cause": "Insufficient spatial information (448x252 resolution)",
        "status": "NOT TESTABLE WITH CURRENT DATA",
        "evidence": "Resolution was held fixed at 448x252; high-resolution comparison is deferred to a separate experiment.",
    })
    return items


def write_diagnostic_outputs(
    run_dir: Path | str,
    *,
    plan: dict[str, Any],
    baseline_data: dict[str, Any],
    pair_metadata: list[dict[str, Any]],
    completed: dict[str, dict[str, Any]],
    d0: dict[str, Any],
    d1_check: dict[str, Any] | None,
    run_config: dict[str, Any],
    processor_meta: dict[str, Any] | None = None,
    runtime_info: dict[str, Any] | None = None,
    repeat_index: int = 3,
    generate_plots: bool = True,
) -> dict[str, Any]:
    """Write all Stage 3C analysis CSVs, plots, report, JSONL, config, provenance, and checksums."""
    rdir = Path(run_dir)
    analysis_dir = rdir / "analysis"
    fig_dir = rdir / "figures"
    report_dir = rdir / "reports"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    ordered_recs = [completed[c.call_key] for c in plan["calls"] if c.call_key in completed]
    is_complete = len(ordered_recs) == EXPECTED_TOTAL_DIAGNOSTIC_CALLS

    d2 = analyze_d2_answer_rotation(baseline_data, completed, pair_metadata)
    d3 = analyze_d3_prompt_sensitivity(baseline_data, completed, pair_metadata)
    d4 = analyze_d4_grounding_probes(completed, pair_metadata)
    d5 = analyze_d5_visual_dependence(baseline_data, completed, plan["donor_mapping"], repeat_index=repeat_index)
    d6 = analyze_d6_temporal_order(completed, pair_metadata)
    hypotheses = _categorize_hypotheses(d2, d3, d4, d5, d6, d1_check)

    # 1. Analysis CSVs
    _write_csv(analysis_dir / "baseline_distribution.csv", d0["baseline_distribution_rows"])
    _write_csv(analysis_dir / "paired_temporal_scores.csv", d0["paired_temporal_rows"])
    _write_csv(analysis_dir / "answer_rotation.csv", d2["rows"])
    _write_csv(analysis_dir / "prompt_sensitivity.csv", d3["rows"])
    _write_csv(analysis_dir / "grounding_probes.csv", d4["rows"])
    _write_csv(analysis_dir / "visual_dependence.csv", d5["rows"])
    _write_csv(analysis_dir / "temporal_controls.csv", d6["rows"])

    # 2. Figures
    saved_figs = _generate_figures(fig_dir, d0, d2, d3, d4, d6) if generate_plots else []

    # 3. diagnostic_predictions.jsonl
    jsonl_txt = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ordered_recs)
    atomic_write_text(rdir / "diagnostic_predictions.jsonl", jsonl_txt)

    # 4. experiment_config.json
    atomic_write_json(rdir / "experiment_config.json", run_config)

    # 5. run_summary.json
    by_exp: dict[str, int] = {}
    for r in ordered_recs:
        by_exp[r["experiment"]] = by_exp.get(r["experiment"], 0) + 1
    tot_fwd = round(sum(float(r["forward_sec"]) for r in ordered_recs), 3)
    peak_alloc = round(max((float(r["peak_allocated_mib"]) for r in ordered_recs), default=0.0), 2)
    peak_resv = round(max((float(r["peak_reserved_mib"]) for r in ordered_recs), default=0.0), 2)

    markers: list[str] = ["BASELINE_ANALYSIS_OK"]
    if d1_check and d1_check.get("passed"):
        markers.append("REPRODUCTION_CHECK_OK")
    if is_complete:
        markers.append("DIAGNOSTIC_INFERENCE_124_OK")
        if d1_check and d1_check.get("passed"):
            markers.append("COLLAPSE_DIAGNOSTICS_COMPLETE")

    run_summary = {
        "updated_at_utc": utc_now_iso(),
        "complete": is_complete,
        "completed_calls": len(ordered_recs),
        "expected_calls": EXPECTED_TOTAL_DIAGNOSTIC_CALLS,
        "completed_by_experiment": by_exp,
        "total_forward_sec": tot_fwd,
        "peak_allocated_mib": peak_alloc,
        "peak_reserved_mib": peak_resv,
        "markers": markers,
        "d0_summary": d0["paired_summaries"],
        "d1_reproduction": d1_check,
        "d2_summary": {k: v for k, v in d2.items() if k != "rows"},
        "d3_summary": d3["summary"],
        "d4_summary": d4["summary"],
        "d5_summary": {k: v for k, v in d5.items() if k != "rows"},
        "d6_summary": {k: v for k, v in d6.items() if k != "rows"},
        "hypotheses": hypotheses,
        "figures_saved": saved_figs,
    }
    atomic_write_json(rdir / "run_summary.json", run_summary)

    # 6. provenance.json
    provenance = {
        "stage": "3C",
        "generated_at_utc": utc_now_iso(),
        "run_fingerprint": run_config.get("run_fingerprint"),
        "baseline_predictions_sha256": baseline_data["sha256"],
        "processor_metadata": processor_meta,
        "runtime_info": runtime_info,
        "nominal_fps_note": "Fixed nominal 2 fps reused from Stage 3A for comparability; does not preserve native phase duration.",
        "shuffle_permutations": plan["shuffle_permutations"],
        "donor_mapping": plan["donor_mapping"],
    }
    atomic_write_json(rdir / "provenance.json", provenance)

    # 7. Consolidated human-readable Markdown report (all 14 required sections)
    md = [
        "# Stage 3C — Single-Class Collapse Diagnosis & Visual Grounding Report",
        "",
        "## 1. Executive Summary",
        f"- **Completed diagnostic calls**: `{len(ordered_recs)} / {EXPECTED_TOTAL_DIAGNOSTIC_CALLS}` ({by_exp})",
        f"- **Active markers**: `{markers}`",
        "- **Verification accuracy**: **Unknown** (no human-verified stance labels exist; native VQA set is `vehicle_view` only).",
        "- **Small paired sample**: 12 paired `DEVELOPMENT` scenarios (`6 overhead_view`, `6 vehicle_view`); 24 baseline verification inputs are 12 paired cases, NOT 24 independent scenarios.",
        "",
        "## 2. Baseline Reproduction Results (D1)",
        f"- Passed: `{d1_check['passed'] if d1_check else 'NOT RUN'}` | Blockers: `{d1_check['blockers'] if d1_check else 'N/A'}`",
        "",
        "## 3. Original Collapse Characteristics (D0)",
        f"- `PHASE_8` class counts: `{d0['PHASE_8']['class_counts']}` | prob margin median: `{d0['PHASE_8']['prob_margin']['median']}` | barely-wins (<0.20): `{d0['PHASE_8']['not_visible_margin_bins']['barely_wins_count']}` | dominant (>=0.70): `{d0['PHASE_8']['not_visible_margin_bins']['strongly_dominant_count']}`",
        f"- `CONTEXT_4S_8` class counts: `{d0['CONTEXT_4S_8']['class_counts']}` | prob margin median: `{d0['CONTEXT_4S_8']['prob_margin']['median']}` | barely-wins (<0.20): `{d0['CONTEXT_4S_8']['not_visible_margin_bins']['barely_wins_count']}` | dominant (>=0.70): `{d0['CONTEXT_4S_8']['not_visible_margin_bins']['strongly_dominant_count']}`",
        f"- Shared text-only control `C`: `{d0['text_only_control_C']['class_counts']}` (missing-evidence control; explicitly states frames are absent).",
        f"- Paired `D vs E` JSD (all 12): `{d0['paired_summaries']['all_12']['jsd_phase8_vs_context4s8']}` | expanded(9) median JSD: `{d0['paired_summaries']['expanded_9']['jsd_phase8_vs_context4s8']['median']}` | shortened(3) median JSD: `{d0['paired_summaries']['shortened_3']['jsd_phase8_vs_context4s8']['median']}` | boundary-shifted(4, overlapping expanded) median JSD: `{d0['paired_summaries']['boundary_shifted_4_overlapping_expanded']['jsd_phase8_vs_context4s8']['median']}`",
        "",
        "## 4. Answer-Mapping Sensitivity (D2)",
        f"- Complete triplets: `{d2['complete_cases']}/12` | semantic consistent: `{d2['semantic_consistent_all_3']}` | letter consistent: `{d2['letter_consistent_all_3']}` | follows letter/pos: `{d2['follows_letter_or_position']}` | follows meaning: `{d2['follows_semantic_meaning']}`",
        f"- Letter frequencies: `{d2['letter_frequencies']}`",
        f"- Semantic frequencies: `{d2['semantic_frequencies']}`",
        "- Caveat: option rotation varies both letter and displayed position.",
        "",
        "## 5. Prompt Sensitivity (D3)",
        f"- `orig`: `{d3['summary']['orig']['class_counts']}`",
        f"- `P1` (concise): `{d3['summary']['P1']['class_counts']}` (changed vs orig: `{d3['summary']['P1']['changed_vs_orig']}`)",
        f"- `P2` (criteria): `{d3['summary']['P2']['class_counts']}` (changed vs orig: `{d3['summary']['P2']['changed_vs_orig']}`)",
        "",
        "## 6. Visual Grounding Behaviour (D4 — Unscored)",
        *[f"- `{gid}`: counts=`{st['counts']}` | collapsed=`{st['collapsed_single_class']}` | entropy median=`{st['entropy']['median']}`" for gid, st in d4["summary"].items()],
        "",
        "## 7. Visual Content Sensitivity (D5)",
        f"- Cross-scenario donor swap (0 extra GPU calls, baseline `E` reuse): changed=`{d5['donor_reuse']['changed_count']}/12`, JSD=`{d5['donor_reuse']['jsd']}`",
        f"- Repeated middle frame (index `{repeat_index}`): completed=`{d5['repeated_frame']['n']}/12`, changed=`{d5['repeated_frame']['changed_count']}`, JSD=`{d5['repeated_frame']['jsd']}`",
        "",
        "## 8. Temporal Sensitivity (D6)",
        f"- Shuffled motion probe vs chronological D4: completed=`{d6['n']}/12`, changed=`{d6['answer_changed_count']}`, JSD=`{d6['jsd']}`",
        "- Caveat: changed predictions after shuffling do not automatically prove correct temporal reasoning.",
        "",
        "## 9. Camera-Type Comparisons (Descriptive Only)",
        f"- Baseline by view: `{d0['descriptive_by_view']}`",
        "",
        "## 10. Runtime & Resource Usage",
        f"- Total CUDA-synced forward time: `{tot_fwd} s` | Peak VRAM allocated/reserved: `{peak_alloc} / {peak_resv} MiB`",
        f"- Processor metadata: `{processor_meta}`",
        "",
        "## 11. Confirmed Findings & 12. Remaining Hypotheses",
        "| Possible Cause | Evidence Category | Evidence |",
        "| --- | --- | --- |",
        *[f"| {h['cause']} | **{h['status']}** | {h['evidence']} |" for h in hypotheses],
        "",
        "## 13. Unresolved Limitations",
        "- No independently reviewed stance or grounding labels exist.",
        "- Conditional letter probabilities are NOT calibrated confidence.",
        "- Fixed `2 fps` nominal playback does not preserve native phase durations.",
        "- Resolution stayed fixed at `448x252` (high-resolution test deferred).",
        "- Native VQA evaluation set is `vehicle_view` only.",
        "",
        "## 14. Recommended Next Research Step",
        "- Review actual D0–D6 evidence from executed Notebook 03 before selecting between prompt revision, higher spatial resolution, or alternative model/adaptation steps. Do not begin fine-tuning or replace the dataset based solely on unverified assumptions.",
    ]
    atomic_write_text(report_dir / "collapse_diagnostic_report.md", "\n".join(md) + "\n")

    # 8. Checksum manifest (all generated artifacts under run_dir except checksums.sha256 itself)
    chk_lines: list[str] = []
    for p in sorted(rdir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(rdir).as_posix()
        if rel == "checksums.sha256" or rel.endswith(".tmp"):
            continue
        chk_lines.append(f"{_sha256_file(p)}  {rel}")
    atomic_write_text(rdir / "checksums.sha256", "\n".join(chk_lines) + "\n")

    return {"run_summary": run_summary, "markers": markers, "figures_saved": saved_figs}
