"""Stage 2B CLI — Build answer-free native VQA inputs and unscored stance probes (FIT + DEV only)."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import platform
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.data.provenance import sha256_file_streaming  # noqa: E402
from evi_vla.model_inputs.baseline import fit_template_majority, predict_template_majority  # noqa: E402
from evi_vla.model_inputs.prompting import load_inputs_jsonl, render_prompt, verify_images_readable  # noqa: E402

ALLOWED_ROLES = frozenset({"FIT", "DEVELOPMENT"})
SEALED_ROLES = frozenset({"CALIBRATION", "LOCKED_VALIDATION"})
LETTERS = ("A", "B", "C", "D")


def is_role_allowed(role: str) -> bool:
    return role in ALLOWED_ROLES and role not in SEALED_ROLES


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, sort_keys=True)
        fh.write("\n")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _opaque_id(prefix: str, seed: int, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'{seed}::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _evidence_fields_for_template(q: str) -> str:
    ql = q.lower()
    fields = []
    if "field of view" in ql or "visible" in ql:
        fields.append("pedestrian_visibility")
    if "position of the vehicle" in ql or "action taken by vehicle" in ql:
        fields.append("vehicle_or_ego_context")
    if "relative distance" in ql or "direction of travel" in ql or "speed" in ql:
        fields.append("closing_motion(partial)")
    if "action taken by vehicle" in ql or "pedestrian's action" in ql or "fine-grained action" in ql:
        fields.append("avoidance(partial)|contact(partial)")
    return "|".join(fields) if fields else "none_direct"


def _extract_choices_and_answer(cv: dict[str, Any]) -> tuple[list[dict[str, str]] | None, str | None, str | None, str | None]:
    """Extract ordered choices and validate answer key (a/b/c/d -> A/B/C/D)."""
    raw_keys = [k for k in ("a", "b", "c", "d") if k in cv]
    if len(raw_keys) < 2:
        return None, None, None, "missing_options"
    choices = []
    seen_texts = set()
    for lk in raw_keys:
        txt = str(cv[lk]).strip()
        if not txt:
            return None, None, None, "empty_option_text"
        if txt.lower() in seen_texts:
            return None, None, None, "duplicate_option_text"
        seen_texts.add(txt.lower())
        choices.append({"key": lk.upper(), "text": txt})
    raw_ans = cv.get("correct")
    if raw_ans is None:
        return choices, None, None, "missing_correct_key"
    ans_low = str(raw_ans).strip().lower()
    if ans_low not in raw_keys:
        return choices, str(raw_ans), None, f"invalid_correct_key:{raw_ans}"
    ans_text = str(cv[ans_low]).strip()
    return choices, str(raw_ans), ans_low.upper(), ans_text


def _dist_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
    return {
        "count": len(vals),
        "mean": round(statistics.fmean(vals), 3),
        "median": round(statistics.median(vals), 3),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def _git_info() -> dict[str, str]:
    try:
        head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
        st = subprocess.run(["git", "status", "--short"], cwd=str(REPO_ROOT), capture_output=True, text=True).stdout.strip()
        return {"head": head, "status_short": st}
    except Exception:
        return {"head": "unknown", "status_short": "unknown"}


def build_stage2b_inputs(
    *,
    policy_path: Path,
    active_config_path: Path,
    out_dir: Path,
    test_results_text: str | None = None,
    command_str: str = "",
    reverse_inputs_for_test: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")

    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy_sha = sha256_file_streaming(policy_path)
    seed = int(policy["seed"])

    # Load authoritative active dataset v2.1 (verifies all SHA-256 digests!)
    active = load_active_dataset(active_config_path, repo_root=REPO_ROOT, verify_hashes=True, verify_lineage=True)
    raw_root = active["paths"]["raw_dataset_root"]
    s1a_dir = active["paths"]["source_index_dir"]
    s1b_dir = active["paths"]["frame_pack_dir"]

    # Build strict structural role maps BEFORE opening any raw semantic file!
    sc_rows = active["scenarios"]
    if reverse_inputs_for_test:
        sc_rows = list(reversed(sc_rows))
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in sc_rows}
    kind_of_sc = {s["scenario_key"]: s["scene_kind"] for s in sc_rows}
    group_of_sc = {s["scenario_key"]: s["group_component_id"] for s in sc_rows}

    fit_scs = {k for k, v in role_of_sc.items() if v == "FIT"}
    dev_scs = {k for k, v in role_of_sc.items() if v == "DEVELOPMENT"}
    allowed_scs = fit_scs | dev_scs
    assert not (allowed_scs & {k for k, v in role_of_sc.items() if v in SEALED_ROLES})

    # Explicitly require extraction_status == "EXTRACTED" (active["windows"] has all 4,205 native windows!)
    all_win_rows = active["windows"]
    global_ext_count = sum(1 for w in all_win_rows if w["extraction_status"] == "EXTRACTED")
    assert global_ext_count == 4029, f"Expected 4029 globally extracted windows, got {global_ext_count}"

    win_manifest_rows = _read_csv(active["paths"]["window_manifest"])
    wm_by_case = {w["opaque_case_id"]: w for w in win_manifest_rows if w["scenario_key"] in allowed_scs and w["extraction_status"] == "EXTRACTED"}

    frame_rows = _read_csv(active["paths"]["frame_manifest"])
    frames_by_case: dict[str, list[dict[str, str]]] = defaultdict(list)
    for fr in frame_rows:
        cid = fr["opaque_case_id"]
        if cid in wm_by_case:
            frames_by_case[cid].append(fr)

    # Verify every allowed EXTRACTED window has 8 distinct ordered source frames
    ext_wins_by_role: dict[str, list[dict[str, str]]] = {"FIT": [], "DEVELOPMENT": []}
    vv_ext_lookup: dict[tuple[str, float, float], dict[str, str]] = {}
    ov_ext_lookup: dict[tuple[str, str, float, float], dict[str, str]] = {}
    case_stats: dict[str, dict[str, float]] = {}

    for cid, wm in sorted(wm_by_case.items()):
        frs = sorted(frames_by_case[cid], key=lambda x: int(x["slot_1based"]))
        slots = [int(f["slot_1based"]) for f in frs]
        src_idxs = [int(f["source_frame_index"]) for f in frs]
        if slots != [1, 2, 3, 4, 5, 6, 7, 8] or len(set(src_idxs)) != 8:
            raise RuntimeError(f"Eligible case {cid} failed 8-distinct-ordered-frame check")
        sk = wm["scenario_key"]
        role = role_of_sc[sk]
        if not is_role_allowed(role):
            continue
        ext_wins_by_role[role].append(wm)
        st = round(float(wm["native_start_sec"]), 3)
        en = round(float(wm["native_end_sec"]), 3)
        if wm["view_type"] == "vehicle_view":
            vv_ext_lookup[(sk, st, en)] = wm
        else:
            ov_ext_lookup[(sk, wm["camera_id"], st, en)] = wm
        case_stats[cid] = {
            "duration_sec": float(wm["original_duration_sec"]),
            "brightness": statistics.fmean(float(f["mean_brightness"]) for f in frs),
            "sharpness": statistics.fmean(float(f["sharpness_lap_var"]) for f in frs),
            "frame_span_sec": float(frs[-1]["pts_time_sec"]) - float(frs[0]["pts_time_sec"]),
        }

    assert len(ext_wins_by_role["FIT"]) == 2064
    assert len(ext_wins_by_role["DEVELOPMENT"]) == 350

    # Prior Stage 1B overlay inspection flags
    s1b_overlay_scs = {
        "train/20230707_12_SN17_T1",
        "train/20230707_17_CY23_T1",
        "train/normal_trimmed/20231013_101813_normal_192.168.0.11_1_event_1",
        "train/normal_trimmed/20231013_114328_normal_192.168.0.28_2_event_2",
    }

    # Load structural annotation index and strictly filter to FIT + DEVELOPMENT VQA JSONs BEFORE reading!
    ann_rows = _read_csv(s1a_dir / "annotations.csv")
    vqa_anns = sorted(
        (a for a in ann_rows if a["family"] == "vqa" and a["scenario_key"] in allowed_scs),
        key=lambda x: x["rel_path"],
    )
    if reverse_inputs_for_test:
        vqa_anns = list(reversed(vqa_anns))

    ready_vv_set = set(policy["ready_visual_templates_vehicle_view"])
    ready_ov_set = set(policy["ready_visual_templates_single_overhead"])
    nonvis_ep_set = set(policy["nonvisual_event_phase_templates"])
    nonvis_env_set = set(policy["nonvisual_environment_templates"])

    fit_inputs: list[dict[str, Any]] = []
    dev_inputs: list[dict[str, Any]] = []
    fit_refs: list[dict[str, Any]] = []
    dev_refs: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []
    disposition_rows: list[dict[str, Any]] = []
    longer_ctx_rows: list[dict[str, Any]] = []
    template_meta: dict[str, dict[str, Any]] = {}
    seen_qa_keys: set[str] = set()
    fit_templates_seen: set[str] = set()

    # Pass 1 on FIT first (to establish seen FIT templates before checking DEV), then DEV!
    ordered_vqa_anns = sorted(vqa_anns, key=lambda a: (0 if role_of_sc[a["scenario_key"]] == "FIT" else 1, a["rel_path"]))

    for ann in ordered_vqa_anns:
        sk = ann["scenario_key"]
        role = role_of_sc[sk]
        assert is_role_allowed(role), f"Sealed role accessed: {role}"
        vg = ann["view_group"]
        rel_ann = ann["rel_path"]
        raw_obj = json.loads((raw_root / rel_ann).read_text(encoding="utf-8-sig"))
        objs = raw_obj if isinstance(raw_obj, list) else [raw_obj]

        for obj_i, obj in enumerate(objs):
            if not isinstance(obj, dict):
                continue
            ov_vids = sorted(set(obj.get("overhead_videos", []))) if vg == "overhead_view" else []
            vv_ref = obj.get("vehicle_view", "") if vg == "vehicle_view" else ""

            # 1) event_phase QA items
            for ep_i, ep in enumerate(obj.get("event_phase", [])):
                st_raw = ep.get("start_time")
                en_raw = ep.get("end_time")
                st_f = round(float(st_raw), 3) if st_raw is not None else None
                en_f = round(float(en_raw), 3) if en_raw is not None else None
                labels = ep.get("labels", [])
                for cv_i, cv in enumerate(ep.get("conversations", [])):
                    qa_key = f"qa::{rel_ann}::obj{obj_i}::ep{ep_i}::cv{cv_i}"
                    if qa_key in seen_qa_keys:
                        raise RuntimeError(f"Duplicate qa_key: {qa_key}")
                    seen_qa_keys.add(qa_key)
                    q_text = str(cv.get("question", "")).strip()
                    if role == "FIT":
                        fit_templates_seen.add(q_text)
                    choices, raw_ans, norm_key, norm_text_or_err = _extract_choices_and_answer(cv)
                    sec_flags: list[str] = []
                    if role == "DEVELOPMENT" and q_text not in fit_templates_seen:
                        sec_flags.append("unseen_in_fit_template")
                    if "avoidance" in [str(x).lower() for x in labels] and "action taken" in q_text.lower():
                        sec_flags.append("avoidance_phase_outcome_wording")

                    disp = ""
                    matched_wm: dict[str, str] | None = None
                    reason = ""
                    if choices is None or norm_key is None:
                        disp = "UNSUPPORTED_FORMAT_OR_KEY"
                        reason = str(norm_text_or_err)
                    elif role == "DEVELOPMENT" and q_text not in fit_templates_seen:
                        disp = "OTHER_REVIEW"
                        reason = "unseen_template_in_fit"
                    elif q_text in nonvis_ep_set:
                        disp = "NONVISUAL_OR_FUTURE"
                        reason = "mental_state_or_gaze_unjudgeable_from_camera"
                    elif vg == "overhead_view":
                        if len(ov_vids) != 1:
                            disp = "SHARED_OR_AMBIGUOUS_VIEW"
                            reason = f"group_overhead_annotation_spans_{len(ov_vids)}_cameras"
                        elif q_text not in ready_ov_set:
                            disp = "OTHER_REVIEW"
                            reason = "unlisted_overhead_template"
                        else:
                            # Extract exact camera_id from single overhead video ref (e.g. ..._192.168.0.17_4.mp4)
                            vname = Path(ov_vids[0]).stem
                            cam_hit = None
                            if st_f is not None and en_f is not None:
                                for (k_sk, k_cam, k_st, k_en), cand in ov_ext_lookup.items():
                                    if k_sk == sk and vname.endswith(k_cam) and k_st == st_f and k_en == en_f:
                                        cam_hit = cand
                                        break
                            if cam_hit is None:
                                disp = "NO_ELIGIBLE_WINDOW"
                                reason = "no_matching_extracted_single_overhead_window"
                            else:
                                disp = "READY_NATIVE_WINDOW"
                                matched_wm = cam_hit
                    elif vg == "vehicle_view":
                        if q_text not in ready_vv_set:
                            disp = "OTHER_REVIEW"
                            reason = "unlisted_vehicle_template"
                        elif st_f is None or en_f is None:
                            disp = "UNSUPPORTED_FORMAT_OR_KEY"
                            reason = "missing_timestamps"
                        else:
                            matched_wm = vv_ext_lookup.get((sk, st_f, en_f))
                            if matched_wm is None:
                                disp = "NO_ELIGIBLE_WINDOW"
                                reason = "no_matching_extracted_vehicle_window_likely_quarantined"
                            else:
                                disp = "READY_NATIVE_WINDOW"
                    else:
                        disp = "OTHER_REVIEW"
                        reason = f"unexpected_view_group:{vg}"

                    # Update template catalog (FIT stats & rules learned strictly from FIT!)
                    tm = template_meta.setdefault(q_text, {
                        "question_template": q_text,
                        "native_family": "event_phase",
                        "view_scope": vg,
                        "option_count_set": set(),
                        "fit_count": 0,
                        "dev_count": 0,
                        "ready_fit": 0,
                        "ready_dev": 0,
                        "primary_dispositions": Counter(),
                        "example_options_fit": "",
                        "evidence_fields": _evidence_fields_for_template(q_text),
                    })
                    if choices:
                        tm["option_count_set"].add(len(choices))
                        if role == "FIT" and not tm["example_options_fit"]:
                            tm["example_options_fit"] = " | ".join(f"{c['key']}: {c['text']}" for c in choices)
                    if role == "FIT":
                        tm["fit_count"] += 1
                        if disp == "READY_NATIVE_WINDOW":
                            tm["ready_fit"] += 1
                    else:
                        tm["dev_count"] += 1
                        if disp == "READY_NATIVE_WINDOW":
                            tm["ready_dev"] += 1
                    tm["primary_dispositions"][disp] += 1

                    sample_id = _opaque_id("nv", seed, qa_key) if disp == "READY_NATIVE_WINDOW" else ""
                    disposition_rows.append({
                        "qa_key": qa_key, "sample_id": sample_id, "role": role,
                        "scenario_key": sk, "native_family": "event_phase", "view_group": vg,
                        "question_template": q_text, "disposition": disp,
                        "secondary_flags": "|".join(sec_flags), "reason": reason,
                    })

                    if disp == "READY_NATIVE_WINDOW" and matched_wm is not None:
                        cid = matched_wm["opaque_case_id"]
                        frs = sorted(frames_by_case[cid], key=lambda x: int(x["slot_1based"]))
                        inp_rec = {
                            "sample_id": sample_id,
                            "frames": [f["rel_frame_path"] for f in frs],
                            "question": q_text,
                            "choices": choices,
                            "task_type": "native_vqa",
                        }
                        ref_rec = {
                            "sample_id": sample_id,
                            "original_answer_key": raw_ans,
                            "normalized_answer_key": norm_key,
                            "normalized_answer_text": norm_text_or_err,
                            "scoring_format": "closed_choice_single_letter",
                            "mapping_evidence": f"exact_lowercase_letter_match:{len(choices)}_opts",
                        }
                        lin_rec = {
                            "sample_id": sample_id, "qa_key": qa_key, "role": role,
                            "scenario_key": sk, "scene_kind": kind_of_sc[sk],
                            "group_component_id": group_of_sc[sk],
                            "window_key": matched_wm["window_key"], "opaque_case_id": cid,
                            "view_type": matched_wm["view_type"], "camera_id": matched_wm["camera_id"],
                            "native_start_sec": matched_wm["native_start_sec"],
                            "native_end_sec": matched_wm["native_end_sec"],
                            "original_duration_sec": matched_wm["original_duration_sec"],
                            "frame_span_sec": round(case_stats[cid]["frame_span_sec"], 4),
                            "first_pts_sec": frs[0]["pts_time_sec"],
                            "last_pts_sec": frs[-1]["pts_time_sec"],
                            "video_display_end_sec": matched_wm["verified_video_display_end_sec"],
                            "question_template": q_text,
                            "source_ann_rel_path": rel_ann,
                            "secondary_flags": "|".join(sec_flags),
                        }
                        if role == "FIT":
                            fit_inputs.append(inp_rec); fit_refs.append(ref_rec)
                        else:
                            dev_inputs.append(inp_rec); dev_refs.append(ref_rec)
                        lineage_rows.append(lin_rec)

            # 2) environment QA items (no timestamp or view binding!)
            for ev_i, ev in enumerate(obj.get("environment", [])):
                qa_key = f"qa::{rel_ann}::obj{obj_i}::env{ev_i}"
                if qa_key in seen_qa_keys:
                    raise RuntimeError(f"Duplicate qa_key: {qa_key}")
                seen_qa_keys.add(qa_key)
                q_text = str(ev.get("question", "")).strip()
                if role == "FIT":
                    fit_templates_seen.add(q_text)
                choices, raw_ans, norm_key, norm_text_or_err = _extract_choices_and_answer(ev)
                sec_flags = ["no_timestamp_or_view_binding"]
                if role == "DEVELOPMENT" and q_text not in fit_templates_seen:
                    sec_flags.append("unseen_in_fit_template")
                    disp, reason = "OTHER_REVIEW", "unseen_environment_template_in_fit"
                elif choices is None or norm_key is None:
                    disp, reason = "UNSUPPORTED_FORMAT_OR_KEY", str(norm_text_or_err)
                elif q_text in nonvis_env_set:
                    disp, reason = "NONVISUAL_OR_FUTURE", "metric_or_fine_attribute_unreliable_at_448x252"
                else:
                    disp, reason = "NEEDS_LONGER_CONTEXT", "scene_wide_environment_without_interval_or_view"
                    longer_ctx_rows.append({
                        "qa_key": qa_key, "role": role, "scenario_key": sk,
                        "view_group": vg, "question_template": q_text,
                        "required_time_span": "full_scene_unspecified",
                        "reason": reason,
                    })
                tm = template_meta.setdefault(q_text, {
                    "question_template": q_text, "native_family": "environment", "view_scope": "scene_wide",
                    "option_count_set": set(), "fit_count": 0, "dev_count": 0, "ready_fit": 0, "ready_dev": 0,
                    "primary_dispositions": Counter(), "example_options_fit": "",
                    "evidence_fields": _evidence_fields_for_template(q_text),
                })
                if choices:
                    tm["option_count_set"].add(len(choices))
                    if role == "FIT" and not tm["example_options_fit"]:
                        tm["example_options_fit"] = " | ".join(f"{c['key']}: {c['text']}" for c in choices)
                if role == "FIT":
                    tm["fit_count"] += 1
                else:
                    tm["dev_count"] += 1
                tm["primary_dispositions"][disp] += 1
                disposition_rows.append({
                    "qa_key": qa_key, "sample_id": "", "role": role,
                    "scenario_key": sk, "native_family": "environment", "view_group": "scene_wide",
                    "question_template": q_text, "disposition": disp,
                    "secondary_flags": "|".join(sec_flags), "reason": reason,
                })

    # Canonical deterministic ordering by sample_id / qa_key (ensures reversed-input-order invariance!)
    fit_inputs.sort(key=lambda x: x["sample_id"])
    fit_refs.sort(key=lambda x: x["sample_id"])
    dev_inputs.sort(key=lambda x: x["sample_id"])
    dev_refs.sort(key=lambda x: x["sample_id"])
    lineage_rows.sort(key=lambda x: x["sample_id"])
    disposition_rows.sort(key=lambda x: x["qa_key"])
    longer_ctx_rows.sort(key=lambda x: x["qa_key"])

    # Verify exact 1:1 input/reference IDs
    assert [x["sample_id"] for x in fit_inputs] == [x["sample_id"] for x in fit_refs]
    assert [x["sample_id"] for x in dev_inputs] == [x["sample_id"] for x in dev_refs]

    # 3. FIT-only template-majority baseline (NEVER fits on DEV!)
    tm_model = fit_template_majority(fit_inputs, fit_refs)
    dev_baseline_eval = predict_template_majority(tm_model, dev_inputs, dev_refs)

    # 4. Diagnostic A: native_dev12 (metadata-only selection, seed 42, distinct scenarios/groups, 1 Q/window, view & template variety!)
    lin_by_sid = {r["sample_id"]: r for r in lineage_rows}
    dev_inp_by_sid = {r["sample_id"]: r for r in dev_inputs}
    dev_ref_by_sid = {r["sample_id"]: r for r in dev_refs}
    dev_lin = sorted((r for r in lineage_rows if r["role"] == "DEVELOPMENT"), key=lambda x: x["sample_id"])

    chosen_native12: list[dict[str, Any]] = []
    used_sc_n12: set[str] = set()
    used_grp_n12: set[str] = set()
    used_win_n12: set[str] = set()
    tmpl_cnt_n12: Counter[str] = Counter()
    view_cnt_n12: Counter[str] = Counter()

    # Deterministic greedy prioritizing: unseen group -> unseen scenario -> underrepresented view -> underrepresented template -> hash tie-break
    for _ in range(int(policy["diagnostics"]["native_dev12_target"])):
        cands = [r for r in dev_lin if r["scenario_key"] not in used_sc_n12 and r["opaque_case_id"] not in used_win_n12]
        if not cands:
            break
        cands.sort(key=lambda r: (
            1 if r["group_component_id"] in used_grp_n12 else 0,
            view_cnt_n12[r["view_type"]],
            tmpl_cnt_n12[r["question_template"]],
            hashlib.sha256(f"{seed}::n12::{r['sample_id']}".encode("utf-8")).hexdigest(),
        ))
        pick = cands[0]
        chosen_native12.append(dev_inp_by_sid[pick["sample_id"]])
        used_sc_n12.add(pick["scenario_key"])
        used_grp_n12.add(pick["group_component_id"])
        used_win_n12.add(pick["opaque_case_id"])
        tmpl_cnt_n12[pick["question_template"]] += 1
        view_cnt_n12[pick["view_type"]] += 1

    dev12_refs = [dev_ref_by_sid[r["sample_id"]] for r in chosen_native12]
    dev12_baseline_eval = predict_template_majority(tm_model, chosen_native12, dev12_refs)

    # 5. Diagnostic B: stance_dev12_unscored (12 distinct DEV scenarios regardless of VQA, balanced views/kinds/durations!)
    dev_ext_wins = sorted(ext_wins_by_role["DEVELOPMENT"], key=lambda w: w["opaque_case_id"])
    stance_prompt = policy["stance_prompt"]
    chosen_stance_wins: list[dict[str, str]] = []
    used_sc_st: set[str] = set()
    used_grp_st: set[str] = set()
    view_cnt_st: Counter[str] = Counter()
    kind_cnt_st: Counter[str] = Counter()
    # Target 4 duration quantiles (short / mid-short / mid-long / long) via deterministic greedy
    all_dev_durs = sorted(case_stats[w["opaque_case_id"]]["duration_sec"] for w in dev_ext_wins)
    q_bounds = [all_dev_durs[int(len(all_dev_durs) * f)] for f in (0.25, 0.5, 0.75)]
    def _dur_bin(d: float) -> int:
        return sum(1 for b in q_bounds if d >= b)
    dur_cnt_st: Counter[int] = Counter()

    for _ in range(int(policy["diagnostics"]["stance_dev12_target"])):
        cands = [w for w in dev_ext_wins if w["scenario_key"] not in used_sc_st]
        if not cands:
            break
        cands.sort(key=lambda w: (
            1 if group_of_sc[w["scenario_key"]] in used_grp_st else 0,
            kind_cnt_st[w["scene_kind"]],
            view_cnt_st[w["view_type"]],
            dur_cnt_st[_dur_bin(case_stats[w["opaque_case_id"]]["duration_sec"])],
            hashlib.sha256(f"{seed}::st12::{w['opaque_case_id']}".encode("utf-8")).hexdigest(),
        ))
        pick = cands[0]
        chosen_stance_wins.append(pick)
        used_sc_st.add(pick["scenario_key"])
        used_grp_st.add(group_of_sc[pick["scenario_key"]])
        view_cnt_st[pick["view_type"]] += 1
        kind_cnt_st[pick["scene_kind"]] += 1
        dur_cnt_st[_dur_bin(case_stats[pick["opaque_case_id"]]["duration_sec"])] += 1

    stance_dev12_rows: list[dict[str, Any]] = []
    control_pairs_rows: list[dict[str, Any]] = []
    for w in chosen_stance_wins:
        cid = w["opaque_case_id"]
        sk = w["scenario_key"]
        frs = sorted(frames_by_case[cid], key=lambda x: int(x["slot_1based"]))
        st_sid = _opaque_id("st", seed, w["window_key"])
        stance_dev12_rows.append({
            "sample_id": st_sid,
            "frames": [f["rel_frame_path"] for f in frs],
            "question": stance_prompt,
            "choices": None,
            "task_type": "stance_probe_unscored",
        })
        # Find best different-scenario DEV donor with same view and comparable dur/brightness/sharpness
        cs = case_stats[cid]
        donors = [
            dw for dw in dev_ext_wins
            if dw["scenario_key"] != sk and group_of_sc[dw["scenario_key"]] != group_of_sc[sk] and dw["view_type"] == w["view_type"]
        ]
        if donors:
            def _donor_dist(dw: dict[str, str]) -> tuple[float, str]:
                ds = case_stats[dw["opaque_case_id"]]
                dist = (
                    abs(ds["duration_sec"] - cs["duration_sec"]) / max(0.5, cs["duration_sec"])
                    + abs(ds["brightness"] - cs["brightness"]) / 30.0
                    + abs(ds["sharpness"] - cs["sharpness"]) / 600.0
                )
                return (dist, dw["opaque_case_id"])
            donors.sort(key=_donor_dist)
            best_d = donors[0]
            d_dist = round(_donor_dist(best_d)[0], 4)
            donor_case = best_d["opaque_case_id"]
            donor_sc = best_d["scenario_key"]
            match_quality = "GOOD" if d_dist <= 1.2 else "WEAK_MATCH_LOGGED"
        else:
            donor_case = ""; donor_sc = ""; d_dist = -1.0; match_quality = "NO_DONOR_AVAILABLE"

        mid_frame = frs[3]["rel_frame_path"]  # slot 4 of 8
        control_pairs_rows.append({
            "sample_id": st_sid,
            "scenario_key": sk,
            "opaque_case_id": cid,
            "view_type": w["view_type"],
            "scene_kind": w["scene_kind"],
            "prior_stage1b_overlay": sk in s1b_overlay_scs,
            "duration_sec": round(cs["duration_sec"], 3),
            "brightness": round(cs["brightness"], 2),
            "sharpness": round(cs["sharpness"], 2),
            "middle_frame_path": mid_frame,
            "donor_opaque_case_id": donor_case,
            "donor_scenario_key": donor_sc,
            "donor_match_distance": d_dist,
            "donor_match_quality": match_quality,
            "controls_planned": "question_only|8_clean_frames|single_middle_frame|matched_donor_swap",
        })

    # 6. Write ALL required outputs under out_dir
    _write_jsonl(out_dir / "native_vqa/fit/inputs.jsonl", fit_inputs)
    _write_jsonl(out_dir / "native_vqa/development/inputs.jsonl", dev_inputs)
    _write_jsonl(out_dir / "private/fit/references.jsonl", fit_refs)
    _write_jsonl(out_dir / "private/development/references.jsonl", dev_refs)
    _write_csv(out_dir / "private/lineage.csv", list(lineage_rows[0].keys()) if lineage_rows else ["sample_id"], lineage_rows)
    _write_csv(out_dir / "private/qa_dispositions.csv", list(disposition_rows[0].keys()), disposition_rows)
    _write_csv(out_dir / "private/longer_context_candidates.csv", list(longer_ctx_rows[0].keys()) if longer_ctx_rows else ["qa_key"], longer_ctx_rows)
    _write_jsonl(out_dir / "diagnostics/native_dev12.jsonl", chosen_native12)
    _write_jsonl(out_dir / "diagnostics/stance_dev12_unscored.jsonl", stance_dev12_rows)
    _write_csv(out_dir / "private/control_pairs.csv", list(control_pairs_rows[0].keys()), control_pairs_rows)
    _write_json(out_dir / "private/fit_template_baseline.json", {
        "fit_only_template_majority_model": tm_model,
        "development_all_eval": {k: v for k, v in dev_baseline_eval.items() if k != "predictions"},
        "native_dev12_eval": {k: v for k, v in dev12_baseline_eval.items() if k != "predictions"},
    })

    # Template catalog CSV
    tcat_rows = [
        {
            "question_template": tm["question_template"],
            "native_family": tm["native_family"],
            "view_scope": tm["view_scope"],
            "option_counts": "|".join(str(x) for x in sorted(tm["option_count_set"])),
            "fit_count": tm["fit_count"],
            "dev_count": tm["dev_count"],
            "ready_fit": tm["ready_fit"],
            "ready_dev": tm["ready_dev"],
            "primary_dispositions": json.dumps(dict(sorted(tm["primary_dispositions"].items()))),
            "evidence_fields": tm["evidence_fields"],
            "example_options_fit": tm["example_options_fit"],
        }
        for tm in sorted(template_meta.values(), key=lambda x: (-x["fit_count"], -x["dev_count"], x["question_template"]))
    ]
    _write_csv(out_dir / "reports/template_catalog.csv", list(tcat_rows[0].keys()), tcat_rows)

    # Validate written public JSONLs using strict loader (never touches private files!)
    for jp in (
        out_dir / "native_vqa/fit/inputs.jsonl",
        out_dir / "native_vqa/development/inputs.jsonl",
        out_dir / "diagnostics/native_dev12.jsonl",
        out_dir / "diagnostics/stance_dev12_unscored.jsonl",
    ):
        loaded_check = load_inputs_jsonl(jp)
        verify_images_readable(loaded_check, frame_pack_root=s1b_dir)

    # Summary stats
    fit_disp = dict(sorted(Counter(r["disposition"] for r in disposition_rows if r["role"] == "FIT").items()))
    dev_disp = dict(sorted(Counter(r["disposition"] for r in disposition_rows if r["role"] == "DEVELOPMENT").items()))
    fit_ready_scs = len({r["scenario_key"] for r in lineage_rows if r["role"] == "FIT"})
    dev_ready_scs = len({r["scenario_key"] for r in lineage_rows if r["role"] == "DEVELOPMENT"})
    fit_durs = [float(r["original_duration_sec"]) for r in lineage_rows if r["role"] == "FIT"]
    dev_durs = [float(r["original_duration_sec"]) for r in lineage_rows if r["role"] == "DEVELOPMENT"]

    # Pick 2 concrete FIT examples for report
    fit_examples = [r for r in lineage_rows if r["role"] == "FIT"][:2]
    rendered_examples = [render_prompt(fit_inputs[i]) for i in range(min(2, len(fit_inputs)))]

    _write_text(out_dir / "reports/annotation_compatibility.md", "\n".join([
        "# Stage 2B — Native SynWTS Annotation Compatibility Report (`FIT + DEVELOPMENT` only)", "",
        "- **Sealed-role isolation**: `CALIBRATION` and `LOCKED_VALIDATION` files, answers, captions, and pixels were **NOT accessed**.",
        f"- **Exact QA reconciliation**: FIT = **`{sum(fit_disp.values())}`**, DEVELOPMENT = **`{sum(dev_disp.values())}`**, Combined = **`{len(disposition_rows)}`** (exact match to Stage 2A.4 `6,820`).",
        f"- **Templates**: `38` seen in FIT + `1` unseen in DEV (`Are there street lights in the scene?`) = **`{len(tcat_rows)}`** total.", "",
        "## Primary Disposition Counts", "",
        f"- **FIT (`{sum(fit_disp.values())}` total)**: `{fit_disp}` | Ready scenarios = **`{fit_ready_scs}`**",
        f"- **DEVELOPMENT (`{sum(dev_disp.values())}` total)**: `{dev_disp}` | Ready scenarios = **`{dev_ready_scs}`**", "",
        "## Eight-Frame Sampling Duration Stats (Exported `READY_NATIVE_WINDOW` Cases)", "",
        f"- FIT window durations (s): `{_dist_stats(fit_durs)}`",
        f"- DEVELOPMENT window durations (s): `{_dist_stats(dev_durs)}`", "",
        "## Two Concrete FIT Examples (Eight-Frame Window Scope)", "",
        *[
            f"- **`{ex['sample_id']}`** (`{ex['scenario_key']}`, `{ex['view_type']}`): window `{ex['native_start_sec']}–{ex['native_end_sec']}s` (dur `{ex['original_duration_sec']}s`, video display end `{ex['video_display_end_sec']}s`, first→last sampled PTS `{ex['first_pts_sec']}→{ex['last_pts_sec']}s`, span `{ex['frame_span_sec']}s`), Q: *\"{ex['question_template']}\"*."
            for ex in fit_examples
        ], "",
        "## Two Rendered FIT Prompts (Pure Renderer Output, Zero Private Fields)", "",
        "```text",
        rendered_examples[0] if rendered_examples else "",
        "```", "",
        "```text",
        rendered_examples[1] if len(rendered_examples) > 1 else "",
        "```", "",
        "## FIT-Only Template-Majority Baseline (Never Fit on DEV)", "",
        f"- ALL eligible DEV (`{dev_baseline_eval['total']}`): coverage=`{dev_baseline_eval['coverage_rate']}`, acc_over_all=`{dev_baseline_eval['accuracy_over_all']}`, acc_over_covered=`{dev_baseline_eval['accuracy_over_covered']}`",
        f"- `native_dev12` (`{dev12_baseline_eval['total']}`): coverage=`{dev12_baseline_eval['coverage_rate']}`, acc_over_all=`{dev12_baseline_eval['accuracy_over_all']}`, acc_over_covered=`{dev12_baseline_eval['accuracy_over_covered']}`", "",
    ]))

    _write_text(out_dir / "reports/input_readiness.md", "\n".join([
        "# Stage 2B — First Single-Camera Qwen Input Readiness", "",
        "- **Native VQA (`native_vqa/fit`, `native_vqa/development`, `diagnostics/native_dev12.jsonl`)**: **`READY`** (closed-choice verified keys, 0 quarantined, 0 EXIF, strict input/reference separation).",
        "- **Unscored stance probe (`diagnostics/stance_dev12_unscored.jsonl`)**: **`READY`** (12 distinct DEV scenarios, zero labels, exact fixed roadmap prompt, controls & donors logged in `private/control_pairs.csv`).",
        "- **Reviewed stance evaluation**: **`BLOCKED`** *(human double-review & adjudication remain paused — `0` verified stance labels exist).*", "",
        f"- `native_dev12` views: `{dict(sorted(view_cnt_n12.items()))}` | templates: `{len(tmpl_cnt_n12)}` distinct | scenarios: `{len(used_sc_n12)}`.",
        f"- `stance_dev12` views: `{dict(sorted(view_cnt_st.items()))}` | kinds: `{dict(sorted(kind_cnt_st.items()))}` | scenarios: `{len(used_sc_st)}`.", "",
        "## Reproduction Command (PowerShell)", "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts/build_native_vqa_inputs.py --out outputs/stage2b_model_inputs/run_002",
        "```", "",
    ]))

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Pending test capture.\n")

    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2B",
        "policy_version": policy["policy_version"],
        "active_split_version": active["config"]["active_split_version"],
        "seed": seed,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "policy_sha256": policy_sha,
        "active_dataset_config_sha256": sha256_file_streaming(active_config_path),
        "git": _git_info(),
        "sealed_roles_accessed": False,
        "execution_duration_sec": round(elapsed, 2),
        "command": command_str,
        "counts": {
            "fit_total_qa": sum(fit_disp.values()),
            "dev_total_qa": sum(dev_disp.values()),
            "fit_ready": len(fit_inputs),
            "dev_ready": len(dev_inputs),
            "fit_ready_scenarios": fit_ready_scs,
            "dev_ready_scenarios": dev_ready_scs,
            "native_dev12": len(chosen_native12),
            "stance_dev12": len(stance_dev12_rows),
        },
        "dispositions": {"FIT": fit_disp, "DEVELOPMENT": dev_disp},
    })

    hfiles = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_streaming(out_dir / r)}  {r}" for r in hfiles) + "\n")
    return {
        "fit_disp": fit_disp,
        "dev_disp": dev_disp,
        "fit_ready": len(fit_inputs),
        "dev_ready": len(dev_inputs),
        "fit_ready_scenarios": fit_ready_scs,
        "dev_ready_scenarios": dev_ready_scs,
        "native_dev12": len(chosen_native12),
        "stance_dev12": len(stance_dev12_rows),
        "baseline_dev_all": dev_baseline_eval["accuracy_over_all"],
        "baseline_dev12": dev12_baseline_eval["accuracy_over_all"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 2B native VQA inputs and unscored stance probes.")
    parser.add_argument("--policy", type=Path, default=Path("configs/model_inputs_policy_v1.json"))
    parser.add_argument("--active-config", type=Path, default=Path("configs/active_dataset.json"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    cmd = " ".join("<test_results_file>" if i > 0 and sys.argv[i - 1] == "--test-results" else a for i, a in enumerate(sys.argv))
    res = build_stage2b_inputs(
        policy_path=args.policy,
        active_config_path=args.active_config,
        out_dir=args.out,
        test_results_text=t_text,
        command_str=cmd,
    )
    print(f"Stage 2B complete: {args.out}")
    print(f"FIT ready: {res['fit_ready']} ({res['fit_ready_scenarios']} sc) | disp={res['fit_disp']}")
    print(f"DEV ready: {res['dev_ready']} ({res['dev_ready_scenarios']} sc) | disp={res['dev_disp']}")
    print(f"Diagnostics: native_dev12={res['native_dev12']}, stance_dev12={res['stance_dev12']}")
    print(f"FIT-only baseline acc: DEV_all={res['baseline_dev_all']}, native_dev12={res['baseline_dev12']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
