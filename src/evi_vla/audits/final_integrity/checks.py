"""Independent read-only audit checks for Stage 2A.4 (no reuse of split-builder code)."""
from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

_NORMAL_RE = re.compile(r"^(\d{8}_\d{6}_normal)_(\d+\.\d+\.\d+\.\d+_\d+)_event_(\d+)$")
_STAGED_RE = re.compile(r"^(\d{8})_\d+_([A-Za-z0-9]+)_T\d+$")

FORBIDDEN_INPUT_KEYS = frozenset({
    "answer", "correct_answer", "ground_truth", "label", "incident_type",
    "stance", "caption", "captions", "reference_caption", "scenario_key",
    "scenario_id", "original_scenario_id", "scene_kind", "source_filename",
    "camera_id", "video_key", "research_split", "official_split", "split",
    "native_phase_id", "phase", "confidence_gt", "bbox_label",
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_normal_prefix_indep(orig_id: str) -> str:
    m = _NORMAL_RE.match(orig_id)
    return m.group(1) if m else ""


def parse_session_camera_indep(orig_id: str) -> str:
    m = _NORMAL_RE.match(orig_id)
    return f"{m.group(1)}_{m.group(2)}" if m else ""


def parse_staged_family_indep(orig_id: str) -> str:
    m = _STAGED_RE.match(orig_id)
    return f"{m.group(1)}_{m.group(2)}" if m else ""


def verify_split_assignments_and_inheritance(
    *,
    scenarios: list[dict[str, str]],
    videos: list[dict[str, str]],
    windows: list[dict[str, str]],
    win_manifest: list[dict[str, str]],
    frames: list[dict[str, str]],
    vqa_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Independently check unique assignment, inheritance, camera match, and quarantine exclusion."""
    errors: list[dict[str, str]] = []

    # 1. Duplicate or conflicting scenario assignments
    sc_roles: dict[str, set[str]] = defaultdict(set)
    sc_official: dict[str, str] = {}
    for r in scenarios:
        sk = r["scenario_key"]
        sc_roles[sk].add(r["research_split"])
        sc_official[sk] = r["official_split"]

    for sk, roles in sorted(sc_roles.items()):
        if len(roles) != 1:
            errors.append({"error_type": "DUPLICATE_OR_CONFLICTING_SCENARIO_ROLE", "key": sk, "detail": f"roles={sorted(roles)}"})
        if sc_official[sk] == "val" and roles != {"LOCKED_VALIDATION"}:
            errors.append({"error_type": "OFFICIAL_VAL_ESCAPED", "key": sk, "detail": f"roles={sorted(roles)}"})
        if sc_official[sk] == "train" and "LOCKED_VALIDATION" in roles:
            errors.append({"error_type": "OFFICIAL_TRAIN_IN_VAL", "key": sk, "detail": f"roles={sorted(roles)}"})

    role_map = {sk: next(iter(rs)) for sk, rs in sc_roles.items() if len(rs) == 1}

    # 2. Video inheritance
    vid_map: dict[str, dict[str, str]] = {}
    for v in videos:
        vk = v["video_key"]
        vid_map[vk] = v
        sk = v["scenario_key"]
        if sk not in role_map:
            errors.append({"error_type": "ORPHAN_VIDEO_SCENARIO", "key": vk, "detail": sk})
        elif v.get("research_split") and v["research_split"] != role_map[sk]:
            errors.append({"error_type": "VIDEO_ROLE_MISMATCH", "key": vk, "detail": f"{v['research_split']} != {role_map[sk]}"})

    # 3. Window inheritance & quarantine exclusion check
    wm_by_wk = {w["window_key"]: w for w in win_manifest}
    seen_wk: Counter[str] = Counter()
    eligible_cases: set[str] = set()
    quarantined_cases: set[str] = set()
    for w in windows:
        wk = w["window_key"]
        seen_wk[wk] += 1
        sk = w["scenario_key"]
        if sk not in role_map:
            errors.append({"error_type": "ORPHAN_WINDOW_SCENARIO", "key": wk, "detail": sk})
        elif w["research_split"] != role_map[sk]:
            errors.append({"error_type": "WINDOW_ROLE_MISMATCH", "key": wk, "detail": f"{w['research_split']} != {role_map[sk]}"})
        wm = wm_by_wk.get(wk)
        if wm is None:
            errors.append({"error_type": "MISSING_WINDOW_MANIFEST_LINK", "key": wk, "detail": sk})
        else:
            if w["extraction_status"] == "EXTRACTED":
                eligible_cases.add(w["opaque_case_id"])
                if wm["extraction_status"] != "EXTRACTED":
                    errors.append({"error_type": "QUARANTINED_WINDOW_MARKED_ELIGIBLE", "key": wk, "detail": wm["extraction_status"]})
            else:
                quarantined_cases.add(w["opaque_case_id"])
            if wm["video_key"] in vid_map:
                if wm["camera_id"] != vid_map[wm["video_key"]]["camera_id"]:
                    errors.append({"error_type": "CAMERA_ID_MISMATCH", "key": wk, "detail": f"{wm['camera_id']} != {vid_map[wm['video_key']]['camera_id']}"})
                if wm["view_type"] != vid_map[wm["video_key"]]["view_type"]:
                    errors.append({"error_type": "VIEW_TYPE_MISMATCH", "key": wk, "detail": f"{wm['view_type']} != {vid_map[wm['video_key']]['view_type']}"})

    for wk, cnt in seen_wk.items():
        if cnt > 1:
            errors.append({"error_type": "DUPLICATE_WINDOW_KEY", "key": wk, "detail": f"count={cnt}"})

    # 4. Frame linkage: every frame belongs to an eligible case (never quarantined!) and has 8 ordered slots
    slots_by_case: dict[str, list[int]] = defaultdict(list)
    for fr in frames:
        cid = fr["opaque_case_id"]
        if cid in quarantined_cases:
            errors.append({"error_type": "QUARANTINED_CASE_HAS_FRAMES", "key": cid, "detail": fr.get("rel_frame_path", "")})
        if cid not in eligible_cases:
            errors.append({"error_type": "FRAME_WITHOUT_ELIGIBLE_CASE", "key": cid, "detail": fr.get("rel_frame_path", "")})
        slots_by_case[cid].append(int(fr["slot_1based"]))
    for cid in eligible_cases:
        sl = sorted(slots_by_case.get(cid, []))
        if sl != [1, 2, 3, 4, 5, 6, 7, 8]:
            errors.append({"error_type": "BAD_FRAME_SLOT_SEQUENCE", "key": cid, "detail": f"slots={sl}"})

    # 5. VQA record uniqueness across roles
    vqa_roles: dict[str, set[str]] = defaultdict(set)
    for q in vqa_rows:
        sk = q.get("scenario_key", "")
        qk = q.get("qa_key", "")
        if sk not in role_map:
            errors.append({"error_type": "ORPHAN_VQA_SCENARIO", "key": qk, "detail": sk})
        else:
            vqa_roles[qk].add(role_map[sk])
    for qk, rs in vqa_roles.items():
        if len(rs) > 1:
            errors.append({"error_type": "VQA_RECORD_ACROSS_ROLES", "key": qk, "detail": f"roles={sorted(rs)}"})

    return {
        "error_count": len(errors),
        "errors": errors,
        "eligible_case_count": len(eligible_cases),
        "quarantined_case_count": len(quarantined_cases),
    }


def check_frame_files_on_disk(
    *,
    frames: list[dict[str, str]],
    frame_pack_dir: Path,
    verify_decode: bool = True,
) -> dict[str, Any]:
    """Verify every referenced frame exists, matches SHA-256, and optionally decodes cleanly."""
    missing: list[str] = []
    sha_mismatch: list[str] = []
    decode_fail: list[str] = []
    exif_flagged: list[str] = []
    for fr in frames:
        rp = fr["rel_frame_path"]
        fp = frame_pack_dir / rp
        if not fp.is_file():
            missing.append(rp)
            continue
        if sha256_file(fp) != fr["file_sha256"]:
            sha_mismatch.append(rp)
        if fr.get("has_exif_metadata") == "True" or fr.get("has_comment_metadata") == "True":
            exif_flagged.append(rp)
        if verify_decode:
            try:
                with Image.open(fp) as im:
                    im.verify()
            except Exception:
                decode_fail.append(rp)
    return {
        "checked_count": len(frames),
        "missing": missing,
        "sha_mismatch": sha_mismatch,
        "decode_fail": decode_fail,
        "exif_or_comment_flagged": exif_flagged,
    }


def compute_independent_pairwise_overlaps(
    *,
    scenarios: list[dict[str, str]],
    videos: list[dict[str, str]],
    frames: list[dict[str, str]],
    windows: list[dict[str, str]],
    win_manifest: list[dict[str, str]],
    sync_rows: list[dict[str, str]],
    seq_review_rows: list[dict[str, str]],
) -> list[dict[str, Any]]:
    """Compute all 6 pairwise overlaps independently across every identity & hash dimension."""
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in scenarios}
    case_of_sc = {w["opaque_case_id"]: w["scenario_key"] for w in windows if w.get("opaque_case_id")}
    pairs = [
        ("FIT", "DEVELOPMENT"), ("FIT", "CALIBRATION"), ("DEVELOPMENT", "CALIBRATION"),
        ("FIT", "LOCKED_VALIDATION"), ("DEVELOPMENT", "LOCKED_VALIDATION"), ("CALIBRATION", "LOCKED_VALIDATION"),
    ]
    sc_by_role: dict[str, list[dict[str, str]]] = defaultdict(list)
    for s in scenarios:
        sc_by_role[s["research_split"]].append(s)

    vid_id_by_role: dict[str, set[str]] = defaultdict(set)
    vid_sha_by_role: dict[str, set[str]] = defaultdict(set)
    for v in videos:
        r = role_of_sc[v["scenario_key"]]
        vid_id_by_role[r].add(v["video_key"])
        if v.get("sha256"):
            vid_sha_by_role[r].add(v["sha256"])

    jpeg_sha_by_role: dict[str, set[str]] = defaultdict(set)
    pix_sha_by_role: dict[str, set[str]] = defaultdict(set)
    vid_frame_idx_by_role: dict[str, set[tuple[str, int]]] = defaultdict(set)
    wm_by_case = {w["opaque_case_id"]: w for w in win_manifest if w.get("opaque_case_id")}
    for fr in frames:
        cid = fr["opaque_case_id"]
        r = role_of_sc[case_of_sc[cid]]
        jpeg_sha_by_role[r].add(fr["file_sha256"])
        pix_sha_by_role[r].add(fr["pixel_sha256"])
        wm = wm_by_case.get(cid)
        if wm:
            vid_frame_idx_by_role[r].add((wm["video_key"], int(fr["source_frame_index"])))

    sync_sets = [
        {role_of_sc[case_of_sc[c]] for c in sg["opaque_case_ids"].split("|") if c in case_of_sc}
        for sg in sync_rows
    ]
    strong_seq_pairs = [
        (r["scenario_a"], r["scenario_b"])
        for r in seq_review_rows
        if r.get("classification") == "STRONGLY_SUPPORTED_SEQUENCE_MATCH"
        and r["scenario_a"] in role_of_sc and r["scenario_b"] in role_of_sc
    ]

    out: list[dict[str, Any]] = []
    for sa, sb in pairs:
        la, lb = sc_by_role[sa], sc_by_role[sb]
        norm_a = {parse_normal_prefix_indep(x["original_scenario_id"]) for x in la if x["scene_kind"] == "normal_trimmed"} - {""}
        norm_b = {parse_normal_prefix_indep(x["original_scenario_id"]) for x in lb if x["scene_kind"] == "normal_trimmed"} - {""}
        scam_a = {parse_session_camera_indep(x["original_scenario_id"]) for x in la if x["scene_kind"] == "normal_trimmed"} - {""}
        scam_b = {parse_session_camera_indep(x["original_scenario_id"]) for x in lb if x["scene_kind"] == "normal_trimmed"} - {""}
        cap_a = {x.get("caption_id", "") for x in la if x.get("caption_id")}
        cap_b = {x.get("caption_id", "") for x in lb if x.get("caption_id")}
        sfam_a = {parse_staged_family_indep(x["original_scenario_id"]) for x in la if x["scene_kind"] == "staged"} - {""}
        sfam_b = {parse_staged_family_indep(x["original_scenario_id"]) for x in lb if x["scene_kind"] == "staged"} - {""}
        out.append({
            "split_pair": f"{sa}_vs_{sb}",
            "is_internal": sb != "LOCKED_VALIDATION",
            "shared_scenarios": len({x["scenario_key"] for x in la} & {x["scenario_key"] for x in lb}),
            "shared_video_keys": len(vid_id_by_role[sa] & vid_id_by_role[sb]),
            "shared_video_sha256": len(vid_sha_by_role[sa] & vid_sha_by_role[sb]),
            "shared_jpeg_sha256": len(jpeg_sha_by_role[sa] & jpeg_sha_by_role[sb]),
            "shared_pixel_sha256": len(pix_sha_by_role[sa] & pix_sha_by_role[sb]),
            "shared_video_frame_indices": len(vid_frame_idx_by_role[sa] & vid_frame_idx_by_role[sb]),
            "shared_normal_session_prefixes": len(norm_a & norm_b),
            "shared_session_camera_ids": len(scam_a & scam_b),
            "shared_caption_ids": len(cap_a & cap_b),
            "shared_staged_date_code_families": len(sfam_a & sfam_b),
            "shared_sync_groups": sum(1 for sr in sync_sets if sa in sr and sb in sr),
            "shared_strong_sequence_pairs": sum(1 for pa, pb in strong_seq_pairs if {role_of_sc[pa], role_of_sc[pb]} == {sa, sb}),
        })
    return out


def compute_ahash_and_color_vec(img: Image.Image) -> tuple[np.ndarray, np.ndarray]:
    """Independent perceptual descriptor: 8x8 average hash (64b) + 48-D RGB histogram."""
    g = np.asarray(img.convert("L").resize((8, 8), Image.Resampling.BILINEAR), dtype=np.float32)
    ahash = (g > float(g.mean())).reshape(-1).astype(np.uint8)
    arr = np.asarray(img.convert("RGB").resize((112, 63), Image.Resampling.BILINEAR), dtype=np.uint8)
    hists = []
    for ch in range(3):
        h, _ = np.histogram(arr[:, :, ch], bins=16, range=(0, 256))
        hists.append(h.astype(np.float32))
    hv = np.concatenate(hists)
    n = float(np.linalg.norm(hv))
    if n > 1e-6:
        hv /= n
    return ahash, hv


def scan_complementary_internal_near_duplicates(
    *,
    train_frame_rows: list[dict[str, str]],
    case_to_role: dict[str, str],
    case_to_sc: dict[str, str],
    frame_pack_dir: Path,
    color_cos_gate: float = 0.992,
    max_ahash_hamming: int = 4,
    batch_size: int = 512,
) -> dict[str, Any]:
    """Independent cross-role check inside official train using aHash + RGB histogram."""
    n = len(train_frame_rows)
    ahashes = np.zeros((n, 64), dtype=np.uint8)
    hvecs = np.zeros((n, 48), dtype=np.float32)
    roles: list[str] = []
    cases: list[str] = []
    scs: list[str] = []
    slots: list[int] = []

    for i, fr in enumerate(train_frame_rows):
        cid = fr["opaque_case_id"]
        with Image.open(frame_pack_dir / fr["rel_frame_path"]) as im:
            ah, hv = compute_ahash_and_color_vec(im)
        ahashes[i] = ah
        hvecs[i] = hv
        roles.append(case_to_role[cid])
        cases.append(cid)
        scs.append(case_to_sc[cid])
        slots.append(int(fr["slot_1based"]))

    role_arr = np.array(roles)
    seq_tracker: dict[tuple[str, str], list[tuple[int, int, float, int]]] = defaultdict(list)
    pair_hits: dict[str, int] = {}
    pairs_screened = 0

    for ra, rb in [("FIT", "DEVELOPMENT"), ("FIT", "CALIBRATION"), ("DEVELOPMENT", "CALIBRATION")]:
        ia = np.where(role_arr == ra)[0]
        ib = np.where(role_arr == rb)[0]
        pairs_screened += int(len(ia)) * int(len(ib))
        label = f"{ra}_vs_{rb}"
        hits = 0
        if len(ia) == 0 or len(ib) == 0:
            pair_hits[label] = 0
            continue
        va = hvecs[ia]
        vb = hvecs[ib]
        for s0 in range(0, len(ia), batch_size):
            s1 = min(len(ia), s0 + batch_size)
            sim = va[s0:s1] @ vb.T
            rs, cs = np.where(sim >= color_cos_gate)
            for hr, hc in zip(rs.tolist(), cs.tolist()):
                ga = int(ia[s0 + hr])
                gb = int(ib[hc])
                hd = int(np.sum(ahashes[ga] != ahashes[gb]))
                if hd <= max_ahash_hamming:
                    hits += 1
                    seq_tracker[(cases[ga], cases[gb])].append((slots[ga], slots[gb], float(sim[hr, hc]), hd))
        pair_hits[label] = hits

    seq_findings: list[dict[str, Any]] = []
    for (ca, cb), matches in sorted(seq_tracker.items()):
        if len(matches) < 2:
            continue
        offs = sorted({m[1] - m[0] for m in matches})
        da = len({m[0] for m in matches})
        db = len({m[1] for m in matches})
        consistent = len(offs) == 1
        max_sim = max(m[2] for m in matches)
        min_hd = min(m[3] for m in matches)
        if da >= 4 and db >= 4 and consistent and min_hd <= 2:
            cls = "STRONGLY_SUPPORTED_REPEATED_EVENT"
        elif da >= 3 and db >= 3:
            cls = "POSSIBLE_RELATED_OR_STATIC_BG"
        else:
            cls = "WEAK_MULTI_FRAME_SIMILARITY"
        seq_findings.append({
            "case_a": ca,
            "scenario_a": case_to_sc[ca],
            "role_a": case_to_role[ca],
            "case_b": cb,
            "scenario_b": case_to_sc[cb],
            "role_b": case_to_role[cb],
            "matched_pairs": len(matches),
            "distinct_slots_a": da,
            "distinct_slots_b": db,
            "slot_offsets": "|".join(str(x) for x in offs),
            "consistent_offset": consistent,
            "max_rgb_hist_cos": round(max_sim, 5),
            "min_ahash_hamming": min_hd,
            "classification": cls,
        })

    return {
        "method": "independent_8x8_ahash_plus_48d_rgb_histogram_cosine",
        "total_train_frames_indexed": n,
        "total_cross_role_pairs_screened": pairs_screened,
        "hits_by_internal_pair": pair_hits,
        "sequence_findings_count": len(seq_findings),
        "sequence_by_class": dict(sorted(Counter(r["classification"] for r in seq_findings).items())),
        "findings": seq_findings,
    }


def detect_answer_leakage_in_model_input(record: dict[str, Any]) -> list[str]:
    """Flag forbidden target/provenance keys inside any proposed model-facing input dict."""
    leaked: list[str] = []
    for k in sorted(record.keys()):
        kl = k.lower()
        if kl in FORBIDDEN_INPUT_KEYS:
            leaked.append(k)
    return leaked


def verify_reporting_masks_independent(
    *,
    scenarios: list[dict[str, str]],
    mask_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Independently recompute all 4 read-only official validation reporting masks."""
    tr_scs = [s for s in scenarios if s["official_split"] == "train"]
    va_scs = [s for s in scenarios if s["official_split"] == "val"]

    tr_scam = {parse_session_camera_indep(s["original_scenario_id"]) for s in tr_scs if s["scene_kind"] == "normal_trimmed"} - {""}
    tr_npref = {parse_normal_prefix_indep(s["original_scenario_id"]) for s in tr_scs if s["scene_kind"] == "normal_trimmed"} - {""}
    tr_sfam = {parse_staged_family_indep(s["original_scenario_id"]) for s in tr_scs if s["scene_kind"] == "staged"} - {""}

    mask_by_sc = {r["scenario_key"]: r for r in mask_rows}
    mismatches: list[str] = []
    counts = {
        m: {"scenarios": 0, "staged": 0, "normal_trimmed": 0, "extracted_windows": 0}
        for m in ("OFFICIAL_ALL", "SESSION_CAMERA_DISJOINT", "FAMILY_SCREENED", "STRICT_SESSION_SENSITIVITY")
    }
    for s in va_scs:
        sk = s["scenario_key"]
        mr = mask_by_sc.get(sk)
        if mr is None:
            mismatches.append(f"missing_mask_row:{sk}")
            continue
        f_scam = (s["scene_kind"] == "normal_trimmed" and parse_session_camera_indep(s["original_scenario_id"]) in tr_scam)
        f_sfam = (s["scene_kind"] == "staged" and parse_staged_family_indep(s["original_scenario_id"]) in tr_sfam)
        f_npref = (s["scene_kind"] == "normal_trimmed" and parse_normal_prefix_indep(s["original_scenario_id"]) in tr_npref)
        exp = {
            "OFFICIAL_ALL": True,
            "SESSION_CAMERA_DISJOINT": not f_scam,
            "FAMILY_SCREENED": (not f_scam) and (not f_sfam),
            "STRICT_SESSION_SENSITIVITY": (not f_scam) and (not f_sfam) and (not f_npref),
        }
        wcnt = int(s["eligible_window_count"])
        for m_name, exp_keep in exp.items():
            got_keep = (mr.get(f"keep_{m_name}") == "True")
            if got_keep != exp_keep:
                mismatches.append(f"mask_mismatch:{sk}:{m_name}:got={got_keep}:exp={exp_keep}")
            if exp_keep:
                counts[m_name]["scenarios"] += 1
                counts[m_name][s["scene_kind"]] += 1
                counts[m_name]["extracted_windows"] += wcnt

    extra_rows = sorted(set(mask_by_sc.keys()) - {s["scenario_key"] for s in va_scs})
    if extra_rows:
        mismatches.extend(f"extra_mask_row:{x}" for x in extra_rows)

    return {
        "mismatches": mismatches,
        "recomputed_counts": counts,
        "shared_session_camera_ids_union": len(tr_scam & ({parse_session_camera_indep(s["original_scenario_id"]) for s in va_scs if s["scene_kind"] == "normal_trimmed"} - {""})),
        "shared_normal_prefixes": len(tr_npref & ({parse_normal_prefix_indep(s["original_scenario_id"]) for s in va_scs if s["scene_kind"] == "normal_trimmed"} - {""})),
        "shared_staged_families": len(tr_sfam & ({parse_staged_family_indep(s["original_scenario_id"]) for s in va_scs if s["scene_kind"] == "staged"} - {""})),
    }
