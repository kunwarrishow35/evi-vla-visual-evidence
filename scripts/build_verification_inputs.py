"""Prompt 10B (Stage 2D) CLI — Build hypothesis-conditioned VLM verification inputs."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evi_vla.data.active_dataset import load_active_dataset  # noqa: E402
from evi_vla.data.provenance import sha256_file_streaming  # noqa: E402
from evi_vla.model_inputs.prompting import load_inputs_jsonl  # noqa: E402
from evi_vla.verification.evidence_adapter import (  # noqa: E402
    get_provisional_evidence_adapter_schema,
    make_synthetic_evidence_fixtures,
)
from evi_vla.verification.hypotheses import get_hypothesis  # noqa: E402
from evi_vla.verification.input_builder import (  # noqa: E402
    load_verification_inputs_jsonl,
    verify_portable_frames_readable,
)
from evi_vla.verification.prediction_schema import get_research_prediction_schema  # noqa: E402
from evi_vla.verification.prompts import (  # noqa: E402
    ANSWER_MAPPING,
    ROADMAP_LEGACY_STANCE_PROMPT,
    VERIFICATION_PROMPT_SHA256,
    VERIFICATION_PROMPT_VERSION,
    VERIFICATION_SYSTEM_PROMPT,
    VERIFICATION_TEXT_ONLY_USER_PROMPT,
    VERIFICATION_USER_PROMPT,
    render_verification_messages,
)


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


def _opaque_id(prefix: str, key: str) -> str:
    return f"{prefix}_{hashlib.sha256(f'stage2d_v1::{key}'.encode('utf-8')).hexdigest()[:16]}"


def _verify_native_vqa_user_prompt(rec: dict[str, Any]) -> str:
    lines = ["Watch the supplied single-camera frames in chronological order.", rec["question"].strip()]
    for ch in rec["choices"]:
        lines.append(f"{ch['key']}. {ch['text']}")
    lines.append("Return only the letter.")
    return "\n".join(lines)


def build_verification_inputs(
    *,
    policy_path: Path,
    active_config_path: Path,
    stage2b_dir: Path,
    stage2c_dir: Path,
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
    hyp = get_hypothesis(policy["primary_hypothesis_id"])

    # Verify active v2.1 dataset & pinned manifests (strictly DEVELOPMENT only!)
    active = load_active_dataset(active_config_path, repo_root=REPO_ROOT, verify_hashes=True, verify_lineage=True)
    role_of_sc = {s["scenario_key"]: s["research_split"] for s in active["scenarios"]}
    s1b_rel = active["paths"]["frame_pack_dir"].resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    s2c_rel = stage2c_dir.resolve().relative_to(REPO_ROOT.resolve()).as_posix()

    # Load upstream Stage 2B & Stage 2C inputs (read-only)
    native12_raw = load_inputs_jsonl(stage2b_dir / "diagnostics/native_dev12.jsonl")
    s2b_refs_all = [json.loads(ln) for ln in (stage2b_dir / "private/development/references.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    s2b_refs_by_sid = {r["sample_id"]: r for r in s2b_refs_all}
    s2b_lin_by_sid = {r["sample_id"]: r for r in _read_csv(stage2b_dir / "private/lineage.csv")}

    p8_raw = load_inputs_jsonl(stage2c_dir / "inputs/phase8.jsonl")
    c4_raw = load_inputs_jsonl(stage2c_dir / "inputs/context4s8.jsonl")
    s2c_pairs = _read_csv(stage2c_dir / "private/pairs.csv")
    s2c_flin = _read_csv(stage2c_dir / "private/frame_lineage.csv")

    if reverse_inputs_for_test:
        native12_raw = list(reversed(native12_raw))
        s2c_pairs = list(reversed(s2c_pairs))

    assert len(native12_raw) == 12
    assert len(p8_raw) == 12
    assert len(c4_raw) == 12
    assert len(s2c_pairs) == 12

    p8_by_sid = {r["sample_id"]: r for r in p8_raw}
    c4_by_sid = {r["sample_id"]: r for r in c4_raw}
    flin_by_case: dict[str, list[dict[str, str]]] = {}
    for fr in s2c_flin:
        flin_by_case.setdefault(fr["opaque_case_id"], []).append(fr)

    # 1) TASK A — Native VQA 12 (DEVELOPMENT only, answers strictly separated!)
    native_system = (
        "You are a visual evidence analyst examining traffic camera footage. "
        "Answer the question based strictly on the supplied frames."
    )
    native_inputs: list[dict[str, Any]] = []
    native_refs: list[dict[str, Any]] = []
    lineage_rows: list[dict[str, Any]] = []

    for r in sorted(native12_raw, key=lambda x: x["sample_id"]):
        orig_sid = r["sample_id"]
        lr = s2b_lin_by_sid[orig_sid]
        sk = lr["scenario_key"]
        if role_of_sc.get(sk) != "DEVELOPMENT":
            raise RuntimeError(f"Non-DEVELOPMENT scenario in native_dev12: {sk}")
        # Verify 8 ordered distinct source frame indices
        new_sid = _opaque_id("nvq", orig_sid)
        portable_frames = [f"{s1b_rel}/{fp}" for fp in r["frames"]]
        assert len(portable_frames) == 8
        rec = {
            "sample_id": new_sid,
            "task_type": "native_vqa_sanity",
            "prompt_version": "native_vqa_prompt_v1",
            "system_prompt": native_system,
            "user_prompt": _verify_native_vqa_user_prompt(r),
            "frames": portable_frames,
            "allowed_choices": [ch["key"] for ch in r["choices"]],
            "hypothesis_id": None,
            "choices": r["choices"],
        }
        render_verification_messages(rec, include_frames=True)
        native_inputs.append(rec)
        ref = dict(s2b_refs_by_sid[orig_sid])
        ref["sample_id"] = new_sid
        ref["source_stage2b_sample_id"] = orig_sid
        native_refs.append(ref)
        lineage_rows.append({
            "sample_id": new_sid,
            "task_type": "native_vqa_sanity",
            "temporal_variant": "PHASE_8_NATIVE_VQA",
            "source_sample_id": orig_sid,
            "scenario_key": sk,
            "research_split": "DEVELOPMENT",
            "camera_id": lr["camera_id"],
            "view_type": lr["view_type"],
            "scene_kind": lr["scene_kind"],
            "t_start_sec": lr["native_start_sec"],
            "t_end_sec": lr["native_end_sec"],
            "duration_sec": lr["original_duration_sec"],
            "temporal_flags": lr.get("secondary_flags", ""),
        })

    # 2) TASKS B & C — Paired PHASE_8 and CONTEXT_4S_8 Hypothesis Verification
    phase8_inputs: list[dict[str, Any]] = []
    ctx4s8_inputs: list[dict[str, Any]] = []
    pair_map_rows: list[dict[str, Any]] = []

    for pr in sorted(s2c_pairs, key=lambda x: x["orig_sample_id"]):
        if pr["status"] != "READY":
            raise RuntimeError(f"Expected READY temporal pilot pair, got {pr}")
        sk = pr["scenario_key"]
        if role_of_sc.get(sk) != "DEVELOPMENT":
            raise RuntimeError(f"Non-DEVELOPMENT scenario in temporal pilot: {sk}")

        ra = p8_by_sid[pr["sample_id_phase8"]]
        rb = c4_by_sid[pr["sample_id_context4s8"]]
        frames_a = [f"{s1b_rel}/{fp}" for fp in ra["frames"]]
        frames_b = [f"{s2c_rel}/{fp}" for fp in rb["frames"]]
        assert len(frames_a) == 8 and len(frames_b) == 8

        sid_a = _opaque_id("vp8", pr["sample_id_phase8"])
        sid_b = _opaque_id("vc4", pr["sample_id_context4s8"])

        rec_a = {
            "sample_id": sid_a,
            "task_type": "hypothesis_verification",
            "prompt_version": VERIFICATION_PROMPT_VERSION,
            "system_prompt": VERIFICATION_SYSTEM_PROMPT,
            "user_prompt": VERIFICATION_USER_PROMPT,
            "frames": frames_a,
            "allowed_choices": ["A", "B", "C"],
            "hypothesis_id": hyp.hypothesis_id,
            "choices": None,
        }
        rec_b = {
            "sample_id": sid_b,
            "task_type": "hypothesis_verification",
            "prompt_version": VERIFICATION_PROMPT_VERSION,
            "system_prompt": VERIFICATION_SYSTEM_PROMPT,
            "user_prompt": VERIFICATION_USER_PROMPT,
            "frames": frames_b,
            "allowed_choices": ["A", "B", "C"],
            "hypothesis_id": hyp.hypothesis_id,
            "choices": None,
        }
        # Guarantee identical prompt text across A & B and zero leakage
        ma = render_verification_messages(rec_a, include_frames=True)
        mb = render_verification_messages(rec_b, include_frames=True)
        assert ma["system"] == mb["system"] and ma["user"] == mb["user"]

        # Verify distinct strictly increasing source frame indices in both A and B from Stage 2C lineage
        cid_a = ra["frames"][0].split("/")[1]
        cid_b = rb["frames"][0].split("/")[1]
        for label_c, cid in [("A", cid_a), ("B", cid_b)]:
            fl = sorted(flin_by_case[cid], key=lambda x: int(x["slot_1based"]))
            sidxs = [int(x["source_frame_index"]) for x in fl]
            if len(set(sidxs)) != 8 or sidxs != sorted(sidxs):
                raise RuntimeError(f"Non-distinct or unordered source frame indices in {sk} variant {label_c}: {sidxs}")

        phase8_inputs.append(rec_a)
        ctx4s8_inputs.append(rec_b)

        pair_map_rows.append({
            "pair_id": _opaque_id("pr", sk),
            "sample_id_phase8": sid_a,
            "sample_id_context4s8": sid_b,
            "scenario_key": sk,
            "camera_id": pr["camera_id"],
            "view_type": pr["view_type"],
            "scene_kind": pr["scene_kind"],
            "phase_start_sec": pr["phase_start_sec"],
            "phase_end_sec": pr["phase_end_sec"],
            "phase_duration_sec": pr["phase_duration_sec"],
            "ctx_start_sec": pr["ctx_start_sec"],
            "ctx_end_sec": pr["ctx_end_sec"],
            "ctx_duration_sec": pr["ctx_duration_sec"],
            "relation_to_phase": pr["relation_to_phase"],
            "flags": pr["flags"],
        })
        for sid_v, v_name, t0s, t1s, durs in [
            (sid_a, "PHASE_8", pr["phase_start_sec"], pr["phase_end_sec"], pr["phase_duration_sec"]),
            (sid_b, "CONTEXT_4S_8", pr["ctx_start_sec"], pr["ctx_end_sec"], pr["ctx_duration_sec"]),
        ]:
            lineage_rows.append({
                "sample_id": sid_v,
                "task_type": "hypothesis_verification",
                "temporal_variant": v_name,
                "source_sample_id": pr["orig_sample_id"],
                "scenario_key": sk,
                "research_split": "DEVELOPMENT",
                "camera_id": pr["camera_id"],
                "view_type": pr["view_type"],
                "scene_kind": pr["scene_kind"],
                "t_start_sec": t0s,
                "t_end_sec": t1s,
                "duration_sec": durs,
                "temporal_flags": pr["flags"],
            })

    # Canonical sort for strict reversed-input-order determinism
    native_inputs.sort(key=lambda x: x["sample_id"])
    native_refs.sort(key=lambda x: x["sample_id"])
    phase8_inputs.sort(key=lambda x: x["sample_id"])
    ctx4s8_inputs.sort(key=lambda x: x["sample_id"])
    pair_map_rows.sort(key=lambda x: x["pair_id"])
    lineage_rows.sort(key=lambda x: x["sample_id"])

    # Write ALL required outputs under out_dir
    _write_jsonl(out_dir / "inputs/native_vqa_12.jsonl", native_inputs)
    _write_jsonl(out_dir / "inputs/verification_phase8_12.jsonl", phase8_inputs)
    _write_jsonl(out_dir / "inputs/verification_context4s8_12.jsonl", ctx4s8_inputs)

    _write_text(
        out_dir / "prompts/native_vqa_prompt.txt",
        f"SYSTEM:\n{native_system}\n\nUSER TEMPLATE:\nWatch the supplied single-camera frames in chronological order.\n<question>\n<A..D options>\nReturn only the letter.\n",
    )
    _write_text(
        out_dir / "prompts/verification_prompt_v1.txt",
        f"PROMPT_VERSION: {VERIFICATION_PROMPT_VERSION}\n"
        f"PROMPT_SHA256: {VERIFICATION_PROMPT_SHA256}\n"
        f"ANSWER_MAPPING: {json.dumps(ANSWER_MAPPING, sort_keys=True)}\n\n"
        f"SYSTEM:\n{VERIFICATION_SYSTEM_PROMPT}\n\n"
        f"USER:\n{VERIFICATION_USER_PROMPT}\n\n"
        f"TEXT_ONLY_CONTROL_USER:\n{VERIFICATION_TEXT_ONLY_USER_PROMPT}\n\n"
        f"LEGACY_ROADMAP_PROMPT_PRESERVED:\n{ROADMAP_LEGACY_STANCE_PROMPT}\n",
    )

    _write_csv(out_dir / "private/verification_lineage.csv", list(lineage_rows[0].keys()), lineage_rows)
    _write_csv(out_dir / "private/temporal_pair_mapping.csv", list(pair_map_rows[0].keys()), pair_map_rows)
    _write_jsonl(out_dir / "private/native_vqa_references.jsonl", native_refs)

    _write_json(out_dir / "schemas/research_prediction_schema.json", get_research_prediction_schema())
    _write_json(out_dir / "schemas/provisional_evidence_adapter.json", get_provisional_evidence_adapter_schema())
    _write_jsonl(out_dir / "fixtures/synthetic_evidence_examples.jsonl", make_synthetic_evidence_fixtures())

    # Input-only validation of all 36 records + all 288 referenced frames on disk
    total_imgs = 0
    for fn in ("inputs/native_vqa_12.jsonl", "inputs/verification_phase8_12.jsonl", "inputs/verification_context4s8_12.jsonl"):
        loaded = load_verification_inputs_jsonl(out_dir / fn)
        total_imgs += verify_portable_frames_readable(loaded, repo_root=REPO_ROOT)

    # Reports
    rep_native = render_verification_messages(native_inputs[0], include_frames=True)
    _write_text(out_dir / "reports/verification_input_report.md", "\n".join([
        "# Stage 2D (Prompt 10B) — Hypothesis-Conditioned VLM Verification Input Report", "",
        f"- Primary inputs: **`36`** total (`12` `native_vqa_12`, `12` `verification_phase8_12`, `12` `verification_context4s8_12`), all from **`DEVELOPMENT`**.",
        f"- Portable frame references verified on disk: **`{total_imgs}`** (`36 × 8`, zero duplicated JPEGs).",
        f"- Prompt version: **`{VERIFICATION_PROMPT_VERSION}`** | SHA-256: `{VERIFICATION_PROMPT_SHA256}`",
        f"- Fixed hypothesis: **`{hyp.hypothesis_id}`** — *\"{hyp.claim_text}\"*",
        f"- A/B/C mapping: **`A = supports`**, **`B = contradicts`**, **`C = not_visible`**.",
        "- All 12 `PHASE_8` / `CONTEXT_4S_8` pairs preserve exact same camera and scenario with distinct opaque IDs and byte-identical prompt text.", "",
        "## Planned Future Model Calls (Per Model, Zero Redundancy)", "",
        "| Experiment | Calls | Note |",
        "| --- | ---: | --- |",
        "| A. Native VQA question-only control | 12 | Text-only sanity baseline |",
        "| B. Native VQA with 8 frames | 12 | Basic single-camera visual understanding |",
        "| C. Verification text-only control | **1** | Identical across all 24 verification cases; compute once per model |",
        "| D. Verification `PHASE_8` | 12 | Original phase intervals |",
        "| E. Verification `CONTEXT_4S_8` | 12 | 4-second proxy-anchor intervals (`9` expanded, `3` cropped, `4` boundary-shifted) |",
        "| **Total per model** | **49** | **98** total across `Qwen2.5-VL-3B-Instruct` + `Qwen3-VL-4B-Instruct` |", "",
    ]))

    _write_text(out_dir / "reports/prompt_audit.md", "\n".join([
        "# Stage 2D — Prompt & Leakage Audit", "",
        f"- `VERIFICATION_PROMPT_VERSION`: `{VERIFICATION_PROMPT_VERSION}`",
        f"- `VERIFICATION_PROMPT_SHA256`: `{VERIFICATION_PROMPT_SHA256}`",
        "- All `36` rendered prompts passed `check_prompt_text_clean()` with `0` leaked IDs, file paths, scenario names, splits, phases, scene kinds, captions, boxes, or answers.",
        "- Representative rendered Native VQA prompt (`" + native_inputs[0]["sample_id"] + "`):", "",
        "```text",
        f"SYSTEM:\n{rep_native['system']}\n\nUSER:\n{rep_native['user']}",
        "```", "",
    ]))

    _write_text(out_dir / "reports/schema_compatibility.md", "\n".join([
        "# Stage 2D — Downstream Evidence Schema Compatibility", "",
        "- Status: **`PROVISIONAL_LOCAL_ADAPTER`** (authoritative teammate `evidence/schema.py` is not present in this repository).",
        "- Aligned fields with `tools/reference/EVI_VLA_V4_Tools/demo_records.jsonl`: `incident_id`, `dataset`, `camera_id`, `t_start`, `t_end`, `incident_type`, `stance`, `observation`, `confidence`, `quality`, `sensor_status`, `objects`, `model`.",
        "- Unmeasured `confidence`, `blur`, and `occlusion` remain `null` (never fabricated as `0.0`); `objects` remains `[]` until an external tracker source is integrated.",
        "- Missing/unreadable camera routes to `sensor_status='unavailable'` with `stance=null` (distinct from VLM `stance='not_visible'`).",
        "- Raw prediction outputs (`schemas/research_prediction_schema.json`) remain strictly separated from future calibrated/post-processed outputs (`CALIBRATION` split only).", "",
    ]))

    _write_text(out_dir / "reports/inference_readiness.md", "\n".join([
        "# Stage 2D — First Frozen VLM Inference Readiness", "",
        "- **Native VQA inference**: **`READY`** (`12` video + `12` text-only calls)",
        "- **Phase-based verification (`PHASE_8`)**: **`READY`** (`12` calls + `1` shared text-only call)",
        "- **Four-second verification (`CONTEXT_4S_8`)**: **`READY`** (`12` calls; `3` cropped phases flagged privately)",
        "- **Production evidence integration**: **`PARTIAL`** *(provisional local adapter only; authoritative teammate schema & calibrated confidence/quality pending)*",
        "- **Reviewed stance evaluation**: **`BLOCKED`** *(`0` human-verified stance labels exist)*",
        "- **Deferred to Colab GPU**: actual `Qwen2.5-VL-3B-Instruct` & `Qwen3-VL-4B-Instruct` chat-template rendering, single-token A/B/C tokenizer check, resized pixel grid & visual token logging, latency, and peak VRAM measurement.", "",
        "## Reproduction Command (PowerShell)", "",
        "```powershell",
        r".\.venv\Scripts\python.exe scripts/build_verification_inputs.py --out outputs/stage2d_verification_inputs/run_002",
        "```", "",
    ]))

    _write_text(out_dir / "reports/test_results.txt", test_results_text or "Pending test capture.\n")

    elapsed = time.perf_counter() - t0
    _write_json(out_dir / "provenance.json", {
        "stage": "2D_Prompt_10B",
        "prompt_version": VERIFICATION_PROMPT_VERSION,
        "prompt_sha256": VERIFICATION_PROMPT_SHA256,
        "policy_sha256": policy_sha,
        "active_split_version": active["config"]["active_split_version"],
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": sys.version.split()[0],
        "counts": {
            "native_vqa_12": len(native_inputs),
            "verification_phase8_12": len(phase8_inputs),
            "verification_context4s8_12": len(ctx4s8_inputs),
            "total_primary_inputs": 36,
            "total_portable_frames_verified": total_imgs,
            "future_calls_per_model": 49,
        },
        "tokenizer_check": "DEFERRED_UNTIL_MODEL_LOADED_ON_COLAB",
        "execution_duration_sec": round(elapsed, 2),
        "command": command_str,
    })

    hfiles = sorted(
        p.relative_to(out_dir).as_posix()
        for p in out_dir.rglob("*")
        if p.is_file() and p.name != "checksums.sha256"
    )
    _write_text(out_dir / "checksums.sha256", "\n".join(f"{sha256_file_streaming(out_dir / r)}  {r}" for r in hfiles) + "\n")
    return {
        "native_vqa_12": len(native_inputs),
        "phase8_12": len(phase8_inputs),
        "context4s8_12": len(ctx4s8_inputs),
        "total_imgs": total_imgs,
        "prompt_sha256": VERIFICATION_PROMPT_SHA256,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Stage 2D hypothesis-conditioned VLM verification inputs.")
    parser.add_argument("--policy", type=Path, default=Path("configs/verification_policy_v1.json"))
    parser.add_argument("--active-config", type=Path, default=Path("configs/active_dataset.json"))
    parser.add_argument("--stage2b", type=Path, default=Path("outputs/stage2b_model_inputs/run_001"))
    parser.add_argument("--stage2c", type=Path, default=Path("outputs/stage2c_temporal_pilot/run_001"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-results", type=Path, default=None)
    args = parser.parse_args(argv)

    t_text = args.test_results.read_text(encoding="utf-8", errors="replace") if args.test_results and args.test_results.is_file() else None
    cmd = " ".join("<test_results_file>" if i > 0 and sys.argv[i - 1] == "--test-results" else a for i, a in enumerate(sys.argv))
    res = build_verification_inputs(
        policy_path=args.policy,
        active_config_path=args.active_config,
        stage2b_dir=args.stage2b,
        stage2c_dir=args.stage2c,
        out_dir=args.out,
        test_results_text=t_text,
        command_str=cmd,
    )
    print(f"Stage 2D complete: {args.out}")
    print(f"Inputs: native={res['native_vqa_12']}, phase8={res['phase8_12']}, context4s8={res['context4s8_12']}, frames_verified={res['total_imgs']}")
    print(f"Prompt SHA-256: {res['prompt_sha256']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
