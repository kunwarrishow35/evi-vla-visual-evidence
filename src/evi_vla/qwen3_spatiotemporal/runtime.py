"""Standalone portable Qwen3-VL-4B spatiotemporal runtime (shipped inside public ZIP).

Zero repository dependencies — imports only stdlib, numpy, Pillow, and (lazily inside
GPU inference functions) torch / transformers / bitsandbytes.
"""
from __future__ import annotations

import csv
import hashlib
import inspect
import io
import json
import math
import os
import shutil
import stat
import statistics
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

MODEL_ID_DEFAULT = "Qwen/Qwen3-VL-4B-Instruct"
CONFIGS_ORDER: tuple[str, ...] = ("T1", "T2", "T3", "T4", "T5", "T6", "T7")
STANCE_MAP: dict[str, str] = {"A": "supports", "B": "contradicts", "C": "not_visible"}
ALLOWED_PUBLIC_KEYS = frozenset({
    "input_id", "case_opaque_id", "config_id", "num_frames",
    "resolution", "frames", "temporal_metadata", "hypothesis_id",
    "prompt_version", "system_prompt", "user_prompt", "allowed_choices",
    "answer_mapping", "is_smoke",
})
TEXT_ONLY_USER_P1 = (
    "No visual frames are supplied.\n\n"
    "Is a pedestrian-vehicle conflict visible during this\n"
    "interval?\n\n"
    "A. A conflict is clearly visible.\n"
    "B. The interaction is clearly visible and shows no conflict.\n"
    "C. The interaction cannot be judged from this camera.\n\n"
    "Return only A, B, or C."
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for ch in iter(lambda: fh.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def canonical_sha256(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def atomic_write_bytes(path: Path | str, data: bytes, retries: int = 3) -> str:
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    exp = sha256_bytes(data)
    last_exc: Exception | None = None
    for att in range(1, retries + 1):
        tmp_p: Path | None = None
        try:
            fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.name}.", suffix=".tmp", dir=str(dst.parent))
            tmp_p = Path(tmp_name)
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_p, dst)
            tmp_p = None
            if sha256_file(dst) != exp:
                raise IOError(f"Read-back checksum mismatch on {dst}")
            return exp
        except Exception as exc:
            last_exc = exc
            if tmp_p is not None and tmp_p.exists():
                try:
                    tmp_p.unlink()
                except OSError:
                    pass
            if att < retries:
                time.sleep(0.25 * att)
    raise RuntimeError(f"Atomic write failed for {dst}: {last_exc}") from last_exc


def atomic_write_json(path: Path | str, obj: Any) -> str:
    return atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8"))


def verify_and_extract_zip(
    zip_path: Path | str,
    dest_dir: Path | str,
    *,
    expected_sha256: str | None = None,
    sums_path: Path | str | None = None,
) -> dict[str, Any]:
    """Verify SHA-256, reject traversal/symlinks/duplicates/collisions/corruption, and extract."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Archive not found: {zp}")
    actual = sha256_file(zp).lower()
    if sums_path is not None:
        sp = Path(sums_path)
        sums_map: dict[str, str] = {}
        for ln in sp.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                dig, name = ln.strip().split(maxsplit=1)
                sums_map[name.strip().lstrip("*")] = dig.lower()
        if zp.name not in sums_map or sums_map[zp.name] != actual:
            raise ValueError(f"SHA-256 mismatch vs SHA256SUMS.txt for {zp.name}")
    if expected_sha256 and actual != expected_sha256.lower():
        raise ValueError(f"SHA-256 mismatch for {zp.name}: expected={expected_sha256}, actual={actual}")

    dest = Path(dest_dir).resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zp, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"Corrupt ZIP member: {bad!r}")
        seen_exact: set[str] = set()
        seen_lower: set[str] = set()
        infos = zf.infolist()
        for info in infos:
            if stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError(f"Symlink entry rejected: {info.filename!r}")
            n = info.filename
            if not n or "\x00" in n or "\\" in n or n.startswith("/") or ":" in n or ".." in n.split("/"):
                raise ValueError(f"Unsafe ZIP path rejected: {n!r}")
            if n in seen_exact or n.lower() in seen_lower:
                raise ValueError(f"Duplicate/colliding ZIP entry rejected: {n!r}")
            seen_exact.add(n)
            seen_lower.add(n.lower())

        stage = Path(tempfile.mkdtemp(prefix=f".ext_{dest.name}_", dir=str(dest.parent))).resolve()
        try:
            for info in infos:
                if info.is_dir():
                    continue
                target = (stage / info.filename).resolve()
                target.relative_to(stage)
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src_fh, target.open("wb") as out_fh:
                    shutil.copyfileobj(src_fh, out_fh, length=1 << 20)
            chk_p = stage / "metadata/checksums.sha256"
            if not chk_p.is_file():
                raise ValueError("Missing metadata/checksums.sha256 inside archive")
            chk_ok = 0
            for ln in chk_p.read_text(encoding="utf-8").splitlines():
                if not ln.strip():
                    continue
                exp, rel = ln.split("  ", 1)
                fp = (stage / rel).resolve()
                fp.relative_to(stage)
                if not fp.is_file() or sha256_file(fp).lower() != exp.lower():
                    raise ValueError(f"Internal checksum failed for {rel}")
                chk_ok += 1
            if dest.exists():
                bak = dest.parent / f".old_{dest.name}_{os.getpid()}"
                if bak.exists():
                    shutil.rmtree(bak)
                dest.rename(bak)
                stage.rename(dest)
                shutil.rmtree(bak)
            else:
                stage.rename(dest)
        except Exception:
            if stage.exists():
                shutil.rmtree(stage)
            raise
    return {"zip_sha256": actual, "entries": len(infos), "internal_checksums_ok": chk_ok, "dest_dir": str(dest)}


def load_public_pack(pack_dir: Path | str) -> dict[str, Any]:
    """Load and validate all T1–T7 public manifests plus shared text-only control."""
    root = Path(pack_dir).resolve()
    by_cfg: dict[str, list[dict[str, Any]]] = {}
    all_visual: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for cid in CONFIGS_ORDER:
        jp = root / f"inputs/{cid.lower()}.jsonl"
        rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for r in rows:
            extra = set(r.keys()) - ALLOWED_PUBLIC_KEYS
            if extra:
                raise ValueError(f"Forbidden key(s) in {cid}: {sorted(extra)}")
            iid = r["input_id"]
            if iid in seen_ids:
                raise ValueError(f"Duplicate input_id: {iid!r}")
            seen_ids.add(iid)
            if len(r["frames"]) != r["num_frames"]:
                raise ValueError(f"Frame count mismatch in {iid}")
            low_txt = (r["system_prompt"] + "\n" + r["user_prompt"]).lower()
            if iid.lower() in low_txt or r["case_opaque_id"].lower() in low_txt:
                raise ValueError(f"Opaque ID leaked into prompt for {iid}")
            # Verify temporal metadata strictly monotonic
            tm = r["temporal_metadata"]
            if int(tm["distinct_source_indices"]) != r["num_frames"]:
                raise ValueError(f"Duplicate source indices in {iid}")
            if float(tm["effective_sampling_fps"]) <= 0.0:
                raise ValueError(f"Non-positive effective_sampling_fps in {iid}")
        by_cfg[cid] = rows
        all_visual.extend(rows)

    text_ctrl = json.loads((root / "inputs/text_only_control.json").read_text(encoding="utf-8"))
    return {
        "pack_dir": root,
        "by_config": by_cfg,
        "visual_calls": all_visual,
        "text_only_control": text_ctrl,
        "counts_by_config": {c: len(by_cfg[c]) for c in CONFIGS_ORDER},
        "total_visual_calls": len(all_visual),
    }


def build_video_metadata(temporal_meta: dict[str, Any], rel_pts_sec: list[float] | None = None) -> dict[str, Any]:
    """Construct faithful Qwen3 VideoMetadata preserving true relative frame timestamps."""
    src_fps = float(temporal_meta.get("source_fps") or 30.0)
    n = int(temporal_meta["num_frames"])
    if rel_pts_sec and len(rel_pts_sec) == n:
        t0 = float(rel_pts_sec[0])
        indices = [int(round((float(t) - t0) * src_fps)) for t in rel_pts_sec]
        # Ensure strictly increasing indices even for close timestamps
        for i in range(1, n):
            if indices[i] <= indices[i - 1]:
                indices[i] = indices[i - 1] + 1
        total_num = indices[-1] + 1
        return {
            "total_num_frames": total_num,
            "fps": src_fps,
            "duration": round(float(rel_pts_sec[-1] - t0), 6),
            "frames_indices": indices,
        }
    eff_fps = float(temporal_meta.get("effective_sampling_fps") or 2.0)
    return {
        "total_num_frames": n,
        "fps": eff_fps,
        "duration": round((n - 1) / eff_fps, 6) if n > 1 else 0.0,
        "frames_indices": list(range(n)),
    }


def load_video_array_rgb(pack_dir: Path | str, rel_frames: list[str], expected_size: tuple[int, int]) -> np.ndarray:
    root = Path(pack_dir)
    arrs: list[np.ndarray] = []
    for rel in rel_frames:
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frame: {fp}")
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            if rgb.size != expected_size:
                raise ValueError(f"Frame size mismatch for {rel}: got {rgb.size}, expected {expected_size}")
            arrs.append(np.asarray(rgb, dtype=np.uint8))
    return np.stack(arrs, axis=0)


def build_qwen3_bnb_config(torch_module: Any, bnb_config_cls: Any) -> Any:
    """Build consistent 4-bit NF4 double-quantization config (FP16 compute for T4)."""
    return bnb_config_cls(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch_module.float16,
    )


def load_qwen3_model_and_processor(
    model_id: str = MODEL_ID_DEFAULT,
    revision: str | None = None,
    attn_implementation: str = "sdpa",
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen3-VL-4B-Instruct in 4-bit NF4 strictly on single CUDA GPU (no silent offload)."""
    import torch
    from huggingface_hub import HfApi
    from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU unavailable. Select Runtime > Change runtime type > GPU.")

    if not revision:
        revision = HfApi().model_info(model_id).sha
    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(model_id, revision=revision, trust_remote_code=False)
    qcfg = build_qwen3_bnb_config(torch, BitsAndBytesConfig)
    used_attn = attn_implementation
    try:
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=qcfg,
            device_map={"": 0},
            trust_remote_code=False,
            attn_implementation=attn_implementation,
        )
    except Exception:
        used_attn = "eager"
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_id,
            revision=revision,
            quantization_config=qcfg,
            device_map={"": 0},
            trust_remote_code=False,
            attn_implementation="eager",
        )
    model.eval()
    load_sec = round(time.perf_counter() - t0, 3)

    # Verify GPU-resident (zero silent CPU/disk offload)
    hf_map = getattr(model, "hf_device_map", {}) or {}
    offloaded = [k for k, v in hf_map.items() if str(v) in ("cpu", "disk")]
    if offloaded:
        raise RuntimeError(f"Silent CPU/disk offloading detected for modules: {offloaded[:5]}")

    quant_modules = sum(1 for m in model.modules() if "Linear4bit" in type(m).__name__)
    alloc_mib = round(float(torch.cuda.memory_allocated(0)) / (1024 ** 2), 2)
    resv_mib = round(float(torch.cuda.memory_reserved(0)) / (1024 ** 2), 2)
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    return model, processor, {
        "model_id": model_id,
        "model_revision": revision,
        "quantization": "4bit_nf4_double_quant_fp16_compute",
        "quantized_linear4bit_modules": quant_modules,
        "attn_implementation": used_attn,
        "supports_logits_to_keep": "logits_to_keep" in fwd_params,
        "load_sec": load_sec,
        "gpu_alloc_after_load_mib": alloc_mib,
        "gpu_resv_after_load_mib": resv_mib,
        "processor_class": type(processor).__name__,
        "video_processor_class": type(getattr(processor, "video_processor", None)).__name__,
    }


def _to_int_list(t: Any) -> list[int]:
    val = t.tolist() if hasattr(t, "tolist") else list(t)
    if val and isinstance(val[0], list):
        val = val[0]
    return [int(x) for x in val]


def to_processor_video_metadata(meta_dict: dict[str, Any]) -> Any:
    """Convert metadata dict to transformers VideoMetadata (attribute access for Qwen3VLProcessor)."""
    kwargs = {
        "total_num_frames": int(meta_dict["total_num_frames"]),
        "fps": float(meta_dict["fps"]),
        "duration": float(meta_dict["duration"]) if meta_dict.get("duration") is not None else None,
        "frames_indices": [int(i) for i in meta_dict["frames_indices"]],
    }
    try:
        from transformers.video_utils import VideoMetadata
        return VideoMetadata(**kwargs)
    except Exception:
        import types
        return types.SimpleNamespace(**kwargs)


def extract_prompt_timestamps(processor: Any, inputs: dict[str, Any]) -> list[float]:
    """Extract numeric <X.X seconds> timestamps rendered into the Qwen3 prompt."""
    import re
    ids = _to_int_list(inputs["input_ids"])
    decoded = processor.tokenizer.decode(ids, skip_special_tokens=False)
    return [float(m) for m in re.findall(r"<([0-9]+(?:\.[0-9]+)?)\s+seconds>", decoded)]


def expected_pair_midpoint_timestamps(rel_pts_sec: list[float], merge_size: int = 2) -> list[float]:
    """Expected Qwen3 temporal-patch midpoint timestamps rounded to 0.1s."""
    t0 = float(rel_pts_sec[0])
    rel = [float(t) - t0 for t in rel_pts_sec]
    return [round((rel[i] + rel[i + merge_size - 1]) / 2.0, 1) for i in range(0, len(rel), merge_size)]


def prepare_inputs_for_call(
    processor: Any,
    record: dict[str, Any],
    pack_dir: Path | str,
    *,
    include_frames: bool = True,
    text_suffix: str = "",
) -> dict[str, Any]:
    """Render official Qwen3 chat template & process pre-sampled frames with explicit VideoMetadata."""
    if include_frames:
        messages = [
            {"role": "system", "content": record["system_prompt"]},
            {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": record["user_prompt"]}]},
        ]
    else:
        messages = [
            {"role": "system", "content": record["system_prompt"]},
            {"role": "user", "content": record["user_prompt"]},
        ]
    rendered = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if text_suffix:
        rendered = rendered + text_suffix

    if not include_frames:
        return dict(processor(text=[rendered], padding=False, return_tensors="pt"))

    w, h = int(record["resolution"][0]), int(record["resolution"][1])
    varr = load_video_array_rgb(pack_dir, record["frames"], (w, h))
    tm = record["temporal_metadata"]
    vmeta_obj = to_processor_video_metadata(build_video_metadata(tm, tm.get("frame_pts_sec")))
    # Always pass video_metadata explicitly: Qwen3VLProcessor hides it behind **kwargs
    # (inspect.signature would miss it and silently fall back to fps=24 uniform timestamps!).
    return dict(
        processor(
            text=[rendered],
            videos=[varr],
            video_metadata=[vmeta_obj],
            padding=False,
            return_tensors="pt",
            do_sample_frames=False,
        )
    )


def inspect_processed_video(inputs: dict[str, Any], record: dict[str, Any], processor: Any, model: Any = None) -> dict[str, Any]:
    ids = _to_int_list(inputs["input_ids"])
    cfg = getattr(model, "config", model) if model is not None else None
    vcfg = getattr(cfg, "vision_config", None) if cfg is not None else None
    tok = getattr(processor, "tokenizer", None)
    vtok = getattr(cfg, "video_token_id", None) if cfg is not None else None
    if vtok is None and tok is not None:
        vtok = tok.convert_tokens_to_ids("<|video_pad|>")
    vtok = int(vtok) if vtok is not None and vtok >= 0 else -1
    merge_sz = int(getattr(vcfg, "spatial_merge_size", 2) or 2)
    t_patch = int(getattr(vcfg, "temporal_patch_size", 2) or 2)
    patch_sz = int(getattr(vcfg, "patch_size", 16) or 16)

    g = np.asarray(inputs["video_grid_thw"].detach().cpu().numpy() if hasattr(inputs["video_grid_thw"], "detach") else inputs["video_grid_thw"])
    tg, hg, wg = int(g[0, 0]), int(g[0, 1]), int(g[0, 2])
    proc_h = hg * patch_sz
    proc_w = wg * patch_sz
    vis_toks = (tg * hg * wg) // (merge_sz ** 2)
    vtok_count = sum(1 for x in ids if vtok >= 0 and x == vtok)
    if vtok >= 0 and vtok_count != vis_toks:
        raise ValueError(f"Placeholder mismatch for {record['input_id']}: {vtok_count} != {vis_toks}")
    if tg * t_patch != int(record["num_frames"]):
        raise ValueError(
            f"Temporal frame mismatch for {record['input_id']}: "
            f"grid_t={tg}*t_patch={t_patch}={tg * t_patch} != {record['num_frames']}"
        )
    return {
        "orig_thw": [int(record["num_frames"]), int(record["resolution"][1]), int(record["resolution"][0])],
        "processed_thw": [tg * t_patch, proc_h, proc_w],
        "video_grid_thw": [tg, hg, wg],
        "processed_pixels_per_frame": proc_h * proc_w,
        "visual_token_count": vtok_count if vtok >= 0 else vis_toks,
        "prompt_token_count": len(ids),
        "patch_size": patch_sz,
        "spatial_merge_size": merge_sz,
        "temporal_patch_size": t_patch,
    }


def score_logits(next_logits_1d: Any, choice_tids: dict[str, int], allowed: list[str]) -> dict[str, Any]:
    vec = next_logits_1d.detach().float().cpu().numpy().reshape(-1) if hasattr(next_logits_1d, "detach") else np.asarray(next_logits_1d, dtype=np.float32).reshape(-1)
    if vec.size == 0 or not np.all(np.isfinite(vec)):
        raise ValueError("Empty or non-finite next-token logits")
    raw = {ch: float(vec[int(choice_tids[ch])]) for ch in allowed}
    arr = np.asarray([raw[ch] for ch in allowed], dtype=np.float64)
    ex = np.exp(arr - np.max(arr))
    probs = ex / np.sum(ex)
    norm = {ch: float(p) for ch, p in zip(allowed, probs)}
    pred_l = allowed[int(np.argmax(probs))]
    sp = sorted(probs.tolist(), reverse=True)
    sl = sorted(raw.values(), reverse=True)
    ent = float(max(0.0, -sum(p * math.log(p) for p in probs if p > 0.0)))
    top_tid = int(np.argmax(vec))
    return {
        "raw_choice_logits": raw,
        "normalized_choice_scores": norm,
        "predicted_letter": pred_l,
        "predicted_stance": STANCE_MAP[pred_l],
        "prob_margin": float(sp[0] - sp[1]) if len(sp) >= 2 else float(sp[0]),
        "logit_margin": float(sl[0] - sl[1]) if len(sl) >= 2 else 0.0,
        "entropy": ent,
        "unconstrained_top_token_id": top_tid,
        "unconstrained_top_in_allowed": top_tid in {int(choice_tids[c]) for c in allowed},
    }


def verify_choice_boundaries(
    processor: Any,
    sample_record: dict[str, Any],
    pack_dir: Path | str,
    *,
    include_frames: bool = True,
) -> dict[str, int]:
    base_in = prepare_inputs_for_call(processor, sample_record, pack_dir, include_frames=include_frames, text_suffix="")
    base_ids = _to_int_list(base_in["input_ids"])
    tids: dict[str, int] = {}
    seen: set[int] = set()
    for ch in sample_record["allowed_choices"]:
        ext_in = prepare_inputs_for_call(processor, sample_record, pack_dir, include_frames=include_frames, text_suffix=ch)
        ext_ids = _to_int_list(ext_in["input_ids"])
        if len(ext_ids) != len(base_ids) + 1 or ext_ids[:-1] != base_ids:
            raise ValueError(f"Choice boundary check failed for {sample_record['input_id']} letter {ch!r}")
        tid = int(ext_ids[-1])
        if tid in seen:
            raise ValueError(f"Duplicate token ID {tid} across choices")
        seen.add(tid)
        tids[ch] = tid
    return tids


def execute_call_with_oom_recovery(
    model: Any,
    processor: Any,
    record: dict[str, Any],
    pack_dir: Path | str,
    choice_tids: dict[str, int],
    *,
    include_frames: bool = True,
    supports_logits_to_keep: bool = True,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Run one single-turn forward pass with structured OOM recovery (never silently resizes)."""
    t0 = time.perf_counter()
    if torch_module is None:
        import torch as torch_module  # type: ignore[no-redef]
    use_cuda = bool(getattr(torch_module, "cuda", None) and torch_module.cuda.is_available())
    try:
        tp0 = time.perf_counter()
        raw_in = prepare_inputs_for_call(processor, record, pack_dir, include_frames=include_frames)
        vdiag = inspect_processed_video(raw_in, record, processor, model=model) if include_frames else {
            "prompt_token_count": len(_to_int_list(raw_in["input_ids"])),
            "visual_token_count": 0,
            "video_grid_thw": None,
            "processed_thw": None,
            "processed_pixels_per_frame": 0,
        }
        proc_sec = time.perf_counter() - tp0
        dev_in = {}
        for k, v in raw_in.items():
            if hasattr(v, "to") and use_cuda:
                dev_in[k] = v.to(device="cuda:0", dtype=torch_module.float16) if (hasattr(v, "is_floating_point") and v.is_floating_point()) else v.to(device="cuda:0")
            else:
                dev_in[k] = v
        dev_in["use_cache"] = False
        if supports_logits_to_keep:
            dev_in["logits_to_keep"] = 1
        if use_cuda:
            torch_module.cuda.reset_peak_memory_stats(0)
            torch_module.cuda.synchronize(0)
        tf0 = time.perf_counter()
        ctx = torch_module.inference_mode() if hasattr(torch_module, "inference_mode") else torch_module.no_grad()
        with ctx:
            out = model(**dev_in)
        if use_cuda:
            torch_module.cuda.synchronize(0)
        fwd_sec = time.perf_counter() - tf0
        peak_a = float(torch_module.cuda.max_memory_allocated(0)) / (1024 ** 2) if use_cuda else 0.0
        peak_r = float(torch_module.cuda.max_memory_reserved(0)) / (1024 ** 2) if use_cuda else 0.0
        logits = getattr(out, "logits", out["logits"] if isinstance(out, dict) else None)
        scored = score_logits(logits[0, -1, :], choice_tids, record["allowed_choices"])
        del raw_in, dev_in, out
        if use_cuda:
            torch_module.cuda.empty_cache()
        return {
            "input_id": record["input_id"],
            "case_opaque_id": record["case_opaque_id"],
            "config_id": record["config_id"],
            "status": "OK",
            "choice_token_ids": choice_tids,
            **scored,
            **vdiag,
            "preprocessing_sec": round(proc_sec, 4),
            "forward_sec": round(fwd_sec, 4),
            "total_call_sec": round(time.perf_counter() - t0, 4),
            "peak_allocated_mib": round(peak_a, 2),
            "peak_reserved_mib": round(peak_r, 2),
            "error": "",
        }
    except Exception as exc:
        if "out of memory" in str(exc).lower() or type(exc).__name__ == "OutOfMemoryError":
            if use_cuda:
                torch_module.cuda.empty_cache()
            return {
                "input_id": record["input_id"],
                "case_opaque_id": record["case_opaque_id"],
                "config_id": record["config_id"],
                "status": "OOM_EXCLUDED",
                "error": str(exc)[:300],
                "total_call_sec": round(time.perf_counter() - t0, 4),
            }
        raise


def load_resume_records(run_dir: Path | str, expected_fingerprint: str) -> dict[str, dict[str, Any]]:
    rdir = Path(run_dir)
    mp = rdir / "run_manifest.json"
    if mp.is_file():
        m = json.loads(mp.read_text(encoding="utf-8"))
        if m.get("run_fingerprint") != expected_fingerprint:
            raise RuntimeError(
                f"Incompatible resume fingerprint for {rdir}: saved={m.get('run_fingerprint')} != current={expected_fingerprint}. Use a new RUN_ID."
            )
    completed: dict[str, dict[str, Any]] = {}
    rsub = rdir / "records"
    if rsub.is_dir():
        for fp in sorted(rsub.iterdir()):
            if not fp.is_file() or fp.suffix != ".json" or fp.name.endswith(".tmp"):
                continue
            try:
                obj = json.loads(fp.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Corrupt record file detected during resume: {fp} ({exc})") from exc
            iid = obj["input_id"]
            if obj.get("status") in ("OK", "OOM_EXCLUDED"):
                completed[iid] = obj
    return completed


def save_record(run_dir: Path | str, rec: dict[str, Any]) -> Path:
    dst = Path(run_dir) / "records" / f"{rec['input_id']}.json"
    atomic_write_json(dst, rec)
    return dst


def freeze_run_artifacts(
    run_dir: Path | str,
    records_by_id: dict[str, dict[str, Any]],
    manifest_base: dict[str, Any],
    ordered_ids: list[str],
    excluded_configs: list[str] | None = None,
) -> dict[str, Any]:
    rdir = Path(run_dir)
    ordered = [records_by_id[i] for i in ordered_ids if i in records_by_id]
    jsonl_bytes = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in ordered).encode("utf-8")
    preds_sha = atomic_write_bytes(rdir / "predictions.jsonl", jsonl_bytes)

    ok_n = sum(1 for r in ordered if r.get("status") == "OK")
    oom_n = sum(1 for r in ordered if r.get("status") == "OOM_EXCLUDED")
    manifest = {
        **manifest_base,
        "updated_at_utc": utc_now_iso(),
        "total_planned": len(ordered_ids),
        "completed_ok": ok_n,
        "oom_excluded": oom_n,
        "excluded_configs": sorted(set(excluded_configs or [])),
        "predictions_sha256": preds_sha,
        "complete": (ok_n + oom_n) == len(ordered_ids) and ok_n > 0,
    }
    atomic_write_json(rdir / "run_manifest.json", manifest)
    chk_lines = [
        f"{sha256_file(rdir / fn)}  {fn}"
        for fn in ("run_manifest.json", "predictions.jsonl")
    ]
    if (rdir / "records").is_dir():
        for rp in sorted((rdir / "records").glob("*.json")):
            chk_lines.append(f"{sha256_file(rp)}  records/{rp.name}")
    atomic_write_bytes(rdir / "checksums.sha256", ("\n".join(chk_lines) + "\n").encode("utf-8"))
    return manifest
