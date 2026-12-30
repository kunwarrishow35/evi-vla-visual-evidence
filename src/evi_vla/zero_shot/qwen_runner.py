"""Qwen2.5-VL-3B inference, visual tensor validation, and assistant-boundary scoring.

All heavy ML imports (``torch``, ``transformers``, ``huggingface_hub``) are lazy so
CPU-only tests and planning tools never require GPU libraries or downloads.
"""
from __future__ import annotations

import hashlib
import inspect
import math
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .plan import DEFAULT_MODEL_ID, NOMINAL_FPS, ExperimentCall

TARGET_TRANSFORMERS_VERSION = "4.57.1"


def collect_runtime_info() -> dict[str, Any]:
    """Collect hardware, disk, Python, and installed ML package diagnostics without downloading."""
    import sys

    du = shutil.disk_usage("/" if platform.system() != "Windows" else str(Path.cwd()))
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "disk_free_gib": round(du.free / (1024 ** 3), 2),
        "disk_total_gib": round(du.total / (1024 ** 3), 2),
        "cuda_available": False,
        "gpu_name": None,
        "compute_capability": None,
        "vram_total_gib": None,
        "vram_free_gib": None,
        "versions": {
            "numpy": getattr(np, "__version__", "unknown"),
            "pillow": getattr(Image, "__version__", "unknown"),
        },
    }
    try:
        import PIL

        info["versions"]["pillow"] = getattr(PIL, "__version__", info["versions"]["pillow"])
    except Exception:
        pass

    for pkg in ("torch", "torchvision", "transformers", "accelerate", "safetensors", "huggingface_hub"):
        try:
            mod = __import__(pkg)
            info["versions"][pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            info["versions"][pkg] = "NOT_INSTALLED"

    if info["versions"].get("torch") not in (None, "NOT_INSTALLED"):
        import torch

        info["cuda_build"] = getattr(torch.version, "cuda", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            info["gpu_name"] = props.name
            info["compute_capability"] = f"{props.major}.{props.minor}"
            info["vram_total_gib"] = round(total_b / (1024 ** 3), 2)
            info["vram_free_gib"] = round(free_b / (1024 ** 3), 2)
    return info


def resolve_immutable_revision(model_id: str = DEFAULT_MODEL_ID, pinned_revision: str | None = None) -> str:
    """Resolve and return the immutable Hugging Face commit SHA (reusing pinned revision on resume)."""
    if pinned_revision and len(pinned_revision) == 40:
        return pinned_revision
    from huggingface_hub import HfApi

    api = HfApi()
    try:
        model_info = api.model_info(model_id)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to resolve immutable Hugging Face revision for {model_id!r}. "
            f"Check network connectivity and model availability. Detail: {exc}"
        ) from exc
    sha = getattr(model_info, "sha", None)
    if not sha or not isinstance(sha, str):
        raise RuntimeError(f"Hub model_info for {model_id!r} returned invalid revision: {sha!r}")
    return sha


def build_qwen_messages(call: ExperimentCall) -> list[dict[str, Any]]:
    """Build single-turn chat messages (no history, single video block when visual)."""
    if call.include_frames:
        user_content: Any = [
            {"type": "video"},
            {"type": "text", "text": call.user_prompt},
        ]
    else:
        user_content = call.user_prompt
    return [
        {"role": "system", "content": call.system_prompt},
        {"role": "user", "content": user_content},
    ]


def load_video_array_rgb(pack_dir: Path | str, frame_rel_paths: tuple[str, ...] | list[str]) -> dict[str, Any]:
    """Load 8 ordered RGB JPEGs directly into an unambiguous ``(T, H, W, C)`` uint8 numpy array."""
    root = Path(pack_dir)
    if len(frame_rel_paths) != 8:
        raise ValueError(f"Expected exactly 8 frame paths, got {len(frame_rel_paths)}")
    frames: list[np.ndarray] = []
    jpeg_hashes: list[str] = []
    for rel in frame_rel_paths:
        fp = root / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Missing frame image: {fp}")
        jpeg_hashes.append(hashlib.sha256(fp.read_bytes()).hexdigest())
        with Image.open(fp) as im:
            rgb = im.convert("RGB")
            if rgb.size != (448, 252):
                raise ValueError(f"Unexpected frame dimensions for {rel}: {rgb.size}")
            arr = np.asarray(rgb, dtype=np.uint8)
        frames.append(arr)
    video = np.stack(frames, axis=0)  # (8, 252, 448, 3) THWC RGB
    if video.shape != (8, 252, 448, 3):
        raise ValueError(f"Unexpected stacked video shape: {video.shape}")
    return {
        "video": video,
        "frame_jpeg_sha256": jpeg_hashes,
        "video_source_sha256": hashlib.sha256("".join(jpeg_hashes).encode("utf-8")).hexdigest(),
    }


def detect_video_processor_kwargs(processor: Any, *, fps: float = NOMINAL_FPS) -> dict[str, Any]:
    """Inspect processor/video_processor signature and return explicit non-resampling video kwargs."""
    proc_sig = inspect.signature(processor.__call__)
    vp = getattr(processor, "video_processor", None)
    vp_params: set[str] = set()
    if vp is not None:
        try:
            vp_params = set(inspect.signature(vp.preprocess).parameters.keys())
        except (TypeError, ValueError):
            vp_params = set()
    all_params = set(proc_sig.parameters.keys()) | vp_params
    has_var_kw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in proc_sig.parameters.values()
    )
    kwargs: dict[str, Any] = {}
    if "fps" in all_params or has_var_kw:
        kwargs["fps"] = float(fps)
    if "do_sample_frames" in all_params or has_var_kw:
        kwargs["do_sample_frames"] = False
    return kwargs


def _to_int_list(tensor_or_list: Any) -> list[int]:
    if hasattr(tensor_or_list, "tolist"):
        val = tensor_or_list.tolist()
    else:
        val = list(tensor_or_list)
    if val and isinstance(val[0], list):
        if len(val) != 1:
            raise ValueError(f"Expected batch size 1, got batch size {len(val)}")
        val = val[0]
    return [int(x) for x in val]


def _tensor_digest(t: Any) -> str:
    """Compute a compact SHA-256 fingerprint of a tensor/ndarray without printing values."""
    if hasattr(t, "detach"):
        arr = t.detach().cpu().contiguous().numpy()
    else:
        arr = np.ascontiguousarray(t)
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("utf-8"))
    h.update(str(arr.dtype).encode("utf-8"))
    h.update(arr.tobytes())
    return h.hexdigest()


def _get_vision_config_params(model_or_config: Any, processor: Any) -> dict[str, int]:
    """Read video_token_id, image_token_id, temporal_patch_size, and spatial_merge_size cleanly."""
    cfg = getattr(model_or_config, "config", model_or_config) if model_or_config is not None else None
    vcfg = getattr(cfg, "vision_config", None) if cfg is not None else None
    tok = getattr(processor, "tokenizer", None)
    vp = getattr(processor, "video_processor", None)

    video_token_id = getattr(cfg, "video_token_id", None) if cfg is not None else None
    if video_token_id is None and tok is not None:
        video_token_id = tok.convert_tokens_to_ids("<|video_pad|>")
    image_token_id = getattr(cfg, "image_token_id", None) if cfg is not None else None
    if image_token_id is None and tok is not None:
        image_token_id = tok.convert_tokens_to_ids("<|image_pad|>")

    temporal_patch_size = (
        getattr(vcfg, "temporal_patch_size", None)
        or getattr(vp, "temporal_patch_size", None)
        or 2
    )
    spatial_merge_size = (
        getattr(vcfg, "spatial_merge_size", None)
        or getattr(vp, "merge_size", None)
        or 2
    )
    return {
        "video_token_id": int(video_token_id) if video_token_id is not None and video_token_id >= 0 else -1,
        "image_token_id": int(image_token_id) if image_token_id is not None and image_token_id >= 0 else -1,
        "temporal_patch_size": int(temporal_patch_size),
        "spatial_merge_size": int(spatial_merge_size),
    }


def run_processor_for_call(
    processor: Any,
    call: ExperimentCall,
    pack_dir: Path | str,
    *,
    text_suffix: str = "",
    fps: float = NOMINAL_FPS,
    preloaded_video: np.ndarray | None = None,
) -> tuple[dict[str, Any], str]:
    """Render chat template and execute one processor pass matching exact visual/text modality."""
    messages = build_qwen_messages(call)
    rendered_text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    if text_suffix:
        rendered_text = rendered_text + text_suffix

    if call.include_frames:
        if preloaded_video is None:
            video_arr = load_video_array_rgb(pack_dir, call.frame_rel_paths)["video"]
        else:
            video_arr = preloaded_video
        video_kwargs = detect_video_processor_kwargs(processor, fps=fps)
        try:
            inputs = processor(
                text=[rendered_text],
                videos=[video_arr],
                padding=False,
                return_tensors="pt",
                **video_kwargs,
            )
        except TypeError as exc:
            raise RuntimeError(
                f"Processor call failed with video_kwargs={video_kwargs}. "
                f"Check transformers=={TARGET_TRANSFORMERS_VERSION} API compatibility. Detail: {exc}"
            ) from exc
    else:
        inputs = processor(
            text=[rendered_text],
            padding=False,
            return_tensors="pt",
        )
    return dict(inputs), rendered_text


def inspect_and_validate_inputs(
    inputs: dict[str, Any],
    call: ExperimentCall,
    processor: Any,
    model_or_config: Any = None,
) -> dict[str, Any]:
    """Verify visual tensors, grid consistency, expanded placeholders, and text-only purity."""
    if "input_ids" not in inputs:
        raise ValueError(f"Processor output missing 'input_ids' for {call.call_key}")
    ids = _to_int_list(inputs["input_ids"])
    vparams = _get_vision_config_params(model_or_config, processor)
    vtok = vparams["video_token_id"]
    itok = vparams["image_token_id"]
    t_patch = vparams["temporal_patch_size"]
    merge_sz = vparams["spatial_merge_size"]

    video_tok_count = sum(1 for x in ids if vtok >= 0 and x == vtok)
    image_tok_count = sum(1 for x in ids if itok >= 0 and x == itok)

    if not call.include_frames:
        for bad_key in ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"):
            if bad_key in inputs and inputs[bad_key] is not None:
                raise ValueError(f"Text-only call {call.call_key} unexpectedly produced tensor {bad_key!r}")
        if video_tok_count > 0 or image_tok_count > 0:
            raise ValueError(
                f"Text-only call {call.call_key} contains visual placeholders "
                f"(video={video_tok_count}, image={image_tok_count})"
            )
        return {
            "prompt_token_count": len(ids),
            "visual_token_count": 0,
            "video_grid_thw": None,
            "temporal_patch_size": t_patch,
            "spatial_merge_size": merge_sz,
            "pixel_values_videos_shape": None,
            "second_per_grid_ts": None,
            "visual_tensor_digest": None,
        }

    # Visual call validations
    if image_tok_count > 0:
        raise ValueError(f"Video call {call.call_key} unexpectedly contains image placeholders: {image_tok_count}")
    if "pixel_values_videos" not in inputs or inputs["pixel_values_videos"] is None:
        raise ValueError(f"Visual call {call.call_key} missing 'pixel_values_videos'")
    if "video_grid_thw" not in inputs or inputs["video_grid_thw"] is None:
        raise ValueError(f"Visual call {call.call_key} missing 'video_grid_thw'")

    pv = inputs["pixel_values_videos"]
    pv_shape = tuple(int(d) for d in pv.shape)
    if len(pv_shape) == 0 or any(d <= 0 for d in pv_shape):
        raise ValueError(f"Empty pixel_values_videos tensor for {call.call_key}: {pv_shape}")
    if hasattr(pv, "detach"):
        arr_check = pv.detach().cpu().numpy()
    else:
        arr_check = np.asarray(pv)
    if not np.all(np.isfinite(arr_check)):
        raise ValueError(f"Non-finite values in pixel_values_videos for {call.call_key}")

    grid_raw = inputs["video_grid_thw"]
    grid_np = np.asarray(grid_raw.detach().cpu().numpy() if hasattr(grid_raw, "detach") else grid_raw)
    if grid_np.shape != (1, 3):
        raise ValueError(f"Expected video_grid_thw shape (1, 3) for {call.call_key}, got {grid_np.shape}")
    t_grid, h_grid, w_grid = (int(grid_np[0, 0]), int(grid_np[0, 1]), int(grid_np[0, 2]))
    expected_frames_ingested = t_grid * t_patch
    if expected_frames_ingested != 8:
        raise ValueError(
            f"Temporal frame count mismatch for {call.call_key}: "
            f"t_grid={t_grid} * temporal_patch_size={t_patch} = {expected_frames_ingested} != 8 "
            f"(processor may have resampled frames!)"
        )
    if (h_grid * w_grid) % (merge_sz ** 2) != 0:
        raise ValueError(
            f"Grid ({t_grid},{h_grid},{w_grid}) not divisible by merge_size^2={merge_sz ** 2} "
            f"for {call.call_key}"
        )
    expected_visual_tokens = (t_grid * h_grid * w_grid) // (merge_sz ** 2)
    if vtok >= 0 and video_tok_count != expected_visual_tokens:
        raise ValueError(
            f"Expanded video placeholder mismatch for {call.call_key}: "
            f"actual={video_tok_count}, expected={expected_visual_tokens} from grid=({t_grid},{h_grid},{w_grid}), "
            f"merge_size={merge_sz}"
        )

    spgt = inputs.get("second_per_grid_ts")
    spgt_val = None
    if spgt is not None:
        spgt_np = np.asarray(spgt.detach().cpu().numpy() if hasattr(spgt, "detach") else spgt)
        spgt_val = [float(x) for x in spgt_np.reshape(-1).tolist()]

    return {
        "prompt_token_count": len(ids),
        "visual_token_count": video_tok_count if vtok >= 0 else expected_visual_tokens,
        "video_grid_thw": [t_grid, h_grid, w_grid],
        "temporal_patch_size": t_patch,
        "spatial_merge_size": merge_sz,
        "pixel_values_videos_shape": list(pv_shape),
        "second_per_grid_ts": spgt_val,
        "visual_tensor_digest": _tensor_digest(pv),
    }


def verify_all_token_boundaries(
    processor: Any,
    calls: list[ExperimentCall],
    pack_dir: Path | str,
    *,
    model_or_config: Any = None,
    fps: float = NOMINAL_FPS,
) -> dict[str, Any]:
    """Verify single-token assistant boundary for EVERY call and allowed letter choice."""
    token_map: dict[str, dict[str, int]] = {}
    preflight_rows: list[dict[str, Any]] = []
    visual_digests: dict[str, str] = {}
    source_hashes: dict[str, str] = {}
    tok = getattr(processor, "tokenizer", processor)

    for call in calls:
        preloaded = None
        src_sha = None
        if call.include_frames:
            vinfo = load_video_array_rgb(pack_dir, call.frame_rel_paths)
            preloaded = vinfo["video"]
            src_sha = vinfo["video_source_sha256"]
            source_hashes[call.call_key] = src_sha

        base_inputs, _ = run_processor_for_call(
            processor, call, pack_dir, text_suffix="", fps=fps, preloaded_video=preloaded
        )
        diag = inspect_and_validate_inputs(base_inputs, call, processor, model_or_config=model_or_config)
        base_ids = _to_int_list(base_inputs["input_ids"])

        choice_ids: dict[str, int] = {}
        seen_ids: dict[int, str] = {}
        for ch in call.allowed_choices:
            ext_inputs, _ = run_processor_for_call(
                processor, call, pack_dir, text_suffix=ch, fps=fps, preloaded_video=preloaded
            )
            ext_ids = _to_int_list(ext_inputs["input_ids"])
            if len(ext_ids) != len(base_ids) + 1:
                piece_info = tok.decode(ext_ids[len(base_ids):]) if hasattr(tok, "decode") else "?"
                raise ValueError(
                    f"Choice boundary check FAILED (not +1 token) for condition={call.condition}, "
                    f"sample_id={call.sample_id}, choice={ch!r}: base_len={len(base_ids)}, "
                    f"ext_len={len(ext_ids)}, delta={ext_ids[len(base_ids):]!r}, decoded={piece_info!r}"
                )
            if ext_ids[:-1] != base_ids:
                raise ValueError(
                    f"Choice boundary check FAILED (prefix mismatch) for condition={call.condition}, "
                    f"sample_id={call.sample_id}, choice={ch!r}"
                )
            tid = int(ext_ids[-1])
            if tid in seen_ids:
                raise ValueError(
                    f"Choice boundary check FAILED (duplicate token ID {tid}) for "
                    f"condition={call.condition}, sample_id={call.sample_id}: "
                    f"{seen_ids[tid]!r} and {ch!r}"
                )
            seen_ids[tid] = ch
            choice_ids[ch] = tid

        token_map[call.call_key] = choice_ids
        if diag["visual_tensor_digest"] is not None:
            visual_digests[call.call_key] = diag["visual_tensor_digest"]
        preflight_rows.append({
            "call_key": call.call_key,
            "condition": call.condition,
            "sample_id": call.sample_id,
            "include_frames": call.include_frames,
            "allowed_choices": list(call.allowed_choices),
            "choice_token_ids": choice_ids,
            **diag,
        })

    # Verify visual tensors differ whenever underlying JPEG hashes differ
    by_src: dict[str, set[str]] = {}
    digest_to_srcs: dict[str, set[str]] = {}
    for ck, src_sha in source_hashes.items():
        vd = visual_digests[ck]
        by_src.setdefault(src_sha, set()).add(vd)
        digest_to_srcs.setdefault(vd, set()).add(src_sha)
    colliding = {vd: sorted(srcs) for vd, srcs in digest_to_srcs.items() if len(srcs) > 1}
    if colliding:
        raise ValueError(
            f"Accidentally identical processed visual tensors detected for distinct JPEG sequences: {colliding}"
        )

    return {
        "token_map": token_map,
        "preflight_rows": preflight_rows,
        "visual_digests": visual_digests,
        "source_hashes": source_hashes,
        "checked_calls": len(calls),
        "all_boundaries_ok": True,
        "distinct_visual_tensors": len(set(visual_digests.values())),
        "distinct_source_sequences": len(set(source_hashes.values())),
    }


def score_next_token_logits(
    next_logits_1d: Any,
    choice_token_ids: dict[str, int],
    allowed_choices: tuple[str, ...] | list[str],
) -> dict[str, Any]:
    """Compute exact FP32 conditional softmax over allowed choice token logits only."""
    if hasattr(next_logits_1d, "detach"):
        vec = next_logits_1d.detach().float().cpu().numpy().reshape(-1)
    else:
        vec = np.asarray(next_logits_1d, dtype=np.float32).reshape(-1)

    if vec.size == 0:
        raise ValueError("Empty next-token logit vector")
    if not np.all(np.isfinite(vec)):
        raise ValueError("Non-finite (NaN/Inf) value detected in next-token logit vector")

    raw_logits: dict[str, float] = {}
    cand_vals: list[float] = []
    for ch in allowed_choices:
        tid = int(choice_token_ids[ch])
        if tid < 0 or tid >= vec.size:
            raise ValueError(f"Choice {ch!r} token ID {tid} out of vocab bounds [0, {vec.size})")
        lv = float(vec[tid])
        if not math.isfinite(lv):
            raise ValueError(f"Non-finite logit for choice {ch!r}: {lv!r}")
        raw_logits[ch] = lv
        cand_vals.append(lv)

    # Numerically stable FP32 softmax strictly over allowed choice letters
    arr = np.asarray(cand_vals, dtype=np.float64)
    arr_shifted = arr - np.max(arr)
    exps = np.exp(arr_shifted)
    probs = exps / np.sum(exps)
    norm_scores = {ch: float(p) for ch, p in zip(allowed_choices, probs)}

    # Deterministic argmax (tie-break by allowed_choices order)
    best_idx = int(np.argmax(probs))
    predicted_letter = str(allowed_choices[best_idx])

    sorted_probs = sorted(probs.tolist(), reverse=True)
    sorted_logits = sorted(cand_vals, reverse=True)
    top2_prob_margin = float(sorted_probs[0] - sorted_probs[1]) if len(sorted_probs) >= 2 else float(sorted_probs[0])
    top2_logit_margin = float(sorted_logits[0] - sorted_logits[1]) if len(sorted_logits) >= 2 else 0.0

    unconstrained_top_token_id = int(np.argmax(vec))
    allowed_tid_set = {int(choice_token_ids[ch]) for ch in allowed_choices}
    unconstrained_top_in_allowed = unconstrained_top_token_id in allowed_tid_set

    return {
        "raw_choice_logits": raw_logits,
        "normalized_choice_scores": norm_scores,
        "predicted_letter": predicted_letter,
        "top2_prob_margin": top2_prob_margin,
        "top2_logit_margin": top2_logit_margin,
        "unconstrained_top_token_id": unconstrained_top_token_id,
        "unconstrained_top_in_allowed": unconstrained_top_in_allowed,
    }


def load_qwen_model_and_processor(
    model_id: str,
    revision: str,
    *,
    dtype_name: str = "float16",
    attn_implementation: str = "sdpa",
) -> tuple[Any, Any, dict[str, Any]]:
    """Load Qwen2.5-VL processor & model onto a single CUDA GPU with zero silent offloading."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available. In Colab, select Runtime > Change runtime type > GPU "
            "and rerun from the beginning."
        )
    dtype = getattr(torch, dtype_name, None)
    if dtype is None:
        raise ValueError(f"Unsupported torch dtype: {dtype_name!r}")

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(
        model_id,
        revision=revision,
        trust_remote_code=False,
    )

    used_attn = attn_implementation
    try:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=dtype,
            use_safetensors=True,
            trust_remote_code=False,
            attn_implementation=attn_implementation,
        )
    except Exception as exc:
        if attn_implementation == "sdpa":
            used_attn = "eager"
            model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                revision=revision,
                torch_dtype=dtype,
                use_safetensors=True,
                trust_remote_code=False,
                attn_implementation="eager",
            )
            fallback_note = f"sdpa_failed_fallback_to_eager: {exc}"
        else:
            raise
    else:
        fallback_note = None

    model = model.to("cuda:0")
    model.eval()
    load_sec = time.perf_counter() - t0

    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    supports_logits_to_keep = "logits_to_keep" in fwd_params
    meta = {
        "model_id": model_id,
        "model_revision": revision,
        "dtype": dtype_name,
        "device": str(next(model.parameters()).device),
        "attn_implementation": used_attn,
        "attn_fallback_note": fallback_note,
        "supports_logits_to_keep": supports_logits_to_keep,
        "load_sec": round(load_sec, 3),
    }
    return model, processor, meta


def _move_inputs_to_device(inputs: dict[str, Any], device: str, float_dtype: Any) -> dict[str, Any]:
    """Move tensors to target device preserving integer token IDs and grid tensors."""
    moved: dict[str, Any] = {}
    for k, v in inputs.items():
        if hasattr(v, "to"):
            if hasattr(v, "is_floating_point") and v.is_floating_point():
                moved[k] = v.to(device=device, dtype=float_dtype)
            else:
                moved[k] = v.to(device=device)
        else:
            moved[k] = v
    return moved


def execute_single_call(
    model: Any,
    processor: Any,
    call: ExperimentCall,
    pack_dir: Path | str,
    choice_token_ids: dict[str, int],
    *,
    fps: float = NOMINAL_FPS,
    supports_logits_to_keep: bool = True,
    device: str | None = None,
    float_dtype: Any = None,
    torch_module: Any = None,
) -> dict[str, Any]:
    """Execute one independent forward pass (no generation, no chat history, no KV cache)."""
    t_total_start = time.perf_counter()
    if torch_module is None:
        import torch as torch_module  # type: ignore[no-redef]

    if device is None:
        first_p = next(model.parameters(), None) if hasattr(model, "parameters") else None
        device = str(first_p.device) if first_p is not None and hasattr(first_p, "device") else "cpu"
    if float_dtype is None:
        float_dtype = getattr(torch_module, "float16", None)
    use_cuda = str(device).startswith("cuda") and bool(
        getattr(torch_module, "cuda", None) and torch_module.cuda.is_available()
    )

    t_proc_start = time.perf_counter()
    raw_inputs, _ = run_processor_for_call(processor, call, pack_dir, text_suffix="", fps=fps)
    diag = inspect_and_validate_inputs(raw_inputs, call, processor, model_or_config=model)
    proc_sec = time.perf_counter() - t_proc_start

    inputs_dev = _move_inputs_to_device(raw_inputs, device, float_dtype) if use_cuda else raw_inputs
    fwd_kwargs: dict[str, Any] = dict(inputs_dev)
    fwd_kwargs["use_cache"] = False
    if supports_logits_to_keep:
        fwd_kwargs["logits_to_keep"] = 1

    if use_cuda:
        torch_module.cuda.reset_peak_memory_stats(0)
        torch_module.cuda.synchronize(0)
    t_fwd_start = time.perf_counter()
    ctx = torch_module.inference_mode() if hasattr(torch_module, "inference_mode") else torch_module.no_grad()
    with ctx:
        outputs = model(**fwd_kwargs)
    if use_cuda:
        torch_module.cuda.synchronize(0)
    fwd_sec = time.perf_counter() - t_fwd_start

    peak_alloc_mib = (
        float(torch_module.cuda.max_memory_allocated(0)) / (1024 ** 2) if use_cuda else 0.0
    )
    peak_resv_mib = (
        float(torch_module.cuda.max_memory_reserved(0)) / (1024 ** 2) if use_cuda else 0.0
    )

    logits = getattr(outputs, "logits", outputs["logits"] if isinstance(outputs, dict) else None)
    if logits is None:
        raise ValueError(f"Model forward output missing 'logits' for {call.call_key}")
    last_logits = logits[0, -1, :]
    scored = score_next_token_logits(last_logits, choice_token_ids, call.allowed_choices)
    total_sec = time.perf_counter() - t_total_start

    return {
        "call_key": call.call_key,
        "call_index": call.call_index,
        "condition": call.condition,
        "sample_id": call.sample_id,
        "task_type": call.task_type,
        "temporal_variant": call.temporal_variant,
        "include_frames": call.include_frames,
        "prompt_version": call.prompt_version,
        "hypothesis_id": call.hypothesis_id,
        "status": "OK",
        "allowed_choices": list(call.allowed_choices),
        "choice_token_ids": {k: int(v) for k, v in choice_token_ids.items()},
        **scored,
        "image_count": 8 if call.include_frames else 0,
        "prompt_token_count": int(diag["prompt_token_count"]),
        "visual_token_count": int(diag["visual_token_count"]),
        "video_grid_thw": diag["video_grid_thw"],
        "pixel_values_videos_shape": diag["pixel_values_videos_shape"],
        "visual_tensor_digest": diag["visual_tensor_digest"],
        "processing_sec": round(proc_sec, 6),
        "forward_sec": round(fwd_sec, 6),
        "total_call_sec": round(total_sec, 6),
        "peak_allocated_mib": round(peak_alloc_mib, 3),
        "peak_reserved_mib": round(peak_resv_mib, 3),
    }


def detect_collapse_warning(records: list[dict[str, Any]], conditions: tuple[str, ...] = ("D", "E")) -> dict[str, Any]:
    """Flag single-class prediction collapse across completed visual verification calls."""
    warnings: dict[str, Any] = {}
    for cond in conditions:
        preds = [r["predicted_letter"] for r in records if r["condition"] == cond]
        unique = sorted(set(preds))
        warnings[cond] = {
            "count": len(preds),
            "unique_predictions": unique,
            "collapsed": len(preds) >= 4 and len(unique) == 1,
        }
    return warnings
