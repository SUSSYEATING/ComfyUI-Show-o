from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file as safetensors_load_file
from torchvision import transforms
from transformers import AutoTokenizer, PhiConfig, PhiForCausalLM
from transformers.cache_utils import DynamicCache

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import io

from .convrot_ops import _retie_showo2_lm_head, apply_convrot_state_dict, has_convrot_keys
from .model_patcher import (
    ShowoComponentPatcher,
    enable_comfy_weight_streaming,
    hydrate_convrot_to_quantized_tensors,
)
from .vendor.showo_v1 import (
    MAGVITv2,
    UniversalPrompting,
    create_attention_mask_for_mmu,
    create_attention_mask_predict_next,
    get_mask_chedule,
)
from .vendor.showo_v2 import Showo2Qwen2_5, WanVAE, omni_attn_mask_naive
from .vendor.showo_v2.misc import get_text_tokenizer, prepare_gen_input


# =============================================================================
# Folder Registration & Dynamic Checkpoint Discovery (Zero Hardcoded Paths)
# =============================================================================

_DEFAULT_SHOWO_DIR = Path(folder_paths.models_dir) / "showo"
if "showo" not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths["showo"] = (
        [str(_DEFAULT_SHOWO_DIR)],
        folder_paths.supported_pt_extensions,
    )


def _get_showo_roots() -> list[Path]:
    roots: list[Path] = []
    try:
        for p in folder_paths.get_folder_paths("showo"):
            pp = Path(p)
            if pp not in roots:
                roots.append(pp)
    except Exception:
        pass
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                cand = Path(p).parent / "showo"
                if cand.exists() and cand not in roots:
                    roots.append(cand)
        except Exception:
            pass
    if _DEFAULT_SHOWO_DIR not in roots:
        roots.append(_DEFAULT_SHOWO_DIR)
    return roots


def _get_diffusion_roots() -> list[Path]:
    roots: list[Path] = []
    for key in ("diffusion_models", "unet", "checkpoints"):
        try:
            for p in folder_paths.get_folder_paths(key):
                pp = Path(p)
                if pp not in roots:
                    roots.append(pp)
        except Exception:
            pass
    return roots


def _is_v2_name(name: str) -> bool:
    low = name.lower()
    return ("show-o2" in low) or ("showo2" in low)


def _is_v1_name(name: str) -> bool:
    low = name.lower()
    return (("show-o" in low) or ("showo" in low)) and not _is_v2_name(low)


def _discover_v1_models() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in _get_showo_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix in (".safetensors", ".pt", ".bin") and not _is_v2_name(item.name):
                found.setdefault(item.name, item)
            elif item.is_dir() and (item / "pytorch_model.safetensors").exists() and not _is_v2_name(item.name):
                found.setdefault(item.name, item)
    for root in _get_diffusion_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix == ".safetensors" and _is_v1_name(item.name):
                found.setdefault(item.name, item)
    return found


def _discover_v2_models() -> dict[str, Path]:
    found: dict[str, Path] = {}
    for root in _get_showo_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix in (".safetensors", ".pt", ".bin") and _is_v2_name(item.name):
                found.setdefault(item.name, item)
            elif item.is_dir() and _is_v2_name(item.name) and (
                (item / "pytorch_model.bin").exists() or (item / "pytorch_model.safetensors").exists()
            ):
                found.setdefault(item.name, item)
    for root in _get_diffusion_roots():
        if not root.exists():
            continue
        for item in sorted(root.iterdir()):
            if item.is_file() and item.suffix == ".safetensors" and _is_v2_name(item.name):
                found.setdefault(item.name, item)
    return found


def _v1_model_options() -> list[str]:
    names = sorted(_discover_v1_models().keys())
    return names if names else [
        "show-o-512x512-int8-convrot.safetensors",
        "show-o-512x512-int6-convrot.safetensors",
        "show-o-512x512-int4-convrot.safetensors",
        "show-o-512x512",
    ]


def _v2_model_options() -> list[str]:
    names = sorted(_discover_v2_models().keys())
    return names if names else [
        "show-o2-1.5B-HQ-int8-convrot.safetensors",
        "show-o2-1.5B-HQ-int6-convrot.safetensors",
        "show-o2-1.5B-HQ-int4-convrot.safetensors",
        "show-o2-1.5B-int8-convrot.safetensors",
        "show-o2-1.5B-int6-convrot.safetensors",
        "show-o2-1.5B-int4-convrot.safetensors",
        "show-o2-1.5B-HQ",
        "show-o2-1.5B",
    ]


def _find_local_aux(rel_parts: tuple[str, ...]) -> Optional[Path]:
    for root in _get_showo_roots():
        cand = root.joinpath(*rel_parts)
        if cand.exists():
            return cand
    return None


def _get_precision(precision: str) -> torch.dtype:
    if precision == "bfloat16":
        return torch.bfloat16
    if precision == "float32":
        return torch.float32
    raise ValueError(f"Unsupported precision: {precision}")


def _pil_from_comfy_image(image_tensor: torch.Tensor) -> Image.Image:
    arr = (image_tensor[0].detach().cpu().float().clamp(0.0, 1.0).numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def _comfy_image_from_nchw(images: torch.Tensor) -> torch.Tensor:
    out = ((images.detach().float() + 1.0) * 0.5).clamp_(0.0, 1.0)
    return out.permute(0, 2, 3, 1).contiguous().cpu()


def _image_transform(image: Image.Image, resolution: int) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize(resolution, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop((resolution, resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return tf(image)


def _mask_to_32x32(mask_tensor: torch.Tensor, invert_mask: bool = False) -> torch.Tensor:
    # ComfyUI MASK is [B, H, W] or [H, W] float in [0, 1]
    m = mask_tensor.detach().float()
    if m.ndim == 2:
        m = m.unsqueeze(0).unsqueeze(0)
    elif m.ndim == 3:
        m = m[:1].unsqueeze(1)
    elif m.ndim == 4:
        m = m[:1, :1]
    if invert_mask:
        m = 1.0 - m
    # Center-crop square before resizing to 32x32 to match _image_transform
    _, _, h, w = m.shape
    side = min(h, w)
    top = (h - side) // 2
    left = (w - side) // 2
    m = m[:, :, top : top + side, left : left + side]
    m32 = F.interpolate(m, size=(32, 32), mode="bicubic", align_corners=False)
    return (m32 >= 0.5).reshape(1, -1)


def _time_shift(mu: float, sigma: float, t: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(t, dtype=torch.float32)
    t_f = t.float()
    zero_mask = t_f <= 0.0
    one_mask = t_f >= 1.0
    mid_mask = ~(zero_mask | one_mask)
    out[zero_mask] = 0.0
    out[one_mask] = 1.0
    if mid_mask.any():
        t_rev = 1.0 - t_f[mid_mask]
        exp_mu = math.exp(mu)
        t_shifted = exp_mu / (exp_mu + (1.0 / t_rev - 1.0) ** sigma)
        out[mid_mask] = 1.0 - t_shifted
    return out


def _get_lin_mu(x: float, x1: float = 256.0, y1: float = 0.5, x2: float = 4096.0, y2: float = 1.15) -> float:
    m = (y2 - y1) / (x2 - x1)
    b = y1 - m * x1
    return m * x + b


def _build_showo2_timesteps(num_steps: int, do_shift: bool, time_shifting_factor: float, channels: int, device: torch.device) -> torch.Tensor:
    t = torch.linspace(0.0, 1.0, num_steps, dtype=torch.float32, device=device)
    if time_shifting_factor and time_shifting_factor > 0.0:
        t = t / (t + time_shifting_factor - time_shifting_factor * t)
    if do_shift:
        mu = _get_lin_mu(float(channels))
        t = _time_shift(mu, 1.0, t)
    return t


def _load_state_dict_file(path: Path) -> dict:
    if path.suffix == ".safetensors":
        return safetensors_load_file(str(path), device="cpu")
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(str(path), map_location="cpu", weights_only=False)


# =============================================================================
# Single-Slot Model Cache (Cleanly Frees VRAM Between Model Switches)
# =============================================================================

_CACHE: dict = {
    "key": None,
    "bundle": None,
}


def _clear_cache() -> None:
    if _CACHE["bundle"] is not None:
        _CACHE["bundle"] = None
        _CACHE["key"] = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        comfy.model_management.soft_empty_cache()


_SHOWO_V1_DEFAULT_CFG = {
    "w_clip_vit": False,
    "vocab_size": 58498,
    "llm_vocab_size": 50295,
    "codebook_size": 8192,
    "num_vq_tokens": 1024,
    "mask_token_id": 58497,
}


def _cast_offload_module(mod: torch.nn.Module, offload_device: torch.device, dtype: torch.dtype) -> None:
    try:
        from comfy.quant_ops import QuantizedTensor
    except Exception:
        QuantizedTensor = None

    def _cast_fn(t: torch.Tensor):
        if QuantizedTensor is not None and isinstance(t, QuantizedTensor):
            return t
        if t.is_floating_point() and t.dtype != dtype:
            return t.to(device=offload_device, dtype=dtype)
        return t.to(device=offload_device) if t.device != offload_device else t

    mod._apply(_cast_fn)


def _load_showo_v1(model_name: str, precision: str):
    key = ("v1", model_name, precision)
    if _CACHE["key"] == key and _CACHE["bundle"] is not None:
        return _CACHE["bundle"]

    _clear_cache()

    found = _discover_v1_models()
    if model_name not in found:
        roots_str = ", ".join(str(r) for r in _get_showo_roots())
        raise FileNotFoundError(
            f"Show-o checkpoint '{model_name}' not found. Place your `.safetensors` file (or model folder) "
            f"in ComfyUI/models/showo/ (searched: {roots_str})."
        )
    target = found[model_name]

    device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    dtype = _get_precision(precision)

    if target.is_dir():
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        weight_path = target / "pytorch_model.safetensors"
    else:
        cfg = dict(_SHOWO_V1_DEFAULT_CFG)
        weight_path = target

    # Tokenizer & PhiConfig: local models/showo/tokenizers/phi-1_5 -> HF local cache -> HF download
    local_tok = _find_local_aux(("tokenizers", "phi-1_5"))
    tok_src = str(local_tok) if local_tok is not None else "microsoft/phi-1_5"
    if local_tok is not None:
        tokenizer = AutoTokenizer.from_pretrained(tok_src, padding_side="left", local_files_only=True)
        phi_cfg = PhiConfig.from_pretrained(tok_src, local_files_only=True)
    else:
        try:
            tokenizer = AutoTokenizer.from_pretrained(tok_src, padding_side="left", local_files_only=True)
            phi_cfg = PhiConfig.from_pretrained(tok_src, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(tok_src, padding_side="left", local_files_only=False)
            phi_cfg = PhiConfig.from_pretrained(tok_src, local_files_only=False)
    uni_prompting = UniversalPrompting(
        tokenizer,
        max_text_len=128,
        special_tokens=("<|soi|>", "<|eoi|>", "<|sov|>", "<|eov|>", "<|t2i|>", "<|mmu|>", "<|t2v|>", "<|v2v|>", "<|lvg|>"),
        ignore_id=-100,
        cond_dropout_prob=0.1,
    )

    # MAGVIT-v2 visual tokenizer on CPU -> managed by ComfyUI DynamicVRAM
    local_vq = _find_local_aux(("magvitv2", "pytorch_model.safetensors"))
    if local_vq is not None:
        vq_path = local_vq
    else:
        try:
            vq_path = Path(hf_hub_download("showlab/magvitv2", "pytorch_model.safetensors", local_files_only=True))
        except Exception:
            vq_path = Path(hf_hub_download("showlab/magvitv2", "pytorch_model.safetensors", local_files_only=False))
    vq_model = MAGVITv2()
    vq_sd = _load_state_dict_file(vq_path)
    vq_model.load_state_dict(vq_sd, strict=True)
    del vq_sd
    vq_model.to(device=offload_device, dtype=torch.float32).requires_grad_(False).eval()
    enable_comfy_weight_streaming(vq_model)
    vq_patcher = ShowoComponentPatcher.create(vq_model, device, offload_device)

    # Load Show-o Phi-1.5 backbone onto CPU -> native ComfyUI DynamicVRAM + QuantizedTensor streaming
    sd = _load_state_dict_file(weight_path)
    is_convrot = has_convrot_keys(sd)
    eff_dtype = torch.bfloat16 if (is_convrot and dtype == torch.float32) else dtype

    phi_cfg.qk_layernorm = True
    phi_cfg.vocab_size = int(cfg.get("vocab_size", 58498))
    phi_cfg._attn_implementation = "sdpa"

    phi = PhiForCausalLM(phi_cfg).to(dtype=eff_dtype)
    pl = len("showo.")
    norm_sd = {k[pl:] if k.startswith("showo.") else k: v for k, v in sd.items()}
    del sd

    hydrated_fmt = hydrate_convrot_to_quantized_tensors(norm_sd, compute_dtype=eff_dtype)
    if hydrated_fmt is not None or not any(k.endswith(".comfy_quant") for k in norm_sd):
        missing, unexpected = phi.load_state_dict(norm_sd, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"Show-o v1 state dict mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        _cast_offload_module(phi, offload_device, eff_dtype)
        streamed = enable_comfy_weight_streaming(phi)
        q_info = {"mode": "comfy_dynamic_vram", "format": hydrated_fmt or str(eff_dtype), "streamed_modules": streamed}
    else:
        q_info = apply_convrot_state_dict(phi, norm_sd, dtype=eff_dtype)
        phi.to(device=offload_device)
        streamed = enable_comfy_weight_streaming(phi)
        q_info["mode"] = "comfy_kitchen_module_fallback"
        q_info["streamed_modules"] = streamed
    del norm_sd
    phi.requires_grad_(False).eval()
    phi_patcher = ShowoComponentPatcher.create(phi, device, offload_device)
    print(f"[Show-o] Loaded '{model_name}' (DynamicVRAM) -> {q_info} (dtype={eff_dtype})", flush=True)

    bundle = {
        "phi": phi,
        "phi_patcher": phi_patcher,
        "vq_model": vq_model,
        "vq_patcher": vq_patcher,
        "uni_prompting": uni_prompting,
        "cfg": cfg,
        "device": device,
        "dtype": eff_dtype,
        "q_info": q_info,
    }
    _CACHE["key"] = key
    _CACHE["bundle"] = bundle
    return bundle


# =============================================================================
# Show-o v1 Exact MaskGIT Sampler & Fast KV-Cached MMU Decoder
# =============================================================================

def _mask_by_random_topk(
    mask_len: torch.Tensor,
    probs: torch.Tensor,
    temperature: float = 1.0,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    noise = torch.zeros_like(probs).uniform_(0, 1, generator=generator)
    gumbel = -torch.log((-torch.log(noise.clamp(min=1e-20))).clamp(min=1e-20))
    confidence = torch.log(probs.clamp(min=1e-20)) + temperature * gumbel
    sorted_confidence = torch.sort(confidence, dim=-1).values
    cut_off = torch.gather(sorted_confidence, 1, mask_len.long())
    return confidence < cut_off


@torch.inference_mode()
def _sample_showo_v1_vq(
    bundle: dict,
    prompt: str,
    init_image_tokens: torch.Tensor,
    steps: int,
    guidance_scale: float,
    temperature: float,
    mask_schedule: str,
    seed: int,
) -> torch.Tensor:
    comfy.model_management.load_models_gpu([bundle["phi_patcher"]])
    phi: PhiForCausalLM = bundle["phi"]
    uni_prompting: UniversalPrompting = bundle["uni_prompting"]
    cfg = bundle["cfg"]
    device = bundle["phi_patcher"].load_device
    dtype = bundle["dtype"]

    num_vq_tokens = int(cfg.get("num_vq_tokens", 1024))
    codebook_size = int(cfg.get("codebook_size", 8192))
    mask_token_id = int(cfg.get("mask_token_id", int(cfg.get("vocab_size", 58498)) - 1))
    off = len(uni_prompting.text_tokenizer)  # 50305
    max_seq_len = 128

    input_ids, _ = uni_prompting(([prompt], init_image_tokens), "t2i_gen")
    pad_id = int(uni_prompting.sptids_dict["<|pad|>"])
    soi_id = int(uni_prompting.sptids_dict["<|soi|>"])
    eoi_id = int(uni_prompting.sptids_dict["<|eoi|>"])

    if guidance_scale > 0.0:
        uncond_ids, _ = uni_prompting(([""], init_image_tokens), "t2i_gen")
        mask_seq = torch.cat([input_ids, uncond_ids], dim=0)
        uncond_prefix = uncond_ids[:, : max_seq_len + 1]
    else:
        uncond_ids = None
        uncond_prefix = None
        mask_seq = input_ids

    bool_mask = create_attention_mask_predict_next(
        mask_seq, pad_id=pad_id, soi_id=soi_id, eoi_id=eoi_id, rm_pad_in_image=True, return_inverse_mask=False
    )
    attn_mask = torch.zeros_like(bool_mask, dtype=dtype)
    attn_mask.masked_fill_(~bool_mask, torch.finfo(dtype).min)

    schedule_fn = get_mask_chedule(mask_schedule)
    gen = torch.Generator(device=device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
    pbar = comfy.utils.ProgressBar(steps)

    cur_codes = input_ids[:, -(num_vq_tokens + 1) : -1].clone()
    cur_codes = torch.where(cur_codes == mask_token_id, mask_token_id, cur_codes - off)
    if int((cur_codes == mask_token_id).sum().item()) == 0:
        return torch.clamp(cur_codes, min=0, max=codebook_size - 1)
    cur_temp = float(temperature)
    sampled_ids = cur_codes

    for step in range(steps):
        comfy.model_management.throw_exception_if_processing_interrupted()
        unknown_map = cur_codes == mask_token_id
        if int(unknown_map.sum().item()) == 0:
            break
        if uncond_prefix is not None and guidance_scale > 0.0:
            uncond_cur = torch.cat([uncond_prefix, input_ids[:, max_seq_len + 1 :]], dim=1)
            model_in = torch.cat([input_ids, uncond_cur], dim=0)
            logits_all = phi(input_ids=model_in, attention_mask=attn_mask).logits
            cond_l, uncond_l = logits_all.chunk(2, dim=0)
            logits = (1.0 + guidance_scale) * cond_l - guidance_scale * uncond_l
        else:
            logits = phi(input_ids=input_ids, attention_mask=attn_mask).logits

        logits = logits[:, -(num_vq_tokens + 1) : -1, off : off + codebook_size]
        probs = logits.float().softmax(dim=-1)
        sampled_ids = torch.multinomial(probs.reshape(-1, probs.size(-1)), 1, generator=gen)[:, 0].view(*logits.shape[:-1])
        sampled_ids = torch.where(unknown_map, sampled_ids, cur_codes)

        ratio = float(step + 1) / float(steps)
        mask_ratio = schedule_fn(torch.tensor(ratio, device=device))
        sel_probs = torch.gather(probs, -1, sampled_ids.long().unsqueeze(-1)).squeeze(-1)
        sel_probs = torch.where(unknown_map, sel_probs, torch.finfo(sel_probs.dtype).max)
        mask_len = torch.floor(num_vq_tokens * mask_ratio).unsqueeze(0).expand(input_ids.shape[0], 1)
        mask_len = torch.maximum(
            torch.ones_like(mask_len),
            torch.minimum(unknown_map.sum(dim=-1, keepdim=True) - 1, mask_len),
        )
        cur_temp = cur_temp * (1.0 - ratio)
        masking = _mask_by_random_topk(mask_len, sel_probs, cur_temp, generator=gen)
        input_ids[:, -(num_vq_tokens + 1) : -1] = torch.where(masking, mask_token_id, sampled_ids + off)
        cur_codes = torch.where(masking, mask_token_id, sampled_ids)
        pbar.update_absolute(step + 1, steps)

    return torch.clamp(sampled_ids, min=0, max=codebook_size - 1)


def _sample_text_token(logits: torch.Tensor, temperature: float = 0.8, top_k: int = 1) -> torch.Tensor:
    if top_k <= 1 or temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    scaled = logits.float() / max(float(temperature), 1e-6)
    v, _ = torch.topk(scaled, min(int(top_k), scaled.size(-1)))
    scaled = scaled.masked_fill(scaled < v[:, -1:], float("-inf"))
    return torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)


# =============================================================================
# Show-o v2 Loader (Preserved + ConvRot Ready)
# =============================================================================

_SHOWO2_1_5B_DEFAULT_CFG = {
    "image_latent_dim": 16,
    "image_latent_height": 27,
    "image_latent_width": 27,
    "video_latent_height": 27,
    "video_latent_width": 27,
    "patch_size": 2,
    "hidden_size": 1536,
    "clip_latent_dim": 1152,
    "num_diffusion_layers": 10,
    "add_time_embeds": True,
    "add_qk_norm": False,
}


def _resolve_showo2_default_cfg(model_name: str, sd: dict) -> dict:
    cfg = dict(_SHOWO2_1_5B_DEFAULT_CFG)
    if "showo.model.embed_tokens.weight" in sd:
        cfg["hidden_size"] = int(sd["showo.model.embed_tokens.weight"].shape[1])
    if "hq" in model_name.lower():
        cfg["image_latent_height"] = 32
        cfg["image_latent_width"] = 32
        cfg["video_latent_height"] = 32
        cfg["video_latent_width"] = 32
    return cfg


def _load_showo_v2(model_name: str, precision: str):
    key = ("v2", model_name, precision)
    if _CACHE["key"] == key and _CACHE["bundle"] is not None:
        return _CACHE["bundle"]

    _clear_cache()
    found = _discover_v2_models()
    if model_name not in found:
        roots_str = ", ".join(str(r) for r in _get_showo_roots())
        raise FileNotFoundError(
            f"Show-o2 checkpoint '{model_name}' not found. Place your `.safetensors` file (or model folder) "
            f"in ComfyUI/models/showo/ or ComfyUI/models/diffusion_models/ (searched: {roots_str})."
        )
    target = found[model_name]

    # Wan2.1 VAE: local models/showo/wan21_vae -> HF local cache -> HF download
    vae_path = _find_local_aux(("wan21_vae", "Wan2.1_VAE.pth"))
    if vae_path is None:
        try:
            vae_path = Path(hf_hub_download("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth", local_files_only=True))
        except Exception:
            vae_path = Path(hf_hub_download("Wan-AI/Wan2.1-T2V-1.3B", "Wan2.1_VAE.pth", local_files_only=False))

    device = comfy.model_management.get_torch_device()
    offload_device = comfy.model_management.unet_offload_device()
    dtype = _get_precision(precision)

    if target.is_dir():
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
        weight_path = (target / "pytorch_model.safetensors") if (target / "pytorch_model.safetensors").exists() else (target / "pytorch_model.bin")
        sd = _load_state_dict_file(weight_path)
    else:
        weight_path = target
        sd = _load_state_dict_file(weight_path)
        cfg_file = target.with_suffix(".json")
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        else:
            cfg = _resolve_showo2_default_cfg(model_name, sd)

    is_7b = int(cfg.get("hidden_size", 1536)) >= 3072
    llm_tok_dir = _find_local_aux(("tokenizers", "qwen2.5-7b-instruct" if is_7b else "qwen2.5-1.5b-instruct"))
    siglip_cfg_dir = _find_local_aux(("tokenizers", "siglip-so400m-patch14-384"))
    llm_src = str(llm_tok_dir) if llm_tok_dir is not None else ("Qwen/Qwen2.5-7B-Instruct" if is_7b else "Qwen/Qwen2.5-1.5B-Instruct")
    siglip_src = str(siglip_cfg_dir) if siglip_cfg_dir is not None else "google/siglip-so400m-patch14-384"

    eff_dtype = torch.bfloat16 if (has_convrot_keys(sd) and dtype == torch.float32) else dtype

    text_tokenizer, showo_token_ids = get_text_tokenizer(
        llm_src,
        add_showo_tokens=True,
        return_showo_token_ids=True,
        llm_name="qwen2_5",
    )

    # Wan2.1 VAE on CPU -> managed by ComfyUI DynamicVRAM
    vae_model = WanVAE(vae_pth=str(vae_path), dtype=eff_dtype, device=offload_device)
    enable_comfy_weight_streaming(vae_model.model)
    vae_patcher = ShowoComponentPatcher.create(vae_model.model, device, offload_device)

    model = Showo2Qwen2_5(
        llm_vocab_size=len(text_tokenizer),
        llm_model_path=llm_src,
        load_from_showo=True,
        image_latent_dim=cfg["image_latent_dim"],
        image_latent_height=cfg["image_latent_height"],
        image_latent_width=cfg["image_latent_width"],
        video_latent_height=cfg["video_latent_height"],
        video_latent_width=cfg["video_latent_width"],
        patch_size=cfg["patch_size"],
        hidden_size=cfg["hidden_size"],
        clip_latent_dim=cfg["clip_latent_dim"],
        num_diffusion_layers=cfg["num_diffusion_layers"],
        add_time_embeds=cfg["add_time_embeds"],
        add_qk_norm=cfg["add_qk_norm"],
        clip_pretrained_model_path=siglip_src,
    ).to(dtype=eff_dtype)

    loaded_keys = set(sd.keys())
    hydrated_fmt = hydrate_convrot_to_quantized_tensors(sd, compute_dtype=eff_dtype)
    if hydrated_fmt is not None or not any(k.endswith(".comfy_quant") for k in sd):
        missing, unexpected = model.load_state_dict(sd, strict=False, assign=True)
        _cast_offload_module(model, offload_device, eff_dtype)
        _retie_showo2_lm_head(model, loaded_keys)
        real_missing = [k for k in missing if k != "showo.lm_head.weight"]
        if real_missing or unexpected:
            raise RuntimeError(f"Show-o2 state dict mismatch: missing={real_missing[:5]}, unexpected={unexpected[:5]}")
        streamed = enable_comfy_weight_streaming(model)
        q_info = {"mode": "comfy_dynamic_vram", "format": hydrated_fmt or str(eff_dtype), "streamed_modules": streamed}
    else:
        q_info = apply_convrot_state_dict(model, sd, dtype=eff_dtype)
        model.to(device=offload_device)
        streamed = enable_comfy_weight_streaming(model)
        q_info["mode"] = "comfy_kitchen_module_fallback"
        q_info["streamed_modules"] = streamed
    del sd
    model.requires_grad_(False).eval()
    model_patcher = ShowoComponentPatcher.create(model, device, offload_device)
    print(f"[Show-o2] Loaded '{model_name}' (DynamicVRAM) -> {q_info} (dtype={eff_dtype})", flush=True)

    bundle = {
        "model": model,
        "model_patcher": model_patcher,
        "vae_model": vae_model,
        "vae_patcher": vae_patcher,
        "tokenizer": text_tokenizer,
        "token_ids": showo_token_ids,
        "cfg": cfg,
        "device": device,
        "dtype": eff_dtype,
        "q_info": q_info,
    }
    _CACHE["key"] = key
    _CACHE["bundle"] = bundle
    return bundle


def _showo2_seq_params(width: int, height: int, add_time_embeds: bool) -> tuple[int, int, int, int, int]:
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(f"Show-o2 width and height must be multiples of 16, got {width}x{height}")
    latent_w = width // 16
    latent_h = height // 16
    num_image_tokens = latent_w * latent_h + (1 if add_time_embeds else 0)
    if (latent_w, latent_h) == (27, 27):
        max_seq_len = 1024
    elif (latent_w, latent_h) == (32, 32):
        max_seq_len = 1280
    elif (latent_w, latent_h) == (64, 64):
        max_seq_len = 4352
    else:
        max_seq_len = ((num_image_tokens + 4 + 251 + 63) // 64) * 64
    max_text_len = max_seq_len - num_image_tokens - 4
    return latent_w, latent_h, num_image_tokens, max_seq_len, max_text_len


# =============================================================================
# ComfyUI Nodes: Show-o v1 (T2I, Inpaint, Extrapolate, Understanding)
# =============================================================================

class ShowoT2I(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v1_model_options()
        return io.Schema(
            node_id="ShowoT2I",
            display_name="Show-o 512x512 T2I",
            category="Show-o",
            description="Text-to-image generation with Show-o 512x512 (BF16 or ConvRot INT8/INT6/INT4).",
            inputs=[
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("prompt", multiline=True, default="A 3D render of a futuristic car made of glass, driving through a city of mirrors."),
                io.Int.Input("width", default=512, min=512, max=512, step=16),
                io.Int.Input("height", default=512, min=512, max=512, step=16),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=50, min=1, max=200),
                io.Float.Input("guidance_scale", default=5.0, min=0.0, max=30.0, step=0.25),
                io.Float.Input("temperature", default=1.0, min=0.05, max=5.0, step=0.05),
                io.Combo.Input("mask_schedule", options=["cosine", "linear"], default="cosine"),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls,
        *,
        model_name: str,
        prompt: str,
        width: int = 512,
        height: int = 512,
        seed: int = 42,
        steps: int = 50,
        guidance_scale: float = 5.0,
        temperature: float = 1.0,
        mask_schedule: str = "cosine",
        precision: str = "bfloat16",
    ):
        if int(width) != 512 or int(height) != 512:
            raise ValueError(f"show-o-512x512 only supports 512x512 output, got {width}x{height}")
        bundle = _load_showo_v1(model_name, precision)
        cfg = bundle["cfg"]
        num_vq_tokens = int(cfg.get("num_vq_tokens", 1024))
        mask_token_id = int(cfg.get("mask_token_id", 58497))
        init_toks = torch.full((1, num_vq_tokens), mask_token_id, dtype=torch.long, device=bundle["device"])

        with torch.inference_mode():
            codes = _sample_showo_v1_vq(
                bundle, prompt, init_toks, int(steps), float(guidance_scale), float(temperature), mask_schedule, int(seed)
            )
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            images = bundle["vq_model"].decode_code(codes)
        return io.NodeOutput(_comfy_image_from_nchw(images))


class ShowoInpaint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v1_model_options()
        return io.Schema(
            node_id="ShowoInpaint",
            display_name="Show-o 512x512 Inpaint",
            category="Show-o",
            description="Text-guided masked inpainting with Show-o 512x512 (BF16 or ConvRot INT8/INT6/INT4).",
            inputs=[
                io.Image.Input("image"),
                io.Mask.Input("mask"),
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("prompt", multiline=True, default="A bright red velvet pillow resting on the chair."),
                io.Boolean.Input("invert_mask", default=False),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=18, min=1, max=200),
                io.Float.Input("guidance_scale", default=3.0, min=0.0, max=30.0, step=0.25),
                io.Float.Input("temperature", default=1.0, min=0.05, max=5.0, step=0.05),
                io.Combo.Input("mask_schedule", options=["cosine", "linear"], default="cosine"),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls,
        *,
        image: torch.Tensor,
        mask: torch.Tensor,
        model_name: str,
        prompt: str,
        invert_mask: bool = False,
        seed: int = 42,
        steps: int = 18,
        guidance_scale: float = 3.0,
        temperature: float = 1.0,
        mask_schedule: str = "cosine",
        precision: str = "bfloat16",
    ):
        bundle = _load_showo_v1(model_name, precision)
        device = bundle["device"]
        off = len(bundle["uni_prompting"].text_tokenizer)
        mask_token_id = int(bundle["cfg"].get("mask_token_id", 58497))

        pil_img = _pil_from_comfy_image(image)
        img_t = _image_transform(pil_img, resolution=512).unsqueeze(0).to(device=device, dtype=torch.float32)
        msk_32 = _mask_to_32x32(mask, invert_mask=bool(invert_mask)).to(device=device)

        with torch.inference_mode():
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            init_toks = bundle["vq_model"].get_code(img_t) + off
            init_toks[msk_32] = mask_token_id
            codes = _sample_showo_v1_vq(
                bundle, prompt, init_toks, int(steps), float(guidance_scale), float(temperature), mask_schedule, int(seed)
            )
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            images = bundle["vq_model"].decode_code(codes)
        return io.NodeOutput(_comfy_image_from_nchw(images))


class ShowoExtrapolate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v1_model_options()
        return io.Schema(
            node_id="ShowoExtrapolate",
            display_name="Show-o 512x512 Extrapolate",
            category="Show-o",
            description="Text-guided image extrapolation / outpainting (512x768 or 768x512) with Show-o 512x512.",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("prompt", multiline=True, default="A serene winter forest extending into the distance with snow-covered pine trees."),
                io.Combo.Input("direction", options=["right", "left", "up", "down"], default="right"),
                io.Int.Input("offset", default=0, min=-8, max=8, step=1),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=18, min=1, max=200),
                io.Float.Input("guidance_scale", default=2.0, min=0.0, max=30.0, step=0.25),
                io.Float.Input("temperature", default=1.0, min=0.05, max=5.0, step=0.05),
                io.Combo.Input("mask_schedule", options=["cosine", "linear"], default="cosine"),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls,
        *,
        image: torch.Tensor,
        model_name: str,
        prompt: str,
        direction: str = "right",
        offset: int = 0,
        seed: int = 42,
        steps: int = 18,
        guidance_scale: float = 2.0,
        temperature: float = 1.0,
        mask_schedule: str = "cosine",
        precision: str = "bfloat16",
    ):
        bundle = _load_showo_v1(model_name, precision)
        device = bundle["device"]
        off = len(bundle["uni_prompting"].text_tokenizer)
        mask_token_id = int(bundle["cfg"].get("mask_token_id", 58497))

        pil_img = _pil_from_comfy_image(image)
        img_t = _image_transform(pil_img, resolution=512).unsqueeze(0).to(device=device, dtype=torch.float32)
        W = 32
        keep = max(1, min(W - 1, W // 2 - int(offset)))

        with torch.inference_mode():
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            src = (bundle["vq_model"].get_code(img_t) + off).reshape(1, W, W)
            left_keep = src[:, :, :-keep] - off
            right_keep = src[:, :, keep:] - off
            up_keep = src[:, :-keep, :] - off
            down_keep = src[:, keep:, :] - off

            if direction in ("left", "right"):
                m = torch.full((1, W, W - keep), mask_token_id, dtype=torch.long, device=device)
                init = torch.cat([m, src[:, :, :keep]], dim=-1) if direction == "left" else torch.cat([src[:, :, -keep:], m], dim=-1)
            else:
                m = torch.full((1, W - keep, W), mask_token_id, dtype=torch.long, device=device)
                init = torch.cat([m, src[:, :keep, :]], dim=-2) if direction == "up" else torch.cat([src[:, -keep:, :], m], dim=-2)

            gen_codes = _sample_showo_v1_vq(
                bundle, prompt, init.reshape(1, -1), int(steps), float(guidance_scale), float(temperature), mask_schedule, int(seed)
            ).reshape(1, W, W)

            if direction == "left":
                full = torch.cat([gen_codes, right_keep], dim=-1)
            elif direction == "right":
                full = torch.cat([left_keep, gen_codes], dim=-1)
            elif direction == "up":
                full = torch.cat([gen_codes, down_keep], dim=-2)
            else:
                full = torch.cat([up_keep, gen_codes], dim=-2)

            _, h_tok, w_tok = full.shape
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            images = bundle["vq_model"].decode_code(full.reshape(1, -1), shape=(h_tok, w_tok))
        return io.NodeOutput(_comfy_image_from_nchw(images))


class ShowoUnderstanding(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v1_model_options()
        return io.Schema(
            node_id="ShowoUnderstanding",
            display_name="Show-o 512x512 Understanding",
            category="Show-o",
            description="KV-cached image captioning / VQA with Show-o 512x512 (BF16 or ConvRot INT8/INT6/INT4).",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("question", multiline=True, default="Please describe this image in detail."),
                io.Int.Input("max_new_tokens", default=128, min=1, max=512),
                io.Float.Input("temperature", default=0.8, min=0.05, max=5.0, step=0.05),
                io.Int.Input("top_k", default=1, min=1, max=100),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.String.Output(display_name="TEXT")],
        )

    @classmethod
    def execute(
        cls,
        *,
        image: torch.Tensor,
        model_name: str,
        question: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        precision: str,
    ):
        bundle = _load_showo_v1(model_name, precision)
        phi: PhiForCausalLM = bundle["phi"]
        vq_model = bundle["vq_model"]
        uni_prompting = bundle["uni_prompting"]
        device = bundle["device"]
        dtype = bundle["dtype"]

        pil_img = _pil_from_comfy_image(image)
        img_t = _image_transform(pil_img, resolution=512).unsqueeze(0).to(device=device, dtype=torch.float32)

        with torch.inference_mode():
            comfy.model_management.load_models_gpu([bundle["vq_patcher"]])
            image_tokens = vq_model.get_code(img_t) + len(uni_prompting.text_tokenizer)
            text_ids = uni_prompting.text_tokenizer([f"USER: \n{question} ASSISTANT:"])["input_ids"]
            text_ids = torch.tensor(text_ids, dtype=torch.long, device=device)

            input_ids = torch.cat(
                [
                    uni_prompting.sptids_dict["<|mmu|>"].to(device).unsqueeze(0),
                    uni_prompting.sptids_dict["<|soi|>"].to(device).unsqueeze(0),
                    image_tokens,
                    uni_prompting.sptids_dict["<|eoi|>"].to(device).unsqueeze(0),
                    uni_prompting.sptids_dict["<|sot|>"].to(device).unsqueeze(0),
                    text_ids,
                ],
                dim=1,
            ).long()

            bool_mask = create_attention_mask_for_mmu(
                input_ids,
                eoi_id=int(uni_prompting.sptids_dict["<|eoi|>"]),
                return_inverse_mask=False,
            )
            attn_mask = torch.zeros_like(bool_mask, dtype=dtype)
            attn_mask.masked_fill_(~bool_mask, torch.finfo(dtype).min)

            comfy.model_management.load_models_gpu([bundle["phi_patcher"]])
            eot = int(uni_prompting.sptids_dict["<|eot|>"])
            past = DynamicCache()
            out = phi(input_ids=input_ids, attention_mask=attn_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            cur_len = input_ids.shape[1]
            out_tokens: list[int] = []

            for _ in range(int(max_new_tokens)):
                comfy.model_management.throw_exception_if_processing_interrupted()
                next_tok = _sample_text_token(logits, temperature=float(temperature), top_k=int(top_k))
                tid = int(next_tok.item())
                out_tokens.append(tid)
                if tid == eot:
                    break
                cur_len += 1
                step_mask = torch.zeros((1, 1, 1, cur_len), dtype=dtype, device=device)
                out = phi(input_ids=next_tok, attention_mask=step_mask, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]

            text = uni_prompting.text_tokenizer.decode(
                out_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            ).strip()

        return io.NodeOutput(text)


# =============================================================================
# ComfyUI Nodes: Show-o2 (T2I & Understanding, ConvRot Ready)
# =============================================================================

class Showo2T2I(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v2_model_options()
        return io.Schema(
            node_id="Showo2T2I",
            display_name="Show-o2 T2I",
            category="Show-o",
            description="Text-to-image generation with Show-o2 (1.5B / 1.5B-HQ) using Euler flow matching and Wan2.1 VAE.",
            inputs=[
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("prompt", multiline=True, default="A cozy wooden bookstore interior at dusk, warm glowing pendant lamps, wooden shelves filled with books, photorealistic."),
                io.Int.Input("width", default=432, min=256, max=2048, step=16),
                io.Int.Input("height", default=432, min=256, max=2048, step=16),
                io.Int.Input("seed", default=42, min=0, max=0xFFFFFFFFFFFFFFFF, control_after_generate=True),
                io.Int.Input("steps", default=50, min=1, max=200),
                io.Float.Input("guidance_scale", default=7.5, min=0.0, max=30.0, step=0.25),
                io.Float.Input("time_shifting_factor", default=3.0, min=0.1, max=20.0, step=0.1),
                io.Boolean.Input("do_shift", default=False),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.Image.Output(display_name="IMAGE")],
        )

    @classmethod
    def execute(
        cls,
        *,
        model_name: str,
        prompt: str,
        width: int,
        height: int,
        seed: int,
        steps: int,
        guidance_scale: float,
        time_shifting_factor: float,
        do_shift: bool,
        precision: str,
    ):
        bundle = _load_showo_v2(model_name, precision)
        model = bundle["model"]
        vae_model = bundle["vae_model"]
        tokenizer = bundle["tokenizer"]
        tids = bundle["token_ids"]
        cfg = bundle["cfg"]
        device = bundle["device"]
        dtype = bundle["dtype"]

        image_latent_dim = int(cfg["image_latent_dim"])
        patch_size = int(cfg["patch_size"])
        add_time_embeds = bool(cfg["add_time_embeds"])

        latent_w, latent_h, num_image_tokens, max_seq_len, max_text_len = _showo2_seq_params(
            int(width), int(height), add_time_embeds
        )

        batch_text_tokens, batch_text_tokens_null, batch_modality_positions, batch_modality_positions_null = prepare_gen_input(
            [prompt],
            tokenizer,
            num_image_tokens,
            tids["bos_id"],
            tids["eos_id"],
            tids["boi_id"],
            tids["eoi_id"],
            tokenizer.pad_token_id,
            tids["img_pad_id"],
            max_text_len,
            device,
        )

        gen = torch.Generator(device=device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
        z = torch.randn(
            (1, image_latent_dim, latent_h * patch_size, latent_w * patch_size),
            generator=gen,
            device=device,
            dtype=torch.float32,
        )

        use_sequential_cfg = (guidance_scale > 0.0) and (max_seq_len > 1536)

        if guidance_scale > 0.0 and not use_sequential_cfg:
            x = torch.cat([z, z], dim=0)
            text_tokens = torch.cat([batch_text_tokens, batch_text_tokens_null], dim=0)
            modality_positions = torch.cat([batch_modality_positions, batch_modality_positions_null], dim=0)
            block_mask = omni_attn_mask_naive(
                text_tokens.size(0), max_seq_len, modality_positions, device, inverted=True, dtype=dtype
            )
            block_mask_uncond = None
        elif use_sequential_cfg:
            x = z
            text_tokens = batch_text_tokens
            modality_positions = batch_modality_positions
            block_mask = omni_attn_mask_naive(1, max_seq_len, modality_positions, device, inverted=True, dtype=dtype)
            block_mask_uncond = omni_attn_mask_naive(
                1, max_seq_len, batch_modality_positions_null, device, inverted=True, dtype=dtype
            )
        else:
            x = z
            text_tokens = batch_text_tokens
            modality_positions = batch_modality_positions
            block_mask = omni_attn_mask_naive(1, max_seq_len, modality_positions, device, inverted=True, dtype=dtype)
            block_mask_uncond = None

        t_schedule = _build_showo2_timesteps(int(steps), bool(do_shift), float(time_shifting_factor), image_latent_dim, device)

        pbar = comfy.utils.ProgressBar(max(len(t_schedule) - 1, 1))
        with torch.inference_mode():
            comfy.model_management.load_models_gpu([bundle["model_patcher"]])
            for i in range(len(t_schedule) - 1):
                comfy.model_management.throw_exception_if_processing_interrupted()
                t_cur = t_schedule[i]
                dt = t_schedule[i + 1] - t_cur
                if use_sequential_cfg:
                    t_vec = torch.full((1,), float(t_cur.item()), device=device, dtype=dtype)
                    x_in = x.to(dtype)
                    v_cond = model.t2i_generate(
                        image_latents=x_in, t=t_vec, text_tokens=batch_text_tokens, attention_mask=block_mask,
                        modality_positions=batch_modality_positions, max_seq_len=max_seq_len, guidance_scale=0.0,
                    )
                    v_uncond = model.t2i_generate(
                        image_latents=x_in, t=t_vec, text_tokens=batch_text_tokens_null, attention_mask=block_mask_uncond,
                        modality_positions=batch_modality_positions_null, max_seq_len=max_seq_len, guidance_scale=0.0,
                    )
                    v = v_uncond + float(guidance_scale) * (v_cond - v_uncond)
                else:
                    t_vec = torch.full((x.size(0),), float(t_cur.item()), device=device, dtype=dtype)
                    v = model.t2i_generate(
                        image_latents=x.to(dtype), t=t_vec, text_tokens=text_tokens, attention_mask=block_mask,
                        modality_positions=modality_positions, max_seq_len=max_seq_len, guidance_scale=float(guidance_scale),
                    )
                x = x + v.float() * dt
                pbar.update_absolute(i + 1, len(t_schedule) - 1)

            sample = x[:1].to(dtype).unsqueeze(2)
            comfy.model_management.load_models_gpu([bundle["vae_patcher"]])
            images = vae_model.batch_decode(sample).squeeze(2)

        return io.NodeOutput(_comfy_image_from_nchw(images))


class Showo2Understanding(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        opts = _v2_model_options()
        return io.Schema(
            node_id="Showo2Understanding",
            display_name="Show-o2 Understanding",
            category="Show-o",
            description="Image captioning / VQA with Show-o2 (1.5B / 1.5B-HQ).",
            inputs=[
                io.Image.Input("image"),
                io.Combo.Input("model_name", options=opts, default=opts[0]),
                io.String.Input("question", multiline=True, default="Describe the image in detail."),
                io.Int.Input("max_new_tokens", default=256, min=1, max=1024),
                io.Float.Input("temperature", default=1.0, min=0.05, max=5.0, step=0.05),
                io.Int.Input("top_k", default=1, min=1, max=100),
                io.Combo.Input("precision", options=["bfloat16", "float32"], default="bfloat16"),
            ],
            outputs=[io.String.Output(display_name="TEXT")],
        )

    @classmethod
    def execute(
        cls,
        *,
        image: torch.Tensor,
        model_name: str,
        question: str,
        max_new_tokens: int,
        temperature: float,
        top_k: int,
        precision: str,
    ):
        bundle = _load_showo_v2(model_name, precision)
        model = bundle["model"]
        vae_model = bundle["vae_model"]
        tokenizer = bundle["tokenizer"]
        tids = bundle["token_ids"]
        cfg = bundle["cfg"]
        device = bundle["device"]
        dtype = bundle["dtype"]

        resolution = 432
        add_time_embeds = bool(cfg["add_time_embeds"])
        num_mmu_image_tokens = 27 * 27 + (1 if add_time_embeds else 0)

        pil_img = _pil_from_comfy_image(image)
        img_t = _image_transform(pil_img, resolution=resolution).unsqueeze(0).to(device=device, dtype=dtype)

        sys_prompt_ids = tokenizer("system\nYou are a helpful assistant.<|im_end|>", add_special_tokens=False)["input_ids"]
        role_a = tokenizer("\n<|im_start|>user\n", add_special_tokens=False)["input_ids"]
        role_b = tokenizer("\n<|im_start|>assistant\n", add_special_tokens=False)["input_ids"]
        q_ids = tokenizer(question, add_special_tokens=False)["input_ids"]

        with torch.inference_mode():
            comfy.model_management.load_models_gpu([bundle["vae_patcher"]])
            image_latents = vae_model.sample(img_t.unsqueeze(2)).squeeze(2).to(dtype)
            comfy.model_management.load_models_gpu([bundle["model_patcher"]])
            image_embeds_und = model.image_embedder_und(image_latents)
            image_embeds_gen = model.image_embedder_gen(image_latents)
            pos_ids = torch.arange(27 * 27, device=device).unsqueeze(0)
            image_embeds_und = image_embeds_und + model.position_embedding(pos_ids)
            image_embeds_und = model.und_trans(image_embeds_und)["last_hidden_state"]
            image_embeds = model.fusion_proj(torch.cat([image_embeds_und, image_embeds_gen], dim=-1))

            text_tokens_a = torch.tensor([tids["bos_id"]] + sys_prompt_ids + role_a, device=device, dtype=torch.long).unsqueeze(0)
            text_tokens_b = torch.tensor([tids["boi_id"], tids["eoi_id"]] + q_ids + role_b, device=device, dtype=torch.long).unsqueeze(0)
            text_embeds_a = model.showo.model.embed_tokens(text_tokens_a)
            text_embeds_b = model.showo.model.embed_tokens(text_tokens_b)

            if add_time_embeds:
                time_embeds = model.time_embed(torch.tensor([[1.0]], device=device, dtype=dtype), dtype)
                if hasattr(model, "time_embed_proj"):
                    time_embeds = model.time_embed_proj(time_embeds)
                input_embeds = torch.cat(
                    [text_embeds_a, text_embeds_b[:, :1], time_embeds.unsqueeze(1) if time_embeds.ndim == 2 else time_embeds, image_embeds, text_embeds_b[:, 1:]],
                    dim=1,
                ).to(dtype)
                modality_positions = torch.tensor([[[text_tokens_a.shape[1] + 2, num_mmu_image_tokens]]], device=device, dtype=torch.long)
            else:
                input_embeds = torch.cat(
                    [text_embeds_a, text_embeds_b[:, :1], image_embeds, text_embeds_b[:, 1:]],
                    dim=1,
                ).to(dtype)
                modality_positions = torch.tensor([[[text_tokens_a.shape[1] + 1, num_mmu_image_tokens]]], device=device, dtype=torch.long)

            attention_mask = omni_attn_mask_naive(
                B=input_embeds.size(0), LEN=input_embeds.size(1), modalities=modality_positions,
                device=device, inverted=True, dtype=dtype,
            )

            # Fast KV-cached DynamicCache decode (2.5x faster than uncached mmu_generate, exact tokens)
            past = DynamicCache()
            eos_id = int(tokenizer.eos_token_id)
            out = model.showo(inputs_embeds=input_embeds, attention_mask=attention_mask, past_key_values=past, use_cache=True)
            past = out.past_key_values
            logits = out.logits[:, -1, :]
            cur_len = input_embeds.size(1)
            out_tokens: list[int] = []

            for _ in range(int(max_new_tokens)):
                comfy.model_management.throw_exception_if_processing_interrupted()
                next_tok = _sample_text_token(logits, temperature=float(temperature), top_k=int(top_k))
                tid = int(next_tok.item())
                if tid == eos_id:
                    break
                out_tokens.append(tid)
                cur_len += 1
                step_emb = model.showo.model.embed_tokens(next_tok)
                step_mask = torch.zeros((1, 1, 1, cur_len), dtype=dtype, device=device)
                out = model.showo(inputs_embeds=step_emb, attention_mask=step_mask, past_key_values=past, use_cache=True)
                past = out.past_key_values
                logits = out.logits[:, -1, :]

            text = tokenizer.decode(out_tokens, skip_special_tokens=True).strip()

        return io.NodeOutput(text)
