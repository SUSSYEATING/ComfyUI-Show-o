"""Native comfy-kitchen ConvRot INT8 / INT6 (w6a8_int8) / INT4 (asym_w4a8_int8) linear modules for ComfyUI-Show-o."""
from __future__ import annotations

import json
from typing import Optional

import torch
import torch.nn as nn

try:
    import comfy_kitchen as ck
except Exception:
    ck = None

try:
    from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8 as _ck_unpack_to_int8
except Exception:
    _ck_unpack_to_int8 = None


def _require_ck():
    if ck is None:
        raise ImportError(
            "ConvRot quantized checkpoints require `comfy-kitchen` (`pip install -U comfy-kitchen`)."
        )
    return ck


def _decode_comfy_quant(tensor: torch.Tensor) -> dict:
    return json.loads(bytes(tensor.detach().cpu().numpy().tolist()).decode("utf-8"))


class ConvRotInt8Linear(nn.Module):
    """Native comfy-kitchen ConvRot INT8 linear layer (`int8_tensorwise`)."""

    def __init__(
        self,
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        convrot: bool = True,
        convrot_groupsize: int = 256,
    ):
        super().__init__()
        self.register_buffer("weight", weight.contiguous())
        self.register_buffer("weight_scale", weight_scale.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None
        self.convrot = bool(convrot)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features, self.in_features = int(weight.shape[0]), int(weight.shape[1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        dev = x2d.device
        w = self.weight if self.weight.device == dev else self.weight.to(dev)
        ws = self.weight_scale if self.weight_scale.device == dev else self.weight_scale.to(dev)
        bias = self.bias
        if bias is not None and (bias.device != dev or bias.dtype != x2d.dtype):
            bias = bias.to(device=dev, dtype=x2d.dtype)
        out = k.int8_linear(
            x2d,
            w,
            ws,
            bias=bias,
            out_dtype=x.dtype,
            convrot=self.convrot,
            convrot_groupsize=self.convrot_groupsize,
        )
        return out.reshape(*orig_shape[:-1], self.out_features)


class ConvRotPackedLinear(nn.Module):
    """Native comfy-kitchen ConvRot W6A8 (`w6a8_int8`) / W4A8 (`asym_w4a8_int8`) linear layer."""

    def __init__(
        self,
        qdata: torch.Tensor,
        s_rel: torch.Tensor,
        s_channel: torch.Tensor,
        codebook: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
        group_size: int = 16,
        convrot_groupsize: int = 256,
        preunpack_w8: bool = False,
    ):
        super().__init__()
        self.group_size = int(group_size)
        self.convrot_groupsize = int(convrot_groupsize)
        self.out_features = int(s_channel.reshape(-1).shape[0])
        self.in_features = int(s_rel.shape[1]) * self.group_size
        self.register_buffer("s_channel", s_channel.to(torch.float32).reshape(-1).contiguous())
        if bias is not None:
            self.register_buffer("bias", bias.contiguous())
        else:
            self.bias = None

        cb_f32 = codebook.to(torch.float32).contiguous() if codebook is not None else None
        if (preunpack_w8 or self.convrot_groupsize != 256) and _ck_unpack_to_int8 is not None:
            w8 = _ck_unpack_to_int8(qdata.contiguous(), s_rel.contiguous(), cb_f32, self.group_size).contiguous()
            self.register_buffer("_fast_w8", w8)
            self.qdata = None
            self.s_rel = None
            self.codebook = None
        else:
            self._fast_w8 = None
            self.register_buffer("qdata", qdata.contiguous())
            self.register_buffer("s_rel", s_rel.contiguous())
            if cb_f32 is not None:
                self.register_buffer("codebook", cb_f32)
            else:
                self.codebook = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = _require_ck()
        orig_shape = x.shape
        x_in = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
        x2d = x_in.reshape(-1, orig_shape[-1])
        dev = x2d.device
        sc = self.s_channel if self.s_channel.device == dev else self.s_channel.to(dev)
        bias = self.bias
        if bias is not None and (bias.device != dev or bias.dtype != x2d.dtype):
            bias = bias.to(device=dev, dtype=x2d.dtype)
        if self._fast_w8 is not None:
            w8 = self._fast_w8 if self._fast_w8.device == dev else self._fast_w8.to(dev)
            out = k.int8_linear(
                x2d,
                w8,
                sc,
                bias=bias,
                out_dtype=x.dtype,
                convrot=True,
                convrot_groupsize=self.convrot_groupsize,
            )
        else:
            qd = self.qdata if self.qdata.device == dev else self.qdata.to(dev)
            sr = self.s_rel if self.s_rel.device == dev else self.s_rel.to(dev)
            cb = self.codebook if (self.codebook is None or self.codebook.device == dev) else self.codebook.to(dev)
            out = k.w4a8_int8_linear(
                x2d,
                qd,
                sr,
                sc,
                codebook=cb,
                bias=bias,
                group_size=self.group_size,
                convrot_groupsize=self.convrot_groupsize,
                out_dtype=x.dtype,
            )
        return out.reshape(*orig_shape[:-1], self.out_features)


def _set_submodule(root: nn.Module, dotted: str, mod: nn.Module) -> None:
    parts = dotted.split(".")
    parent = root
    for p in parts[:-1]:
        parent = parent[int(p)] if p.isdigit() else getattr(parent, p)
    last = parts[-1]
    if last.isdigit():
        parent[int(last)] = mod
    else:
        setattr(parent, last, mod)


def has_convrot_keys(sd: dict[str, torch.Tensor]) -> bool:
    return any(k.endswith(".comfy_quant") for k in sd.keys())


def _retie_showo2_lm_head(root: nn.Module, loaded_keys) -> None:
    """Re-tie showo.lm_head.weight to embed_tokens.weight when omitted to save storage."""
    if (
        "showo.lm_head.weight" not in loaded_keys
        and hasattr(root, "showo")
        and hasattr(root.showo, "lm_head")
        and hasattr(root.showo, "model")
        and hasattr(root.showo.model, "embed_tokens")
    ):
        root.showo.lm_head.weight = root.showo.model.embed_tokens.weight


def apply_convrot_state_dict(
    root: nn.Module,
    sd: dict[str, torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    strip_prefix: Optional[str] = None,
    preunpack_w8: bool = False,
) -> dict:
    """Load standard BF16/FP32 or pure ConvRot INT8/INT6/INT4 checkpoint into `root`."""
    if strip_prefix:
        pl = len(strip_prefix)
        norm_sd = {k[pl:] if k.startswith(strip_prefix) else k: v for k, v in sd.items()}
    else:
        norm_sd = sd

    quant_prefixes = sorted(
        k[: -len(".comfy_quant")] for k in norm_sd.keys() if k.endswith(".comfy_quant")
    )
    if not quant_prefixes:
        cast_sd = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in norm_sd.items()}
        missing, unexpected = root.load_state_dict(cast_sd, strict=False)
        _retie_showo2_lm_head(root, norm_sd.keys())
        real_missing = [k for k in missing if k != "showo.lm_head.weight"]
        if real_missing or unexpected:
            raise RuntimeError(f"State dict mismatch: missing={real_missing[:5]}, unexpected={unexpected[:5]}")
        return {"format": str(dtype), "quantized_layers": 0}

    _require_ck()
    quant_set = set(quant_prefixes)
    base_sd = {}
    for k, v in norm_sd.items():
        if any(k.startswith(p + ".") for p in quant_set):
            continue
        base_sd[k] = v.to(dtype) if v.is_floating_point() else v
    root.load_state_dict(base_sd, strict=False)
    _retie_showo2_lm_head(root, norm_sd.keys())

    formats: dict[str, int] = {}
    for prefix in quant_prefixes:
        meta = _decode_comfy_quant(norm_sd[f"{prefix}.comfy_quant"])
        fmt = meta["format"]
        formats[fmt] = formats.get(fmt, 0) + 1
        bias = norm_sd.get(f"{prefix}.bias")
        if bias is not None:
            bias = bias.to(dtype)
        cgs = int(meta.get("convrot_groupsize", 256))
        if fmt == "int8_tensorwise":
            mod: nn.Module = ConvRotInt8Linear(
                weight=norm_sd[f"{prefix}.weight"],
                weight_scale=norm_sd[f"{prefix}.weight_scale"],
                bias=bias,
                convrot=bool(meta.get("convrot", True)),
                convrot_groupsize=cgs,
            )
        elif fmt in ("w6a8_int8", "asym_w4a8_int8"):
            mod = ConvRotPackedLinear(
                qdata=norm_sd[f"{prefix}.weight"],
                s_rel=norm_sd[f"{prefix}.weight_scale_rel"],
                s_channel=norm_sd[f"{prefix}.weight_scale"],
                codebook=norm_sd.get(f"{prefix}.weight_codebook"),
                bias=bias,
                group_size=int(meta.get("group_size", 16)),
                convrot_groupsize=cgs,
                preunpack_w8=preunpack_w8,
            )
        else:
            raise ValueError(f"Unsupported ConvRot format {fmt!r} at {prefix}")
        _set_submodule(root, prefix, mod)

    return {"formats": formats, "quantized_layers": len(quant_prefixes)}
