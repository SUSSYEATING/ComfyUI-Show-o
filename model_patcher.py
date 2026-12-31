"""ComfyUI-native DynamicVRAM (CoreModelPatcher / ModelPatcherDynamic) wrapper and QuantizedTensor hydrator for Show-o & Show-o2."""
from __future__ import annotations

import functools
import inspect
import json
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


def _load_model_patcher_base(load_device=None):
    import comfy.model_management as mm
    import comfy.model_patcher as mp

    base = getattr(mp, "CoreModelPatcher", mp.ModelPatcher)
    if (
        load_device is not None
        and mm.is_device_cpu(load_device)
        and hasattr(mp, "ModelPatcherDynamic")
        and issubclass(base, mp.ModelPatcherDynamic)
    ):
        return mp.ModelPatcher
    return base


class ShowoComponentPatcher:
    """Factory creating real ComfyUI CoreModelPatcher / ModelPatcherDynamic instances for Show-o components."""

    _cls_by_base: Dict[type, type] = {}

    @classmethod
    def cls(cls, load_device=None):
        BasePatcher = _load_model_patcher_base(load_device)
        if BasePatcher not in cls._cls_by_base:

            class _ShowoPatcher(BasePatcher):
                def __new__(cls, model=None, load_device=None, offload_device=None, size=0, weight_inplace_update=False, fast_disk=False, **_extra):
                    parent = cls.__mro__[1]
                    if "__new__" in parent.__dict__:
                        sig = inspect.signature(parent.__new__)
                        if "fast_disk" in sig.parameters:
                            return parent.__new__(cls, model, load_device, offload_device, size, weight_inplace_update, fast_disk)
                        return parent.__new__(cls, model, load_device, offload_device, size, weight_inplace_update)
                    return object.__new__(cls)

                def __init__(self, model, load_device, offload_device, size=0, weight_inplace_update=False, fast_disk=False):
                    sig = inspect.signature(super().__init__)
                    if "fast_disk" in sig.parameters:
                        super().__init__(model, load_device, offload_device, size, weight_inplace_update, fast_disk)
                    else:
                        super().__init__(model, load_device, offload_device, size, weight_inplace_update)

                def clone(self, disable_dynamic=False, model_override=None, force_deepcopy=False):
                    params = inspect.signature(super().clone).parameters
                    kw = {}
                    if "disable_dynamic" in params:
                        kw["disable_dynamic"] = disable_dynamic
                    if "model_override" in params:
                        kw["model_override"] = model_override
                    if "force_deepcopy" in params:
                        kw["force_deepcopy"] = force_deepcopy
                    return super().clone(**kw)

            cls._cls_by_base[BasePatcher] = _ShowoPatcher
        return cls._cls_by_base[BasePatcher]

    @classmethod
    def create(cls, model: nn.Module, load_device, offload_device):
        return cls.cls(load_device)(model, load_device, offload_device, 0, False)


def _wrap_custom_norm_for_comfy_cast(mod: nn.Module) -> bool:
    if not hasattr(mod, "weight") or not isinstance(mod.weight, nn.Parameter):
        return False
    if getattr(mod, "_showo_comfy_norm_wrapped", False):
        return True
    import comfy.ops as ops

    orig_fwd = mod.forward
    mod.weight_function = []
    mod.bias_function = []
    mod.comfy_cast_weights = False
    if not hasattr(mod, "bias"):
        mod.bias = None

    @functools.wraps(orig_fwd)
    def _cast_fwd(x: torch.Tensor, *args, **kwargs):
        need_cast = (
            getattr(mod, "comfy_cast_weights", False)
            or len(getattr(mod, "weight_function", ())) > 0
            or len(getattr(mod, "bias_function", ())) > 0
            or mod.weight.device != x.device
        )
        if need_cast:
            orig_w = mod._parameters.get("weight")
            orig_b = mod._parameters.get("bias")
            if hasattr(ops, "CastBiasWeightContext"):
                with ops.CastBiasWeightContext(mod, x, offloadable=True) as (w, b):
                    try:
                        mod._parameters["weight"] = w
                        if b is not None and "bias" in mod._parameters:
                            mod._parameters["bias"] = b
                        return orig_fwd(x, *args, **kwargs)
                    finally:
                        mod._parameters["weight"] = orig_w
                        if "bias" in mod._parameters:
                            mod._parameters["bias"] = orig_b
            else:
                w, b = ops.cast_bias_weight(mod, x)
                try:
                    mod._parameters["weight"] = w
                    if b is not None and "bias" in mod._parameters:
                        mod._parameters["bias"] = b
                    return orig_fwd(x, *args, **kwargs)
                finally:
                    mod._parameters["weight"] = orig_w
                    if "bias" in mod._parameters:
                        mod._parameters["bias"] = orig_b
        return orig_fwd(x, *args, **kwargs)

    mod.forward = _cast_fwd
    mod._showo_comfy_norm_wrapped = True
    return True


def enable_comfy_weight_streaming(model: nn.Module) -> int:
    import comfy.ops as ops

    swaps = {
        nn.Linear: ops.disable_weight_init.Linear,
        nn.Conv1d: ops.disable_weight_init.Conv1d,
        nn.Conv2d: ops.disable_weight_init.Conv2d,
        nn.Conv3d: ops.disable_weight_init.Conv3d,
        nn.GroupNorm: ops.disable_weight_init.GroupNorm,
        nn.LayerNorm: ops.disable_weight_init.LayerNorm,
        nn.Embedding: ops.disable_weight_init.Embedding,
        nn.ConvTranspose1d: ops.disable_weight_init.ConvTranspose1d,
        nn.ConvTranspose2d: ops.disable_weight_init.ConvTranspose2d,
    }
    try:
        from comfy.quant_ops import QuantizedTensor
    except Exception:
        QuantizedTensor = None

    streamed = 0
    for mod in model.modules():
        new_cls = swaps.get(type(mod))
        if new_cls is not None:
            mod.__class__ = new_cls
            mod.weight_function = []
            mod.bias_function = []
            has_qt = QuantizedTensor is not None and isinstance(getattr(mod, "weight", None), QuantizedTensor)
            mod.comfy_cast_weights = bool(has_qt)
            if not hasattr(mod, "bias"):
                mod.bias = None
            streamed += 1
        elif type(mod).__name__ == "CausalConv3d":
            mod.weight_function = []
            mod.bias_function = []
            mod.comfy_cast_weights = False
            if not hasattr(mod, "bias"):
                mod.bias = None
            streamed += 1
        elif "norm" in type(mod).__name__.lower() and hasattr(mod, "weight") and isinstance(mod.weight, nn.Parameter):
            if _wrap_custom_norm_for_comfy_cast(mod):
                streamed += 1
    return streamed


def hydrate_convrot_to_quantized_tensors(
    state_dict: Dict[str, Any],
    compute_dtype: torch.dtype,
    preunpack_w8: bool = False,
) -> Optional[str]:
    """Hydrate `.comfy_quant` ConvRot weights into native ComfyUI `QuantizedTensor`s for DynamicVRAM streaming."""
    try:
        from comfy.quant_ops import QUANT_ALGOS, QuantizedTensor, get_layout_class
    except Exception:
        return None

    q_keys = [k for k in state_dict if k.endswith(".comfy_quant")]
    if not q_keys:
        return None

    layers_conf: Dict[str, Dict[str, Any]] = {}
    for k in q_keys:
        prefix = k[: -len(".comfy_quant")]
        layers_conf[prefix] = json.loads(bytes(state_dict[k].tolist()).decode("utf-8"))

    needed_fmts = {conf.get("format", "int8_tensorwise") for conf in layers_conf.values()}
    if not needed_fmts.issubset(set(QUANT_ALGOS.keys())):
        return None

    for k in q_keys:
        state_dict.pop(k, None)

    for prefix, conf in sorted(layers_conf.items()):
        w_key = f"{prefix}.weight"
        if w_key not in state_dict:
            continue
        fmt = conf.get("format", "int8_tensorwise")
        qconfig = QUANT_ALGOS[fmt]
        layout_type = qconfig["comfy_tensor_layout"]
        layout_cls = get_layout_class(layout_type)
        weight = state_dict[w_key]
        params_conf = conf.get("params", {}) if isinstance(conf.get("params"), dict) else {}

        if fmt == "int8_tensorwise":
            scale = state_dict.pop(f"{prefix}.weight_scale")
            scales: Dict[str, Any] = {"scale": scale}
            if conf.get("convrot", params_conf.get("convrot", False)):
                scales["convrot"] = True
                scales["convrot_groupsize"] = int(
                    conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256))
                )
            orig_shape = tuple(weight.shape)
        elif fmt in ("asym_w4a8_int8", "w6a8_int8"):
            s_rel = state_dict.pop(f"{prefix}.weight_scale_rel", None)
            if s_rel is None:
                s_rel = state_dict.pop(f"{prefix}.weight_s_rel")
            if s_rel.dtype == torch.uint8:
                s_rel = s_rel.view(torch.float8_e4m3fn)
            s_channel = state_dict.pop(f"{prefix}.weight_scale", None)
            if s_channel is None:
                s_channel = state_dict.pop(f"{prefix}.weight_s_channel")
            codebook = state_dict.pop(f"{prefix}.weight_codebook", None)
            group_size = int(conf.get("group_size", params_conf.get("group_size", 16)))
            convrot_groupsize = int(conf.get("convrot_groupsize", params_conf.get("convrot_groupsize", 256)))
            orig_shape = (int(weight.shape[0]), int(s_rel.shape[1]) * group_size)

            unpacked_fast = False
            if (preunpack_w8 or convrot_groupsize != 256) and "int8_tensorwise" in QUANT_ALGOS:
                try:
                    from comfy_kitchen.backends.eager.w4a8_int8 import _dequant_int4_grouped_to_int8

                    cb_f32 = codebook.to(torch.float32) if codebook is not None else None
                    weight = _dequant_int4_grouped_to_int8(
                        weight.contiguous(), s_rel.contiguous(), cb_f32, group_size
                    ).contiguous()
                    qconfig = QUANT_ALGOS["int8_tensorwise"]
                    layout_type = qconfig["comfy_tensor_layout"]
                    layout_cls = get_layout_class(layout_type)
                    scales = {
                        "scale": s_channel.to(torch.float32),
                        "convrot": True,
                        "convrot_groupsize": convrot_groupsize,
                    }
                    unpacked_fast = True
                except Exception:
                    unpacked_fast = False
            if not unpacked_fast:
                scales = {
                    "scale": s_rel,
                    "s_channel": s_channel,
                    "codebook": codebook,
                    "group_size": group_size,
                    "convrot_groupsize": convrot_groupsize,
                }
        else:
            return None

        state_dict.pop(f"{prefix}.input_scale", None)
        params = layout_cls.Params(**scales, orig_dtype=compute_dtype, orig_shape=orig_shape)
        state_dict[w_key] = QuantizedTensor(weight.to(dtype=qconfig["storage_t"]), layout_type, params)

    return "+".join(sorted(needed_fmts))
