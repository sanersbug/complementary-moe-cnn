from __future__ import annotations

import importlib.util
from typing import Any, Callable

import torch.nn as nn

from moe_proj.models.torchvision_common import MoETrainFormatWrapper, parse_tv_weights


def _convnextv2_module() -> Any | None:
    spec = importlib.util.find_spec("torchvision.models.convnextv2")
    if spec is None:
        return None
    return importlib.import_module("torchvision.models.convnextv2")


def build_torchvision_convnext_v1(
    variant: str,
    num_classes: int,
    drop_path_rate: float,
    weights_str: str | None,
) -> nn.Module:
    from torchvision.models import (
        ConvNeXt_Base_Weights,
        ConvNeXt_Large_Weights,
        ConvNeXt_Small_Weights,
        ConvNeXt_Tiny_Weights,
        convnext_base,
        convnext_large,
        convnext_small,
        convnext_tiny,
    )

    v = variant.strip().lower()
    table: dict[str, tuple[Callable[..., nn.Module], Any]] = {
        "tiny": (convnext_tiny, ConvNeXt_Tiny_Weights),
        "small": (convnext_small, ConvNeXt_Small_Weights),
        "base": (convnext_base, ConvNeXt_Base_Weights),
        "large": (convnext_large, ConvNeXt_Large_Weights),
    }
    if v not in table:
        raise ValueError(f"convnext_v1_tv: tv_variant 必须是 {sorted(table)}，收到 {variant!r}")
    fn, w_enum = table[v]
    weights = parse_tv_weights(weights_str, w_enum)
    net = fn(
        weights=weights,
        stochastic_depth_prob=float(drop_path_rate),
        num_classes=num_classes,
    )
    return MoETrainFormatWrapper(net)


def _find_convnext_v2_weights_enum(mod: Any, variant: str) -> Any | None:
    v = variant.strip().lower()
    for name in dir(mod):
        if not name.startswith("ConvNeXt_V2_") or not name.endswith("_Weights"):
            continue
        mid = name[len("ConvNeXt_V2_") : -len("_Weights")]
        if mid.lower().replace("_", "") == v.replace("_", ""):
            return getattr(mod, name)
    return None


def build_torchvision_convnext_v2(
    variant: str,
    num_classes: int,
    drop_path_rate: float,
    weights_str: str | None,
) -> nn.Module:
    mod = _convnextv2_module()
    if mod is None:
        raise ImportError(
            "当前 torchvision 不包含 ConvNeXt V2（无子模块 torchvision.models.convnextv2）。"
            "请升级 torchvision 与 torch 到官方配套较新版本后再使用 model.type=convnext_v2_tv。"
        )

    v = variant.strip().lower()
    fn_name = f"convnextv2_{v}"
    fn = getattr(mod, fn_name, None)
    if fn is None or not callable(fn):
        candidates = sorted(
            n.replace("convnextv2_", "")
            for n in dir(mod)
            if n.startswith("convnextv2_")
            and not n.endswith("Weights")
            and callable(getattr(mod, n, None))
        )
        raise ValueError(
            f"convnext_v2_tv: 未找到 {fn_name!r}。当前 torchvision 提供的变体后缀: {candidates}"
        )

    w_cls_name = "ConvNeXt_V2_" + v.title() + "_Weights"
    w_enum = getattr(mod, w_cls_name, None)
    if w_enum is None:
        w_enum = _find_convnext_v2_weights_enum(mod, v)

    if (
        weights_str
        and str(weights_str).strip()
        and str(weights_str).strip().lower() not in ("none", "null")
        and w_enum is None
    ):
        raise ValueError(
            f"未找到与变体 {variant!r} 对应的 Weights 枚举（已尝试 {w_cls_name!r}），无法加载 tv_weights。"
        )

    weights = parse_tv_weights(weights_str, w_enum) if w_enum is not None else None

    try:
        net = fn(
            weights=weights,
            stochastic_depth_prob=float(drop_path_rate),
            num_classes=num_classes,
        )
    except TypeError:
        net = fn(weights=weights, num_classes=num_classes)

    return MoETrainFormatWrapper(net)
