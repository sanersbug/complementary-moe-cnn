from __future__ import annotations

from typing import Any, Callable

import torch.nn as nn

from moe_proj.models.torchvision_common import MoETrainFormatWrapper, parse_tv_weights


def _build_simple(
    fn: Callable[..., nn.Module],
    weights_enum: Any,
    *,
    num_classes: int,
    weights_str: str | None,
    extra_kw: dict[str, Any] | None = None,
) -> nn.Module:
    weights = parse_tv_weights(weights_str, weights_enum)
    kw: dict[str, Any] = {"weights": weights, "num_classes": num_classes}
    if extra_kw:
        kw.update(extra_kw)
    try:
        net = fn(**kw)
    except TypeError:
        net = fn(weights=weights, num_classes=num_classes)
    return MoETrainFormatWrapper(net)


def build_torchvision_resnet(
    variant: str,
    num_classes: int,
    weights_str: str | None,
    **_: Any,
) -> nn.Module:
    from torchvision.models import (
        ResNet18_Weights,
        ResNet34_Weights,
        ResNet50_Weights,
        resnet18,
        resnet34,
        resnet50,
    )

    table: dict[str, tuple[Callable[..., nn.Module], Any]] = {
        "18": (resnet18, ResNet18_Weights),
        "34": (resnet34, ResNet34_Weights),
        "50": (resnet50, ResNet50_Weights),
    }
    v = variant.strip().lower().replace("resnet", "")
    if v not in table:
        raise ValueError(
            f"resnet_tv: tv_variant 必须是 {sorted(table)}，收到 {variant!r}"
        )
    fn, w_enum = table[v]
    return _build_simple(fn, w_enum, num_classes=num_classes, weights_str=weights_str)


def build_torchvision_mobilenet_v2(
    variant: str,
    num_classes: int,
    weights_str: str | None,
    **_: Any,
) -> nn.Module:
    from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

    _ = variant  # 仅一种结构
    return _build_simple(
        mobilenet_v2, MobileNet_V2_Weights, num_classes=num_classes, weights_str=weights_str
    )


def build_torchvision_mobilenet_v3(
    variant: str,
    num_classes: int,
    weights_str: str | None,
    **_: Any,
) -> nn.Module:
    from torchvision.models import (
        MobileNet_V3_Large_Weights,
        MobileNet_V3_Small_Weights,
        mobilenet_v3_large,
        mobilenet_v3_small,
    )

    table: dict[str, tuple[Callable[..., nn.Module], Any]] = {
        "large": (mobilenet_v3_large, MobileNet_V3_Large_Weights),
        "small": (mobilenet_v3_small, MobileNet_V3_Small_Weights),
    }
    v = variant.strip().lower()
    if v not in table:
        raise ValueError(
            f"mobilenet_v3_tv: tv_variant 必须是 {sorted(table)}，收到 {variant!r}"
        )
    fn, w_enum = table[v]
    return _build_simple(fn, w_enum, num_classes=num_classes, weights_str=weights_str)


def build_torchvision_shufflenet_v2(
    variant: str,
    num_classes: int,
    weights_str: str | None,
    **_: Any,
) -> nn.Module:
    from torchvision.models import (
        ShuffleNet_V2_X0_5_Weights,
        ShuffleNet_V2_X1_0_Weights,
        ShuffleNet_V2_X1_5_Weights,
        ShuffleNet_V2_X2_0_Weights,
        shufflenet_v2_x0_5,
        shufflenet_v2_x1_0,
        shufflenet_v2_x1_5,
        shufflenet_v2_x2_0,
    )

    table: dict[str, tuple[Callable[..., nn.Module], Any]] = {
        "x0_5": (shufflenet_v2_x0_5, ShuffleNet_V2_X0_5_Weights),
        "x1_0": (shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights),
        "x1_5": (shufflenet_v2_x1_5, ShuffleNet_V2_X1_5_Weights),
        "x2_0": (shufflenet_v2_x2_0, ShuffleNet_V2_X2_0_Weights),
    }
    v = variant.strip().lower().replace("-", "_")
    aliases = {"1.0": "x1_0", "0.5": "x0_5", "1.5": "x1_5", "2.0": "x2_0"}
    v = aliases.get(v, v)
    if v not in table:
        raise ValueError(
            f"shufflenet_v2_tv: tv_variant 必须是 {sorted(table)}，收到 {variant!r}"
        )
    fn, w_enum = table[v]
    return _build_simple(fn, w_enum, num_classes=num_classes, weights_str=weights_str)


def build_torchvision_efficientnet(
    variant: str,
    num_classes: int,
    weights_str: str | None,
    **_: Any,
) -> nn.Module:
    from torchvision.models import (
        EfficientNet_B0_Weights,
        EfficientNet_B1_Weights,
        EfficientNet_B2_Weights,
        EfficientNet_B3_Weights,
        efficientnet_b0,
        efficientnet_b1,
        efficientnet_b2,
        efficientnet_b3,
    )

    table: dict[str, tuple[Callable[..., nn.Module], Any]] = {
        "b0": (efficientnet_b0, EfficientNet_B0_Weights),
        "b1": (efficientnet_b1, EfficientNet_B1_Weights),
        "b2": (efficientnet_b2, EfficientNet_B2_Weights),
        "b3": (efficientnet_b3, EfficientNet_B3_Weights),
    }
    v = variant.strip().lower()
    if v not in table:
        raise ValueError(
            f"efficientnet_tv: tv_variant 必须是 {sorted(table)}，收到 {variant!r}"
        )
    fn, w_enum = table[v]
    return _build_simple(fn, w_enum, num_classes=num_classes, weights_str=weights_str)
