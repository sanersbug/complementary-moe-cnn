from __future__ import annotations

from typing import TYPE_CHECKING

import torch.nn as nn

from moe_proj.data.build import normalize_dataset_name
from moe_proj.models.backbones.convnext_moe import build_convnext_moe_backbone
from moe_proj.models.convnext_moe import SimpleConvNeXtMoE
from moe_proj.models.detectors.native import build_native_detector
from moe_proj.models.moe_block import is_moe_routing_block, normalize_moe_block_version
from moe_proj.models.torchvision_baselines import (
    build_torchvision_efficientnet,
    build_torchvision_mobilenet_v2,
    build_torchvision_mobilenet_v3,
    build_torchvision_resnet,
    build_torchvision_shufflenet_v2,
)
from moe_proj.models.torchvision_convnext import (
    build_torchvision_convnext_v1,
    build_torchvision_convnext_v2,
)

if TYPE_CHECKING:
    from moe_proj.config import TrainJobConfig

TORCHVISION_CONVNEXT_V1_TYPES = frozenset(
    {
        "convnext_v1_tv",
        "tv_convnext",
        "torchvision_convnext",
        "convnext_tv",
    }
)

TORCHVISION_CONVNEXT_V2_TYPES = frozenset(
    {
        "convnext_v2_tv",
        "tv_convnextv2",
        "torchvision_convnextv2",
    }
)

TORCHVISION_CONVNEXT_TYPES = TORCHVISION_CONVNEXT_V1_TYPES | TORCHVISION_CONVNEXT_V2_TYPES

RESNET_TV_TYPES = frozenset({"resnet_tv", "tv_resnet", "torchvision_resnet", "resnet18", "resnet34", "resnet50"})

MOBILENET_V2_TV_TYPES = frozenset(
    {"mobilenet_v2_tv", "tv_mobilenet_v2", "torchvision_mobilenet_v2", "mobilenet_v2"}
)

MOBILENET_V3_TV_TYPES = frozenset(
    {
        "mobilenet_v3_tv",
        "tv_mobilenet_v3",
        "torchvision_mobilenet_v3",
        "mobilenet_v3",
        "mobilenet_v3_large",
        "mobilenet_v3_small",
    }
)

SHUFFLENET_V2_TV_TYPES = frozenset(
    {
        "shufflenet_v2_tv",
        "tv_shufflenet_v2",
        "torchvision_shufflenet_v2",
        "shufflenet_v2",
        "shufflenet_v2_x1_0",
    }
)

EFFICIENTNET_TV_TYPES = frozenset(
    {
        "efficientnet_tv",
        "tv_efficientnet",
        "torchvision_efficientnet",
        "efficientnet_b0",
        "efficientnet_b1",
    }
)

TORCHVISION_CLASSIFIER_TYPES = (
    TORCHVISION_CONVNEXT_TYPES
    | RESNET_TV_TYPES
    | MOBILENET_V2_TV_TYPES
    | MOBILENET_V3_TV_TYPES
    | SHUFFLENET_V2_TV_TYPES
    | EFFICIENTNET_TV_TYPES
)

# model.type 别名 → (规范 type, 默认 tv_variant)；variant 为 tiny 时视为未指定
_TYPE_ALIASES: dict[str, tuple[str, str]] = {
    "resnet18": ("resnet_tv", "18"),
    "resnet34": ("resnet_tv", "34"),
    "resnet50": ("resnet_tv", "50"),
    "mobilenet_v2": ("mobilenet_v2_tv", "1.0"),
    "mobilenet_v3": ("mobilenet_v3_tv", "large"),
    "mobilenet_v3_large": ("mobilenet_v3_tv", "large"),
    "mobilenet_v3_small": ("mobilenet_v3_tv", "small"),
    "shufflenet_v2": ("shufflenet_v2_tv", "x1_0"),
    "shufflenet_v2_x1_0": ("shufflenet_v2_tv", "x1_0"),
    "efficientnet_b0": ("efficientnet_tv", "b0"),
    "efficientnet_b1": ("efficientnet_tv", "b1"),
}


def _tv_variant_as_str(value: object) -> str:
    """YAML 可能把 1.0、18 解析成 float/int，统一成字符串再 .strip()。"""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip().lower()
    return str(value).strip().lower()


def _resolve_model_type_and_variant(cfg: "TrainJobConfig") -> tuple[str, str]:
    kind = str(cfg.model.type).strip().lower()
    variant = _tv_variant_as_str(cfg.model.tv_variant)
    if kind in _TYPE_ALIASES:
        kind, default_var = _TYPE_ALIASES[kind]
        if variant in ("", "tiny"):
            variant = default_var
    return kind, variant


def is_torchvision_classifier_job(cfg: "TrainJobConfig") -> bool:
    """torchvision 官方分类骨干（无 MoE 辅助损失）。"""
    kind, _ = _resolve_model_type_and_variant(cfg)
    return kind in TORCHVISION_CLASSIFIER_TYPES


def is_torchvision_convnext_job(cfg: "TrainJobConfig") -> bool:
    """兼容旧名；等价于 ConvNeXt 子集。"""
    kind, _ = _resolve_model_type_and_variant(cfg)
    return kind in TORCHVISION_CONVNEXT_TYPES


def is_torchvision_convnext_v2_job(cfg: "TrainJobConfig") -> bool:
    kind, _ = _resolve_model_type_and_variant(cfg)
    return kind in TORCHVISION_CONVNEXT_V2_TYPES


def model_uses_moe_auxiliary(model: nn.Module) -> bool:
    """是否包含 MoE 门控产生的辅助损失项（与 yaml 中 aux_weight 对应）。"""
    return any(is_moe_routing_block(m) for m in model.modules())


def build_model(cfg: "TrainJobConfig", num_classes: int) -> nn.Module:
    """根据配置构建分类模型。"""
    kind, variant = _resolve_model_type_and_variant(cfg)

    if kind in (
        "convnext_moe",
        "convnext_moe_v4",
        "moe",
        "moe_v4",
        "custom_convnext_moe",
        "convnext_dense",
    ):
        if cfg.model.in_channels != 3:
            raise ValueError("当前 SimpleConvNeXtMoE 仅支持 in_channels=3。")
        ds_key = normalize_dataset_name(cfg.data.name)
        moe_ver = cfg.model.moe_block_version
        if kind == "convnext_dense":
            moe_ver = "dense"
        elif kind in ("convnext_moe_v4", "moe_v4"):
            moe_ver = normalize_moe_block_version(moe_ver)
            if moe_ver == "full":
                moe_ver = "full_v4"
        stage_vers = getattr(cfg.model, "stage_moe_block_versions", None)
        condconv_experts = int(getattr(cfg.model, "condconv_num_experts", 2) or 2)
        condconv_both_pw = bool(getattr(cfg.model, "condconv_both_pw", False))
        return SimpleConvNeXtMoE(
            in_channels=cfg.model.in_channels,
            num_classes=num_classes,
            dims=list(cfg.model.dims),
            depths=list(cfg.model.depths),
            drop_path_rate=cfg.model.drop_path_rate,
            stem_mode=cfg.model.stem_mode,
            moe_block_version=moe_ver,
            stage_moe_block_versions=list(stage_vers) if stage_vers else None,
            dataset_name=ds_key,
            condconv_num_experts=condconv_experts,
            condconv_both_pw=condconv_both_pw,
        )

    if kind in TORCHVISION_CONVNEXT_V2_TYPES:
        return build_torchvision_convnext_v2(
            variant=variant,
            num_classes=num_classes,
            drop_path_rate=cfg.model.drop_path_rate,
            weights_str=cfg.model.tv_weights,
        )

    if kind in TORCHVISION_CONVNEXT_V1_TYPES:
        return build_torchvision_convnext_v1(
            variant=variant,
            num_classes=num_classes,
            drop_path_rate=cfg.model.drop_path_rate,
            weights_str=cfg.model.tv_weights,
        )

    if kind in RESNET_TV_TYPES:
        return build_torchvision_resnet(
            variant=variant,
            num_classes=num_classes,
            weights_str=cfg.model.tv_weights,
        )

    if kind in MOBILENET_V2_TV_TYPES:
        return build_torchvision_mobilenet_v2(
            variant=variant,
            num_classes=num_classes,
            weights_str=cfg.model.tv_weights,
        )

    if kind in MOBILENET_V3_TV_TYPES:
        return build_torchvision_mobilenet_v3(
            variant=variant,
            num_classes=num_classes,
            weights_str=cfg.model.tv_weights,
        )

    if kind in SHUFFLENET_V2_TV_TYPES:
        return build_torchvision_shufflenet_v2(
            variant=variant,
            num_classes=num_classes,
            weights_str=cfg.model.tv_weights,
        )

    if kind in EFFICIENTNET_TV_TYPES:
        return build_torchvision_efficientnet(
            variant=variant,
            num_classes=num_classes,
            weights_str=cfg.model.tv_weights,
        )

    supported = sorted(
        {
            "convnext_moe",
            "convnext_dense",
            *TORCHVISION_CONVNEXT_TYPES,
            *RESNET_TV_TYPES,
            *MOBILENET_V2_TV_TYPES,
            *MOBILENET_V3_TV_TYPES,
            *SHUFFLENET_V2_TV_TYPES,
            *EFFICIENTNET_TV_TYPES,
        }
    )
    raise ValueError(f"未知 model.type={cfg.model.type!r}；可选: {supported}")


def build_detector(cfg: "TrainJobConfig", num_classes: int) -> nn.Module:
    """检测任务：family=native 时构建 backbone+head。"""
    family = cfg.model.family.strip().lower()
    if family == "ultralytics":
        raise ValueError("model.family=ultralytics 请走 benchmarks.ultralytics_runner，勿调用 build_detector。")

    btype = cfg.model.backbone.type.strip().lower()
    if btype in ("convnext_moe", "moe", "custom_convnext_moe"):
        ds_key = normalize_dataset_name(cfg.data.name) if cfg.data.name else None
        backbone = build_convnext_moe_backbone(
            cfg.model.backbone,
            dataset_name=ds_key,
            input_size=cfg.detect.img_size,
        )
    else:
        raise ValueError(
            f"检测骨干暂不支持 backbone.type={cfg.model.backbone.type!r}；"
            "当前仅 convnext_moe（后续可扩展 tv 多尺度特征）。"
        )

    htype = cfg.model.head.type.strip().lower()
    if htype not in ("simple_detect", "simple"):
        raise ValueError(f"未知 head.type={cfg.model.head.type!r}")

    return build_native_detector(
        backbone=backbone,
        num_classes=num_classes,
        head_hidden=cfg.model.head.hidden_channels,
        img_size=cfg.detect.img_size,
        head_scales=cfg.detect.head_scales,
    )
