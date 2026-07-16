from __future__ import annotations

import torch.nn as nn
from torchvision.models.convnext import LayerNorm2d

# 与 moe_proj.data.build.normalize_dataset_name 对齐的常用输入边长
_DATASET_INPUT_SIZE: dict[str, int] = {
    "cifar100": 32,
    "tiny_imagenet": 64,
    "imagenet100": 224,
    "imagenet1k": 224,
    "cub200": 224,
    "stanford_cars": 224,
    "aid": 224,
    "caltech101": 224,
    "nwpu_resisc45": 224,
    "ucm": 224,
    "whu_rs19": 224,
}


def resolve_stem_mode(
    stem_mode: str,
    *,
    dataset_name: str | None = None,
    input_size: int | None = None,
) -> str:
    """
    解析 MoE 骨干 stem 模式。

    - cifar: 3×3 stride1（适合 ≤64 边长）
    - convnext: 4×4 stride4（ImageNet / ConvNeXt 标准，224 输入时 Stage2≈14×14）
    - auto: tiny/cifar 数据集 → cifar；input_size≥128 或其余 224 类数据 → convnext
    """
    mode = (stem_mode or "auto").strip().lower()
    if mode not in ("auto", "cifar", "convnext"):
        raise ValueError(
            f"未知 stem_mode={stem_mode!r}；可选 auto | cifar | convnext"
        )
    if mode != "auto":
        return mode

    if dataset_name:
        ds = dataset_name.strip().lower()
        if ds in ("cifar100", "tiny_imagenet"):
            return "cifar"
        return "convnext"

    if input_size is not None:
        return "convnext" if int(input_size) >= 128 else "cifar"

    return "convnext"


def stem_output_stride(stem_mode: str, num_stages: int) -> int:
    """骨干相对输入的总 stride（stem + 各 stage 间 stride-2）。"""
    stem_s = 4 if stem_mode == "convnext" else 1
    return stem_s * (2 ** max(0, num_stages - 1))


def stage_spatial_sizes(
    input_size: int, stem_mode: str, num_stages: int
) -> list[int]:
    """各 stage 输出特征图边长（正方形假设）。"""
    h = int(input_size)
    if stem_mode == "convnext":
        h //= 4
    sizes: list[int] = []
    for i in range(num_stages):
        if i > 0:
            h //= 2
        sizes.append(h)
    return sizes


def build_stem(
    in_channels: int, out_channels: int, stem_mode: str
) -> nn.Sequential:
    if stem_mode == "convnext":
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=4),
            LayerNorm2d(out_channels),
        )
    if stem_mode == "cifar":
        return nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=3, stride=1, padding=1
            ),
            LayerNorm2d(out_channels),
        )
    raise ValueError(f"未知 stem_mode={stem_mode!r}")


def default_input_size_for_dataset(dataset_name: str | None) -> int:
    if not dataset_name:
        return 224
    return _DATASET_INPUT_SIZE.get(dataset_name.strip().lower(), 224)
