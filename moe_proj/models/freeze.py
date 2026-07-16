from __future__ import annotations

import torch.nn as nn


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """设置 NativeDetector.backbone 是否参与优化（检测 native 分支）。"""
    if not hasattr(model, "backbone"):
        raise AttributeError("模型无 backbone 属性，无法 freeze_backbone。")
    for p in model.backbone.parameters():
        p.requires_grad = trainable


def apply_freeze_backbone(model: nn.Module, freeze: bool) -> dict[str, float | int | bool]:
    """
    freeze=True：只训练 head（及非 backbone 部分）；backbone 前向仍执行，但不更新权重。
    返回可训练参数量统计，供日志与 SwanLab。
    """
    if freeze:
        set_backbone_trainable(model, False)
    else:
        set_backbone_trainable(model, True)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    backbone_total = sum(p.numel() for p in model.backbone.parameters())
    backbone_trainable = sum(
        p.numel() for p in model.backbone.parameters() if p.requires_grad
    )
    return {
        "freeze_backbone": freeze,
        "params_total": total,
        "params_trainable": trainable,
        "params_backbone_total": backbone_total,
        "params_backbone_trainable": backbone_trainable,
    }


def trainable_parameters(model: nn.Module):
    return (p for p in model.parameters() if p.requires_grad)
