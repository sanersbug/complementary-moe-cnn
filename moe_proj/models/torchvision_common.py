from __future__ import annotations

from typing import Any

import torch.nn as nn


class MoETrainFormatWrapper(nn.Module):
    """将仅返回 logits 的分类网包装为 (logits, aux_gates, channel_weights)，与训练循环一致。"""

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, x):
        logits = self.backbone(x)
        return logits, [], []


def parse_tv_weights(weights_str: str | None, weights_enum_cls: Any) -> Any:
    if weights_str is None:
        return None
    s = str(weights_str).strip()
    if not s or s.lower() in ("none", "null"):
        return None
    if s.upper() == "DEFAULT":
        return weights_enum_cls.DEFAULT
    if hasattr(weights_enum_cls, s):
        return getattr(weights_enum_cls, s)
    raise ValueError(
        f"未知 tv_weights={weights_str!r}；可为 null、DEFAULT 或 {weights_enum_cls} 中的枚举名。"
    )
