from __future__ import annotations

import torch
import torch.nn as nn


class SimpleDetectHead(nn.Module):
    """每尺度 1×1 卷积预测 (4 box + num_classes)；训练时由 losses 做 grid 分配。"""

    def __init__(
        self,
        in_channels_list: list[int],
        num_classes: int,
        hidden_channels: int = 256,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.out_per_cell = 4 + num_classes
        self.heads = nn.ModuleList()
        for c in in_channels_list:
            self.heads.append(
                nn.Sequential(
                    nn.Conv2d(c, hidden_channels, kernel_size=1),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(hidden_channels, self.out_per_cell, kernel_size=1),
                )
            )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        return [head(f) for head, f in zip(self.heads, features)]
