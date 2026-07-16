from __future__ import annotations

import torch
import torch.nn as nn

from moe_proj.models.backbones.convnext_moe import ConvNeXtMoEBackbone


class SimpleConvNeXtMoE(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 100,
        dims: list[int] | None = None,
        depths: list[int] | None = None,
        drop_path_rate: float = 0.1,
        *,
        stem_mode: str = "auto",
        moe_block_version: str = "full",
        stage_moe_block_versions: list[str] | None = None,
        dataset_name: str | None = None,
        input_size: int | None = None,
        condconv_num_experts: int = 2,
        condconv_both_pw: bool = False,
    ):
        super().__init__()
        self.backbone = ConvNeXtMoEBackbone(
            in_channels=in_channels,
            dims=dims,
            depths=depths,
            drop_path_rate=drop_path_rate,
            stem_mode=stem_mode,
            moe_block_version=moe_block_version,
            stage_moe_block_versions=stage_moe_block_versions,
            dataset_name=dataset_name,
            input_size=input_size,
            condconv_num_experts=condconv_num_experts,
            condconv_both_pw=condconv_both_pw,
        )
        c = self.backbone.out_channels[-1]
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.LayerNorm(c),
            nn.Linear(c, num_classes),
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        feats, aux_losses, channel_weights = self.backbone.forward_features(x)
        out = self.head(feats[-1])
        return out, aux_losses, channel_weights
