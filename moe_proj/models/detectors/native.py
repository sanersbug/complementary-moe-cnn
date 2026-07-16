from __future__ import annotations

import torch
import torch.nn as nn

from moe_proj.config import normalize_head_scales
from moe_proj.models.backbones.convnext_moe import ConvNeXtMoEBackbone
from moe_proj.models.heads.simple_detect import SimpleDetectHead


class NativeDetector(nn.Module):
    """backbone + 检测头；forward 返回 (preds_per_scale, aux_gate_probs, channel_weights)。"""

    def __init__(
        self,
        backbone: nn.Module,
        head: nn.Module,
        *,
        img_size: int = 640,
        head_scales: str = "all",
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.img_size = img_size
        self.head_scales = normalize_head_scales(head_scales)
        self.strides: list[int] = []

    def _head_input_features(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.head_scales == "last_only":
            return feats[-1:]
        return feats

    def forward(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        feats, aux, ch_w = self.backbone.forward_features(x)
        preds = self.head(self._head_input_features(feats))
        return preds, aux, ch_w


def build_native_detector(
    backbone: ConvNeXtMoEBackbone,
    num_classes: int,
    head_hidden: int,
    img_size: int,
    *,
    head_scales: str = "all",
) -> NativeDetector:
    mode = normalize_head_scales(head_scales)
    channels = list(backbone.out_channels)
    if mode == "last_only":
        channels = [channels[-1]]

    head = SimpleDetectHead(
        in_channels_list=channels,
        num_classes=num_classes,
        hidden_channels=head_hidden,
    )
    det = NativeDetector(
        backbone=backbone,
        head=head,
        img_size=img_size,
        head_scales=mode,
    )
    with torch.no_grad():
        dummy = torch.zeros(1, 3, img_size, img_size)
        feats, _, _ = backbone.forward_features(dummy)
        use_feats = feats[-1:] if mode == "last_only" else feats
        det.strides = [img_size // f.shape[-1] for f in use_feats]
    return det
