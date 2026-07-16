from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models.convnext import LayerNorm2d

from moe_proj.models.backbones.stem import (
    build_stem,
    resolve_stem_mode,
    stem_output_stride,
)
from moe_proj.models.moe_block import (
    build_moe_block,
    is_moe_routing_block,
    normalize_moe_block_version,
)


def _run_stage_block(
    block: nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    out = block(x)
    if isinstance(out, torch.Tensor):
        return out, None, None
    if len(out) == 3:
        return out[0], out[1], out[2]
    if len(out) == 2:
        return out[0], out[1], None
    raise TypeError(f"未知 block 输出长度 {len(out)}")


class ConvNeXtMoEBackbone(nn.Module):
    """多阶段 ConvNeXt 风格骨干；块类型由 moe_block_version 控制。"""

    def __init__(
        self,
        in_channels: int = 3,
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
    ) -> None:
        super().__init__()
        if dims is None:
            dims = [64, 128, 256]
        if depths is None:
            depths = [2, 2, 2]
        self.dims = list(dims)
        self.out_channels = list(dims)
        self.moe_block_version = normalize_moe_block_version(moe_block_version)
        if stage_moe_block_versions is not None:
            if len(stage_moe_block_versions) != len(dims):
                raise ValueError(
                    f"stage_moe_block_versions 长度 {len(stage_moe_block_versions)} "
                    f"须与 dims 长度 {len(dims)} 一致"
                )
            self.stage_moe_block_versions = [
                normalize_moe_block_version(v) for v in stage_moe_block_versions
            ]
        else:
            self.stage_moe_block_versions = None
        self.condconv_num_experts = int(condconv_num_experts)
        self.condconv_both_pw = bool(condconv_both_pw)
        self.stem_mode = resolve_stem_mode(
            stem_mode, dataset_name=dataset_name, input_size=input_size
        )

        self.stem = build_stem(in_channels, dims[0], self.stem_mode)
        self.stages = nn.ModuleList()

        total_depths = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depths)]
        dpr_idx = 0

        for i in range(len(dims)):
            stage_blocks = nn.Sequential()
            if i > 0:
                downsample = nn.Sequential(
                    LayerNorm2d(dims[i - 1]),
                    nn.Conv2d(dims[i - 1], dims[i], kernel_size=2, stride=2),
                )
                stage_blocks.append(downsample)
            stage_ver = (
                self.stage_moe_block_versions[i]
                if self.stage_moe_block_versions is not None
                else self.moe_block_version
            )
            for _ in range(depths[i]):
                stage_blocks.append(
                    build_moe_block(
                        stage_ver,
                        dims[i],
                        drop_path=dpr[dpr_idx],
                        condconv_num_experts=self.condconv_num_experts,
                        condconv_both_pw=self.condconv_both_pw,
                    )
                )
                dpr_idx += 1
            self.stages.append(stage_blocks)

    def forward_features(
        self, x: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]]:
        aux_losses: list[torch.Tensor] = []
        channel_weights: list[torch.Tensor] = []
        feats: list[torch.Tensor] = []
        x = self.stem(x)
        for stage in self.stages:
            for block in stage:
                if isinstance(block, nn.Sequential):
                    x = block(x)
                    continue
                x, gate_probs, ch_w = _run_stage_block(block, x)
                if gate_probs is not None:
                    aux_losses.append(gate_probs)
                if ch_w is not None:
                    channel_weights.append(ch_w)
            feats.append(x)
        return feats, aux_losses, channel_weights

    @property
    def stride(self) -> int:
        return stem_output_stride(self.stem_mode, len(self.dims))


def build_convnext_moe_backbone(
    cfg_backbone,
    *,
    dataset_name: str | None = None,
    input_size: int | None = None,
) -> ConvNeXtMoEBackbone:
    moe_ver = getattr(cfg_backbone, "moe_block_version", "full")
    stage_vers = getattr(cfg_backbone, "stage_moe_block_versions", None)
    return ConvNeXtMoEBackbone(
        in_channels=cfg_backbone.in_channels,
        dims=list(cfg_backbone.dims),
        depths=list(cfg_backbone.depths),
        drop_path_rate=cfg_backbone.drop_path_rate,
        stem_mode=getattr(cfg_backbone, "stem_mode", "auto"),
        moe_block_version=moe_ver,
        stage_moe_block_versions=list(stage_vers) if stage_vers else None,
        dataset_name=dataset_name,
        input_size=input_size,
        condconv_num_experts=int(
            getattr(cfg_backbone, "condconv_num_experts", 2) or 2
        ),
        condconv_both_pw=bool(getattr(cfg_backbone, "condconv_both_pw", False)),
    )
