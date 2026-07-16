from __future__ import annotations

from typing import Any

import torch


def unpack_moe_forward(
    out: Any,
) -> tuple[Any, list[torch.Tensor], list[torch.Tensor]]:
    """统一解包分类/检测前向：支持 (y, gate_list)、(y, gate_list, channel_list)。"""
    if not isinstance(out, tuple):
        return out, [], []
    if len(out) == 3:
        y, gates, ch = out
        return y, list(gates), list(ch)
    if len(out) == 2:
        y, gates = out
        return y, list(gates), []
    raise TypeError(
        "MoE 模型 forward 应返回长度为 2 或 3 的 tuple，"
        f"收到长度 {len(out)} 的 {type(out).__name__}"
    )


def load_balancing_loss(
    gate_probs_list: list[torch.Tensor],
    channel_weights_list: list[torch.Tensor] | None = None,
    *,
    sparsity_target: float = 0.3,
    balance_mode: str = "uniform",
    heavy_target_ratio: float = 0.3,
) -> torch.Tensor:
    """专家负载均衡 + 可选通道稀疏项（HeteroMoEBlockV3）。"""
    if not gate_probs_list:
        return torch.tensor(0.0)
    total_loss = torch.tensor(
        0.0, device=gate_probs_list[0].device, dtype=gate_probs_list[0].dtype
    )
    mode = (balance_mode or "uniform").strip().lower()
    for gates in gate_probs_list:
        if gates.size(-1) < 2:
            continue
        if mode == "target_ratio":
            # 2 类：index 1 = delta/Heavy；3 类：index 1+2 = 任一增量专家
            if gates.size(-1) >= 3:
                f_active = gates[:, 1:].sum(dim=-1).mean()
            else:
                f_active = gates[:, 1].mean()
            total_loss = total_loss + (f_active - heavy_target_ratio) ** 2
        else:
            mean_prob = gates.mean(dim=0)
            target = torch.ones_like(mean_prob) * 0.5
            total_loss = total_loss + ((mean_prob - target) ** 2).mean()

    if channel_weights_list:
        for weights in channel_weights_list:
            mean_weight = weights.mean()
            total_loss = total_loss + (mean_weight - sparsity_target) ** 2

    return total_loss
