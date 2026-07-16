from __future__ import annotations

import torch
import torch.nn as nn

from moe_proj.losses.moe import load_balancing_loss
from moe_proj.eval.metrics import _moe_stages
from moe_proj.models.moe_block import is_hetero_moe_block


class MoEGateBatchAccumulator:
    """
    在一个 epoch 内按 batch 累积门控软统计与负载均衡辅助项（与训练时每个 batch 的 loss_aux 一致）。

    - lb_aux_batch_mean: 各 batch 上 load_balancing_loss 的算术平均（不是全 epoch 拼成一个超大 batch 的值）。
    - mean_p_light / mean_gate_entropy / lb_term: 对 batch 维先算统计量，再在 epoch 内对 batch 算术平均。
    """

    def __init__(self) -> None:
        self.lb_batch_vals: list[float] = []
        self.block_p0: list[list[float]] | None = None
        self.block_entropy: list[list[float]] | None = None
        self.block_lb_term: list[list[float]] | None = None

    def step(
        self,
        aux_losses: list[torch.Tensor],
        channel_weights_list: list[torch.Tensor] | None = None,
    ) -> None:
        if not aux_losses:
            return
        with torch.no_grad():
            self.lb_batch_vals.append(
                float(
                    load_balancing_loss(aux_losses, channel_weights_list).item()
                )
            )
        L = len(aux_losses)
        if self.block_p0 is None:
            self.block_p0 = [[] for _ in range(L)]
            self.block_entropy = [[] for _ in range(L)]
            self.block_lb_term = [[] for _ in range(L)]
        for i, g in enumerate(aux_losses):
            g = g.detach().float()
            pmean = g.mean(dim=0)
            ent = (-(g * g.clamp(min=1e-8).log()).sum(dim=-1)).mean().item()
            lb_term = ((pmean - 0.5) ** 2).mean().item()
            self.block_p0[i].append(float(pmean[0].item()))
            self.block_entropy[i].append(ent)
            self.block_lb_term[i].append(lb_term)

    def to_log_dict(self, key_prefix: str) -> dict[str, float]:
        p = key_prefix.rstrip("/")
        if not self.lb_batch_vals:
            return {}
        out: dict[str, float] = {
            f"{p}/lb_aux_batch_mean": sum(self.lb_batch_vals) / len(self.lb_batch_vals),
        }
        assert self.block_p0 is not None and self.block_entropy is not None and self.block_lb_term is not None
        L = len(self.block_p0)
        pooled_p0 = 0.0
        pooled_ent = 0.0
        pooled_lb = 0.0
        for i in range(L):
            n0 = max(len(self.block_p0[i]), 1)
            mp0 = sum(self.block_p0[i]) / n0
            ment = sum(self.block_entropy[i]) / max(len(self.block_entropy[i]), 1)
            mlb = sum(self.block_lb_term[i]) / max(len(self.block_lb_term[i]), 1)
            out[f"{p}/block_{i}_mean_p_light"] = mp0
            out[f"{p}/block_{i}_mean_p_heavy"] = 1.0 - mp0
            out[f"{p}/block_{i}_mean_gate_entropy"] = ment
            out[f"{p}/block_{i}_lb_term_batch_mean"] = mlb
            pooled_p0 += mp0
            pooled_ent += ment
            pooled_lb += mlb
        out[f"{p}/pooled_mean_p_light"] = pooled_p0 / L
        out[f"{p}/pooled_mean_p_heavy"] = 1.0 - out[f"{p}/pooled_mean_p_light"]
        out[f"{p}/pooled_mean_gate_entropy"] = pooled_ent / L
        out[f"{p}/pooled_lb_term_batch_mean"] = pooled_lb / L
        pl = out[f"{p}/pooled_mean_p_light"]
        out[f"{p}/pooled_gate_balance_l1_vs_uniform_pct"] = abs(pl - 0.5) * 200.0
        return out


def moe_gate_metrics_single_batch(
    aux_losses: list[torch.Tensor],
    key_prefix: str = "moe",
    channel_weights_list: list[torch.Tensor] | None = None,
) -> dict[str, float]:
    """单个验证 batch 的门控与 LB 标量（用于 eval_step 曲线）。"""
    p = key_prefix.rstrip("/")
    if not aux_losses:
        return {}
    out: dict[str, float] = {}
    with torch.no_grad():
        out[f"{p}/lb_aux"] = float(
            load_balancing_loss(aux_losses, channel_weights_list).item()
        )
    for i, g in enumerate(aux_losses):
        g = g.detach().float()
        pmean = g.mean(dim=0)
        ent = (-(g * g.clamp(min=1e-8).log()).sum(dim=-1)).mean().item()
        lb_term = ((pmean - 0.5) ** 2).mean().item()
        out[f"{p}/block_{i}_mean_p_light"] = float(pmean[0].item())
        out[f"{p}/block_{i}_mean_p_heavy"] = float(pmean[1].item())
        out[f"{p}/block_{i}_mean_gate_entropy"] = ent
        out[f"{p}/block_{i}_lb_term"] = lb_term
    L = len(aux_losses)
    pl = sum(out[f"{p}/block_{j}_mean_p_light"] for j in range(L)) / L
    out[f"{p}/pooled_mean_p_light"] = pl
    out[f"{p}/pooled_mean_gate_entropy"] = sum(
        out[f"{p}/block_{j}_mean_gate_entropy"] for j in range(L)
    ) / L
    out[f"{p}/pooled_lb_term"] = sum(out[f"{p}/block_{j}_lb_term"] for j in range(L)) / L
    out[f"{p}/pooled_gate_balance_l1_vs_uniform_pct"] = abs(pl - 0.5) * 200.0
    return out


def snapshot_moe_expert_counts(model: nn.Module) -> list[torch.Tensor]:
    """与 stages 遍历顺序一致的各 MoE 块 expert_counts 快照。"""
    snaps: list[torch.Tensor] = []
    stages = _moe_stages(model)
    if stages is None:
        return snaps
    for stage in stages:
        for block in stage:
            if is_hetero_moe_block(block):
                snaps.append(block.expert_counts.clone())
    return snaps


def expert_delta_batch_to_log(
    before: list[torch.Tensor],
    after: list[torch.Tensor],
    key_prefix: str,
    *,
    per_block: bool,
) -> dict[str, float]:
    """由相邻两次 expert_counts 快照得到「本 batch」top-1 路由占比（仅本 batch 增量）。"""
    p = key_prefix.rstrip("/")
    if len(before) != len(after) or not before:
        return {}
    out: dict[str, float] = {}
    pooled_lights: list[float] = []
    for i, (b, a) in enumerate(zip(before, after)):
        d = a - b
        tot = float(d.sum().item())
        if tot <= 0.0:
            continue
        lp = float(d[0].item() / tot * 100.0)
        if per_block:
            out[f"{p}/block_{i}_light_pct_batch"] = lp
            out[f"{p}/block_{i}_heavy_pct_batch"] = 100.0 - lp
        pooled_lights.append(lp)
    if pooled_lights:
        pl = sum(pooled_lights) / len(pooled_lights)
        out[f"{p}/pooled_light_pct_batch"] = pl
        out[f"{p}/pooled_heavy_pct_batch"] = 100.0 - pl
        out[f"{p}/pooled_balance_l1_vs_uniform_pct_batch"] = abs(pl - 50.0) * 2.0
    return out
