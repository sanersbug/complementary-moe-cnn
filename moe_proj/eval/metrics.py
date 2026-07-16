from __future__ import annotations

import torch
import torch.nn as nn

from moe_proj.models.moe_block import is_hetero_moe_block


def _moe_stages(model: nn.Module):
    """分类 SimpleConvNeXtMoE 与检测 NativeDetector 的 stages 位置不同。"""
    if hasattr(model, "stages"):
        return model.stages
    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "stages"):
        return backbone.stages
    return None


@torch.no_grad()
def accuracy_top1(logits: torch.Tensor, targets: torch.Tensor) -> tuple[int, int]:
    _, predicted = logits.max(1)
    correct = predicted.eq(targets).sum().item()
    return correct, targets.size(0)


def _block_num_experts(block: nn.Module) -> int:
    n = getattr(block, "num_gate_classes", None)
    if n is not None:
        return int(n)
    return int(block.expert_counts.numel())


def reset_expert_counts(model: nn.Module, num_experts: int = 2) -> None:
    for m in model.modules():
        if is_hetero_moe_block(m):
            m.expert_counts = torch.zeros(_block_num_experts(m))


def collect_expert_utilization_scalars(
    model: nn.Module,
    *,
    key_prefix: str,
    per_block: bool = True,
) -> dict[str, float]:
    """
    从各异构 MoE 块（V2/V3）的 expert_counts 汇总标量，供 SwanLab / 论文作图。

    定义与控制台「Expert Utilization」一致：对 gate softmax 做 **argmax（top-1 路由）**，
    在「当前计数区间」内按样本累计每个专家的选中次数，再换算为占比。
    注意：调用方应在所关心的数据上先 reset_expert_counts，再跑 forward，再调用本函数。
    """
    out: dict[str, float] = {}
    stages = _moe_stages(model)
    if stages is None:
        return out
    if not any(is_hetero_moe_block(m) for m in model.modules()):
        return out

    p = key_prefix.rstrip("/")

    stage_light: list[float] = []
    for si, stage in enumerate(stages):
        light_sum = 0.0
        heavy_sum = 0.0
        block_count = 0
        for block in stage:
            if is_hetero_moe_block(block):
                counts = block.expert_counts
                total = float(counts.sum().item())
                if total > 0.0:
                    lp = float(counts[0].item() / total * 100.0)
                    hp = float(counts[1:].sum().item() / total * 100.0)
                    light_sum += lp
                    heavy_sum += hp
                    block_count += 1
        if block_count > 0:
            s_lp = light_sum / block_count
            s_hp = heavy_sum / block_count
            out[f"{p}/stage_{si}_light_pct"] = s_lp
            out[f"{p}/stage_{si}_heavy_pct"] = s_hp
            stage_light.append(s_lp)

    if stage_light:
        pooled = sum(stage_light) / len(stage_light)
        out[f"{p}/pooled_light_pct"] = pooled
        out[f"{p}/pooled_heavy_pct"] = 100.0 - pooled
        # 与 50-50 理想分配的 L1 偏差（0 表示完美均衡，最大 100）
        out[f"{p}/pooled_balance_l1_vs_uniform_pct"] = abs(pooled - 50.0) * 2.0

    if per_block:
        gi = 0
        for stage in stages:
            for block in stage:
                if not is_hetero_moe_block(block):
                    continue
                counts = block.expert_counts
                total = float(counts.sum().item())
                if total > 0.0:
                    lp = float(counts[0].item() / total * 100.0)
                    out[f"{p}/block_{gi}_light_pct"] = lp
                    out[f"{p}/block_{gi}_heavy_pct"] = 100.0 - lp
                    if counts.numel() >= 3:
                        out[f"{p}/block_{gi}_spatial_pct"] = float(
                            counts[1].item() / total * 100.0
                        )
                        out[f"{p}/block_{gi}_ctx_pct"] = float(
                            counts[2].item() / total * 100.0
                        )
                gi += 1

    return out


def format_expert_utilization(model: nn.Module) -> str:
    if not any(is_hetero_moe_block(m) for m in model.modules()):
        return "  (当前模型无 MoE 专家块，跳过专家利用率统计)"
    lines: list[str] = []
    stages = _moe_stages(model)
    if stages is None:
        return "  (当前模型无 MoE 专家块，跳过专家利用率统计)"
    for i, stage in enumerate(stages):
        light_sum = 0.0
        heavy_sum = 0.0
        block_count = 0
        for block in stage:
            if is_hetero_moe_block(block):
                counts = block.expert_counts
                total_counts = counts.sum()
                if total_counts > 0:
                    light_sum += counts[0] / total_counts
                    heavy_sum += counts[1:].sum() / total_counts
                    block_count += 1
        if block_count > 0:
            lines.append(
                f"  Stage {i}: Light: {light_sum / block_count * 100:.1f}%, "
                f"Heavy: {heavy_sum / block_count * 100:.1f}%"
            )
    return "\n".join(lines)
