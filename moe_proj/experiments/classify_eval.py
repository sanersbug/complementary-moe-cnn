from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from moe_proj.eval.metrics import (
    accuracy_top1,
    collect_expert_utilization_scalars,
    reset_expert_counts,
)
from moe_proj.eval.moe_route_stats import MoEGateBatchAccumulator
from moe_proj.eval.profile import (
    count_parameters,
    estimate_active_params_moe,
    profile_model_summary,
)
from moe_proj.losses.moe import unpack_moe_forward
from moe_proj.models.moe_block import block_has_channel_sparsity, is_moe_routing_block


@torch.no_grad()
def _run_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int | None = None,
) -> tuple[float, dict[str, float], dict[str, float], float | None]:
    model.eval()
    reset_expert_counts(model)
    gate_acc = MoEGateBatchAccumulator()
    correct = 0
    total = 0
    ch_sum = 0.0
    ch_n = 0

    for bi, (inputs, targets) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs, aux_losses, ch_weights = unpack_moe_forward(model(inputs))
        if aux_losses:
            gate_acc.step(aux_losses, ch_weights if ch_weights else None)
        if ch_weights:
            for w in ch_weights:
                ch_sum += float(w.mean().item())
                ch_n += 1
        c, n = accuracy_top1(outputs, targets)
        correct += c
        total += n

    acc = 100.0 * correct / max(total, 1)
    expert = collect_expert_utilization_scalars(
        model, key_prefix="expert", per_block=False
    )
    gate_soft = gate_acc.to_log_dict("moe_gate")
    ch_mean = (ch_sum / ch_n) if ch_n > 0 else None
    return acc, expert, gate_soft, ch_mean


def _stage_table_from_expert_scalars(expert: dict[str, float]) -> dict[str, dict[str, float]]:
    table: dict[str, dict[str, float]] = {}
    for k, v in expert.items():
        if not k.startswith("expert/stage_") or not k.endswith("_light_pct"):
            continue
        # expert/stage_0_light_pct → stage_0
        stage = k.split("/", 1)[1].removesuffix("_light_pct")
        heavy_k = k.replace("_light_pct", "_heavy_pct")
        table[stage] = {
            "light_pct": float(v),
            "heavy_pct": float(expert.get(heavy_k, 100.0 - v)),
        }
    return table


def evaluate_classify_checkpoint(
    model: nn.Module,
    train_loader: DataLoader,
    eval_loader: DataLoader,
    device: torch.device,
    *,
    dataset_name: str,
    input_size: int,
    max_train_batches: int | None = None,
) -> dict[str, Any]:
    profile = profile_model_summary(
        model, dataset_name=dataset_name, input_size=input_size, device=device
    )
    train_acc, train_expert, train_gate, train_ch = _run_loader(
        model,
        train_loader,
        device,
        max_batches=max_train_batches,
    )
    val_acc, val_expert, val_gate, val_ch = _run_loader(
        model, eval_loader, device
    )
    ch_mean = val_ch if val_ch is not None else train_ch
    active_m = estimate_active_params_moe(model, ch_mean)
    has_moe = any(is_moe_routing_block(m) for m in model.modules())
    has_ch = any(block_has_channel_sparsity(m) for m in model.modules())

    return {
        **profile,
        "params_m": profile["params_m"],
        "active_params_m": round(active_m / 1e6, 4) if active_m else None,
        "top1_acc_train": round(train_acc, 4),
        "top1_acc_val": round(val_acc, 4),
        "has_moe_routing": has_moe,
        "has_channel_sparsity": has_ch,
        "channel_sparsity_mean": round(ch_mean, 4) if ch_mean is not None else None,
        "expert_utilization": {
            "train": _stage_table_from_expert_scalars(train_expert),
            "val": _stage_table_from_expert_scalars(val_expert),
        },
        "gate_soft_stats": {
            "train": train_gate,
            "val": val_gate,
        },
    }
