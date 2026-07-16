from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from moe_proj.data.loader_meta import loader_batch_count
from moe_proj.eval.metrics import accuracy_top1, reset_expert_counts
from moe_proj.eval.moe_route_stats import (
    MoEGateBatchAccumulator,
    expert_delta_batch_to_log,
    moe_gate_metrics_single_batch,
    snapshot_moe_expert_counts,
)
from moe_proj.losses.moe import load_balancing_loss, unpack_moe_forward
from moe_proj.models.moe_block import is_hetero_moe_block


def train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    aux_weight: float,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    base_lr: float,
    scheduler_main: Any,
    grad_clip: float,
    collect_moe_gate_metrics: bool = False,
    show_progress: bool = True,
    sparsity_target: float = 0.3,
    balance_mode: str = "uniform",
    heavy_target_ratio: float = 0.3,
) -> tuple[float, float, dict[str, float]]:
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    if warmup_epochs > 0 and epoch < warmup_epochs:
        warmup_lr = base_lr * (epoch + 1) / warmup_epochs
        for param_group in optimizer.param_groups:
            param_group["lr"] = warmup_lr
    elif scheduler_main is not None:
        scheduler_main.step()

    gate_acc = MoEGateBatchAccumulator() if collect_moe_gate_metrics else None

    n_batches = 0
    pbar = tqdm(
        train_loader,
        desc=f"Epoch {epoch + 1}/{epochs}",
        disable=not show_progress,
        total=loader_batch_count(train_loader),
    )
    for batch_idx, (inputs, targets) in enumerate(pbar):
        if batch_idx == 0 and show_progress:
            pbar.write(
                f"[train] batch shape={tuple(inputs.shape)}, "
                f"expected_steps={loader_batch_count(train_loader)}"
            )
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        outputs, aux_losses, ch_weights = unpack_moe_forward(model(inputs))

        if gate_acc is not None:
            gate_acc.step(aux_losses, ch_weights if ch_weights else None)

        loss_main = criterion(outputs, targets)
        if not aux_losses:
            loss_aux = torch.zeros((), device=loss_main.device, dtype=loss_main.dtype)
        else:
            loss_aux = load_balancing_loss(
                aux_losses,
                ch_weights if ch_weights else None,
                sparsity_target=sparsity_target,
                balance_mode=balance_mode,
                heavy_target_ratio=heavy_target_ratio,
            )
        loss = loss_main + aux_weight * loss_aux

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        train_loss += loss.item()
        c, n = accuracy_top1(outputs, targets)
        correct += c
        total += n

        n_batches = batch_idx + 1
        pbar.set_postfix(
            {
                "Loss": f"{train_loss / n_batches:.3f}",
                "Acc": f"{100.0 * correct / total:.2f}%",
            }
        )

    train_moe = gate_acc.to_log_dict("train/moe") if gate_acc is not None else {}
    return train_loss / max(n_batches, 1), 100.0 * correct / max(total, 1), train_moe


@torch.no_grad()
def evaluate(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    num_experts: int = 2,
    collect_moe_gate_metrics: bool = False,
    *,
    criterion: nn.Module | None = None,
    aux_weight: float = 0.0,
    log_val_per_step: bool = False,
    log_val_step_moe: bool = False,
    expert_per_block: bool = True,
    step_log_fn: Callable[[dict[str, Any], int], None] | None = None,
    val_step_start: int = 0,
    epoch_idx: int = 0,
    epochs: int = 1,
    sparsity_target: float = 0.3,
    balance_mode: str = "uniform",
    heavy_target_ratio: float = 0.3,
) -> tuple[float, dict[str, float], int]:
    """
    返回 (整集准确率, 全验证集聚合的 MoE 门控统计, 下一全局 val step)。

    当 ``log_val_per_step`` 且 ``step_log_fn`` 非空时，每个验证 batch 调用
    ``step_log_fn(payload, step)``，step 从 ``val_step_start`` 起单调 +1。
    """
    model.eval()
    reset_expert_counts(model, num_experts=num_experts)
    gate_acc = MoEGateBatchAccumulator() if collect_moe_gate_metrics else None
    test_correct = 0
    test_total = 0
    val_step = val_step_start
    n_batches = 0

    do_step = bool(log_val_per_step and step_log_fn is not None)
    do_moe_step = bool(
        do_step
        and log_val_step_moe
        and any(is_hetero_moe_block(m) for m in model.modules())
    )

    for batch_idx, (inputs, targets) in enumerate(data_loader):
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        n_batches = batch_idx + 1

        before_expert = snapshot_moe_expert_counts(model) if do_moe_step else []

        outputs, aux_losses, ch_weights = unpack_moe_forward(model(inputs))

        if gate_acc is not None:
            gate_acc.step(aux_losses, ch_weights if ch_weights else None)

        c, n = accuracy_top1(outputs, targets)
        test_correct += c
        test_total += n

        if do_step:
            step_payload: dict[str, Any] = {
                "eval_step/epoch": float(epoch_idx + 1),
                "eval_step/epoch_frac": (epoch_idx + 1) / max(epochs, 1),
                "eval_step/in_epoch_batch": float(batch_idx),
                "eval_step/batch_size": float(targets.size(0)),
                "eval_step/batch_acc_pct": float(100.0 * c / max(n, 1)),
                "eval_step/running_acc_pct": float(100.0 * test_correct / max(test_total, 1)),
            }
            if criterion is not None:
                loss_main = criterion(outputs, targets)
                step_payload["eval_step/ce_loss"] = float(loss_main.item())
                if aux_losses:
                    la = load_balancing_loss(
                        aux_losses,
                        ch_weights if ch_weights else None,
                        sparsity_target=sparsity_target,
                        balance_mode=balance_mode,
                        heavy_target_ratio=heavy_target_ratio,
                    )
                    if la.device != loss_main.device:
                        la = la.to(loss_main.device)
                    step_payload["eval_step/total_loss"] = float(
                        (loss_main + aux_weight * la).item()
                    )
                else:
                    step_payload["eval_step/total_loss"] = float(loss_main.item())

            if do_moe_step and before_expert:
                after_ex = snapshot_moe_expert_counts(model)
                step_payload.update(
                    expert_delta_batch_to_log(
                        before_expert,
                        after_ex,
                        "eval_step/expert",
                        per_block=expert_per_block,
                    )
                )
                step_payload.update(
                    moe_gate_metrics_single_batch(
                        aux_losses,
                        "eval_step/moe",
                        ch_weights if ch_weights else None,
                    )
                )

            step_log_fn(step_payload, val_step)
            val_step += 1

    acc = 100.0 * test_correct / max(test_total, 1)
    moe = gate_acc.to_log_dict("eval/moe") if gate_acc is not None else {}
    if n_batches == 0:
        n_batches = loader_batch_count(data_loader) or 0
    next_step = val_step if do_step else (val_step_start + n_batches)
    return acc, moe, next_step
