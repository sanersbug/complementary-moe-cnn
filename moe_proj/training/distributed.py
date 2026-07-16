from __future__ import annotations

import math
import os
from typing import Any, Literal

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data.distributed import DistributedSampler

LrScaleRule = Literal["none", "linear", "sqrt"]


def is_dist_launched() -> bool:
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ


def setup_distributed(backend: str = "nccl") -> tuple[bool, int, int, torch.device]:
    """
    由 torchrun 启动时初始化进程组。
    返回 (is_distributed, rank, world_size, device)。
    """
    if not is_dist_launched():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, device

    if not dist.is_initialized():
        dist.init_process_group(backend=backend)

    rank = dist.get_rank()
    world_size = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")
    return True, rank, world_size, device


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_main_process(rank: int = 0) -> bool:
    return rank == 0


def is_ddp_active(is_distributed: bool, world_size: int) -> bool:
    """多卡 DDP；单卡 python train.py 或 torchrun --nproc_per_node=1 时为 False。"""
    return is_distributed and world_size > 1


def maybe_set_sampler_epoch(sampler: Any, epoch: int) -> None:
    """仅 DistributedSampler 需要每 epoch 调用 set_epoch；RandomSampler 等无此方法。"""
    if isinstance(sampler, DistributedSampler):
        sampler.set_epoch(epoch)


def ddp_barrier() -> None:
    """多卡同步；rank0 单独做验证/存盘时，其它 rank 须在下一 epoch 训练前等待。"""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def global_batch_size(per_gpu_batch: int, world_size: int) -> int:
    """全局有效 batch（每步梯度等效样本数）。"""
    return int(per_gpu_batch) * int(world_size)


def scaled_learning_rate(
    base_lr: float,
    *,
    per_gpu_batch: int,
    world_size: int,
    reference_global_batch: int,
    rule: LrScaleRule = "linear",
) -> float:
    """
    按全局 batch 相对参考全局 batch 缩放学习率。

    - none: 返回 base_lr（你已手动算好）
    - linear: lr = base_lr * (B_global / B_ref)
    - sqrt:   lr = base_lr * sqrt(B_global / B_ref)
    """
    if rule == "none" or reference_global_batch <= 0:
        return float(base_lr)
    b_global = global_batch_size(per_gpu_batch, world_size)
    ratio = b_global / float(reference_global_batch)
    if rule == "linear":
        return float(base_lr) * ratio
    if rule == "sqrt":
        return float(base_lr) * math.sqrt(ratio)
    raise ValueError(f"未知 lr_scale_rule={rule!r}，可选 none | linear | sqrt")


def resolve_training_lr(
    cfg_lr: float,
    *,
    per_gpu_batch: int,
    world_size: int,
    reference_global_batch: int | None,
    auto_scale_lr: bool,
    lr_scale_rule: str,
) -> float:
    """根据配置决定是否自动缩放 optim.lr。"""
    rule = lr_scale_rule.strip().lower()
    if not auto_scale_lr or world_size <= 1:
        return float(cfg_lr)
    if reference_global_batch is None or reference_global_batch <= 0:
        raise ValueError(
            "optim.auto_scale_lr=true 时需要设置 optim.lr_reference_global_batch（正整数）。"
        )
    if rule not in ("linear", "sqrt", "none"):
        raise ValueError(f"未知 optim.lr_scale_rule={lr_scale_rule!r}")
    return scaled_learning_rate(
        cfg_lr,
        per_gpu_batch=per_gpu_batch,
        world_size=world_size,
        reference_global_batch=reference_global_batch,
        rule=rule,  # type: ignore[arg-type]
    )
