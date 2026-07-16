from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from moe_proj.data.detect.common import DetTarget
from moe_proj.eval.coco_eval import run_coco_eval, save_coco_predictions
from moe_proj.eval.decode import decode_native_predictions
from moe_proj.losses.detection import DetectionLoss
from moe_proj.losses.moe import load_balancing_loss, unpack_moe_forward


def train_one_epoch_detect(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: optim.Optimizer,
    det_loss_fn: DetectionLoss,
    device: torch.device,
    aux_weight: float,
    epoch: int,
    epochs: int,
    warmup_epochs: int,
    base_lr: float,
    scheduler_main: Any,
    grad_clip: float,
) -> tuple[float, dict[str, float]]:
    model.train()
    total_loss = 0.0
    stat_acc: dict[str, float] = {}

    if warmup_epochs > 0 and epoch < warmup_epochs:
        warmup_lr = base_lr * (epoch + 1) / warmup_epochs
        for pg in optimizer.param_groups:
            pg["lr"] = warmup_lr
    elif scheduler_main is not None:
        scheduler_main.step()

    pbar = tqdm(train_loader, desc=f"Detect {epoch + 1}/{epochs}")
    for batch_idx, (images, targets) in enumerate(pbar):
        images = images.to(device, non_blocking=True)
        targets = [t.to(device) for t in targets]

        optimizer.zero_grad(set_to_none=True)
        preds, aux_losses, ch_weights = unpack_moe_forward(model(images))
        loss_det, stats = det_loss_fn(preds, targets)
        if aux_losses:
            loss_aux = load_balancing_loss(
                aux_losses, ch_weights if ch_weights else None
            )
        else:
            loss_aux = torch.zeros((), device=loss_det.device, dtype=loss_det.dtype)
        loss = loss_det + aux_weight * loss_aux
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()

        total_loss += loss.item()
        for k, v in stats.items():
            stat_acc[k] = stat_acc.get(k, 0.0) + v
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    n = max(batch_idx + 1, 1)
    return total_loss / n, {k: v / n for k, v in stat_acc.items()}


@torch.no_grad()
def evaluate_detect(
    model: nn.Module,
    val_loader: DataLoader,
    det_loss_fn: DetectionLoss,
    device: torch.device,
    aux_weight: float,
    *,
    coco_gt: Any = None,
    category_ids: list[int] | None = None,
    coco_eval_enabled: bool = True,
    conf_thresh: float = 0.25,
    nms_iou_thresh: float = 0.45,
    max_det: int = 300,
    save_preds_path: Path | None = None,
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    stat_acc: dict[str, float] = {}
    strides = list(getattr(model, "strides", []))
    all_predictions: list[dict] = []

    for images, targets in tqdm(val_loader, desc="Val", leave=False):
        images = images.to(device, non_blocking=True)
        targets_cpu = targets
        targets_dev = [t.to(device) for t in targets]

        preds, aux_losses, ch_weights = unpack_moe_forward(model(images))
        loss_det, stats = det_loss_fn(preds, targets_dev)
        if aux_losses:
            loss_det = loss_det + aux_weight * load_balancing_loss(
                aux_losses, ch_weights if ch_weights else None
            )
        total_loss += loss_det.item()
        for k, v in stats.items():
            stat_acc[k] = stat_acc.get(k, 0.0) + v

        if coco_eval_enabled and coco_gt is not None and category_ids:
            batch_preds = decode_native_predictions(
                preds,
                strides,
                targets_cpu,
                category_ids=category_ids,
                conf_thresh=conf_thresh,
                nms_iou_thresh=nms_iou_thresh,
                max_det=max_det,
            )
            all_predictions.extend(batch_preds)

    n = max(len(val_loader), 1)
    metrics = {k: v / n for k, v in stat_acc.items()}
    metrics["eval/loss"] = total_loss / n

    if coco_eval_enabled and coco_gt is not None and category_ids:
        coco_metrics = run_coco_eval(coco_gt, all_predictions, max_dets=[1, 10, max_det])
        metrics.update(coco_metrics)
        if save_preds_path is not None:
            save_coco_predictions(save_preds_path, all_predictions)
    elif coco_eval_enabled:
        metrics["eval/coco_eval_skipped"] = 1.0

    return total_loss / n, metrics
