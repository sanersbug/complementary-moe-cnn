from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_proj.data.detect.common import DetTarget


def _assign_cells(
    boxes: torch.Tensor,
    stride: int,
    grid_h: int,
    grid_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """每个 GT 框分配到中心所在 grid；返回 gi, gj, valid mask。"""
    if boxes.numel() == 0:
        empty = torch.zeros(0, dtype=torch.long, device=boxes.device)
        return empty, empty, torch.zeros(0, dtype=torch.bool, device=boxes.device)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    cy = (boxes[:, 1] + boxes[:, 3]) / 2
    gj = torch.clamp((cy / stride).long(), 0, grid_h - 1)
    gi = torch.clamp((cx / stride).long(), 0, grid_w - 1)
    return gi, gj, torch.ones(boxes.shape[0], dtype=torch.bool, device=boxes.device)


def detection_loss_multiscale(
    preds: list[torch.Tensor],
    strides: list[int],
    targets: list[DetTarget],
    num_classes: int,
    *,
    box_weight: float = 5.0,
    cls_weight: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    device = preds[0].device
    total = torch.zeros((), device=device)
    box_acc = 0.0
    cls_acc = 0.0
    n_obj = 0

    for pred, stride in zip(preds, strides):
        b, c_out, gh, gw = pred.shape
        pred = pred.permute(0, 2, 3, 1).contiguous()
        for bi in range(b):
            t = targets[bi]
            if t.boxes.numel() == 0:
                continue
            gi, gj, valid = _assign_cells(t.boxes, stride, gh, gw)
            if not valid.any():
                continue
            for k in range(t.boxes.shape[0]):
                j, i = int(gj[k]), int(gi[k])
                cell = pred[bi, j, i]
                box_t = t.boxes[k] / stride
                box_p = cell[:4]
                cls_t = int(t.labels[k].item())
                if cls_t >= num_classes:
                    continue
                box_loss = F.smooth_l1_loss(box_p, box_t, reduction="sum")
                cls_logits = cell[4:]
                cls_loss = F.cross_entropy(
                    cls_logits.unsqueeze(0),
                    torch.tensor([cls_t], device=device),
                    reduction="sum",
                )
                total = total + box_weight * box_loss + cls_weight * cls_loss
                box_acc += float(box_loss.item())
                cls_acc += float(cls_loss.item())
                n_obj += 1

    stats = {
        "det/box_loss": box_acc / max(n_obj, 1),
        "det/cls_loss": cls_acc / max(n_obj, 1),
        "det/num_objects": float(n_obj),
    }
    if n_obj == 0:
        total = total + pred.sum() * 0.0
    return total, stats


class DetectionLoss(nn.Module):
    def __init__(
        self,
        num_classes: int,
        strides: list[int],
        box_weight: float = 5.0,
        cls_weight: float = 1.0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.strides = strides
        self.box_weight = box_weight
        self.cls_weight = cls_weight

    def forward(
        self,
        preds: list[torch.Tensor],
        targets: list[DetTarget],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        return detection_loss_multiscale(
            preds,
            self.strides,
            targets,
            self.num_classes,
            box_weight=self.box_weight,
            cls_weight=self.cls_weight,
        )
