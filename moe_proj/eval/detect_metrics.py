from __future__ import annotations

import torch

from moe_proj.data.detect.common import DetTarget


def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    if boxes1.numel() == 0 or boxes2.numel() == 0:
        return torch.zeros((boxes1.shape[0], boxes2.shape[0]))
    area1 = (boxes1[:, 2] - boxes1[:, 0]).clamp(min=0) * (boxes1[:, 3] - boxes1[:, 1]).clamp(min=0)
    area2 = (boxes2[:, 2] - boxes2[:, 0]).clamp(min=0) * (boxes2[:, 3] - boxes2[:, 1]).clamp(min=0)
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2 - inter
    return inter / union.clamp(min=1e-6)


@torch.no_grad()
def mean_best_iou(
    preds: list[torch.Tensor],
    strides: list[int],
    targets: list[DetTarget],
    num_classes: int,
    conf_thresh: float = 0.25,
) -> float:
    """简易验证指标：GT 与预测格点框的 mean best IoU（非官方 mAP，仅供训练期监控）。"""
    ious: list[float] = []
    for pred, stride in zip(preds, strides):
        b, _, gh, gw = pred.shape
        pred = pred.permute(0, 2, 3, 1).contiguous()
        for bi in range(b):
            t = targets[bi]
            if t.boxes.numel() == 0:
                continue
            for k in range(t.boxes.shape[0]):
                cx = (t.boxes[k, 0] + t.boxes[k, 2]) / 2
                cy = (t.boxes[k, 1] + t.boxes[k, 3]) / 2
                j = int(torch.clamp((cy / stride).long(), 0, gh - 1))
                i = int(torch.clamp((cx / stride).long(), 0, gw - 1))
                cell = pred[bi, j, i]
                box_p = cell[:4] * stride
                cls_logits = cell[4:]
                if cls_logits.max().sigmoid().item() < conf_thresh and t.labels[k] >= 0:
                    pass
                iou = box_iou(box_p.unsqueeze(0), t.boxes[k : k + 1])
                ious.append(float(iou.max().item()))
    return sum(ious) / len(ious) if ious else 0.0
