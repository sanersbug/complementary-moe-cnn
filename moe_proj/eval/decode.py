from __future__ import annotations

import torch
from torchvision.ops import nms

from moe_proj.data.detect.common import DetTarget
from moe_proj.data.detect.transforms import inverse_letterbox_xyxy, xyxy_to_xywh


@torch.no_grad()
def decode_native_predictions(
    preds: list[torch.Tensor],
    strides: list[int],
    targets: list[DetTarget],
    *,
    category_ids: list[int],
    conf_thresh: float = 0.25,
    nms_iou_thresh: float = 0.45,
    max_det: int = 300,
) -> list[dict]:
    """
    将多尺度 head 输出解码为 COCO 检测结果列表。
    每项: image_id, category_id, bbox [x,y,w,h], score
    """
    batch_size = preds[0].shape[0]
    results: list[dict] = []

    for bi in range(batch_size):
        t = targets[bi]
        boxes_all: list[torch.Tensor] = []
        scores_all: list[torch.Tensor] = []
        labels_all: list[torch.Tensor] = []

        for pred, stride in zip(preds, strides):
            p = pred[bi].permute(1, 2, 0).contiguous()  # H, W, C
            gh, gw, _ = p.shape
            flat = p.reshape(-1, p.shape[-1])
            box_p = flat[:, :4] * float(stride)
            cls_logits = flat[:, 4:]
            probs = cls_logits.sigmoid()
            score, lbl = probs.max(dim=1)

            keep = score >= conf_thresh
            if not keep.any():
                continue
            box_p = box_p[keep]
            score = score[keep]
            lbl = lbl[keep]

            boxes_all.append(box_p)
            scores_all.append(score)
            labels_all.append(lbl)

        if not boxes_all:
            continue

        boxes_lb = torch.cat(boxes_all, dim=0)
        scores = torch.cat(scores_all, dim=0)
        labels = torch.cat(labels_all, dim=0)

        if boxes_lb.shape[0] > 1:
            keep_idx = nms(boxes_lb, scores, nms_iou_thresh)
            keep_idx = keep_idx[:max_det]
            boxes_lb = boxes_lb[keep_idx]
            scores = scores[keep_idx]
            labels = labels[keep_idx]
        else:
            boxes_lb = boxes_lb[:max_det]
            scores = scores[:max_det]
            labels = labels[:max_det]

        if t.orig_size[0] > 0 and t.orig_size[1] > 0:
            boxes_orig = inverse_letterbox_xyxy(
                boxes_lb.cpu(),
                t.orig_size,
                t.letterbox_ratio,
                t.letterbox_pad,
            )
        else:
            boxes_orig = boxes_lb.cpu()

        boxes_xywh = xyxy_to_xywh(boxes_orig)
        image_id = int(t.image_id)

        for j in range(boxes_xywh.shape[0]):
            lbl = int(labels[j].item())
            if lbl < 0 or lbl >= len(category_ids):
                continue
            x, y, w, h = boxes_xywh[j].tolist()
            if w <= 1e-3 or h <= 1e-3:
                continue
            results.append(
                {
                    "image_id": image_id,
                    "category_id": int(category_ids[lbl]),
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "score": float(scores[j].item()),
                }
            )

    return results
