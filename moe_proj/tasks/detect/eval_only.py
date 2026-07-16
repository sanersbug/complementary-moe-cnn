"""仅跑验证集 COCOeval（已有 checkpoint 时）。"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from moe_proj.config import load_train_config
from moe_proj.data.detect.build import build_detect_loaders, resolve_detect_dataset
from moe_proj.data.detect.coco_gt import resolve_coco_gt_for_eval
from moe_proj.losses.detection import DetectionLoss
from moe_proj.models.factory import build_detector
from moe_proj.tasks.classify.run import resolve_device
from moe_proj.tasks.detect.loop import evaluate_detect


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run COCOeval on a trained detector checkpoint")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)
    cfg.task = "detect"
    device = resolve_device(cfg)
    resolved = resolve_detect_dataset(cfg)
    _, val_loader, num_classes = build_detect_loaders(cfg, resolved)
    coco_gt, category_ids = resolve_coco_gt_for_eval(cfg, resolved, val_loader.dataset)

    model = build_detector(cfg, num_classes).to(device)
    state = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state)

    det_loss_fn = DetectionLoss(
        num_classes=num_classes,
        strides=list(model.strides),
        box_weight=cfg.detect.box_loss_weight,
        cls_weight=cfg.detect.cls_loss_weight,
    )
    out = Path(cfg.results_dir) / "eval_only_predictions.json"
    _, metrics = evaluate_detect(
        model,
        val_loader,
        det_loss_fn,
        device,
        aux_weight=0.0,
        coco_gt=coco_gt,
        category_ids=category_ids,
        coco_eval_enabled=True,
        conf_thresh=cfg.detect.conf_thresh,
        nms_iou_thresh=cfg.detect.nms_iou_thresh,
        max_det=cfg.detect.max_det,
        save_preds_path=out,
    )
    print("COCOeval metrics:")
    for k in sorted(metrics):
        if k.startswith("eval/coco"):
            print(f"  {k}: {metrics[k]:.4f}")
    print(f"Predictions saved to {out}")


if __name__ == "__main__":
    main()
