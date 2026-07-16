from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.optim as optim
import yaml

from moe_proj.benchmarks.protocol import append_compare_row, write_experiment_manifest
from moe_proj.config import TrainJobConfig, normalize_head_scales
from moe_proj.data.detect.build import build_detect_loaders, resolve_detect_dataset
from moe_proj.data.detect.coco_gt import resolve_coco_gt_for_eval
from moe_proj.logging.swanlab_util import SwanLabSession, train_job_config_asdict
from moe_proj.losses.detection import DetectionLoss
from moe_proj.models.factory import build_detector, model_uses_moe_auxiliary
from moe_proj.models.freeze import apply_freeze_backbone, trainable_parameters
from moe_proj.tasks.classify.run import resolve_device
from moe_proj.tasks.detect.loop import evaluate_detect, train_one_epoch_detect
from moe_proj.training.checkpoint import (
    last_checkpoint_path,
    load_training_checkpoint,
    normalize_resume_token,
    resolve_resume_path,
    save_training_checkpoint,
)
from moe_proj.utils.seed import set_seed


def run_detect_training(cfg: TrainJobConfig, *, config_path: str | None = None) -> None:
    set_seed(cfg.seed)
    device = resolve_device(cfg)
    resolved = resolve_detect_dataset(cfg)
    train_loader, val_loader, num_classes = build_detect_loaders(cfg, resolved)

    val_dataset = val_loader.dataset
    coco_gt, category_ids = resolve_coco_gt_for_eval(cfg, resolved, val_dataset)

    model = build_detector(cfg, num_classes).to(device)
    if cfg.model.init_checkpoint:
        init_ckpt = Path(cfg.model.init_checkpoint)
        if not init_ckpt.is_file():
            raise FileNotFoundError(f"model.init_checkpoint 不存在: {init_ckpt}")
        model.load_state_dict(
            torch.load(init_ckpt, map_location=device, weights_only=True),
            strict=True,
        )
        print(f"已加载初始权重: {init_ckpt.resolve()}")
    freeze_stats = apply_freeze_backbone(model, cfg.model.freeze_backbone)
    if cfg.model.freeze_backbone:
        print(
            "提示: model.freeze_backbone=true，仅训练检测头；"
            "MoE 辅助损失不会更新 backbone。若骨干为随机初始化，建议先端到端训若干 epoch 再冻结。"
        )
    effective_aux_weight = cfg.aux_weight if model_uses_moe_auxiliary(model) else 0.0
    if cfg.model.freeze_backbone and effective_aux_weight:
        print(
            f"提示: 已冻结 backbone，忽略 aux_weight={cfg.aux_weight}（backbone 不更新）。"
        )
        effective_aux_weight = 0.0
    strides = list(model.strides)
    det_loss_fn = DetectionLoss(
        num_classes=num_classes,
        strides=strides,
        box_weight=cfg.detect.box_loss_weight,
        cls_weight=cfg.detect.cls_loss_weight,
    )

    optimizer = optim.AdamW(
        trainable_parameters(model),
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
    )
    warmup_epochs = cfg.optim.warmup_epochs
    scheduler_main = None
    if cfg.epochs > warmup_epochs:
        scheduler_main = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs - warmup_epochs, eta_min=1e-5
        )

    ckpt_path = Path(cfg.checkpoint_path)
    last_ckpt_path = last_checkpoint_path(ckpt_path)
    resume_from = resolve_resume_path(
        resume=cfg.resume_checkpoint,
        best_checkpoint_path=ckpt_path,
    )
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir = Path(cfg.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    exp_name = cfg.swanlab.experiment_name
    if not (exp_name or "").strip():
        exp_name = f"native-{cfg.model.backbone.type}-nc{num_classes}-s{cfg.seed}"
        cfg.swanlab.experiment_name = exp_name

    exp_out = results_dir / exp_name
    preds_json = exp_out / "val_predictions_coco.json"

    head_scales = normalize_head_scales(cfg.detect.head_scales)
    runtime = {
        "task": "detect",
        "protocol": "native_simple_head",
        "detect_head_scales": head_scales,
        "detect_head_strides": strides,
        "eval_metric_primary": "eval/coco_mAP50-95",
        "config_file": config_path,
        "device": str(device),
        "data_format": resolved.format,
        "num_classes": num_classes,
        "category_ids": category_ids,
        "coco_eval": cfg.detect.coco_eval,
        "strides": strides,
        "aux_weight_effective": effective_aux_weight,
        "checkpoint_path": str(ckpt_path.resolve()),
        "last_checkpoint_path": str(last_ckpt_path.resolve()),
        **freeze_stats,
    }
    if resume_from is not None:
        runtime["resume_checkpoint"] = str(resume_from.resolve())
    print("\n========== 检测训练参数 ==========")
    print(
        yaml.dump(
            {"_runtime": runtime, **train_job_config_asdict(cfg)},
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        ).rstrip()
    )
    print("==================================\n")

    manifest_path = write_experiment_manifest(exp_out, cfg, config_path=config_path, extra=runtime)
    print(f"实验清单已写入: {manifest_path}")

    swan = SwanLabSession(cfg.swanlab)
    swan.init(train_job_config_asdict(cfg))

    best_map = -1.0
    start_epoch = 0

    if resume_from is not None and not resume_from.is_file():
        resume_token = normalize_resume_token(cfg.resume_checkpoint)
        if resume_token == "auto":
            print(f"[resume] 未找到断点 {resume_from.name}，从头开始训练。")
            resume_from = None
        else:
            raise FileNotFoundError(
                f"续训断点不存在: {resume_from.resolve()}。"
                "请检查 resume_checkpoint 路径，或改为 auto/null。"
            )

    if resume_from is not None:
        print(f"从断点恢复: {resume_from.resolve()}")
        resume_info = load_training_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler_main,
            device=device,
            best_metric_key="best_map",
        )
        start_epoch = int(resume_info["start_epoch"])
        best_map = float(resume_info["best_metric"])
        saved_cfg = resume_info.get("config_path")
        if saved_cfg and config_path and str(saved_cfg) != str(config_path):
            print(
                f"警告: 断点 config={saved_cfg!r} 与当前 {config_path!r} 不一致，请确认参数兼容。"
            )

    if start_epoch >= cfg.epochs:
        print(
            f"断点 epoch {start_epoch} 已 >= 总 epoch {cfg.epochs}，无需继续训练。"
        )
        swan.finish()
        return

    try:
        for epoch in range(start_epoch, cfg.epochs):
            train_loss, train_stats = train_one_epoch_detect(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                det_loss_fn=det_loss_fn,
                device=device,
                aux_weight=effective_aux_weight,
                epoch=epoch,
                epochs=cfg.epochs,
                warmup_epochs=warmup_epochs,
                base_lr=cfg.optim.lr,
                scheduler_main=scheduler_main if epoch >= warmup_epochs else None,
                grad_clip=cfg.optim.grad_clip,
            )

            do_eval = (epoch + 1) % cfg.detect.eval_interval_epochs == 0 or epoch == cfg.epochs - 1
            val_metrics: dict[str, float] = {}
            if do_eval:
                _, val_metrics = evaluate_detect(
                    model,
                    val_loader,
                    det_loss_fn,
                    device,
                    effective_aux_weight,
                    coco_gt=coco_gt if cfg.detect.coco_eval else None,
                    category_ids=category_ids,
                    coco_eval_enabled=cfg.detect.coco_eval,
                    conf_thresh=cfg.detect.conf_thresh,
                    nms_iou_thresh=cfg.detect.nms_iou_thresh,
                    max_det=cfg.detect.max_det,
                    save_preds_path=preds_json if epoch == cfg.epochs - 1 else None,
                )
                map95 = val_metrics.get("eval/coco_mAP50-95", -1.0)
                if map95 > best_map:
                    best_map = map95
                    torch.save(model.state_dict(), ckpt_path)

            save_training_checkpoint(
                last_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler_main,
                best_metric=best_map,
                best_metric_key="best_map",
                config_path=config_path,
                seed=cfg.seed,
            )

            payload: dict[str, Any] = {
                "epoch": epoch + 1,
                "train/loss": train_loss,
            }
            for k, v in train_stats.items():
                payload[f"train/{k.replace('det/', '')}"] = v
            if do_eval:
                payload.update(val_metrics)
                payload["eval/best_coco_mAP50-95"] = best_map
            swan.log(payload)

            if (epoch + 1) % cfg.log_interval_epochs == 0:
                msg = f"Epoch {epoch + 1}: train loss {train_loss:.4f}"
                if do_eval:
                    msg += (
                        f" | COCO mAP50-95 {val_metrics.get('eval/coco_mAP50-95', 0):.4f} "
                        f"(best {best_map:.4f})"
                    )
                print(msg)

        if cfg.detect.coco_eval and best_map >= 0:
            append_compare_row(
                Path(cfg.results_dir) / "compare_summary.csv",
                {
                    "experiment": exp_name,
                    "protocol": "native_cocoeval",
                    "model": cfg.model.backbone.type,
                    "data_format": resolved.format,
                    "seed": cfg.seed,
                    "map50_95": best_map,
                    "map50": "",
                    "manifest": str(manifest_path),
                },
            )

        print(f"Detection finished. Best COCO mAP50-95: {best_map:.4f}")
        if preds_json.is_file():
            print(f"末轮预测 JSON: {preds_json}")
    finally:
        swan.finish()
