from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from moe_proj.config import SwanLabConfig, TrainJobConfig, load_train_config
from moe_proj.data.loader_meta import loader_batch_count
from moe_proj.data.build import build_train_eval_loaders, normalize_dataset_name
from moe_proj.models.backbones.stem import (
    default_input_size_for_dataset,
    stage_spatial_sizes,
)
from moe_proj.eval.metrics import (
    collect_expert_utilization_scalars,
    format_expert_utilization,
    reset_expert_counts,
)
from moe_proj.logging.swanlab_util import SwanLabSession, train_job_config_asdict
from moe_proj.models import build_model, is_torchvision_classifier_job, model_uses_moe_auxiliary
from moe_proj.models.moe_block import normalize_moe_block_version, set_collab_soft_routing
from moe_proj.training.checkpoint import (
    last_checkpoint_path,
    load_training_checkpoint,
    normalize_resume_token,
    resolve_resume_path,
    save_training_checkpoint,
)
from moe_proj.training.distributed import (
    cleanup_distributed,
    ddp_barrier,
    global_batch_size,
    is_ddp_active,
    is_main_process,
    maybe_set_sampler_epoch,
    resolve_training_lr,
    setup_distributed,
    unwrap_model,
)
from moe_proj.training.loop import evaluate, train_one_epoch
from moe_proj.utils.seed import set_seed


def resolve_device(cfg: TrainJobConfig) -> torch.device:
    if cfg.device:
        return torch.device(cfg.device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _is_webdataset_loader(loader: torch.utils.data.DataLoader) -> bool:
    return getattr(loader, "loader_kind", None) == "webdataset"


def _loader_sample_count(loader: torch.utils.data.DataLoader) -> int:
    n = getattr(loader, "num_samples", None)
    if n is not None:
        return int(n)
    ds = getattr(loader, "dataset", None)
    if ds is not None and hasattr(ds, "__len__"):
        try:
            return len(ds)
        except TypeError:
            pass
    return 0


_V10C_PATCH = "hetero_main_delta_patch"


def _job_uses_v10c_patch(cfg: TrainJobConfig) -> bool:
    if normalize_moe_block_version(cfg.model.moe_block_version) == _V10C_PATCH:
        return True
    stage_vers = getattr(cfg.model, "stage_moe_block_versions", None)
    if stage_vers:
        return any(normalize_moe_block_version(v) == _V10C_PATCH for v in stage_vers)
    return False


def _set_train_epoch(
    train_loader: torch.utils.data.DataLoader,
    *,
    epoch: int,
    seed: int,
    rank: int,
) -> None:
    if _is_webdataset_loader(train_loader):
        wds_ds = getattr(train_loader, "wds_dataset", None)
        if wds_ds is not None:
            epoch_seed = seed + rank + epoch * 10_000
            if hasattr(wds_ds, "set_seed"):
                wds_ds.set_seed(epoch_seed)
            elif hasattr(wds_ds, "seed"):
                wds_ds.seed = epoch_seed
        return
    maybe_set_sampler_epoch(getattr(train_loader, "sampler", None), epoch)


def print_training_parameters(
    cfg: TrainJobConfig,
    *,
    config_path: str | None,
    device: torch.device,
    ds_key: str,
    num_classes: int,
    train_loader: torch.utils.data.DataLoader,
    eval_loader: torch.utils.data.DataLoader,
    total_params: int,
    effective_aux_weight: float,
    warmup_epochs: int,
    has_cosine_scheduler: bool,
    ckpt_path: Path,
    last_ckpt_path: Path,
    resume_from: Path | None,
    world_size: int,
    effective_lr: float,
) -> None:
    is_tv = is_torchvision_classifier_job(cfg)
    b_pg = cfg.data.train_batch_size
    b_global = global_batch_size(b_pg, world_size)
    runtime: dict[str, Any] = {
        "task": "classify",
        "config_file": config_path,
        "device": str(device),
        "distributed_world_size": world_size,
        "train_batch_per_gpu": b_pg,
        "train_batch_global": b_global,
        "optim_lr_effective": effective_lr,
        "dataset_normalized": ds_key,
        "num_classes": num_classes,
        "train_samples": _loader_sample_count(train_loader),
        "eval_samples": _loader_sample_count(eval_loader),
        "data_loader": getattr(train_loader, "loader_kind", "imagefolder"),
    }
    train_batches = loader_batch_count(train_loader)
    eval_batches = loader_batch_count(eval_loader)
    if train_batches is not None:
        runtime["train_batches_per_epoch"] = train_batches
    if eval_batches is not None:
        runtime["eval_batches_per_epoch"] = eval_batches
    runtime.update(
        {
        "model_parameters_m": round(total_params / 1e6, 4),
        "aux_weight_effective": effective_aux_weight,
        "checkpoint_path": str(ckpt_path.resolve()),
        "last_checkpoint_path": str(last_ckpt_path.resolve()),
        "model_type_resolved": cfg.model.type,
        }
    )
    if is_tv:
        runtime["model_build_note"] = (
            "torchvision 官方分类骨干；dims/depths 不生效；aux_weight 自动为 0。"
        )
    if world_size > 1:
        if getattr(train_loader, "loader_kind", "") == "webdataset":
            runtime["distributed_note"] = (
                "DDP + WebDataset：split_by_node 切 train tar + with_epoch；"
                "val 全量在 rank0 评估；无 DistributedSampler。"
            )
        else:
            runtime["distributed_note"] = (
                "DDP：yaml 中 train_batch_size 为每卡 batch；验证仅在 rank0 全量跑。"
            )
    if resume_from is not None:
        runtime["resume_checkpoint"] = str(resume_from.resolve())
    snapshot: dict[str, Any] = {"_runtime": runtime, **train_job_config_asdict(cfg)}
    print("\n========== 分类训练参数 ==========")
    print(yaml.dump(snapshot, allow_unicode=True, default_flow_style=False, sort_keys=False).rstrip())
    print("==================================\n")


def run_training(cfg: TrainJobConfig, *, config_path: str | None = None) -> None:
    is_distributed, rank, world_size, device = setup_distributed()
    if cfg.device and not is_distributed:
        device = resolve_device(cfg)

    set_seed(cfg.seed + rank)
    ds_key = normalize_dataset_name(cfg.data.name)

    train_loader, eval_loader, num_classes = build_train_eval_loaders(
        cfg, dist_rank=rank, dist_world_size=world_size
    )
    use_wds = _is_webdataset_loader(train_loader)
    ddp_active = is_ddp_active(is_distributed, world_size)
    if ddp_active and not use_wds:
        sampler = getattr(train_loader, "sampler", None)
        if not isinstance(sampler, DistributedSampler):
            raise RuntimeError(
                "多卡 DDP 训练需要 DistributedSampler，请检查 DataLoader 构建。"
            )
    elif ddp_active and use_wds:
        # WebDataset：按 rank 切分 tar + resampled/with_epoch，不用 DistributedSampler
        pass

    model = build_model(cfg, num_classes).to(device)
    if is_main_process(rank):
        backbone = getattr(model, "backbone", None)
        if backbone is not None and hasattr(backbone, "stem_mode"):
            in_sz = default_input_size_for_dataset(ds_key)
            sizes = stage_spatial_sizes(
                in_sz, backbone.stem_mode, len(backbone.dims)
            )
            print(
                f"ConvNeXt-MoE: stem_mode={backbone.stem_mode!r}, "
                f"moe_block={getattr(backbone, 'moe_block_version', 'full')!r}, "
                f"输入≈{in_sz}×{in_sz} → 各 Stage 特征边长 {sizes} "
                f"(总 stride={backbone.stride})"
            )
    if ddp_active:
        # V10c 硬 patch mask 下 router 无梯度；DDP 需 find_unused_parameters
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=_job_uses_v10c_patch(cfg),
        )

    raw_model = unwrap_model(model)
    effective_aux_weight = cfg.aux_weight if model_uses_moe_auxiliary(raw_model) else 0.0

    per_gpu_bs = cfg.data.train_batch_size
    effective_lr = resolve_training_lr(
        cfg.optim.lr,
        per_gpu_batch=per_gpu_bs,
        world_size=world_size,
        reference_global_batch=cfg.optim.lr_reference_global_batch,
        auto_scale_lr=cfg.optim.auto_scale_lr,
        lr_scale_rule=cfg.optim.lr_scale_rule,
    )

    total_params = sum(p.numel() for p in raw_model.parameters())
    optimizer = optim.AdamW(
        raw_model.parameters(), lr=effective_lr, weight_decay=cfg.optim.weight_decay
    )
    warmup_epochs = cfg.optim.warmup_epochs
    scheduler_main = None
    if cfg.epochs > warmup_epochs:
        scheduler_main = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=cfg.epochs - warmup_epochs, eta_min=1e-5
        )
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    ckpt_path = Path(cfg.checkpoint_path)
    last_ckpt_path = last_checkpoint_path(ckpt_path)
    resume_from = resolve_resume_path(
        resume=cfg.resume_checkpoint,
        best_checkpoint_path=ckpt_path,
    )
    resume_token = normalize_resume_token(cfg.resume_checkpoint)
    if resume_from is not None and not resume_from.is_file():
        if resume_token == "auto":
            if is_main_process(rank):
                print(
                    f"[resume] 未找到断点 {resume_from.name}，从头开始训练。"
                )
            resume_from = None
        else:
            raise FileNotFoundError(
                f"续训断点不存在: {resume_from.resolve()}。"
                "请检查 resume_checkpoint 路径，或改为 auto/null。"
            )
    if is_main_process(rank):
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    if cfg.swanlab.enabled and not (cfg.swanlab.experiment_name or "").strip():
        cfg.swanlab.experiment_name = f"{cfg.model.type}-{ds_key}-s{cfg.seed}"

    if is_main_process(rank):
        print_training_parameters(
            cfg,
            config_path=config_path,
            device=device,
            ds_key=ds_key,
            num_classes=num_classes,
            train_loader=train_loader,
            eval_loader=eval_loader,
            total_params=total_params,
            effective_aux_weight=effective_aux_weight,
            warmup_epochs=warmup_epochs,
            has_cosine_scheduler=scheduler_main is not None,
            ckpt_path=ckpt_path,
            last_ckpt_path=last_ckpt_path,
            resume_from=resume_from,
            world_size=world_size,
            effective_lr=effective_lr,
        )

    swan = SwanLabSession(
        cfg.swanlab if is_main_process(rank) else SwanLabConfig(enabled=False)
    )
    if is_main_process(rank):
        swan.init(train_job_config_asdict(cfg))

    best_acc = 0.0
    val_global_step = 0
    start_epoch = 0

    if resume_from is not None:
        if is_main_process(rank):
            print(f"从断点恢复: {resume_from.resolve()}")
        resume_info = load_training_checkpoint(
            resume_from,
            model=raw_model,
            optimizer=optimizer,
            scheduler=scheduler_main,
            device=device,
            best_metric_key="best_acc",
        )
        start_epoch = int(resume_info["start_epoch"])
        best_acc = float(resume_info["best_metric"])
        val_global_step = int(resume_info.get("extra", {}).get("val_global_step", 0))
        saved_cfg = resume_info.get("config_path")
        if (
            saved_cfg
            and config_path
            and str(saved_cfg).replace("\\", "/") != str(config_path).replace("\\", "/")
            and is_main_process(rank)
        ):
            print(
                f"警告: 断点 config={saved_cfg!r} 与当前 {config_path!r} 不一致，请确认参数兼容。"
            )
        saved_seed = resume_info.get("seed")
        if saved_seed is not None and int(saved_seed) != int(cfg.seed) and is_main_process(rank):
            print(
                f"警告: 断点 seed={saved_seed} 与当前 seed={cfg.seed} 不一致。"
            )
        if is_main_process(rank):
            print(
                f"已恢复至 epoch {start_epoch}/{cfg.epochs}（已完成 {start_epoch} 轮），"
                f"best val acc={best_acc:.2f}%"
            )

    if start_epoch >= cfg.epochs:
        if is_main_process(rank):
            print(
                f"断点 epoch {start_epoch} 已 >= 总 epoch {cfg.epochs}，无需继续训练。"
            )
        if is_main_process(rank):
            swan.finish()
        cleanup_distributed()
        return

    try:
        for epoch in range(start_epoch, cfg.epochs):
            _set_train_epoch(
                train_loader,
                epoch=epoch,
                seed=cfg.seed,
                rank=rank,
            )

            reset_expert_counts(raw_model)
            if cfg.moe_soft_epochs > 0:
                set_collab_soft_routing(raw_model, soft=epoch < cfg.moe_soft_epochs)
            want_moe_swan = model_uses_moe_auxiliary(raw_model) and cfg.swanlab.enabled
            want_gate = want_moe_swan and cfg.swanlab.log_moe_gate_metrics
            want_expert = want_moe_swan and cfg.swanlab.log_expert_metrics
            want_val_step = cfg.swanlab.enabled and cfg.swanlab.log_eval_per_step
            step_fn = (
                (lambda d, s: swan.log(d, step=s)) if want_val_step and swan.is_active() else None
            )

            train_loss, train_acc, train_moe = train_one_epoch(
                model=model,
                train_loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=device,
                aux_weight=effective_aux_weight,
                epoch=epoch,
                epochs=cfg.epochs,
                warmup_epochs=warmup_epochs,
                base_lr=effective_lr,
                scheduler_main=scheduler_main if epoch >= warmup_epochs else None,
                grad_clip=cfg.optim.grad_clip,
                collect_moe_gate_metrics=want_gate,
                show_progress=is_main_process(rank),
                sparsity_target=cfg.sparsity_target,
                balance_mode=cfg.moe_balance_mode,
                heavy_target_ratio=cfg.moe_heavy_target_ratio,
            )

            expert_train: dict[str, float] = {}
            if want_expert:
                expert_train = collect_expert_utilization_scalars(
                    raw_model,
                    key_prefix="train/expert",
                    per_block=cfg.swanlab.log_expert_per_block,
                )

            acc = 0.0
            eval_moe: dict[str, float] = {}
            if is_main_process(rank):
                reset_expert_counts(raw_model)
                acc, eval_moe, val_global_step = evaluate(
                    model,
                    eval_loader,
                    device,
                    collect_moe_gate_metrics=want_gate,
                    criterion=criterion,
                    aux_weight=effective_aux_weight,
                    log_val_per_step=want_val_step,
                    log_val_step_moe=want_moe_swan and cfg.swanlab.log_eval_per_step_moe,
                    expert_per_block=cfg.swanlab.log_expert_per_block,
                    step_log_fn=step_fn,
                    val_step_start=val_global_step,
                    epoch_idx=epoch,
                    epochs=cfg.epochs,
                    sparsity_target=cfg.sparsity_target,
                    balance_mode=cfg.moe_balance_mode,
                    heavy_target_ratio=cfg.moe_heavy_target_ratio,
                )

            expert_eval: dict[str, float] = {}
            if is_main_process(rank) and want_expert:
                expert_eval = collect_expert_utilization_scalars(
                    raw_model,
                    key_prefix="eval/expert",
                    per_block=cfg.swanlab.log_expert_per_block,
                )

            if is_main_process(rank):
                if acc > best_acc:
                    best_acc = acc
                    torch.save(raw_model.state_dict(), ckpt_path)

                save_training_checkpoint(
                    last_ckpt_path,
                    epoch=epoch,
                    model=raw_model,
                    optimizer=optimizer,
                    scheduler=scheduler_main,
                    best_metric=best_acc,
                    best_metric_key="best_acc",
                    config_path=config_path,
                    seed=cfg.seed,
                    extra={"val_global_step": val_global_step},
                )

                log_payload: dict[str, Any] = {
                    "epoch": epoch + 1,
                    "train/loss": train_loss,
                    "train/acc": train_acc,
                    "eval/acc": acc,
                    "eval/best_acc": best_acc,
                    "train/global_batch": float(global_batch_size(per_gpu_bs, world_size)),
                    "train/lr_effective": float(
                        optimizer.param_groups[0]["lr"]
                    ),
                }
                log_payload.update(expert_train)
                log_payload.update(expert_eval)
                log_payload.update(train_moe)
                log_payload.update(eval_moe)
                swan.log(log_payload)

                if (epoch + 1) % cfg.log_interval_epochs == 0:
                    print(
                        f"Epoch {epoch + 1}: eval acc {acc:.2f}% (best {best_acc:.2f}%) "
                        f"train loss {train_loss:.4f} "
                        f"[world={world_size} B/gpu={per_gpu_bs} B_global="
                        f"{global_batch_size(per_gpu_bs, world_size)}]"
                    )
                    print(format_expert_utilization(raw_model))

            if ddp_active:
                ddp_barrier()

        if is_main_process(rank):
            print(f"Training finished. Best accuracy: {best_acc:.2f}%")
            try:
                from moe_proj.experiments.results import (
                    experiment_id_from_config,
                    results_dir,
                    write_classify_result,
                )

                exp_id = experiment_id_from_config(config_path or "run", seed=cfg.seed)
                moe_ver = None
                if cfg.model.type.strip().lower() in (
                    "convnext_moe",
                    "convnext_moe_v4",
                    "moe",
                    "moe_v4",
                    "custom_convnext_moe",
                    "convnext_dense",
                ):
                    moe_ver = cfg.model.moe_block_version
                write_classify_result(
                    results_dir(cfg.results_dir, dataset=ds_key)
                    / f"{exp_id}_train_summary.json",
                    {
                        "experiment_id": exp_id,
                        "status": "trained",
                        "config": config_path,
                        "checkpoint": str(ckpt_path),
                        "best_top1_acc_val": best_acc,
                        "params_m": round(total_params / 1e6, 4),
                        "seed": cfg.seed,
                        "model_type": cfg.model.type,
                        "moe_block_version": moe_ver,
                        "dataset": ds_key,
                    },
                )
            except OSError:
                pass
    finally:
        if is_main_process(rank):
            swan.finish()
        cleanup_distributed()
