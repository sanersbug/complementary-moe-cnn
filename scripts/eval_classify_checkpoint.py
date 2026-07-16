#!/usr/bin/env python
"""加载 checkpoint，评测 Top-1 + 专家利用率（表 2/3），写出 results JSON。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from moe_proj.config import load_train_config
from moe_proj.data.build import build_train_eval_loaders, normalize_dataset_name
from moe_proj.experiments.classify_eval import evaluate_classify_checkpoint
from moe_proj.experiments.results import (
    experiment_id_from_config,
    results_dir,
    write_classify_result,
)
from moe_proj.models.backbones.stem import default_input_size_for_dataset
from moe_proj.models.factory import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="分类 checkpoint 评测 + 专家表")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default=None)
    p.add_argument(
        "--max-train-batches",
        type=int,
        default=50,
        help="训练集路由统计最多跑多少 batch（0=跳过 train 统计）",
    )
    p.add_argument(
        "--out",
        default=None,
        help="结果 JSON；默认 results/classify/<dataset>/<exp>.json",
    )
    p.add_argument("--experiment-id", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)
    ds_key = normalize_dataset_name(cfg.data.name)
    train_loader, eval_loader, num_classes = build_train_eval_loaders(cfg)
    device = torch.device(
        args.device or cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    model = build_model(cfg, num_classes).to(device)
    ckpt = Path(args.checkpoint)
    try:
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    in_sz = default_input_size_for_dataset(ds_key)
    max_tb = None if args.max_train_batches == 0 else args.max_train_batches
    metrics = evaluate_classify_checkpoint(
        model,
        train_loader,
        eval_loader,
        device,
        dataset_name=ds_key,
        input_size=in_sz,
        max_train_batches=max_tb,
    )
    exp_id = args.experiment_id or experiment_id_from_config(
        args.config, seed=cfg.seed
    )
    mt = cfg.model.type.strip().lower()
    moe_ver = None
    if mt in (
        "convnext_moe",
        "convnext_moe_v4",
        "moe",
        "moe_v4",
        "custom_convnext_moe",
        "convnext_dense",
    ):
        moe_ver = cfg.model.moe_block_version
    payload = {
        "experiment_id": exp_id,
        "table_group": _infer_table_group(args.config, cfg),
        "config": str(Path(args.config).as_posix()),
        "checkpoint": str(ckpt.as_posix()),
        "dataset": ds_key,
        "seed": cfg.seed,
        "model_type": cfg.model.type,
        "moe_block_version": moe_ver,
        **metrics,
    }
    out_path = (
        Path(args.out)
        if args.out
        else results_dir(cfg.results_dir, dataset=ds_key) / f"{exp_id}.json"
    )
    write_classify_result(out_path, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"\nSaved -> {out_path}")


def _infer_table_group(config_path: str, cfg) -> str:
    p = config_path.replace("\\", "/").lower()
    if "/ablations/" in p:
        return "table2_ablation"
    if "convnext_moe" in p or "hetero" in p or "moe_v4" in p:
        return "table1_or_ours"
    return "table1_baseline"


if __name__ == "__main__":
    main()
