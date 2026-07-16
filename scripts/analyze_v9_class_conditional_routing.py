#!/usr/bin/env python
"""V9 class-conditional routing 分析：按类别统计 delta 激活率与精度相关性。"""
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
from moe_proj.eval.class_conditional_routing import (
    collect_class_conditional_routing,
    compare_with_reference,
    save_routing_analysis,
)
from moe_proj.experiments.results import experiment_id_from_config
from moe_proj.models.factory import build_model

V9_MANIFEST = [
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9a_main_delta_spatial.yaml"),
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9b_main_delta_narrow.yaml"),
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9c_main_delta_ctx.yaml"),
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9a_shallow_dense.yaml"),
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9b_shallow_dense.yaml"),
    ("cifar100", "configs/classify/roadmap/cifar100/p5_v9c_shallow_dense.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9a_main_delta_spatial.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9b_main_delta_narrow.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9c_main_delta_ctx.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9a_shallow_dense.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9b_shallow_dense.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p5_v9c_shallow_dense.yaml"),
]

V10_IN_MANIFEST = [
    ("imagenet100", "configs/classify/roadmap/imagenet100/p6_v10a_main_delta_refine.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p6_v10a_shallow_dense.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p6_v10b_main_delta_dual.yaml"),
    ("imagenet100", "configs/classify/roadmap/imagenet100/p6_v10b_shallow_dense.yaml"),
]

DENSE_REF = {
    "cifar100": "configs/classify/ablations/cifar100/dense_convnext.yaml",
    "imagenet100": "configs/classify/roadmap/imagenet100/p0_dense_convnext.yaml",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="单条分析；省略则跑 manifest")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--device", default=None)
    p.add_argument("--split", choices=["val", "train"], default="val")
    p.add_argument("--max-batches", type=int, default=0, help="0=全量")
    p.add_argument("--out-dir", default="results/analysis/v9_class_conditional_routing")
    p.add_argument("--skip-dense-compare", action="store_true")
    p.add_argument(
        "--manifest",
        default="v9",
        choices=["v9", "v10_in", "all"],
        help="批量清单：v9 | v10_in（IN-100 四条）| all",
    )
    p.add_argument("--manifest-only", action="store_true", help="只列出将分析的条目")
    return p.parse_args()


def _manifest_for(args: argparse.Namespace) -> list[tuple[str, str]]:
    if args.manifest == "v10_in":
        return list(V10_IN_MANIFEST)
    if args.manifest == "all":
        return list(V9_MANIFEST) + list(V10_IN_MANIFEST)
    return list(V9_MANIFEST)


def _load_checkpoint(model, ckpt_path: Path, device: torch.device) -> None:
    try:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(state, strict=True)


def _analyze_one(
    config_path: str,
    *,
    checkpoint: str | None,
    device: torch.device,
    split: str,
    max_batches: int | None,
    dense_routing: dict[str, Any] | None,
) -> dict:
    cfg = load_train_config(config_path)
    ds_key = normalize_dataset_name(cfg.data.name)
    train_loader, eval_loader, num_classes = build_train_eval_loaders(cfg)
    loader = eval_loader if split == "val" else train_loader
    model = build_model(cfg, num_classes).to(device)
    ckpt = Path(checkpoint or cfg.checkpoint_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint 不存在: {ckpt}")
    _load_checkpoint(model, ckpt, device)
    routing = collect_class_conditional_routing(
        model,
        loader,
        device,
        num_classes=num_classes,
        max_batches=max_batches,
    )
    exp_id = experiment_id_from_config(config_path, seed=cfg.seed)
    payload: dict = {
        "experiment_id": exp_id,
        "dataset": ds_key,
        "config": config_path.replace("\\", "/"),
        "checkpoint": str(ckpt).replace("\\", "/"),
        "split": split,
        "routing": routing,
    }
    if dense_routing is not None:
        payload["dense_comparison"] = compare_with_reference(routing, dense_routing)
    return payload


def _dense_routing_cache(
    dataset: str,
    device: torch.device,
    split: str,
    max_batches: int | None,
) -> dict[str, Any] | None:
    ref_cfg = DENSE_REF.get(dataset)
    if not ref_cfg:
        return None
    cfg = load_train_config(ref_cfg)
    ckpt = Path(cfg.checkpoint_path)
    if not ckpt.is_file():
        print(f"[warn] Dense ref 缺失，跳过对比: {ckpt}")
        return None
    _, eval_loader, num_classes = build_train_eval_loaders(cfg)
    train_loader, _, _ = build_train_eval_loaders(cfg)
    loader = eval_loader if split == "val" else train_loader
    model = build_model(cfg, num_classes).to(device)
    _load_checkpoint(model, ckpt, device)
    return collect_class_conditional_routing(
        model, loader, device, num_classes=num_classes, max_batches=max_batches
    )


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    out_dir = Path(args.out_dir)
    max_batches = None if args.max_batches == 0 else args.max_batches

    if args.config:
        cfg = load_train_config(args.config)
        ds_key = normalize_dataset_name(cfg.data.name)
        dense_ref = None
        if not args.skip_dense_compare:
            dense_ref = _dense_routing_cache(ds_key, device, args.split, max_batches)
        payload = _analyze_one(
            args.config,
            checkpoint=args.checkpoint,
            device=device,
            split=args.split,
            max_batches=max_batches,
            dense_routing=dense_ref,
        )
        exp_id = payload["experiment_id"]
        out_path = out_dir / f"{exp_id}_{ds_key}_{args.split}.json"
        save_routing_analysis(payload, out_path)
        print(f"Saved -> {out_path}")
        return

    dense_cache: dict[str, dict[str, Any] | None] = {}
    summary_rows: list[dict] = []

    manifest = _manifest_for(args)

    for dataset, cfg_path in manifest:
        if args.manifest_only:
            print(cfg_path)
            continue
        cfg = load_train_config(cfg_path)
        ckpt = Path(cfg.checkpoint_path)
        if not ckpt.is_file():
            print(f"[skip] 无 checkpoint: {cfg_path}")
            continue
        if not args.skip_dense_compare and dataset not in dense_cache:
            dense_cache[dataset] = _dense_routing_cache(
                dataset, device, args.split, max_batches
            )
        try:
            payload = _analyze_one(
                cfg_path,
                checkpoint=None,
                device=device,
                split=args.split,
                max_batches=max_batches,
                dense_routing=dense_cache.get(dataset),
            )
        except Exception as exc:
            print(f"[fail] {cfg_path}: {exc}")
            continue
        exp_id = payload["experiment_id"]
        ds = payload["dataset"]
        out_path = out_dir / f"{exp_id}_{ds}_{args.split}.json"
        save_routing_analysis(payload, out_path)
        sm = payload["routing"]["summary"]
        row = {
            "experiment_id": exp_id,
            "dataset": dataset,
            "mean_delta_pct": sm.get("mean_delta_active_pct"),
            "mean_acc_pct": sm.get("mean_acc_pct"),
            "spearman_delta_err": sm.get("spearman_delta_vs_error_rate"),
        }
        if payload.get("dense_comparison"):
            row["spearman_delta_dense_gap"] = payload["dense_comparison"]["summary"].get(
                "spearman_delta_vs_ref_acc_gap"
            )
        summary_rows.append(row)
        print(f"OK {exp_id} -> {out_path}")

    if summary_rows:
        index_path = out_dir / f"index_{args.split}.json"  # legacy; per-dataset below
        by_ds: dict[str, list] = {}
        for row in summary_rows:
            by_ds.setdefault(row["dataset"], []).append(row)
        for ds_name, rows in by_ds.items():
            (out_dir / f"index_{ds_name}_{args.split}.json").write_text(
                json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        index_path.write_text(
            json.dumps(summary_rows, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"\nIndex -> {index_path}")


if __name__ == "__main__":
    main()
