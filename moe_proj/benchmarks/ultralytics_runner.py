from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from moe_proj.benchmarks.protocol import append_compare_row, write_experiment_manifest
from moe_proj.config import TrainJobConfig, train_job_config_asdict
from moe_proj.data.detect.yolo_yaml import load_yolo_data_yaml, ultralytics_data_yaml_path
from moe_proj.logging.swanlab_util import SwanLabSession, train_job_config_asdict as swan_cfg
from moe_proj.tasks.classify.run import resolve_device

_REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_ultralytics_model_spec(cfg: TrainJobConfig) -> str:
    """解析 .pt / 内置名 / 仓库内 .yaml 模型路径。"""
    u = cfg.ultralytics
    mid = (u.model_id or "yolo11n.pt").strip()
    if mid.endswith(".yaml"):
        p = Path(mid)
        if not p.is_file():
            p = _REPO_ROOT / mid
        if not p.is_file():
            p = Path.cwd() / mid
        if not p.is_file():
            raise FileNotFoundError(
                f"未找到 Ultralytics 模型 yaml: {mid}（已尝试仓库根与当前目录）"
            )
        return str(p.resolve())
    if u.pretrained and not mid.endswith(".pt"):
        return f"{mid}.pt"
    return mid


def resolve_ultralytics_data_yaml(cfg: TrainJobConfig) -> str:
    dd = cfg.data.detect
    fmt = dd.format.strip().lower()
    if fmt == "yolo":
        return ultralytics_data_yaml_path(dd.data_yaml, dd.root or cfg.data.root)
    if dd.data_yaml:
        return str(Path(dd.data_yaml).resolve())
    raise ValueError(
        "Ultralytics 训练需要 YOLO 格式 data.yaml。"
        "COCO 目录请先转为 YOLO 布局，或在 data.detect.data_yaml 指向已有 yaml。"
    )


def run_ultralytics_detect(cfg: TrainJobConfig, *, config_path: str | None = None) -> dict[str, Any]:
    try:
        from ultralytics import YOLO
    except ImportError as e:
        raise ImportError("请安装检测依赖: pip install -r requirements-detect.txt") from e

    data_yaml = resolve_ultralytics_data_yaml(cfg)
    meta = load_yolo_data_yaml(data_yaml)
    u = cfg.ultralytics

    try:
        from moe_proj.integrations.ultralytics.register import register_custom_modules

        register_custom_modules()
    except ImportError:
        pass

    model_id = resolve_ultralytics_model_spec(cfg)

    device = u.device or (str(resolve_device(cfg)).replace("cuda", "0") if cfg.device else None)
    imgsz = u.imgsz or cfg.detect.img_size
    epochs = u.epochs or cfg.epochs
    batch = u.batch or cfg.data.train_batch_size
    seed = u.seed if u.seed is not None else cfg.seed

    exp_name = cfg.swanlab.experiment_name
    if not (exp_name or "").strip():
        exp_name = f"ultra-{Path(model_id).stem}-s{seed}"
        cfg.swanlab.experiment_name = exp_name

    project = u.project or cfg.swanlab.project
    name = u.name or exp_name
    results_dir = Path(cfg.results_dir) / name

    runtime = {
        "task": "detect",
        "protocol": (
            "ultralytics_custom_yaml"
            if str(model_id).endswith(".yaml")
            else "ultralytics_official"
        ),
        "model_id": model_id,
        "data_yaml": data_yaml,
        "nc": meta.get("nc"),
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "seed": seed,
    }
    print("\n========== Ultralytics YOLO 训练 ==========")
    print(yaml.dump({"_runtime": runtime}, allow_unicode=True, default_flow_style=False))
    print("===========================================\n")

    manifest_path = write_experiment_manifest(
        results_dir, cfg, config_path=config_path, extra=runtime
    )

    swan = SwanLabSession(cfg.swanlab)
    swan.init(swan_cfg(cfg))

    train_kwargs: dict[str, Any] = {
        "data": data_yaml,
        "imgsz": imgsz,
        "epochs": epochs,
        "batch": batch,
        "seed": seed,
        "project": str(Path(project)),
        "name": name,
        "workers": u.workers if u.workers is not None else cfg.data.num_workers,
    }
    if device is not None:
        train_kwargs["device"] = device
    train_kwargs.update(dict(u.extra))

    model = YOLO(model_id)
    results = model.train(**train_kwargs)

    metrics: dict[str, Any] = {}
    if hasattr(results, "results_dict"):
        metrics = dict(results.results_dict)
    elif hasattr(results, "box"):
        try:
            metrics = {
                "metrics/mAP50-95(B)": float(results.box.map),
                "metrics/mAP50(B)": float(results.box.map50),
            }
        except Exception:
            metrics = {}

    metrics_path = results_dir / "metrics_summary.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    write_experiment_manifest(
        results_dir, cfg, config_path=config_path, extra=runtime, results=metrics
    )

    summary_csv = Path(cfg.results_dir) / "compare_summary.csv"
    append_compare_row(
        summary_csv,
        {
            "experiment": name,
            "protocol": "ultralytics",
            "model_id": model_id,
            "data_yaml": data_yaml,
            "seed": seed,
            "map50_95": metrics.get("metrics/mAP50-95(B)", ""),
            "map50": metrics.get("metrics/mAP50(B)", ""),
            "manifest": str(manifest_path),
        },
    )

    swan.log({f"ultra/{k}": v for k, v in metrics.items()})
    swan.finish()
    print(f"Ultralytics 训练完成。指标: {metrics_path}")
    return metrics
