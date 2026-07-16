from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.optim as optim

CHECKPOINT_VERSION = 1


def last_checkpoint_path(best_path: str | Path) -> Path:
    """由 best 权重路径推导完整断点路径，例如 foo.pt -> foo_last.ckpt。"""
    p = Path(best_path)
    return p.with_name(f"{p.stem}_last.ckpt")


def normalize_resume_token(value: str | bool | None) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return "auto" if value else None
    token = str(value).strip()
    if not token or token.lower() in ("false", "0", "no", "null", "none"):
        return None
    if token.lower() in ("true", "auto"):
        return "auto"
    return token


def resolve_resume_path(
    *,
    resume: str | bool | None,
    best_checkpoint_path: str | Path,
) -> Path | None:
    """解析续训路径：None 表示不续训；'auto' 使用默认 last.ckpt。"""
    token = normalize_resume_token(resume)
    if token is None:
        return None
    if token.lower() == "auto":
        return last_checkpoint_path(best_checkpoint_path)
    return Path(token)


def atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def _torch_load(path: Path, *, map_location: torch.device | str = "cpu") -> dict[str, Any]:
    try:
        raw = torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        raw = torch.load(path, map_location=map_location)
    if not isinstance(raw, dict):
        raise ValueError(f"断点格式无效（应为 dict）: {path}")
    return raw


def save_training_checkpoint(
    path: Path,
    *,
    epoch: int,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler | None,
    best_metric: float,
    best_metric_key: str = "best_acc",
    config_path: str | None = None,
    seed: int | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "version": CHECKPOINT_VERSION,
        "epoch": int(epoch),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        best_metric_key: float(best_metric),
        "config_path": config_path,
        "seed": seed,
    }
    if extra:
        payload.update(extra)
    atomic_torch_save(payload, path)


def load_training_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.LRScheduler | None,
    device: torch.device,
    best_metric_key: str = "best_acc",
) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"断点文件不存在: {path.resolve()}")

    ckpt = _torch_load(path, map_location=device)
    version = ckpt.get("version")
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"不支持的断点 version={version!r}（当前 {CHECKPOINT_VERSION}）: {path}"
        )

    model.load_state_dict(ckpt["model"], strict=True)
    optimizer.load_state_dict(ckpt["optimizer"])
    sched_state = ckpt.get("scheduler")
    if scheduler is not None and sched_state is not None:
        scheduler.load_state_dict(sched_state)

    epoch = int(ckpt["epoch"])
    best_metric = float(ckpt.get(best_metric_key, 0.0))
    return {
        "epoch": epoch,
        "start_epoch": epoch + 1,
        "best_metric": best_metric,
        "config_path": ckpt.get("config_path"),
        "seed": ckpt.get("seed"),
        "extra": {
            k: v
            for k, v in ckpt.items()
            if k
            not in {
                "version",
                "epoch",
                "model",
                "optimizer",
                "scheduler",
                best_metric_key,
                "config_path",
                "seed",
            }
        },
    }
