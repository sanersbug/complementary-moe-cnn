from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dataclasses import asdict

from moe_proj.config import TrainJobConfig


def write_experiment_manifest(
    out_dir: Path,
    cfg: TrainJobConfig,
    *,
    config_path: str | None = None,
    extra: dict[str, Any] | None = None,
    results: dict[str, Any] | None = None,
) -> Path:
    """每次实验写入 manifest.json，便于批量对比与论文复现。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "config_path": config_path,
        "task": cfg.task,
        "model_family": cfg.model.family,
        "seed": cfg.seed,
        "config": asdict(cfg),
    }
    if extra:
        payload["runtime"] = extra
    if results:
        payload["results"] = results
    path = out_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def append_compare_row(summary_csv: Path, row: dict[str, Any]) -> None:
    import csv

    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not summary_csv.is_file()
    with summary_csv.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
