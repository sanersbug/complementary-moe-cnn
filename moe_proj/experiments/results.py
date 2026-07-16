from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from moe_proj.data.build import normalize_dataset_name


def results_dir(cfg_results_dir: str = "results", *, dataset: str | None = None) -> Path:
    """分类实验 JSON 目录：results/classify/<dataset>/（按数据集隔离，避免互相覆盖）。"""
    p = Path(cfg_results_dir) / "classify"
    if dataset:
        p = p / normalize_dataset_name(dataset)
    p.mkdir(parents=True, exist_ok=True)
    return p


def experiment_id_from_config(cfg_path: str | Path, seed: int | None = None) -> str:
    stem = Path(cfg_path).stem
    if seed is not None:
        suf = f"_s{seed}"
        if stem.endswith(suf):
            return stem
        return f"{stem}_s{seed}"
    return stem


def write_classify_result(path: Path, payload: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload.setdefault("saved_at", datetime.now(timezone.utc).isoformat())
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def load_classify_results(results_dir_path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not results_dir_path.is_dir():
        return out
    for p in sorted(results_dir_path.rglob("*.json")):
        try:
            with p.open(encoding="utf-8") as f:
                row = json.load(f)
            row["_file"] = str(p)
            out.append(row)
        except (json.JSONDecodeError, OSError):
            continue
    return out
