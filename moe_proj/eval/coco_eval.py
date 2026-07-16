from __future__ import annotations

import json
import sys
from io import StringIO
from pathlib import Path
from typing import Any

# COCOeval summarize() 打印到 stdout，评测时重定向避免刷屏
_COCO_METRIC_KEYS = (
    "coco_mAP50-95",
    "coco_mAP50",
    "coco_mAP75",
    "coco_mAP_small",
    "coco_mAP_medium",
    "coco_mAP_large",
    "coco_AR1",
    "coco_AR10",
    "coco_AR100",
    "coco_AR_small",
    "coco_AR_medium",
    "coco_AR_large",
)


def _empty_coco_metrics() -> dict[str, float]:
    return {f"eval/{k}": 0.0 for k in _COCO_METRIC_KEYS}


def run_coco_eval(
    coco_gt: Any,
    predictions: list[dict[str, Any]],
    *,
    iou_type: str = "bbox",
    max_dets: list[int] | None = None,
) -> dict[str, float]:
    """
    对 predictions 跑 COCOeval。
    coco_gt: pycocotools COCO 实例，或 instances JSON 路径。
  predictions: [{image_id, category_id, bbox [x,y,w,h], score}, ...]
    """
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError as e:
        raise ImportError("COCOeval 需要 pycocotools：pip install pycocotools") from e

    if isinstance(coco_gt, (str, Path)):
        coco_gt = COCO(str(coco_gt))

    if not predictions:
        return _empty_coco_metrics()

    coco_dt = coco_gt.loadRes(predictions)
    coco_eval = COCOeval(coco_gt, coco_dt, iou_type)
    if max_dets is not None:
        coco_eval.params.maxDets = max_dets

    old_stdout = sys.stdout
    sys.stdout = StringIO()
    try:
        coco_eval.evaluate()
        coco_eval.accumulate()
        coco_eval.summarize()
    finally:
        sys.stdout = old_stdout

    stats = coco_eval.stats
    out: dict[str, float] = {}
    for i, key in enumerate(_COCO_METRIC_KEYS):
        if i < len(stats):
            out[f"eval/{key}"] = float(stats[i])
    return out


def save_coco_predictions(
    path: Path,
    predictions: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(predictions, f)
