#!/usr/bin/env python3
"""分类模型推理延迟（墙钟），用于效率叙事。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from moe_proj.config import load_train_config
from moe_proj.data.build import build_train_eval_loaders, normalize_dataset_name
from moe_proj.losses.moe import unpack_moe_forward
from moe_proj.models.backbones.stem import default_input_size_for_dataset
from moe_proj.models.factory import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Benchmark classify inference latency")
    p.add_argument("--config", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--batch-sizes", default="1,32", help="逗号分隔")
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--device", default=None)
    p.add_argument("--out", default=None, help="JSON 输出路径")
    return p.parse_args()


def _bench(
    model: torch.nn.Module,
    device: torch.device,
    batch_size: int,
    input_size: int,
    warmup: int,
    iters: int,
) -> dict:
    model.eval()
    x = torch.randn(batch_size, 3, input_size, input_size, device=device)

    with torch.no_grad():
        for _ in range(warmup):
            unpack_moe_forward(model(x))

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(iters):
            unpack_moe_forward(model(x))
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    per_batch_ms = elapsed_ms / iters
    per_image_ms = per_batch_ms / batch_size
    throughput = batch_size * iters / (elapsed_ms / 1000.0)

    return {
        "batch_size": batch_size,
        "warmup": warmup,
        "iters": iters,
        "latency_ms_per_batch": round(per_batch_ms, 3),
        "latency_ms_per_image": round(per_image_ms, 3),
        "throughput_img_per_s": round(throughput, 1),
    }


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = load_train_config(args.config)
    ds_key = normalize_dataset_name(cfg.data.name)
    _, _, num_classes = build_train_eval_loaders(cfg)
    model = build_model(cfg, num_classes=num_classes)
    state = torch.load(
        args.checkpoint,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(state, strict=True)
    model = model.to(device)
    in_sz = default_input_size_for_dataset(ds_key)

    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    results = []
    for bs in batch_sizes:
        results.append(
            _bench(model, device, bs, in_sz, args.warmup, args.iters)
        )

    payload = {
        "config": str(Path(args.config).as_posix()),
        "checkpoint": str(Path(args.checkpoint).as_posix()),
        "dataset": ds_key,
        "input_size": in_sz,
        "device": str(device),
        "benchmarks": results,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
        print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
