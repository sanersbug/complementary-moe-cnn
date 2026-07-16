#!/usr/bin/env python
"""
将 ImageNet-1K ImageFolder 布局 (train|val/<class>/*.JPEG) 转为 WebDataset tar 分片。

输出布局（默认 <src>/wds/）:
  wds/train/imagenet-train-000000.tar ...
  wds/val/imagenet-val-000000.tar ...
  wds/meta.json
  wds/class_map.json

用法:
  python scripts/convert_imagenet1k_to_webdataset.py --src ./data/imagenet1k
  python scripts/convert_imagenet1k_to_webdataset.py --src D:/data/imagenet1k --dst D:/data/imagenet1k/wds --shard-size 8000
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tqdm import tqdm

from moe_proj.data.imagenet_wds import (
    IMAGENET_WDS_TRAIN_SHARD_PATTERN,
    IMAGENET_WDS_VAL_SHARD_PATTERN,
)


def _list_images(class_dir: Path) -> list[Path]:
    exts = {".jpeg", ".jpg", ".png", ".JPEG", ".JPG", ".PNG"}
    out: list[Path] = []
    for p in class_dir.iterdir():
        if p.is_file() and p.suffix in exts:
            out.append(p)
    return sorted(out)


def _collect_split(split_dir: Path, class_to_idx: dict[str, int]) -> list[tuple[Path, int, str]]:
    samples: list[tuple[Path, int, str]] = []
    if not split_dir.is_dir():
        raise FileNotFoundError(f"缺少目录: {split_dir}")
    classes = sorted([d.name for d in split_dir.iterdir() if d.is_dir()])
    for cls_name in classes:
        if cls_name not in class_to_idx:
            class_to_idx[cls_name] = len(class_to_idx)
        idx = class_to_idx[cls_name]
        cdir = split_dir / cls_name
        for img_path in _list_images(cdir):
            samples.append((img_path, idx, cls_name))
    return samples


def _write_shards(
    samples: list[tuple[Path, int, str]],
    out_dir: Path,
    split: str,
    shard_size: int,
    pattern_tpl: str,
) -> int:
    try:
        import webdataset as wds
    except ImportError as e:
        raise SystemExit("请先安装: pip install webdataset>=0.2.86") from e

    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / pattern_tpl)
    n_written = 0
    with wds.ShardWriter(pattern, maxcount=shard_size, maxsize=3e9) as sink:
        for i, (img_path, label, cls_name) in enumerate(
            tqdm(samples, desc=f"shard {split}", unit="img")
        ):
            with open(img_path, "rb") as f:
                data = f.read()
            key = f"{cls_name}_{i:08d}"
            sink.write(
                {
                    "__key__": key,
                    "jpg": data,
                    "cls": str(label).encode("ascii"),
                }
            )
            n_written += 1
    return n_written


def main() -> None:
    p = argparse.ArgumentParser(description="ImageNet-1K → WebDataset tar 分片")
    p.add_argument(
        "--src",
        required=True,
        help="ImageFolder 根目录，含 train/ 与 val/ 子目录",
    )
    p.add_argument(
        "--dst",
        default=None,
        help="输出 wds 根目录，默认 <src>/wds",
    )
    p.add_argument(
        "--shard-size",
        type=int,
        default=10_000,
        help="每个 .tar 内样本数（默认 10000）",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="只转换 val",
    )
    p.add_argument(
        "--skip-val",
        action="store_true",
        help="只转换 train",
    )
    args = p.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve() if args.dst else src / "wds"
    train_dir = src / "train"
    val_dir = src / "val"
    if not train_dir.is_dir() and not args.skip_train:
        raise SystemExit(f"缺少 {train_dir}")
    if not val_dir.is_dir() and not args.skip_val:
        raise SystemExit(f"缺少 {val_dir}")

    class_to_idx: dict[str, int] = {}
    train_count = 0
    val_count = 0

    if not args.skip_train:
        train_samples = _collect_split(train_dir, class_to_idx)
        train_count = _write_shards(
            train_samples,
            dst / "train",
            "train",
            args.shard_size,
            IMAGENET_WDS_TRAIN_SHARD_PATTERN,
        )

    if not args.skip_val:
        val_samples = _collect_split(val_dir, class_to_idx)
        val_count = _write_shards(
            val_samples,
            dst / "val",
            "val",
            args.shard_size,
            IMAGENET_WDS_VAL_SHARD_PATTERN,
        )

    idx_to_class = {str(i): name for name, i in class_to_idx.items()}
    meta = {
        "format": "webdataset",
        "source": str(src),
        "num_classes": len(class_to_idx),
        "train_samples": train_count,
        "val_samples": val_count,
        "shard_size": args.shard_size,
        "train_shard_glob": "imagenet-train-*.tar",
        "val_shard_glob": "imagenet-val-*.tar",
    }
    dst.mkdir(parents=True, exist_ok=True)
    with open(dst / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    with open(dst / "class_map.json", "w", encoding="utf-8") as f:
        json.dump(
            {"class_to_idx": class_to_idx, "idx_to_class": idx_to_class},
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"完成。输出目录: {dst}")
    print(f"  类别数: {len(class_to_idx)}")
    print(f"  train 样本: {train_count}")
    print(f"  val 样本: {val_count}")
    print("训练 yaml 示例:")
    print("  data:")
    print("    name: imagenet1k")
    print("    imagenet1k_loader: webdataset")
    print(f"    imagenet1k_wds_root: {dst}")


if __name__ == "__main__":
    main()
