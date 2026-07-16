from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="按配置列表批量跑训练（分类/检测均可，依次调用 train.py）"
    )
    p.add_argument(
        "configs",
        nargs="+",
        help="一个或多个 yaml，如 configs/detect/ultralytics_yolo8n.yaml",
    )
    p.add_argument("--dry-run", action="store_true", help="只打印命令不执行")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parents[2]
    train_py = root / "train.py"
    for cfg_path in args.configs:
        cfg = Path(cfg_path)
        if not cfg.is_file():
            raise FileNotFoundError(cfg)
        cmd = [sys.executable, str(train_py), "--config", str(cfg)]
        print(">>>", " ".join(cmd))
        if not args.dry_run:
            subprocess.run(cmd, cwd=str(root), check=True)


if __name__ == "__main__":
    main()
