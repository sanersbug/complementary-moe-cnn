from __future__ import annotations

import argparse

from moe_proj.config import load_train_config


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MoeProj 训练入口（分类 / 检测 / YOLO 基线）")
    p.add_argument("--config", type=str, default="configs/default.yaml")
    p.add_argument("--seed", type=int, default=None, help="覆盖 yaml 中的 seed")
    p.add_argument(
        "--task",
        type=str,
        default=None,
        choices=["classify", "detect"],
        help="覆盖配置文件中的 task",
    )
    p.add_argument(
        "--resume",
        nargs="?",
        const="auto",
        default=None,
        help="断点续训：不带路径则从 checkpoint_path 推导 *_last.ckpt；也可指定 .ckpt 路径",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_train_config(args.config)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.task:
        cfg.task = args.task
    if args.resume is not None:
        cfg.resume_checkpoint = args.resume

    task = cfg.task.strip().lower()
    if task == "classify":
        from moe_proj.tasks.classify.run import run_training

        run_training(cfg, config_path=args.config)
        return

    if task == "detect":
        family = cfg.model.family.strip().lower()
        if family == "ultralytics":
            from moe_proj.benchmarks.ultralytics_runner import run_ultralytics_detect

            run_ultralytics_detect(cfg, config_path=args.config)
            return
        from moe_proj.tasks.detect.run import run_detect_training

        run_detect_training(cfg, config_path=args.config)
        return

    raise ValueError(f"未知 task={cfg.task!r}，应为 classify 或 detect")
