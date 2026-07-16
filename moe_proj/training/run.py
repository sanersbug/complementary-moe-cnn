"""向后兼容：分类训练入口已迁至 moe_proj.tasks.classify.run。"""

from moe_proj.tasks.classify.run import run_training

__all__ = ["run_training"]


def main() -> None:
    from moe_proj.training.dispatch import main as dispatch_main

    dispatch_main()
