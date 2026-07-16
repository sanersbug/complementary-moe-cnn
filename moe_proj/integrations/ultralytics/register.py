"""
将 MoeProj 自定义层注册到 Ultralytics，以便在 model yaml 的 backbone 中引用。

用法（训练前自动调用，见 benchmarks/ultralytics_runner.py）：
  1. 在本文件下方取消注释并实现你的 Module 类
  2. 在 configs/detect/models/*.yaml 的 backbone 里写模块名，例如 ConvNeXtMoEStage
  3. python train.py --config configs/detect/ultralytics_custom_backbone.yaml

若尚未注册，可使用占位模板 yolo11_custom_backbone.template.yaml（标准 C3k2 骨干）。
"""


def register_custom_modules() -> None:
    """注册自定义模块到 Ultralytics 全局命名空间；未实现时为空操作。"""
    try:
        from ultralytics.nn import tasks
    except ImportError:
        return

    # --- 从旧 MoeProj 迁入时在此注册，示例： ---
    # from moe_proj.integrations.ultralytics.moe_backbone import ConvNeXtMoEStage
    # tasks.ConvNeXtMoEStage = ConvNeXtMoEStage
    _ = tasks  # 占位，避免空函数
