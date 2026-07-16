from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class BackboneConfig:
    """检测任务骨干；分类任务仍用 model.type。"""

    type: str = "convnext_moe"
    tv_variant: str = "tiny"
    tv_weights: str | None = None
    in_channels: int = 3
    dims: list[int] = field(default_factory=lambda: [64, 128, 256])
    depths: list[int] = field(default_factory=lambda: [2, 2, 2])
    drop_path_rate: float = 0.1
    # MoE 骨干 stem：auto | cifar (3×3 s1) | convnext (4×4 s4，224 时 Stage2≈14×14)
    stem_mode: str = "auto"
    # homo | hetero | hetero_shared(v2) | full(v3) | full_v4(v4) |
    # hetero_collab(v5) | hetero_collab_ctx(v6) | hetero_collab_eff(v8) | dense | dense_condconv
    moe_block_version: str = "full"
    # CondConv-PW baseline：每 block FFN 中 1×1 专家数（仅 dense_condconv）
    condconv_num_experts: int = 2
    # True：expand+proj 均为 CondConv；False：仅 expand（同尺度 ~2M 时推荐）
    condconv_both_pw: bool = False
    # 按 stage 指定块类型，长度须等于 len(dims)；未设则各 stage 均用 moe_block_version
    stage_moe_block_versions: list[str] | None = None


@dataclass
class HeadConfig:
    type: str = "simple_detect"
    hidden_channels: int = 256


@dataclass
class ModelConfig:
    # classify 示例:
    #   convnext_moe | resnet_tv | mobilenet_v2_tv | mobilenet_v3_tv
    #   shufflenet_v2_tv | efficientnet_tv | convnext_v1_tv | convnext_v2_tv
    #   或别名 resnet18、mobilenet_v2、efficientnet_b0 等（见 factory._TYPE_ALIASES）
    # detect + family=native: 由 backbone.type / head.type 构建
    type: str = "convnext_moe"
    family: str = "native"  # native | ultralytics（仅 detect）
    tv_variant: str = "tiny"
    tv_weights: str | None = None
    in_channels: int = 3
    num_classes: int = 100
    dims: list[int] = field(default_factory=lambda: [64, 128, 256])
    depths: list[int] = field(default_factory=lambda: [2, 2, 2])
    drop_path_rate: float = 0.1
    stem_mode: str = "auto"
    moe_block_version: str = "full"
    condconv_num_experts: int = 2
    condconv_both_pw: bool = False
    stage_moe_block_versions: list[str] | None = None
    # detect + native：true 时冻结 backbone，仅优化检测头
    freeze_backbone: bool = False
    # 训练开始前加载整网 state_dict（如先端到端训好的 checkpoint，再 freeze_backbone: true 只训 head）
    init_checkpoint: str | None = None
    backbone: BackboneConfig = field(default_factory=BackboneConfig)
    head: HeadConfig = field(default_factory=HeadConfig)


@dataclass
class DetectDataConfig:
    """目标检测数据：COCO JSON 或 YOLO 目录 + data.yaml。"""

    format: str = "yolo"  # coco | yolo
    root: str | None = None
    # YOLO：Ultralytics 风格 data.yaml（含 path/train/val/names/nc）
    data_yaml: str | None = None
    # COCO：标注 JSON 与图像目录（可为相对 data.root 的路径）
    train_ann: str | None = None
    val_ann: str | None = None
    train_images: str | None = None
    val_images: str | None = None
    num_classes: int | None = None
    # YOLO 训练时若另有 COCO JSON 作评测 GT，可单独指定；否则从 val 标签自动构建
    coco_eval_ann: str | None = None


@dataclass
class DataConfig:
    name: str = "cifar100"
    root: str = "./data"
    tiny_imagenet_root: str | None = None
    imagenet100_root: str | None = None
    # ImageNet-1K：data/imagenet1k/train|val，每类一个子文件夹（ImageFolder）
    imagenet1k_root: str | None = None
    # imagefolder（默认）| webdataset（tar 分片，需先 convert_imagenet1k_to_webdataset.py）
    imagenet1k_loader: str = "imagefolder"
    # WebDataset 根目录，默认 <imagenet1k_root>/wds
    imagenet1k_wds_root: str | None = None
    # WebDataset 训练 shuffle buffer（仅 imagenet1k_loader=webdataset）
    wds_shuffle_buffer: int = 5000
    wds_shard_shuffle: int = 10000
    cub_root: str | None = None
    stanford_cars_root: str | None = None
    rs_data_parent: str | None = None
    train_batch_size: int = 128
    eval_batch_size: int = 100
    num_workers: int = 0
    pin_memory: bool = True
    detect: DetectDataConfig = field(default_factory=DetectDataConfig)


def normalize_head_scales(value: str) -> str:
    """检测头接在哪些骨干尺度上：all=全部 stage；last_only=仅最深/最小分辨率特征（省显存）。"""
    v = value.strip().lower().replace("-", "_")
    aliases = {
        "last": "last_only",
        "single": "last_only",
        "one": "last_only",
        "p5": "last_only",
        "multiscale": "all",
        "multi": "all",
    }
    v = aliases.get(v, v)
    if v not in ("all", "last_only"):
        raise ValueError(
            f"未知 detect.head_scales={value!r}；可选: all | last_only"
        )
    return v


@dataclass
class DetectTrainConfig:
    img_size: int = 640
    # all：每个 stage 输出各接一层检测头（默认，显存大）
    # last_only：仅在最后一层特征上检测（类似 YOLO 只在 P5 上接 head，显存小很多）
    head_scales: str = "all"
    box_loss_weight: float = 5.0
    cls_loss_weight: float = 1.0
    obj_loss_weight: float = 1.0
    eval_interval_epochs: int = 5
    coco_eval: bool = True
    conf_thresh: float = 0.25
    nms_iou_thresh: float = 0.45
    max_det: int = 300


@dataclass
class UltralyticsConfig:
    model_id: str = "yolo11n.pt"  # yolov8n.pt | yolo11n.pt 等，取决于 ultralytics 版本
    pretrained: bool = True
    imgsz: int | None = None
    batch: int | None = None
    epochs: int | None = None
    device: str | None = None
    project: str | None = None
    name: str | None = None
    workers: int | None = None
    seed: int | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class OptimConfig:
    lr: float = 5e-3
    weight_decay: float = 0.05
    warmup_epochs: int = 20
    grad_clip: float = 1.0
    # 多卡时可选：按全局 batch 相对参考值自动缩放 lr（见 docs/classify_baseline_guide.md §六）
    auto_scale_lr: bool = False
    lr_reference_global_batch: int | None = None
    lr_scale_rule: str = "linear"  # none | linear | sqrt


@dataclass
class SwanLabConfig:
    enabled: bool = False
    mode: str = "cloud"
    # 直接写在 yaml 里的 API Key（优先于 api_key_env）；勿提交到公开仓库
    api_key: str | None = None
    api_key_env: str = "SWANLAB_API_KEY"
    project: str = "moe-proj"
    experiment_name: str | None = None
    tags: list[str] = field(default_factory=list)
    group: str = "self"
    job_type: str = "research"
    description: str = ""
    # 实验曲线颜色；null 且 experiment_name 非空时按名称稳定哈希取色（避免 offline 随机撞色）
    color: str | None = None
    log_expert_metrics: bool = True
    log_expert_per_block: bool = True
    log_moe_gate_metrics: bool = True
    log_eval_per_step: bool = True
    log_eval_per_step_moe: bool = True


@dataclass
class TrainJobConfig:
    task: str = "classify"  # classify | detect
    seed: int = 42
    epochs: int = 300
    aux_weight: float = 0.1
    sparsity_target: float = 0.3
    # V5+：uniform=50/50 门控均衡；target_ratio=Heavy 目标占比 ρ
    moe_balance_mode: str = "uniform"
    moe_heavy_target_ratio: float = 0.3
    # V5/V6：前 N epoch 软路由预热，之后硬/Gumbel（V8 忽略）
    moe_soft_epochs: int = 0
    label_smoothing: float = 0.1
    log_interval_epochs: int = 10
    checkpoint_path: str = "checkpoints/best_model_cifar_v3.pth"
    # 断点续训：null 不续训；true/"auto" 使用 checkpoint_path 同目录的 *_last.ckpt；也可写具体路径
    resume_checkpoint: str | bool | None = None
    device: str | None = None
    results_dir: str = "results"

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    detect: DetectTrainConfig = field(default_factory=DetectTrainConfig)
    ultralytics: UltralyticsConfig = field(default_factory=UltralyticsConfig)
    swanlab: SwanLabConfig = field(default_factory=SwanLabConfig)


def _merge_dataclass(dc: Any, updates: dict[str, Any]) -> None:
    for k, v in updates.items():
        if not hasattr(dc, k):
            continue
        current = getattr(dc, k)
        if isinstance(v, dict) and hasattr(current, "__dataclass_fields__"):
            _merge_dataclass(current, v)
        else:
            setattr(dc, k, v)


def _coerce_model_yaml_scalars(cfg: TrainJobConfig) -> None:
    """修正 YAML 将 tv_variant 解析为 float/int 等情况。"""
    v = cfg.model.tv_variant
    if not isinstance(v, str):
        cfg.model.tv_variant = str(v).strip()
    t = cfg.model.type
    if not isinstance(t, str):
        cfg.model.type = str(t).strip()


def load_train_config(path: str | Path) -> TrainJobConfig:
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = TrainJobConfig()
    _merge_dataclass(cfg, raw)
    _coerce_model_yaml_scalars(cfg)
    _sync_model_backbone_from_legacy(cfg)
    return cfg


def _sync_model_backbone_from_legacy(cfg: TrainJobConfig) -> None:
    """将 model.* 顶层字段同步到 model.backbone，便于检测与分类共用一份 yaml。"""
    b = cfg.model.backbone
    b.in_channels = cfg.model.in_channels
    b.drop_path_rate = cfg.model.drop_path_rate
    b.tv_variant = cfg.model.tv_variant
    b.tv_weights = cfg.model.tv_weights
    if cfg.model.dims:
        b.dims = list(cfg.model.dims)
    if cfg.model.depths:
        b.depths = list(cfg.model.depths)
    if getattr(cfg.model, "stem_mode", None):
        b.stem_mode = cfg.model.stem_mode
    if getattr(cfg.model, "moe_block_version", None):
        b.moe_block_version = cfg.model.moe_block_version
    if getattr(cfg.model, "stage_moe_block_versions", None):
        b.stage_moe_block_versions = list(cfg.model.stage_moe_block_versions)
    if getattr(cfg.model, "condconv_num_experts", None) is not None:
        b.condconv_num_experts = int(cfg.model.condconv_num_experts)
    if getattr(cfg.model, "condconv_both_pw", None) is not None:
        b.condconv_both_pw = bool(cfg.model.condconv_both_pw)
    mt = cfg.model.type.strip().lower()
    if mt and b.type in ("convnext_moe", ""):
        if mt not in ("convnext_moe", "moe", "custom_convnext_moe"):
            b.type = cfg.model.type
