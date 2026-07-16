分类 Baseline 配置目录（按数据集分子文件夹）

详细说明: docs/classify_baseline_guide.md
论文表 1 公平对比（Dense / Ours vs torchvision ConvNeXt）: docs/classify_table1_fair_comparison.md
CIFAR 结果解读与 IN-100/IN-1K 排期: docs/classify_cifar_results_and_scaling_plan.md
论文定位与文献对照: docs/paper.md | Related Work 草稿: docs/Related_Work.md
论文表 1/2/3 流程: docs/classify_experiment_workflow.md

  baselines/cifar100/*.yaml      CIFAR-100
  baselines/tiny_imagenet/*.yaml Tiny-ImageNet
  baselines/imagenet100/*.yaml   ImageNet-100 子集
    convnext_moe_balanced.yaml   MoE 防坍塌协议（标准 stem 仍塌时，见 guide §9.7）
  baselines/imagenet1k/*.yaml    ImageNet-1K 全量（核心对比）

示例:
  python train.py --config configs/classify/baselines/cifar100/resnet18.yaml
  python train.py --config configs/classify/baselines/imagenet1k/resnet18.yaml

重新生成上述四个目录下全部配置:
  python scripts/gen_classify_dataset_baselines.py

手写/调试模板（非 baseline 矩阵）:
  configs/default.yaml
