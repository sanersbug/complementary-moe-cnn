# Roadmap 实验分支（P0–P5）
#
# 文档：docs/model_structure_roadmap.md
# 结构彩图：docs/model_structure_diagrams.md
#
# ── 最快路径（推荐）────────────────────────────────────────
# IN-100 必要 9 条（见 experiments_essential_imagenet100.txt）：
#   .\scripts\run_roadmap_essential.ps1 -Dataset imagenet100 -Phase train
#   .\scripts\run_roadmap_essential.ps1 -Dataset imagenet100 -Phase eval
#
# IN-1K 必要 5 条（见 experiments_essential_imagenet1k.txt，需先转 WebDataset）：
#   python scripts/convert_imagenet1k_to_webdataset.py --src ./data/imagenet1k
#   .\scripts\run_roadmap_essential.ps1 -Dataset imagenet1k -Phase train
#
# CIFAR 补跑 V9 + P0（见 experiments_essential_cifar100.txt）：
#   .\scripts\run_roadmap_essential.ps1 -Dataset cifar100 -Phase both
#
# ── 全量 ────────────────────────────────────────────────────
#   .\scripts\run_roadmap_classify.ps1 -Dataset imagenet100
#   .\scripts\run_roadmap_eval.ps1 -Dataset imagenet100
#
# ── 实验矩阵 ───────────────────────────────────────────────
# P0 对照：dense / v2_full / v3_full
# P1：浅密 + 深 V2
# P2–P4：V5/V6/V8（CIFAR 已跑；IN 可选）
# P5：V9a/b/c ×（全 stage + shallow_dense）
#
# 单条：
#   python train.py --config configs/classify/roadmap/imagenet100/p0_v2_full_shared.yaml
