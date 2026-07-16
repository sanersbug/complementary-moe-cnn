# ImageNet-1K 正式 eval 指南

训练完成后，用 **conda base**（含 **thop**）跑 Val Top-1 + FLOPs + 路由统计，结果写入 `results/classify/imagenet1k/*.json`。

数据与训练前置见 [`imagenet1k_webdataset.md`](imagenet1k_webdataset.md)。

---

## 实验清单

| 批次 | 清单文件 | 条数 | 论文角色 |
|------|----------|------|----------|
| **NC-P0 核心** | `configs/classify/roadmap/experiments_essential_imagenet1k.txt` | 5 | Dense / V2 / V9a full / V9b / V9a+P1（s42） |
| **Multi-seed** | `configs/classify/roadmap/experiments_multiseed_imagenet1k.txt` | 4 | V9a full + V9a+P1 的 s43、s44 |
| **Dense multiseed（可选）** | `experiments_multiseed_imagenet1k_dense_optional.txt` | 2 | paired 基线 s43/s44 |

**NC-P0 五条 yaml**

```
p0_dense_convnext.yaml
p0_v2_full_shared.yaml
p5_v9a_main_delta_spatial.yaml
p5_v9b_main_delta_narrow.yaml
p5_v9a_shallow_dense.yaml
```

**Multi-seed yaml**（在对应 s42 训完后）

```
p5_v9a_main_delta_spatial_s43.yaml / _s44.yaml
p5_v9a_shallow_dense_s43.yaml / _s44.yaml
```

---

## 命令（推荐）

```powershell
# 五条核心 eval + 汇总表（训练全部完成后）
powershell -File scripts/run_in1k_core_eval.ps1

# 仅 multi-seed（4 条 s43/s44）
powershell -File scripts/run_in1k_multiseed_eval.ps1

# 一次跑完核心 + multi-seed + summarize
powershell -File scripts/run_in1k_eval.ps1 -Target all

# 预览（不执行）
powershell -File scripts/run_in1k_eval.ps1 -Target core -DryRun
```

等价统一入口参数：

| `-Target` | 含义 |
|-----------|------|
| `core` | NC-P0 五条 |
| `multiseed` | V9 s43/s44 四条 |
| `all` | 上述全部 |

可选：` -CondaEnv base`（默认）、`-NoSummarize`（只 eval 不成表）。

---

## 单条手动 eval

```powershell
conda run -n base python scripts/eval_classify_checkpoint.py `
  --config configs/classify/roadmap/imagenet1k/p0_dense_convnext.yaml `
  --checkpoint checkpoints/classify/roadmap/imagenet1k/p0_dense_convnext.pt `
  --experiment-id p0_dense_convnext_s42 `
  --max-train-batches 0
```

Multi-seed 的 `experiment-id` 与 yaml 文件名一致（如 `p5_v9a_main_delta_spatial_s43`），**不要**再加 `_s42` 后缀。

---

## 输出与汇总

| 输出 | 路径 |
|------|------|
| 单条 eval JSON | `results/classify/imagenet1k/<experiment_id>.json` |
| Roadmap 汇总表 | `results/classify/paper_tables_roadmap_imagenet1k.md` |
| 核心五条分析模板 | `results/classify/imagenet1k_core_eval.md`（训 eval 后填写） |
| Multi-seed 分析模板 | `results/classify/imagenet1k_multiseed_v9_eval.md` |

手动汇总：

```powershell
conda run -n base python scripts/summarize_classify_experiments.py `
  --dataset imagenet1k `
  --out results/classify/paper_tables_roadmap_imagenet1k.md
```

---

## 耗时说明

IN-1K val 约 **5 万张 × 224×224**；单条正式 eval 通常 **数十分钟～数小时**（视 GPU 与 `num_workers`）。  
五条核心建议 **串行 overnight** 或训完一条 eval 一条。

`--max-train-batches 0` 跳过训练集路由统计，仅跑 val（与 IN-100 multi-seed 协议一致）。

---

## 训完必做（对照 IN-100）

1. 跑 `run_in1k_core_eval.ps1`（或 `-Target all`）✅ 2026-07-06
2. 更新 `paper/NARRATIVE_REPORT.md` §4.5e（IN-1K Verified Facts）✅
3. 填写 `results/classify/imagenet1k_core_eval.md` ✅
4. Multi-seed 训完后：`run_in1k_multiseed_eval.ps1` → 填写 `imagenet1k_multiseed_v9_eval.md`（部分进行中）
5. 统一改稿时替换 `main.tex` 中 `tab:in1k` ✅

---

## 与 IN-100 脚本对应

| IN-100 | IN-1K |
|--------|-------|
| `scripts/run_in100_multiseed_eval.ps1` | `scripts/run_in1k_multiseed_eval.ps1` |
| — | `scripts/run_in1k_core_eval.ps1`（五条核心） |
| — | `scripts/run_in1k_eval.ps1`（统一入口） |
