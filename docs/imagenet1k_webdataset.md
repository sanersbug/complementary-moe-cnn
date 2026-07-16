# ImageNet-1K WebDataset 加载（可选）

ImageFolder 在百万级 JPEG 上常因 **海量小文件随机读** 成为瓶颈（多卡也慢）。  
本仓库在保留 **`imagenet1k_loader: imagefolder`（默认）** 的前提下，增加 **tar 分片 WebDataset** 路径。

---

## 1. 安装依赖

```powershell
pip install webdataset>=0.2.86
# 或
pip install -r requirements.txt
```

---

## 2. 转换数据（一次性）

源数据为标准 ImageFolder：

```text
data/imagenet1k/
  train/<class_name>/*.JPEG
  val/<class_name>/*.JPEG
```

转换命令（输出默认到 `data/imagenet1k/wds/`）：

```powershell
cd D:\Project\02-own\MoeProj_v2
python scripts/convert_imagenet1k_to_webdataset.py --src ./data/imagenet1k
```

常用参数：

| 参数 | 说明 |
|------|------|
| `--src` | ImageFolder 根目录（含 train/、val/） |
| `--dst` | 输出目录，默认 `<src>/wds` |
| `--shard-size` | 每个 `.tar` 内图片数，默认 10000 |
| `--skip-val` / `--skip-train` | 只转一侧 |

输出结构：

```text
data/imagenet1k/wds/
  train/imagenet-train-000000.tar ...
  val/imagenet-val-000000.tar ...
  meta.json
  class_map.json
```

分片为 **未再 gzip 的 tar**（内为原始 JPEG 字节）；JPEG 本身已压缩，这是 WebDataset 常规做法。

---

## 3. 训练配置

在 yaml 的 `data` 段设置：

```yaml
data:
  name: imagenet1k
  imagenet1k_root: ./data/imagenet1k
  imagenet1k_loader: webdataset
  imagenet1k_wds_root: null   # 默认 <imagenet1k_root>/wds
  num_workers: 8              # 强烈建议 >= 4
  train_batch_size: 64
  wds_shuffle_buffer: 5000
  wds_shard_shuffle: 10000
```

示例配置：[`configs/classify/baselines/imagenet1k/convnext_moe_wds.yaml`](../configs/classify/baselines/imagenet1k/convnext_moe_wds.yaml)

```powershell
python train.py --config configs/classify/baselines/imagenet1k/convnext_moe_wds.yaml
```

切回旧方式：将 `imagenet1k_loader` 改为 `imagefolder` 或删除该字段即可。

---

## 4. 性能建议

| 项 | 建议 |
|----|------|
| `num_workers` | 每卡 4–8，NVMe 上可更高 |
| `pin_memory` | `true`（默认） |
| 数据盘 | 分片放在 **本地 SSD**，避免网络盘 |
| DDP | 自动按节点划分 tar 分片；训练用 `resampled` + `with_epoch` |

---

## 5. 与 ImageFolder 的差异

| | ImageFolder | WebDataset |
|--|-------------|------------|
| 磁盘布局 | 1000 类 × 百万文件 | 数百个 `.tar` |
| 随机读 | 极多 seek | 顺序读 tar |
| 类别映射 | 文件夹名 | `class_map.json` + 样本内 `cls` |
| 依赖 | 仅 torchvision | + `webdataset` |

---

## 6. 故障排查

- **`未安装 webdataset`** → `pip install webdataset`
- **找不到 tar** → 确认 `--dst` 下 `train/imagenet-train-*.tar` 存在
- **仍然慢** → 检查 `num_workers: 0`、是否 HDD、是否未走 `webdataset` loader
- **`train_loader.sampler` / DistributedSampler 报错** → WebDataset 路径**不使用** PyTorch `DistributedSampler`；由 `imagenet_wds.py` 按 rank 切分 tar。请拉取最新 `run.py`（识别 `loader_kind=webdataset`）。
