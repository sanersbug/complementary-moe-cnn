# ImageNet-100 推理延迟汇总（2026-07-10）

**脚本**：`scripts/benchmark_classify_latency.py`  
**设备**：NVIDIA GeForce RTX 4090 Laptop GPU，CUDA，`input_size=224`  
**协议**：warmup=30，iters=100，随机张量前向；latency 为 **ms/image**（batch 总时延 / batch size）

| Model | FLOPs (M) | bs=1 (ms/img) | bs=32 (ms/img) | JSON |
|-------|-----------|---------------|----------------|------|
| Dense control | 684 | **1.81** | **0.34** | `p0_dense_convnext.json` |
| Substitute V2 full | 2843 | **5.88** | **0.49** | `p0_v2_full_shared.json` |
| V9a+P1 | 711 | **3.48** | **0.38** | `p5_v9a_shallow_dense.json` |
| V9b full | 995 | **5.58** | **0.54** | `p5_v9b_main_delta_narrow.json` |

## 解读（入稿用）

1. **bs=1**：V9a+P1 为 Dense 的 **~1.9×** 墙钟（3.48 vs 1.81 ms），低于 V2（5.88 ms）与 V9b（5.58 ms）；soft FLOPs 比值（711/684≈1.04×）**低估** MoE 单图延迟开销。
2. **bs=32**：差距收窄：V9a+P1 **0.38** vs Dense **0.34** ms（~1.12×）；V2 0.49 ms；批处理摊销路由与 kernel launch。
3. **叙事**：FLOPs 与 latency **趋势一致**（Dense < V9a+P1 < V9b < V2），但 MoE 的 **绝对延迟惩罚在 bs=1 更明显**；效率 claim 应同时引用 FLOPs 与 Table `tab:latency`。
