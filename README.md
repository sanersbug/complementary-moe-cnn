# Complementary MoE for Lightweight CNNs

Official **code** release for block-level mixture-of-experts (MoE) with **complementary Main+Δ routing** in a ~2M-parameter ConvNeXt-style CNN.

- **Paradigm**: substitute routing (Light/Heavy *replaces* dense FFN) vs. complementary routing (dense Main stays on; gated Δ *refines*).
- **Benchmarks**: CIFAR-100, ImageNet-100 (4-seed multiseed), ImageNet-1K (matched 4-GPU protocol).
- **Paper**: manuscript not included in this repository (pre-submission).

## Quick start

```bash
conda env create -f environment.yml
conda activate moeproj
python train.py --config configs/classify/roadmap/cifar100/p0_dense_convnext.yaml
```

Datasets are **not** redistributed. Expected layout:

```
data/
├── cifar-100-python/
├── imagenet100/{train,val}/
└── imagenet1k/   # or WebDataset shards — see docs/
```

## Reproduce paper results

| Task | Entry |
|------|--------|
| Full command map | [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) |
| IN-1K eval protocol | [`docs/in1k_eval.md`](docs/in1k_eval.md) |
| IN-1K WebDataset | [`docs/imagenet1k_webdataset.md`](docs/imagenet1k_webdataset.md) |
| Shipped metric JSON | [`results/classify/`](results/classify/) |
| What is / isn't published | [`MANIFEST.md`](MANIFEST.md) |

**Checkpoints** are not included (size). Validation Top-1, FLOPs, routing, and latency **summaries** are provided as JSON under `results/classify/`.

## Repository layout

| Path | Role |
|------|------|
| `moe_proj/` | Models, MoE blocks, training & eval |
| `configs/classify/` | Experiment YAML (roadmap, ablations, baselines, reviewer) |
| `scripts/` | Eval, latency, multiseed wrappers, figure helpers |
| `experiments/complementarity_alpha_sweep/` | Post-hoc α-scaling analysis |

## Citation

If you use this code, please cite the accompanying Neurocomputing paper (BibTeX to be added upon acceptance).

## License

MIT — see [`LICENSE`](LICENSE).
