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
| What is / isn't published | [`MANIFEST.md`](MANIFEST.md) |

**Checkpoints** and **metric JSON dumps** are not included. Reported Top-1 / FLOPs / latency numbers appear in the paper tables; retrain or re-evaluate locally with the configs and scripts above (outputs typically land under a local `results/` directory, which is gitignored).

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
