# Public release manifest

Code release for **complementary Main+Δ block-level MoE** in lightweight ConvNeXt-style CNNs (Neurocomputing submission). **No LaTeX manuscript** is included.

## Included

| Area | Contents |
|------|----------|
| Core | `moe_proj/`, `train.py`, `tests/`, `requirements.txt`, `environment.yml` |
| Configs | `configs/classify/{roadmap,ablations,baselines,reviewer}/` |
| Scripts | 12 reproduction scripts (eval, latency, IN-1K/IN-100 multiseed, WDS prep, routing/α figures, FLOPs/params) |
| Experiments | `experiments/complementarity_alpha_sweep/` |
| Docs | `docs/in1k_eval.md`, `docs/imagenet1k_webdataset.md`, `docs/REPRODUCTION.md` |

## Explicitly excluded

- `results/` — metric JSON / latency dumps not redistributed in this public tree (paper tables remain the reference; local runs may recreate `results/`)
- `paper/` — manuscript not submitted; kept private
- `checkpoints/`, `data/`, `swanlog/` — size / license
- Detection configs (`configs/detect/`)
- Internal tooling: audit scripts, ARIS setup, roadmap batch launchers, V10 runners, config generators, timm SOTA query utilities
- `third_party/ARIS`, `review-stage/`, `chat/`

Regenerate this tree from the private monorepo:

```powershell
powershell -File scripts/publish_complementary_moe_cnn.ps1
```

(script lives in the private development repository)
