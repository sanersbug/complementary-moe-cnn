#!/usr/bin/env python3
"""Print parameter count for a classify yaml (quick sanity check before training)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from moe_proj.config import load_train_config
from moe_proj.data.build import build_train_eval_loaders
from moe_proj.models.factory import build_model


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True, help="Path to classify yaml")
    args = p.parse_args()
    cfg = load_train_config(args.config)
    _, _, num_classes = build_train_eval_loaders(cfg)
    model = build_model(cfg, num_classes=num_classes)
    total = sum(x.numel() for x in model.parameters())
    trainable = sum(x.numel() for x in model.parameters() if x.requires_grad)
    print(f"config: {args.config}")
    print(f"model.type: {cfg.model.type}")
    print(f"moe_block_version: {cfg.model.moe_block_version}")
    if cfg.model.moe_block_version in ("dense_condconv", "condconv_pw"):
        print(f"condconv_num_experts: {cfg.model.condconv_num_experts}")
        print(f"condconv_both_pw: {cfg.model.condconv_both_pw}")
    print(f"params_total: {total / 1e6:.3f} M")
    print(f"params_trainable: {trainable / 1e6:.3f} M")


if __name__ == "__main__":
    main()
