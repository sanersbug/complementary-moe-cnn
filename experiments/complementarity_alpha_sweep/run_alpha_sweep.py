#!/usr/bin/env python
"""Post-hoc V9 α sweep: Output = Main + α·Δ (eval-only, no training changes)."""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from experiments.complementarity_alpha_sweep.v9_delta_alpha import (
    clear_v9_alpha_patches,
    describe_alpha_setting,
    has_v9_blocks,
    patch_v9_alpha,
)
from moe_proj.config import load_train_config
from moe_proj.data.build import build_train_eval_loaders, normalize_dataset_name
from moe_proj.eval.metrics import accuracy_top1, reset_expert_counts
from moe_proj.losses.moe import unpack_moe_forward
from moe_proj.models.factory import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="V9 Main+αΔ complementarity sweep (eval only)")
    p.add_argument("--config", required=True, help="V9 model yaml")
    p.add_argument("--checkpoint", required=True, help="V9 checkpoint .pt")
    p.add_argument(
        "--alphas",
        default="0,0.25,0.5,0.75,1,learned",
        help="Comma-separated α values; 'learned' = trained hard gate",
    )
    p.add_argument(
        "--mode",
        choices=("fixed", "gated"),
        default="fixed",
        help="fixed: Main+α·Δ; gated: Main+α·(g·Δ)",
    )
    p.add_argument("--dense-config", default=None, help="Optional dense baseline yaml")
    p.add_argument("--dense-checkpoint", default=None, help="Optional dense baseline .pt")
    p.add_argument("--device", default=None)
    p.add_argument(
        "--out-dir",
        default="results/analysis/v9_alpha_sweep",
        help="Output directory for JSON + markdown",
    )
    p.add_argument("--run-name", default=None, help="Subfolder name under out-dir")
    p.add_argument("--batch-size", type=int, default=None, help="Override eval batch size")
    return p.parse_args()


def _parse_alphas(raw: str) -> list[float | str]:
    out: list[float | str] = []
    for part in raw.split(","):
        token = part.strip()
        if not token:
            continue
        if token.lower() == "learned":
            out.append("learned")
        else:
            out.append(float(token))
    return out


def _load_v9_bundle(
    cfg_path: str,
    ckpt_path: str,
    device: torch.device,
    batch_size: int | None,
) -> tuple[nn.Module, DataLoader, object]:
    cfg = load_train_config(cfg_path)
    if batch_size is not None:
        cfg.data.eval_batch_size = batch_size
    _, eval_loader, num_classes = build_train_eval_loaders(cfg)
    model = build_model(cfg, num_classes).to(device)
    ckpt = Path(ckpt_path)
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt}")
    try:
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    return model, eval_loader, cfg


@torch.no_grad()
def _eval_top1(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    model.eval()
    reset_expert_counts(model)
    correct = 0
    total = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs, _, _ = unpack_moe_forward(model(inputs))
        c, n = accuracy_top1(outputs, targets)
        correct += c
        total += n
    return 100.0 * correct / max(total, 1)


def _eval_dense_top1(
    dense_cfg: str,
    dense_ckpt: str,
    device: torch.device,
    batch_size: int | None,
) -> float | None:
    cfg = load_train_config(dense_cfg)
    if batch_size is not None:
        cfg.data.eval_batch_size = batch_size
    _, eval_loader, num_classes = build_train_eval_loaders(cfg)
    model = build_model(cfg, num_classes).to(device)
    ckpt = Path(dense_ckpt)
    if not ckpt.is_file():
        print(f"[warn] Dense checkpoint missing: {ckpt}", file=sys.stderr)
        return None
    try:
        state = torch.load(ckpt, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(ckpt, map_location=device)
    model.load_state_dict(state, strict=True)
    return round(_eval_top1(model, eval_loader, device), 4)


def main() -> None:
    args = parse_args()
    alphas = _parse_alphas(args.alphas)
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    v9_model, eval_loader, cfg = _load_v9_bundle(
        args.config, args.checkpoint, device, args.batch_size
    )
    ds_key = normalize_dataset_name(cfg.data.name)

    if not has_v9_blocks(v9_model):
        raise RuntimeError("No HeteroMoEBlockV9 blocks found — is this a V9 config?")

    dense_top1 = None
    if args.dense_config and args.dense_checkpoint:
        dense_top1 = _eval_dense_top1(
            args.dense_config,
            args.dense_checkpoint,
            device,
            args.batch_size,
        )

    rows: list[dict] = []
    for alpha in alphas:
        clear_v9_alpha_patches(v9_model)
        patch_alpha = None if alpha == "learned" else float(alpha)
        patch_v9_alpha(v9_model, alpha=patch_alpha, mode=args.mode)
        top1 = round(_eval_top1(v9_model, eval_loader, device), 4)
        label = describe_alpha_setting(
            None if alpha == "learned" else alpha,
            args.mode,
        )
        row = {
            "alpha": alpha,
            "formula": label,
            "top1_acc_val": top1,
        }
        if dense_top1 is not None and alpha in (0, 0.0, "0"):
            row["vs_dense_pt"] = round(top1 - dense_top1, 4)
        rows.append(row)
        print(f"α={alpha!s:>7}  Top-1={top1:.4f}%  ({label})")

    clear_v9_alpha_patches(v9_model)

    run_name = args.run_name or Path(args.config).stem
    out_dir = Path(args.out_dir) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "run_name": run_name,
        "dataset": ds_key,
        "config": str(Path(args.config).as_posix()),
        "checkpoint": str(Path(args.checkpoint).as_posix()),
        "alpha_mode": args.mode,
        "alphas_requested": alphas,
        "dense_control": {
            "config": args.dense_config,
            "checkpoint": args.dense_checkpoint,
            "top1_acc_val": dense_top1,
        }
        if args.dense_config
        else None,
        "results": rows,
        "saved_at": datetime.now(timezone.utc).isoformat(),
    }

    json_path = out_dir / "alpha_sweep.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_lines = [
        f"# V9 Main+αΔ sweep — {run_name}",
        "",
        f"- Dataset: **{ds_key}**",
        f"- Mode: `{args.mode}` (`fixed` = Main+α·Δ; `gated` = Main+α·(g·Δ))",
        f"- Checkpoint: `{args.checkpoint}`",
        "",
        "| α | Formula | Val Top-1 (%) | vs Dense (pt) |",
        "|---|---------|---------------|---------------|",
    ]
    for row in rows:
        vs = ""
        if dense_top1 is not None:
            vs = f"{row['top1_acc_val'] - dense_top1:+.4f}"
        md_lines.append(
            f"| {row['alpha']} | {row['formula']} | **{row['top1_acc_val']:.4f}** | {vs or '—'} |"
        )
    if dense_top1 is not None:
        md_lines.extend(
            [
                "",
                f"**Independent Dense control**: {dense_top1:.4f}%",
                "",
                "**Interpretation**: α=0 should match Dense (complement, not substitute); "
                "optimum in (0,1) supports conditional Δ; α=1 full Δ tests overshoot.",
            ]
        )

    md_path = out_dir / "alpha_sweep.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\nSaved JSON -> {json_path}")
    print(f"Saved MD   -> {md_path}")


if __name__ == "__main__":
    main()
