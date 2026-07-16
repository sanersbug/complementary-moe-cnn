#!/usr/bin/env python3
"""估计期望活跃 FLOPs（V9/V2）并可选写回 eval JSON。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from moe_proj.config import load_train_config
from moe_proj.data.build import build_train_eval_loaders, normalize_dataset_name
from moe_proj.eval.expected_flops import estimate_expected_flops
from moe_proj.experiments.results import load_classify_results as _load_all_json
from moe_proj.models.backbones.stem import default_input_size_for_dataset
from moe_proj.models.factory import build_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compute expected active FLOPs")
    p.add_argument("--dataset", default=None, help="如 imagenet100")
    p.add_argument("--results-dir", default="results/classify")
    p.add_argument("--config", default=None, help="单条：yaml 路径")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--json", default=None, help="单条：已有 eval JSON")
    p.add_argument("--write-back", action="store_true", help="将结果写回 JSON")
    p.add_argument("--out", default=None, help="批量 Markdown 输出")
    p.add_argument("--device", default=None)
    return p.parse_args()


def _load_row_from_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_one(
    cfg_path: str,
    ckpt_path: str,
    *,
    expert_util_val: dict | None,
    moe_ver: str | None,
    device: torch.device,
    write_back_path: Path | None,
    dense_flops_m: float | None = None,
) -> dict:
    cfg = load_train_config(cfg_path)
    ds_key = normalize_dataset_name(cfg.data.name)
    _, _, num_classes = build_train_eval_loaders(cfg)
    model = build_model(cfg, num_classes=num_classes)
    ckpt = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(ckpt, strict=True)
    in_sz = default_input_size_for_dataset(ds_key)
    est = estimate_expected_flops(
        model,
        moe_block_version=moe_ver or cfg.model.moe_block_version,
        input_size=in_sz,
        device=device,
        expert_util_val=expert_util_val,
        dense_flops_m=dense_flops_m,
    )
    est["config"] = cfg_path.replace("\\", "/")
    est["checkpoint"] = ckpt_path.replace("\\", "/")
    if write_back_path and write_back_path.exists():
        row = _load_row_from_json(write_back_path)
        row.update(est)
        write_back_path.write_text(
            json.dumps(row, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return est


def main() -> None:
    args = parse_args()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )

    if args.config and args.checkpoint:
        util = None
        json_path = Path(args.json) if args.json else None
        if json_path and json_path.exists():
            util = _load_row_from_json(json_path).get("expert_utilization", {}).get(
                "val"
            )
        est = _run_one(
            args.config,
            args.checkpoint,
            expert_util_val=util,
            moe_ver=None,
            device=device,
            write_back_path=json_path if args.write_back else None,
        )
        print(json.dumps(est, ensure_ascii=False, indent=2))
        return

    if args.json:
        row = _load_row_from_json(Path(args.json))
        est = _run_one(
            row["config"],
            row["checkpoint"],
            expert_util_val=row.get("expert_utilization", {}).get("val"),
            moe_ver=row.get("moe_block_version"),
            device=device,
            write_back_path=Path(args.json) if args.write_back else None,
        )
        est["experiment_id"] = row.get("experiment_id")
        print(json.dumps(est, ensure_ascii=False, indent=2))
        return

    ds_filter = args.dataset
    rows = _load_all_json(Path(args.results_dir))
    rows = [
        r
        for r in rows
        if r.get("flops_m") is not None
        and r.get("config")
        and "train_summary" not in str(r.get("_file", ""))
        and (not ds_filter or r.get("dataset") == ds_filter)
    ]

    dense_flops_m = None
    for r in rows:
        if r.get("experiment_id") == "p0_dense_convnext_s42" or (
            r.get("moe_block_version") == "dense"
        ):
            dense_flops_m = float(r.get("flops_m"))
            break

    lines = [
        "# Expected active FLOPs",
        "",
        f"Device: {device}",
        "",
        "| experiment_id | thop (M) | expected (M) | saved (M) | Δ active % | method |",
        "|---------------|----------|--------------|-----------|------------|--------|",
    ]

    for row in sorted(rows, key=lambda r: str(r.get("experiment_id", ""))):
        exp_id = row.get("experiment_id", "")
        json_path = Path(args.results_dir) / row.get("dataset", ds_filter or "") / f"{exp_id}.json"
        if not json_path.exists():
            # try flat path
            alt = Path(args.results_dir) / f"{exp_id}.json"
            json_path = alt if alt.exists() else json_path
        try:
            est = _run_one(
                row["config"],
                row["checkpoint"],
                expert_util_val=row.get("expert_utilization", {}).get("val"),
                moe_ver=row.get("moe_block_version"),
                device=device,
                write_back_path=json_path if args.write_back and json_path.exists() else None,
                dense_flops_m=dense_flops_m,
            )
        except Exception as exc:
            print(f"Skip {exp_id}: {exc}")
            continue
        thop = est.get("flops_m_thop", row.get("flops_m"))
        exp_m = est.get("expected_flops_m", "-")
        saved = est.get("expected_flops_saved_m", "-")
        dp = est.get("delta_active_pct_pooled", "-")
        method = est.get("expected_flops_method", "")
        lines.append(
            f"| {exp_id} | {thop} | {exp_m} | {saved} | {dp} | {method} |"
        )
        print(f"OK {exp_id}: thop={thop} expected={exp_m}")

    out_path = Path(args.out or "results/classify/expected_flops_summary.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
