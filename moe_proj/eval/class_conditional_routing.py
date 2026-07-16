from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from moe_proj.eval.metrics import accuracy_top1
from moe_proj.losses.moe import unpack_moe_forward
from moe_proj.models.moe_block import is_main_delta_moe_block


@dataclass
class ClassRoutingStats:
    n: int = 0
    correct: int = 0
    delta_active_sum: float = 0.0
    delta_soft_sum: float = 0.0
    per_block_delta: dict[int, float] = field(default_factory=dict)
    per_block_n: dict[int, int] = field(default_factory=dict)

    def observe(
        self,
        *,
        correct: bool,
        delta_hard: float,
        delta_soft: float,
        block_delta_hard: dict[int, bool],
    ) -> None:
        self.n += 1
        self.correct += int(correct)
        self.delta_active_sum += delta_hard
        self.delta_soft_sum += delta_soft
        for bi, active in block_delta_hard.items():
            self.per_block_delta[bi] = self.per_block_delta.get(bi, 0.0) + float(active)
            self.per_block_n[bi] = self.per_block_n.get(bi, 0) + 1

    def to_dict(self) -> dict[str, Any]:
        acc = 100.0 * self.correct / max(self.n, 1)
        out: dict[str, Any] = {
            "n": self.n,
            "acc_pct": round(acc, 4),
            "delta_active_pct": round(100.0 * self.delta_active_sum / max(self.n, 1), 4),
            "delta_soft_mean_pct": round(100.0 * self.delta_soft_sum / max(self.n, 1), 4),
        }
        blocks: dict[str, dict[str, float]] = {}
        for bi in sorted(self.per_block_delta):
            bn = max(self.per_block_n.get(bi, 0), 1)
            blocks[f"block_{bi}"] = {
                "delta_active_pct": round(
                    100.0 * self.per_block_delta[bi] / bn, 4
                ),
            }
        if blocks:
            out["per_block"] = blocks
        return out


def _moe_block_indices(model: nn.Module) -> list[int]:
    indices: list[int] = []
    gi = 0
    stages = getattr(getattr(model, "backbone", model), "stages", None)
    if stages is None:
        return indices
    for stage in stages:
        for block in stage:
            if is_main_delta_moe_block(block):
                indices.append(gi)
            if not isinstance(block, nn.Sequential):
                gi += 1
    return indices


def _spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    n = len(x)

    def ranks(vals: list[float]) -> list[float]:
        order = sorted(range(n), key=lambda i: vals[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r

    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    den_x = math.sqrt(sum((rx[i] - mx) ** 2 for i in range(n)))
    den_y = math.sqrt(sum((ry[i] - my) ** 2 for i in range(n)))
    if den_x == 0.0 or den_y == 0.0:
        return None
    return num / (den_x * den_y)


@torch.no_grad()
def collect_class_conditional_routing(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int,
    max_batches: int | None = None,
) -> dict[str, Any]:
    model.eval()
    moe_indices = _moe_block_indices(model)
    per_class = {c: ClassRoutingStats() for c in range(num_classes)}

    for bi, (inputs, targets) in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs, gate_list, _ = unpack_moe_forward(model(inputs))
        _, pred = outputs.max(1)

        for si in range(targets.size(0)):
            cls = int(targets[si].item())
            correct = bool(pred[si].eq(targets[si]).item())
            block_hard: dict[int, bool] = {}
            soft_vals: list[float] = []
            for gi, gates in enumerate(gate_list):
                if gates.size(-1) >= 3:
                    hard = int(gates[si].argmax().item()) > 0
                    soft = float(gates[si, 1:].sum().item())
                else:
                    hard = int(gates[si].argmax().item()) == 1
                    soft = float(gates[si, 1].item())
                block_hard[gi] = hard
                soft_vals.append(soft)
            pooled_hard = (
                sum(1 for v in block_hard.values() if v) / max(len(block_hard), 1)
                if block_hard
                else 0.0
            )
            pooled_soft = sum(soft_vals) / max(len(soft_vals), 1) if soft_vals else 0.0
            per_class[cls].observe(
                correct=correct,
                delta_hard=pooled_hard,
                delta_soft=pooled_soft,
                block_delta_hard=block_hard,
            )

    classes_out = {str(c): per_class[c].to_dict() for c in range(num_classes)}
    delta_rates = [
        classes_out[str(c)]["delta_active_pct"] for c in range(num_classes)
    ]
    accs = [classes_out[str(c)]["acc_pct"] for c in range(num_classes)]
    err_rates = [100.0 - a for a in accs]
    valid = [c for c in range(num_classes) if classes_out[str(c)]["n"] > 0]

    ranked_by_delta = sorted(
        valid,
        key=lambda c: classes_out[str(c)]["delta_active_pct"],
        reverse=True,
    )
    ranked_by_err = sorted(valid, key=lambda c: err_rates[c], reverse=True)

    return {
        "num_classes": num_classes,
        "moe_block_indices": moe_indices,
        "per_class": classes_out,
        "summary": {
            "mean_delta_active_pct": round(
                sum(delta_rates) / max(len(delta_rates), 1), 4
            ),
            "mean_acc_pct": round(sum(accs) / max(len(accs), 1), 4),
            "spearman_delta_vs_error_rate": (
                round(_spearman(
                    [delta_rates[c] for c in valid],
                    [err_rates[c] for c in valid],
                ), 4)
                if _spearman(
                    [delta_rates[c] for c in valid],
                    [err_rates[c] for c in valid],
                )
                is not None
                else None
            ),
            "top10_delta_active_classes": [
                {
                    "class_id": c,
                    "delta_active_pct": classes_out[str(c)]["delta_active_pct"],
                    "acc_pct": classes_out[str(c)]["acc_pct"],
                    "n": classes_out[str(c)]["n"],
                }
                for c in ranked_by_delta[:10]
            ],
            "top10_error_classes": [
                {
                    "class_id": c,
                    "acc_pct": classes_out[str(c)]["acc_pct"],
                    "delta_active_pct": classes_out[str(c)]["delta_active_pct"],
                    "n": classes_out[str(c)]["n"],
                }
                for c in ranked_by_err[:10]
            ],
        },
    }


def compare_with_reference(
    model_stats: dict[str, Any],
    ref_stats: dict[str, Any],
) -> dict[str, Any]:
    """对比 V9 与 Dense 的 per-class 精度，检验 delta 是否偏向难类。"""
    out: dict[str, Any] = {"per_class": {}, "summary": {}}
    deltas: list[float] = []
    err_gaps: list[float] = []
    for ck, mv in model_stats["per_class"].items():
        rv = ref_stats["per_class"].get(ck)
        if rv is None:
            continue
        gap = float(rv["acc_pct"]) - float(mv["acc_pct"])
        out["per_class"][ck] = {
            "model_acc_pct": mv["acc_pct"],
            "ref_acc_pct": rv["acc_pct"],
            "ref_minus_model_acc": round(gap, 4),
            "delta_active_pct": mv["delta_active_pct"],
        }
        deltas.append(float(mv["delta_active_pct"]))
        err_gaps.append(gap)
    rho = _spearman(deltas, err_gaps)
    out["summary"]["spearman_delta_vs_ref_acc_gap"] = (
        round(rho, 4) if rho is not None else None
    )
    return out


def write_routing_report_md(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Class-Conditional Routing — {payload.get('experiment_id', 'unknown')}",
        "",
        f"- **Dataset**: {payload.get('dataset')}",
        f"- **Config**: `{payload.get('config')}`",
        f"- **Checkpoint**: `{payload.get('checkpoint')}`",
        f"- **Split**: {payload.get('split', 'val')}",
        "",
        "## Summary",
        "",
    ]
    sm = payload.get("routing", {}).get("summary", {})
    lines.append(f"- Mean delta-active (pooled blocks): **{sm.get('mean_delta_active_pct')}%**")
    lines.append(f"- Mean per-class acc: **{sm.get('mean_acc_pct')}%**")
    lines.append(
        f"- Spearman(delta-active, error-rate): **{sm.get('spearman_delta_vs_error_rate')}**"
    )
    cmp_sm = payload.get("dense_comparison", {}).get("summary", {})
    if cmp_sm:
        lines.append(
            f"- Spearman(delta-active, Dense−Model acc gap): "
            f"**{cmp_sm.get('spearman_delta_vs_ref_acc_gap')}**"
        )
    lines.extend(["", "## Top-10 delta-active classes", ""])
    lines.append("| class_id | delta_active% | acc% | n |")
    lines.append("|---:|---:|---:|---:|")
    for row in sm.get("top10_delta_active_classes", []):
        lines.append(
            f"| {row['class_id']} | {row['delta_active_pct']} | "
            f"{row['acc_pct']} | {row['n']} |"
        )
    lines.extend(["", "## Top-10 highest error classes", ""])
    lines.append("| class_id | acc% | delta_active% | n |")
    lines.append("|---:|---:|---:|---:|")
    for row in sm.get("top10_error_classes", []):
        lines.append(
            f"| {row['class_id']} | {row['acc_pct']} | "
            f"{row['delta_active_pct']} | {row['n']} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_routing_analysis(payload: dict[str, Any], out_json: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_routing_report_md(payload, out_json.with_suffix(".md"))
