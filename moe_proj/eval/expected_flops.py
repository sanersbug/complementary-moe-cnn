"""期望活跃 FLOPs 估计（V9 硬路由：主路恒算 + 按观测 Δ 激活率缩放增量分支）。"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.nn as nn

from moe_proj.eval.profile import profile_flops_m
from moe_proj.models.moe_block import HeteroMoEBlockV9, HeteroMoEBlockV2


def _profile_module_flops_m(
    module: nn.Module,
    x: torch.Tensor,
    *,
    device: torch.device,
) -> float | None:
    try:
        from thop import profile  # type: ignore[import-not-found]

        probe = copy.deepcopy(module).to(device).eval()
        x = x.to(device)
        with torch.no_grad():
            macs, _ = profile(probe, inputs=(x,), verbose=False)
        del probe
        return float(macs) / 1e6
    except Exception:
        return None


def _collect_v9_delta_flops_m(
    model: nn.Module,
    *,
    input_size: int,
    device: torch.device,
) -> list[tuple[str, float]]:
    """对每个 V9 块 profile delta 子模块 FLOPs（thop）。"""
    model = model.to(device).eval()
    v9_blocks = [m for m in model.modules() if isinstance(m, HeteroMoEBlockV9)]
    if not v9_blocks:
        return []

    spatial: dict[int, tuple[int, int]] = {}
    hooks: list[torch.utils.hooks.RemovableHandle] = []

    def _make_hook(block: HeteroMoEBlockV9):
        def _fn(_mod: nn.Module, _inp: tuple, out: torch.Tensor) -> None:
            spatial[id(block)] = (int(out.shape[-2]), int(out.shape[-1]))

        return _fn

    for block in v9_blocks:
        hooks.append(block.shared_base.register_forward_hook(_make_hook(block)))

    dummy = torch.zeros(1, 3, input_size, input_size, device=device)
    with torch.no_grad():
        unpack = model(dummy)
        if isinstance(unpack, tuple):
            pass

    for h in hooks:
        h.remove()

    out: list[tuple[str, float]] = []
    for idx, block in enumerate(v9_blocks):
        hw = spatial.get(id(block))
        if hw is None:
            continue
        h, w = hw
        dim = block.dim
        feat = torch.zeros(1, dim, h, w, device=device)
        delta_m = _profile_module_flops_m(block.delta, feat, device=device)
        if delta_m is not None:
            out.append((f"v9_block_{idx}", delta_m))
    return out


def _pooled_delta_active_pct(expert_util_val: dict[str, Any]) -> float | None:
    """V9：heavy_pct = Δ 激活比例（argmax 选 delta）。"""
    if not expert_util_val:
        return None
    heavies: list[float] = []
    for stage_data in expert_util_val.values():
        if isinstance(stage_data, dict) and "heavy_pct" in stage_data:
            heavies.append(float(stage_data["heavy_pct"]) / 100.0)
    if not heavies:
        return None
    return sum(heavies) / len(heavies)


def _stage_delta_active_pct(expert_util_val: dict[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for stage_key, stage_data in expert_util_val.items():
        if isinstance(stage_data, dict) and "heavy_pct" in stage_data:
            out[stage_key] = float(stage_data["heavy_pct"]) / 100.0
    return out


def estimate_expected_flops_v9(
    model: nn.Module,
    *,
    input_size: int,
    device: torch.device,
    expert_util_val: dict[str, Any] | None = None,
    dense_flops_m: float | None = None,
) -> dict[str, Any]:
    """
    期望 FLOPs = thop 全路径 − Σ (1 − p_Δ) × FLOPs_delta_block。
    p_Δ 来自 eval JSON 的 val expert_utilization（按 stage 对齐，不足则用池化均值）。
    """
    full_m = profile_flops_m(model, input_size, device=device)
    delta_blocks = _collect_v9_delta_flops_m(
        model, input_size=input_size, device=device
    )
    if full_m is None:
        return {
            "flops_m_thop": None,
            "expected_flops_m": None,
            "expected_flops_note": "thop unavailable",
        }

    stage_p = _stage_delta_active_pct(expert_util_val or {})
    pooled_p = _pooled_delta_active_pct(expert_util_val or {})
    saved_m = 0.0
    per_block: list[dict[str, Any]] = []

    for name, delta_m in delta_blocks:
        # name: stage_{i}_block_{j}
        stage_key = name.split("_block_", 1)[0] if "_block_" in name else ""
        p = stage_p.get(stage_key, pooled_p)
        if p is None:
            p = 0.0
        skip = (1.0 - p) * delta_m
        saved_m += skip
        per_block.append(
            {
                "block": name,
                "delta_flops_m": round(delta_m, 3),
                "delta_active_pct": round(p * 100.0, 2),
                "skipped_flops_m": round(skip, 3),
            }
        )

    expected_m = max(full_m - saved_m, 0.0)
    method = "thop_minus_inactive_delta"
    if not delta_blocks and pooled_p is not None and saved_m == 0.0:
        if dense_flops_m is not None and full_m > dense_flops_m:
            saved_m = (1.0 - pooled_p) * (full_m - dense_flops_m)
            expected_m = max(full_m - saved_m, dense_flops_m)
            method = "thop_minus_pooled_on_increment_vs_dense"
        else:
            method = "thop_only_no_delta_profile"

    return {
        "flops_m_thop": round(full_m, 2),
        "expected_flops_m": round(expected_m, 2),
        "expected_flops_saved_m": round(saved_m, 2),
        "delta_active_pct_pooled": round(pooled_p * 100.0, 2) if pooled_p else None,
        "delta_blocks": per_block,
        "expected_flops_method": method,
    }


def estimate_expected_flops_v2_substitute(
    model: nn.Module,
    *,
    input_size: int,
    device: torch.device,
    expert_util_val: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """V2 软路由 thop 双路均计；期望按轻/重利用率折单路（近似）。"""
    full_m = profile_flops_m(model, input_size, device=device)
    if full_m is None:
        return {"flops_m_thop": None, "expected_flops_m": None}

    util = expert_util_val or {}
    light_pcts = [
        float(v["light_pct"]) / 100.0
        for v in util.values()
        if isinstance(v, dict) and "light_pct" in v
    ]
    if not light_pcts:
        return {
            "flops_m_thop": round(full_m, 2),
            "expected_flops_m": round(full_m / 2.0, 2),
            "expected_flops_method": "v2_thop_half_approx",
            "expected_flops_note": "无利用率 JSON，假定双路 thop 折半",
        }
    # thop 计两路；单路期望 ≈ full * max(light, heavy) 的粗估（两专家对称时 ~0.5*full）
    pooled_light = sum(light_pcts) / len(light_pcts)
    expected_m = full_m * (0.5 + 0.5 * max(pooled_light, 1.0 - pooled_light))
    return {
        "flops_m_thop": round(full_m, 2),
        "expected_flops_m": round(expected_m, 2),
        "expected_flops_method": "v2_thop_scaled_by_util",
        "light_pct_pooled": round(pooled_light * 100.0, 2),
    }


def estimate_expected_flops(
    model: nn.Module,
    *,
    moe_block_version: str | None,
    input_size: int,
    device: torch.device,
    expert_util_val: dict[str, Any] | None = None,
    dense_flops_m: float | None = None,
) -> dict[str, Any]:
    ver = (moe_block_version or "").strip().lower()
    has_v9 = any(isinstance(m, HeteroMoEBlockV9) for m in model.modules())
    has_v2 = any(isinstance(m, HeteroMoEBlockV2) for m in model.modules())

    if has_v9 or "main_delta" in ver:
        return estimate_expected_flops_v9(
            model,
            input_size=input_size,
            device=device,
            expert_util_val=expert_util_val,
            dense_flops_m=dense_flops_m,
        )
    if has_v2 or ver in ("hetero_shared", "hetero"):
        return estimate_expected_flops_v2_substitute(
            model,
            input_size=input_size,
            device=device,
            expert_util_val=expert_util_val,
        )

    full_m = profile_flops_m(model, input_size, device=device)
    return {
        "flops_m_thop": round(full_m, 2) if full_m else None,
        "expected_flops_m": round(full_m, 2) if full_m else None,
        "expected_flops_method": "dense_thop",
    }
