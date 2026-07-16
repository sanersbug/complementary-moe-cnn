from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from moe_proj.models.backbones.stem import default_input_size_for_dataset


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def estimate_active_params_moe(
    model: nn.Module, channel_sparsity_mean: float | None = None
) -> float | None:
    """
    粗估 V3 通道稀疏下的激活参数量（相对总参数量缩放）。
    无 MoE / 无 channel gate 时返回 None。
    """
    backbone = getattr(model, "backbone", None)
    if backbone is None or getattr(backbone, "moe_block_version", "") not in ("full", "full_v4"):
        return None
    if channel_sparsity_mean is None:
        return None
    total = count_parameters(model)
    # 仅作论文参考：按平均通道激活率线性缩放 FFN+专家相关参数（近似）
    active_ratio = max(0.05, min(1.0, float(channel_sparsity_mean)))
    return total * (0.35 + 0.65 * active_ratio)


def _clear_thop_hooks(model: nn.Module) -> None:
    """thop.profile 可能残留 hook / total_ops，污染后续 forward。"""
    for m in model.modules():
        for attr in ("total_ops", "total_params"):
            if hasattr(m, attr):
                try:
                    delattr(m, attr)
                except AttributeError:
                    pass
        # 移除 thop 注册的 forward hook
        if m._forward_hooks:
            to_drop = [
                hid
                for hid, fn in list(m._forward_hooks.items())
                if getattr(fn, "__module__", "").startswith("thop")
            ]
            for hid in to_drop:
                m._forward_hooks.pop(hid, None)


def profile_flops_m(
    model: nn.Module,
    input_size: int,
    *,
    device: torch.device | None = None,
) -> float | None:
    """
    返回 FLOPs (单位: M)。优先 thop；失败则尝试 fvcore；均不可用返回 None。

    在模型副本上跑 thop，避免 hook 污染原模型（否则后续 eval forward 会报错）。
    """
    dev = device or torch.device("cpu")
    dummy = torch.zeros(1, 3, input_size, input_size, device=dev)

    try:
        import copy

        from thop import profile  # type: ignore[import-not-found]

        probe = copy.deepcopy(model)
        probe = probe.to(dev)
        probe.eval()
        with torch.no_grad():
            macs, _ = profile(probe, inputs=(dummy,), verbose=False)
        del probe
        return float(macs) / 1e6
    except ImportError:
        pass
    except Exception:
        _clear_thop_hooks(model)
        pass

    try:
        from fvcore.nn import FlopCountAnalysis  # type: ignore[import-not-found]

        m = model.to(dev)
        m.eval()
        with torch.no_grad():
            flops = FlopCountAnalysis(m, dummy).total()
        return float(flops) / 1e6
    except ImportError:
        pass
    except Exception:
        pass
    finally:
        _clear_thop_hooks(model)

    return None


def profile_model_summary(
    model: nn.Module,
    *,
    dataset_name: str | None = None,
    input_size: int | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    in_sz = int(input_size or default_input_size_for_dataset(dataset_name))
    params = count_parameters(model)
    flops = profile_flops_m(model, in_sz, device=device)
    backbone = getattr(model, "backbone", None)
    out: dict[str, Any] = {
        "input_size": in_sz,
        "params": params,
        "params_m": round(params / 1e6, 4),
        "flops_m": round(flops, 2) if flops is not None else None,
        "flops_note": None if flops is not None else "安装 thop 或 fvcore 以统计 FLOPs: pip install thop",
    }
    if backbone is not None:
        out["stem_mode"] = getattr(backbone, "stem_mode", None)
        out["moe_block_version"] = getattr(backbone, "moe_block_version", None)
    return out
