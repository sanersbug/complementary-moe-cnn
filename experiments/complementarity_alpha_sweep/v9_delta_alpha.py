"""Eval-only V9 Main+αΔ override — does not modify training code paths."""
from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from moe_proj.models.moe_block import HeteroMoEBlockV9, is_main_delta_moe_block

AlphaMode = Literal["fixed", "gated"]
_ORIGINAL_FORWARDS: dict[int, object] = {}


def _gate_probs_eval(block: HeteroMoEBlockV9, gate_logits: torch.Tensor) -> torch.Tensor:
    index = gate_logits.argmax(dim=-1)
    return F.one_hot(index, num_classes=2).to(
        dtype=gate_logits.dtype, device=gate_logits.device
    )


def _make_alpha_forward(
    block: HeteroMoEBlockV9,
    *,
    alpha: float | None,
    mode: AlphaMode,
):
    def forward(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        b, _, _, _ = x.shape
        residual = x
        base_feat = block.shared_base(x)
        main_out = block.main_ffn(base_feat)
        delta_out = block.delta(base_feat)
        gate_logits = block._router_logits(x, base_feat)
        gate_probs = _gate_probs_eval(block, gate_logits)

        if alpha is None:
            p_delta = gate_probs[:, 1].view(b, 1, 1, 1)
            mix = p_delta * delta_out
        elif mode == "gated":
            p_delta = gate_probs[:, 1].view(b, 1, 1, 1)
            mix = float(alpha) * p_delta * delta_out
        else:
            mix = float(alpha) * delta_out

        output = main_out + mix
        out = residual + block.drop_path(output)

        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                block.expert_counts[i] += (indices == i).sum().item()
        return out, gate_probs, None

    return forward


def patch_v9_alpha(
    model: nn.Module,
    *,
    alpha: float | None,
    mode: AlphaMode = "fixed",
) -> None:
    """Patch all V9 blocks for eval. alpha=None restores learned hard routing."""
    for module in model.modules():
        if not isinstance(module, HeteroMoEBlockV9):
            continue
        mid = id(module)
        if mid not in _ORIGINAL_FORWARDS:
            _ORIGINAL_FORWARDS[mid] = module.forward
        if alpha is None:
            module.forward = _ORIGINAL_FORWARDS[mid]  # type: ignore[method-assign]
        else:
            module.forward = _make_alpha_forward(module, alpha=alpha, mode=mode)  # type: ignore[method-assign]


def clear_v9_alpha_patches(model: nn.Module) -> None:
    for module in model.modules():
        if not isinstance(module, HeteroMoEBlockV9):
            continue
        mid = id(module)
        if mid in _ORIGINAL_FORWARDS:
            module.forward = _ORIGINAL_FORWARDS[mid]  # type: ignore[method-assign]


def count_v9_blocks(model: nn.Module) -> int:
    return sum(1 for m in model.modules() if isinstance(m, HeteroMoEBlockV9))


def has_v9_blocks(model: nn.Module) -> bool:
    return count_v9_blocks(model) > 0


def describe_alpha_setting(alpha: float | str | None, mode: AlphaMode) -> str:
    if alpha == "learned":
        return "learned hard gate (g·Δ)"
    if alpha is None:
        return "learned hard gate (g·Δ)"
    if mode == "gated":
        return f"Main + {alpha}·(g·Δ)"
    return f"Main + {alpha}·Δ"
