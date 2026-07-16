from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models.convnext import LayerNorm2d

from moe_proj.models.drop_path import DropPath

# 规范名: homo | hetero | hetero_shared | full | full_v4 | dense
MOE_BLOCK_ALIASES: dict[str, str] = {
    "baseline": "homo",
    "homogeneous": "homo",
    "homo_ffn": "homo",
    "homo": "homo",
    "hetero_noshared": "hetero",
    "heterogeneous": "hetero",
    "hetero": "hetero",
    "v2": "hetero_shared",
    "hetero_shared": "hetero_shared",
    "shared": "hetero_shared",
    "v3": "full",
    "full": "full",
    "sparsity": "full",
    "hetero_shared_sparse": "full",
    "v4": "full_v4",
    "full_v4": "full_v4",
    "hard": "full_v4",
    "hard_routing": "full_v4",
    "gumbel": "full_v4",
    "v5": "hetero_collab",
    "hetero_collab": "hetero_collab",
    "collab": "hetero_collab",
    "v6": "hetero_collab_ctx",
    "hetero_collab_ctx": "hetero_collab_ctx",
    "collab_ctx": "hetero_collab_ctx",
    "v8": "hetero_collab_eff",
    "hetero_collab_eff": "hetero_collab_eff",
    "collab_eff": "hetero_collab_eff",
    "v9": "hetero_main_delta_spatial",
    "v9a": "hetero_main_delta_spatial",
    "hetero_main_delta_spatial": "hetero_main_delta_spatial",
    "main_delta_spatial": "hetero_main_delta_spatial",
    "v9b": "hetero_main_delta_narrow",
    "hetero_main_delta_narrow": "hetero_main_delta_narrow",
    "main_delta_narrow": "hetero_main_delta_narrow",
    "v9c": "hetero_main_delta_ctx",
    "hetero_main_delta_ctx": "hetero_main_delta_ctx",
    "main_delta_ctx": "hetero_main_delta_ctx",
    "v10": "hetero_main_delta_refine",
    "v10a": "hetero_main_delta_refine",
    "hetero_main_delta_refine": "hetero_main_delta_refine",
    "main_delta_refine": "hetero_main_delta_refine",
    "v10b": "hetero_main_delta_dual",
    "hetero_main_delta_dual": "hetero_main_delta_dual",
    "main_delta_dual": "hetero_main_delta_dual",
    "v10c": "hetero_main_delta_patch",
    "hetero_main_delta_patch": "hetero_main_delta_patch",
    "main_delta_patch": "hetero_main_delta_patch",
    "dense": "dense",
    "convnext_dense": "dense",
    "dense_condconv": "dense_condconv",
    "condconv_pw": "dense_condconv",
    "condconv": "dense_condconv",
}


def normalize_moe_block_version(value: str) -> str:
    v = (value or "full").strip().lower()
    v = MOE_BLOCK_ALIASES.get(v, v)
    if v not in (
        "homo",
        "hetero",
        "hetero_shared",
        "full",
        "full_v4",
        "hetero_collab",
        "hetero_collab_ctx",
        "hetero_collab_eff",
        "hetero_main_delta_spatial",
        "hetero_main_delta_narrow",
        "hetero_main_delta_ctx",
        "hetero_main_delta_refine",
        "hetero_main_delta_dual",
        "hetero_main_delta_patch",
        "dense",
        "dense_condconv",
    ):
        raise ValueError(
            f"未知 moe_block_version={value!r}；"
            "可选 homo | hetero | hetero_shared(v2) | full(v3) | full_v4(v4) | "
            "hetero_collab(v5) | hetero_collab_ctx(v6) | hetero_collab_eff(v8) | "
            "hetero_main_delta_spatial(v9a) | hetero_main_delta_narrow(v9b) | "
            "hetero_main_delta_ctx(v9c) | hetero_main_delta_refine(v10a) | "
            "hetero_main_delta_dual(v10b) | hetero_main_delta_patch(v10c) | "
            "dense | dense_condconv(condconv_pw)"
        )
    return v


def _ffn_expert(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(dim, dim * 4, kernel_size=1),
        nn.GELU(),
        nn.Conv2d(dim * 4, dim, kernel_size=1),
        LayerNorm2d(dim),
    )


class _CondConvFfn(nn.Module):
    """FFN with CondConv 1×1 experts (Yang et al., 2019 kernel-mixture baseline)."""

    def __init__(
        self, dim: int, num_experts: int = 2, *, condconv_both_pw: bool = False
    ):
        super().__init__()
        from timm.layers import CondConv2d

        self.routing = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, num_experts),
        )
        self.expand = CondConv2d(dim, dim * 4, kernel_size=1, num_experts=num_experts)
        if condconv_both_pw:
            self.proj: nn.Module = CondConv2d(
                dim * 4, dim, kernel_size=1, num_experts=num_experts
            )
        else:
            self.proj = nn.Conv2d(dim * 4, dim, kernel_size=1)
        self.act = nn.GELU()
        self.norm = LayerNorm2d(dim)
        self._condconv_both_pw = condconv_both_pw

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rout = F.softmax(self.routing(x), dim=-1)
        h = self.act(self.expand(x, rout))
        if self._condconv_both_pw:
            h = self.proj(h, rout)
        else:
            h = self.proj(h)
        return self.norm(h)


def _light_expert(dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(dim, dim, kernel_size=1),
        nn.GELU(),
        LayerNorm2d(dim),
    )


def _narrow_ffn_expert(dim: int, ratio: int = 2) -> nn.Sequential:
    hidden = dim * ratio
    return nn.Sequential(
        nn.Conv2d(dim, hidden, kernel_size=1),
        nn.GELU(),
        nn.Conv2d(hidden, dim, kernel_size=1),
        LayerNorm2d(dim),
    )


def _spatial_delta_expert(dim: int, pw_ratio: int = 2) -> nn.Sequential:
    mid = max(dim // pw_ratio, 8)
    return nn.Sequential(
        nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
        nn.GELU(),
        nn.Conv2d(dim, mid, kernel_size=1),
        nn.GELU(),
        nn.Conv2d(mid, dim, kernel_size=1),
        LayerNorm2d(dim),
    )


class _ContextDeltaExpert(nn.Module):
    """全局上下文通道调制增量（SE 风格），输出与主路同形残差。"""

    def __init__(self, dim: int, ratio: int = 4):
        super().__init__()
        mid = max(dim // ratio, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(dim, mid, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(mid, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(self.pool(x))
        return x * torch.tanh(w)


def _gate_probs_from_logits(
    gate_logits: torch.Tensor,
    *,
    training: bool,
    force_hard_routing: bool,
    use_soft_routing: bool,
    gumbel_temperature: float,
) -> torch.Tensor:
    use_soft = training and not force_hard_routing and use_soft_routing
    if use_soft:
        return F.softmax(gate_logits, dim=-1)
    if training and not force_hard_routing:
        return F.gumbel_softmax(
            gate_logits,
            tau=gumbel_temperature,
            hard=True,
            dim=-1,
        )
    index = gate_logits.argmax(dim=-1)
    return F.one_hot(index, num_classes=gate_logits.size(-1)).to(
        dtype=gate_logits.dtype, device=gate_logits.device
    )


class HomoMoEBlock(nn.Module):
    """消融 Baseline：同质双 FFN 专家，无共享基座。"""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.expert_A = _ffn_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 2),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, _, _ = x.shape
        residual = x
        gate_logits = self.gate(x)
        gate_probs = F.softmax(gate_logits, dim=-1)
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            weight = gate_probs[:, i].view(B, 1, 1, 1)
            output += weight * expert(x)
        x = residual + self.drop_path(output)
        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs


class HeteroMoEBlockNoShared(nn.Module):
    """消融 +Heterogeneous：异构 Conv+FFN，无共享基座。"""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.expert_A = _light_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 2),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, _, _ = x.shape
        residual = x
        gate_logits = self.gate(x)
        gate_probs = F.softmax(gate_logits, dim=-1)
        output = torch.zeros_like(x)
        for i, expert in enumerate(self.experts):
            weight = gate_probs[:, i].view(B, 1, 1, 1)
            output += weight * expert(x)
        x = residual + self.drop_path(output)
        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs


class HeteroMoEBlockV2(nn.Module):
    """+Shared Base：共享 DW 基座 + 异构专家（无通道稀疏）。"""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.expert_A = _light_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 2),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, _, _, _ = x.shape
        residual = x
        base_feat = self.shared_base(x)
        gate_logits = self.gate(base_feat)
        gate_probs = F.softmax(gate_logits, dim=-1)
        output = torch.zeros_like(base_feat)
        for i, expert in enumerate(self.experts):
            weight = gate_probs[:, i].view(B, 1, 1, 1)
            output += weight * expert(base_feat)
        x = residual + self.drop_path(output)
        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs


class HeteroMoEBlockV3(nn.Module):
    """+Sparsity：共享基座 + 异构专家 + 通道 sigmoid 门控。"""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.expert_A = _light_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.gate_expert = nn.Linear(dim, 2)
        self.gate_channel = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _, _ = x.shape
        residual = x
        global_feat = self.gate(x)
        gate_logits = self.gate_expert(global_feat)
        gate_probs = F.softmax(gate_logits, dim=-1)
        channel_logits = self.gate_channel(global_feat)
        channel_weights = torch.sigmoid(channel_logits)
        channel_mask = channel_weights.view(B, C, 1, 1)
        base_feat = self.shared_base(x)
        masked_feat = base_feat * channel_mask
        output = torch.zeros_like(masked_feat)
        for i, expert in enumerate(self.experts):
            weight = gate_probs[:, i].view(B, 1, 1, 1)
            output += weight * expert(masked_feat)
        x = residual + self.drop_path(output)
        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, channel_weights


class HeteroMoEBlockV4(nn.Module):
    """V3 + Hard Routing：训练 Gumbel-Softmax(hard)，推理 argmax one-hot。"""

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        gumbel_temperature: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.gumbel_temperature = gumbel_temperature
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.expert_A = _light_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.gate_expert = nn.Linear(dim, 2)
        self.gate_channel = nn.Linear(dim, dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, _, _ = x.shape
        residual = x
        global_feat = self.gate_pool(x)
        channel_logits = self.gate_channel(global_feat)
        channel_weights = torch.sigmoid(channel_logits)
        channel_mask = channel_weights.view(B, C, 1, 1)
        gate_logits = self.gate_expert(global_feat)
        if self.training:
            gate_probs = F.gumbel_softmax(
                gate_logits,
                tau=self.gumbel_temperature,
                hard=True,
                dim=-1,
            )
        else:
            index = gate_logits.argmax(dim=-1)
            gate_probs = F.one_hot(index, num_classes=2).to(
                dtype=gate_logits.dtype, device=gate_logits.device
            )
        base_feat = self.shared_base(x)
        masked_feat = base_feat * channel_mask
        output = torch.zeros_like(masked_feat)
        for i, expert in enumerate(self.experts):
            mask = gate_probs[:, i].view(B, 1, 1, 1)
            expert_out = expert(masked_feat)
            output += mask * expert_out
        x = residual + self.drop_path(output)
        with torch.no_grad():
            indices = gate_logits.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, channel_weights


class HeteroMoEBlockV5(nn.Module):
    """
    V5 协同残差：Shared DW + Light 恒算 + Heavy 稀疏增量。
    gate[:,0]=仅 Light；gate[:,1]=Light+Heavy。无通道 mask（V8 为硬路由默认）。
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        use_context_router: bool = False,
        force_hard_routing: bool = False,
        gumbel_temperature: float = 1.0,
    ):
        super().__init__()
        self.dim = dim
        self.use_context_router = use_context_router
        self.force_hard_routing = force_hard_routing
        self.gumbel_temperature = gumbel_temperature
        self.use_soft_routing = True
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.expert_A = _light_expert(dim)
        self.expert_B = _ffn_expert(dim)
        self.experts = nn.ModuleList([self.expert_A, self.expert_B])
        self.gate_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        if use_context_router:
            self.gate_linear = nn.Linear(dim * 2, 2)
        else:
            self.gate = nn.Sequential(
                self.gate_pool,
                nn.Linear(dim, 2),
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def _router_logits(self, x: torch.Tensor, base_feat: torch.Tensor) -> torch.Tensor:
        if self.use_context_router:
            local = self.gate_pool(base_feat)
            global_ctx = self.gate_pool(x)
            z = torch.cat([local, global_ctx], dim=1)
            return self.gate_linear(z)
        return self.gate(base_feat)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        B, _, _, _ = x.shape
        residual = x
        base_feat = self.shared_base(x)
        light_out = self.expert_A(base_feat)
        gate_logits = self._router_logits(x, base_feat)

        use_soft = (
            self.training
            and not self.force_hard_routing
            and self.use_soft_routing
        )
        if use_soft:
            gate_probs = F.softmax(gate_logits, dim=-1)
        elif self.training and not self.force_hard_routing:
            gate_probs = F.gumbel_softmax(
                gate_logits,
                tau=self.gumbel_temperature,
                hard=True,
                dim=-1,
            )
        else:
            index = gate_logits.argmax(dim=-1)
            gate_probs = F.one_hot(index, num_classes=2).to(
                dtype=gate_logits.dtype, device=gate_logits.device
            )

        p_heavy = gate_probs[:, 1].view(B, 1, 1, 1)
        heavy_out = self.expert_B(base_feat)
        output = light_out + p_heavy * heavy_out
        x = residual + self.drop_path(output)

        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, None


class HeteroMoEBlockV9(nn.Module):
    """
    V9 Main+Delta：Dense 等价 FFN 主路恒算 + 条件增量分支。
    gate[:,0]=仅 main（≈ Dense block）；gate[:,1]=main + delta。
    表 3 / expert 统计：light=main-only，heavy=delta 激活（与 V2 命名对齐）。
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        delta_kind: str = "spatial",
        use_context_router: bool = False,
        force_hard_routing: bool = False,
        gumbel_temperature: float = 1.0,
        delta_pw_ratio: int = 2,
        delta_ffn_ratio: int = 2,
    ):
        super().__init__()
        self.dim = dim
        dk = (delta_kind or "spatial").strip().lower()
        if dk not in ("spatial", "narrow_ffn"):
            raise ValueError(f"delta_kind 须为 spatial | narrow_ffn，收到 {delta_kind!r}")
        self.delta_kind = dk
        self.use_context_router = use_context_router
        self.force_hard_routing = force_hard_routing
        self.gumbel_temperature = gumbel_temperature
        self.use_soft_routing = True
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.main_ffn = _ffn_expert(dim)
        if dk == "spatial":
            self.delta = _spatial_delta_expert(dim, pw_ratio=delta_pw_ratio)
        else:
            self.delta = _narrow_ffn_expert(dim, ratio=delta_ffn_ratio)
        self.gate_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        if use_context_router:
            self.gate_linear = nn.Linear(dim * 2, 2)
        else:
            self.gate = nn.Sequential(
                self.gate_pool,
                nn.Linear(dim, 2),
            )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def _router_logits(self, x: torch.Tensor, base_feat: torch.Tensor) -> torch.Tensor:
        if self.use_context_router:
            local = self.gate_pool(base_feat)
            global_ctx = self.gate_pool(x)
            z = torch.cat([local, global_ctx], dim=1)
            return self.gate_linear(z)
        return self.gate(base_feat)

    def _gate_probs(self, gate_logits: torch.Tensor) -> torch.Tensor:
        use_soft = (
            self.training
            and not self.force_hard_routing
            and self.use_soft_routing
        )
        if use_soft:
            return F.softmax(gate_logits, dim=-1)
        if self.training and not self.force_hard_routing:
            return F.gumbel_softmax(
                gate_logits,
                tau=self.gumbel_temperature,
                hard=True,
                dim=-1,
            )
        index = gate_logits.argmax(dim=-1)
        return F.one_hot(index, num_classes=2).to(
            dtype=gate_logits.dtype, device=gate_logits.device
        )

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        B, _, _, _ = x.shape
        residual = x
        base_feat = self.shared_base(x)
        main_out = self.main_ffn(base_feat)
        gate_logits = self._router_logits(x, base_feat)
        gate_probs = self._gate_probs(gate_logits)
        p_delta = gate_probs[:, 1].view(B, 1, 1, 1)
        delta_out = self.delta(base_feat)
        output = main_out + p_delta * delta_out
        x = residual + self.drop_path(output)

        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, None


class HeteroMoEBlockV10a(nn.Module):
    """
    V10a 串行精修：Dense 等价 FFN 主路恒算 + delta(main) 空间增量。
    与 V9a 差异：delta 吃 main 输出而非 base，分工为「通道混合 → 空间精修」。
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        force_hard_routing: bool = False,
        gumbel_temperature: float = 1.0,
        delta_pw_ratio: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.num_gate_classes = 2
        self.force_hard_routing = force_hard_routing
        self.gumbel_temperature = gumbel_temperature
        self.use_soft_routing = True
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.main_ffn = _ffn_expert(dim)
        self.delta = _spatial_delta_expert(dim, pw_ratio=delta_pw_ratio)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 2),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        B, _, _, _ = x.shape
        residual = x
        base_feat = self.shared_base(x)
        main_out = self.main_ffn(base_feat)
        gate_logits = self.gate(base_feat)
        gate_probs = _gate_probs_from_logits(
            gate_logits,
            training=self.training,
            force_hard_routing=self.force_hard_routing,
            use_soft_routing=self.use_soft_routing,
            gumbel_temperature=self.gumbel_temperature,
        )
        p_delta = gate_probs[:, 1].view(B, 1, 1, 1)
        delta_out = self.delta(main_out)
        output = main_out + p_delta * delta_out
        x = residual + self.drop_path(output)

        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(2):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, None


class HeteroMoEBlockV10b(nn.Module):
    """
    V10b 双增量专家：main 恒算 + Top-1 在 spatial / context 增量间路由。
    gate: 0=仅 main，1=main+spatial(main)，2=main+context(base)。
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        force_hard_routing: bool = False,
        gumbel_temperature: float = 1.0,
        delta_pw_ratio: int = 2,
        ctx_ratio: int = 4,
    ):
        super().__init__()
        self.dim = dim
        self.num_gate_classes = 3
        self.force_hard_routing = force_hard_routing
        self.gumbel_temperature = gumbel_temperature
        self.use_soft_routing = True
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.main_ffn = _ffn_expert(dim)
        self.delta_spatial = _spatial_delta_expert(dim, pw_ratio=delta_pw_ratio)
        self.delta_ctx = _ContextDeltaExpert(dim, ratio=ctx_ratio)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim, 3),
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(3)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        B, _, _, _ = x.shape
        residual = x
        base_feat = self.shared_base(x)
        main_out = self.main_ffn(base_feat)
        gate_logits = self.gate(base_feat)
        gate_probs = _gate_probs_from_logits(
            gate_logits,
            training=self.training,
            force_hard_routing=self.force_hard_routing,
            use_soft_routing=self.use_soft_routing,
            gumbel_temperature=self.gumbel_temperature,
        )
        p_spatial = gate_probs[:, 1].view(B, 1, 1, 1)
        p_ctx = gate_probs[:, 2].view(B, 1, 1, 1)
        spatial_out = self.delta_spatial(main_out)
        ctx_out = self.delta_ctx(base_feat)
        output = main_out + p_spatial * spatial_out + p_ctx * ctx_out
        x = residual + self.drop_path(output)

        with torch.no_grad():
            indices = gate_probs.argmax(dim=-1)
            for i in range(3):
                self.expert_counts[i] += (indices == i).sum().item()
        return x, gate_probs, None


class HeteroMoEBlockV10c(nn.Module):
    """
    V10c Patch 级空间路由：main 全图恒算 + 空间 mask 控制 delta(base)。
    gate_probs[:,1] = 每图 delta 激活像素占比（供 aux loss 与统计）。
    """

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        patch_size: int = 2,
        router_ratio: int = 8,
        force_hard_routing: bool = False,
        gumbel_temperature: float = 1.0,
        delta_pw_ratio: int = 2,
    ):
        super().__init__()
        self.dim = dim
        self.num_gate_classes = 2
        self.patch_size = max(1, int(patch_size))
        self.force_hard_routing = force_hard_routing
        self.gumbel_temperature = gumbel_temperature
        self.use_soft_routing = True
        router_ch = max(dim // router_ratio, 8)
        self.shared_base = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim),
            LayerNorm2d(dim),
        )
        self.main_ffn = _ffn_expert(dim)
        self.delta = _spatial_delta_expert(dim, pw_ratio=delta_pw_ratio)
        self.router_down = nn.Conv2d(dim, router_ch, kernel_size=1)
        self.router_logits = nn.Conv2d(router_ch, 1, kernel_size=1)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.expert_counts = torch.zeros(2)

    def _spatial_mask(self, logits: torch.Tensor) -> torch.Tensor:
        use_soft = (
            self.training
            and not self.force_hard_routing
            and self.use_soft_routing
        )
        if use_soft:
            return torch.sigmoid(logits)
        ps = self.patch_size
        if ps > 1:
            patch_logits = F.avg_pool2d(logits, ps)
            patch_hard = (patch_logits > 0).to(dtype=logits.dtype)
            return F.interpolate(
                patch_hard, size=logits.shape[-2:], mode="nearest"
            )
        return (logits > 0).to(dtype=logits.dtype)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, None]:
        B, _, H, W = x.shape
        residual = x
        base_feat = self.shared_base(x)
        main_out = self.main_ffn(base_feat)
        rf = self.router_down(base_feat)
        logits = self.router_logits(rf)
        mask = self._spatial_mask(logits)
        delta_out = self.delta(base_feat)
        output = main_out + mask * delta_out
        x = residual + self.drop_path(output)

        p_delta = mask.view(B, -1).mean(dim=1)
        gate_probs = torch.stack([1.0 - p_delta, p_delta], dim=1)
        with torch.no_grad():
            for i in range(B):
                if p_delta[i].item() < 0.5:
                    self.expert_counts[0] += 1
                else:
                    self.expert_counts[1] += 1
        return x, gate_probs, None


class DenseConvNeXtBlock(nn.Module):
    """同尺度 Dense 对照：DWConv + 单路 FFN，无 MoE 路由。"""

    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dim = dim
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.ffn = _ffn_expert(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ffn(self.norm(self.dw(x)))
        return residual + self.drop_path(x)


class CondConvPwDenseBlock(nn.Module):
    """~2M 同尺度动态卷积对照：DW + CondConv 点卷积 FFN（kernel mixture）。"""

    def __init__(
        self,
        dim: int,
        drop_path: float = 0.0,
        *,
        condconv_num_experts: int = 2,
        condconv_both_pw: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.dw = nn.Conv2d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm = LayerNorm2d(dim)
        self.ffn = _CondConvFfn(
            dim,
            num_experts=condconv_num_experts,
            condconv_both_pw=condconv_both_pw,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.ffn(self.norm(self.dw(x)))
        return residual + self.drop_path(x)


def build_moe_block(
    version: str,
    dim: int,
    drop_path: float = 0.0,
    *,
    condconv_num_experts: int = 2,
    condconv_both_pw: bool = False,
) -> nn.Module:
    v = normalize_moe_block_version(version)
    if v == "homo":
        return HomoMoEBlock(dim, drop_path=drop_path)
    if v == "hetero":
        return HeteroMoEBlockNoShared(dim, drop_path=drop_path)
    if v == "hetero_shared":
        return HeteroMoEBlockV2(dim, drop_path=drop_path)
    if v == "full":
        return HeteroMoEBlockV3(dim, drop_path=drop_path)
    if v == "full_v4":
        return HeteroMoEBlockV4(dim, drop_path=drop_path)
    if v == "hetero_collab":
        return HeteroMoEBlockV5(dim, drop_path=drop_path)
    if v == "hetero_collab_ctx":
        return HeteroMoEBlockV5(dim, drop_path=drop_path, use_context_router=True)
    if v == "hetero_collab_eff":
        return HeteroMoEBlockV5(
            dim, drop_path=drop_path, force_hard_routing=True
        )
    if v == "hetero_main_delta_spatial":
        return HeteroMoEBlockV9(
            dim, drop_path=drop_path, delta_kind="spatial"
        )
    if v == "hetero_main_delta_narrow":
        return HeteroMoEBlockV9(
            dim, drop_path=drop_path, delta_kind="narrow_ffn"
        )
    if v == "hetero_main_delta_ctx":
        return HeteroMoEBlockV9(
            dim,
            drop_path=drop_path,
            delta_kind="spatial",
            use_context_router=True,
        )
    if v == "hetero_main_delta_refine":
        return HeteroMoEBlockV10a(dim, drop_path=drop_path)
    if v == "hetero_main_delta_dual":
        return HeteroMoEBlockV10b(dim, drop_path=drop_path)
    if v == "hetero_main_delta_patch":
        return HeteroMoEBlockV10c(dim, drop_path=drop_path)
    if v == "dense":
        return DenseConvNeXtBlock(dim, drop_path=drop_path)
    if v == "dense_condconv":
        return CondConvPwDenseBlock(
            dim,
            drop_path=drop_path,
            condconv_num_experts=condconv_num_experts,
            condconv_both_pw=condconv_both_pw,
        )
    raise ValueError(v)


def is_moe_routing_block(module: nn.Module) -> bool:
    return isinstance(
        module,
        (
            HomoMoEBlock,
            HeteroMoEBlockNoShared,
            HeteroMoEBlockV2,
            HeteroMoEBlockV3,
            HeteroMoEBlockV4,
            HeteroMoEBlockV5,
            HeteroMoEBlockV9,
            HeteroMoEBlockV10a,
            HeteroMoEBlockV10b,
            HeteroMoEBlockV10c,
        ),
    )


def is_hetero_moe_block(module: nn.Module) -> bool:
    """含专家路由与 expert_counts 的块（供 metrics / SwanLab）。"""
    return is_moe_routing_block(module)


def block_has_channel_sparsity(module: nn.Module) -> bool:
    return isinstance(module, (HeteroMoEBlockV3, HeteroMoEBlockV4))


def is_collab_moe_block(module: nn.Module) -> bool:
    return isinstance(
        module,
        (
            HeteroMoEBlockV5,
            HeteroMoEBlockV9,
            HeteroMoEBlockV10a,
            HeteroMoEBlockV10b,
            HeteroMoEBlockV10c,
        ),
    )


def is_main_delta_moe_block(module: nn.Module) -> bool:
    return isinstance(
        module,
        (
            HeteroMoEBlockV9,
            HeteroMoEBlockV10a,
            HeteroMoEBlockV10b,
            HeteroMoEBlockV10c,
        ),
    )


def set_collab_soft_routing(model: nn.Module, soft: bool) -> None:
    """训练循环按 epoch 切换 V5/V6/V8/V9/V10 软/硬路由（force_hard 时无效）。"""
    for m in model.modules():
        if isinstance(
            m,
            (
                HeteroMoEBlockV5,
                HeteroMoEBlockV9,
                HeteroMoEBlockV10a,
                HeteroMoEBlockV10b,
                HeteroMoEBlockV10c,
            ),
        ) and not m.force_hard_routing:
            m.use_soft_routing = soft
