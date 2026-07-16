from __future__ import annotations

import copy
import os
import warnings
from dataclasses import asdict
from typing import Any

from moe_proj.config import SwanLabConfig


# 扩展调色板（32 色，比 SwanLab 默认 16 色更易区分多实验对比）
_SWANLAB_COLOR_PALETTE: tuple[str, ...] = (
    "#528d59",
    "#587ad2",
    "#c24d46",
    "#9cbe5d",
    "#6ebad3",
    "#dfb142",
    "#6d4ba4",
    "#892d58",
    "#40877c",
    "#d0703c",
    "#d47694",
    "#b15fbb",
    "#905f4a",
    "#989fa3",
    "#e6194b",
    "#3cb44b",
    "#4363d8",
    "#f58231",
    "#911eb4",
    "#46f0f0",
    "#f032e6",
    "#bcf60c",
    "#fabebe",
    "#008080",
    "#e6beff",
    "#9a6324",
    "#800000",
    "#aaffc3",
    "#808000",
    "#ffd8b1",
    "#000075",
    "#808080",
)


def resolve_swanlab_color(sw_cfg: SwanLabConfig) -> str | None:
    """
    解析 SwanLab 实验颜色。
    - yaml 显式 color 优先
    - 否则按 experiment_name 稳定映射到调色板（同一名称同色）
    """
    direct = (sw_cfg.color or "").strip()
    if direct:
        return direct
    name = (sw_cfg.experiment_name or "").strip()
    if not name:
        return None
    idx = sum(ord(c) for c in name) % len(_SWANLAB_COLOR_PALETTE)
    return _SWANLAB_COLOR_PALETTE[idx]


def resolve_swanlab_api_key(sw_cfg: SwanLabConfig) -> str | None:
    """
    解析 SwanLab API Key：swanlab.api_key > 环境变量 api_key_env >
    兼容误把密钥写在 api_key_env 字段的情况。
    """
    direct = (sw_cfg.api_key or "").strip()
    if direct:
        return direct

    env_name = (sw_cfg.api_key_env or "").strip() or "SWANLAB_API_KEY"
    from_env = os.environ.get(env_name, "").strip()
    if from_env:
        return from_env

    # 误将密钥填在 api_key_env（非常见变量名且较长）
    if (
        env_name != "SWANLAB_API_KEY"
        and len(env_name) > 12
        and " " not in env_name
    ):
        warnings.warn(
            "检测到 api_key_env 填的是密钥本身；已临时使用该值登录。"
            "请改为 swanlab.api_key: '...' 且 api_key_env: SWANLAB_API_KEY。",
            stacklevel=3,
        )
        return env_name

    return None


def _redact_config_for_swanlab(config: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(config)
    sw = out.get("swanlab")
    if isinstance(sw, dict) and sw.get("api_key"):
        sw = dict(sw)
        sw["api_key"] = "***"
        out["swanlab"] = sw
    return out


class SwanLabSession:
    """可选 SwanLab 实验记录；Key 来自 swanlab.api_key 或环境变量。"""

    def __init__(self, sw_cfg: SwanLabConfig) -> None:
        self._cfg = sw_cfg
        self._sl: Any = None
        self._active = False
        if not sw_cfg.enabled:
            return
        try:
            import swanlab as sl  # type: ignore[import-not-found]

            self._sl = sl
        except ImportError:
            warnings.warn(
                "已在配置中启用 swanlab，但未安装 swanlab 包；跳过实验记录。可执行: pip install swanlab",
                stacklevel=2,
            )

    def init(self, config: dict[str, Any]) -> None:
        if self._sl is None:
            return
        mode = (getattr(self._cfg, "mode", None) or "cloud").strip().lower()
        if mode in ("cloud", ""):
            mode = "cloud"
        if mode == "cloud":
            key = resolve_swanlab_api_key(self._cfg)
            if not key:
                env_name = (self._cfg.api_key_env or "").strip() or "SWANLAB_API_KEY"
                raise ValueError(
                    "SwanLab 云端模式需要 API Key。任选其一：\n"
                    "  1) yaml: swanlab.api_key: '你的密钥'\n"
                    f"  2) 环境变量: $env:{env_name}='你的密钥'（PowerShell）\n"
                    "  3) swanlab.mode: local（无需 Key）"
                )
            self._sl.login(api_key=key)
        elif mode in ("local", "offline", "disabled"):
            pass
        else:
            raise ValueError(
                f"未知 swanlab.mode={mode!r}；可为 cloud、local、offline、disabled。"
            )
        exp = self._cfg.experiment_name
        if not exp:
            exp = "convnext-moe"
        color = resolve_swanlab_color(self._cfg)
        init_kwargs: dict[str, Any] = dict(
            project=self._cfg.project,
            experiment_name=exp,
            tags=list(self._cfg.tags),
            group=self._cfg.group,
            job_type=self._cfg.job_type,
            description=self._cfg.description or "",
            config=_redact_config_for_swanlab(config),
            mode=mode,
        )
        if color:
            init_kwargs["color"] = color
        self._sl.init(**init_kwargs)
        self._active = True

    def is_active(self) -> bool:
        return self._active

    def log(self, data: dict[str, Any], step: int | None = None) -> None:
        if not self._active:
            return
        if step is None:
            self._sl.log(data)
        else:
            self._sl.log(data, step=step)

    def finish(self) -> None:
        if not self._active or self._sl is None:
            return
        self._sl.finish()
        self._active = False


def train_job_config_asdict(cfg: Any) -> dict[str, Any]:
    """供 SwanLab / 外部工具序列化完整训练配置。"""
    return asdict(cfg)
