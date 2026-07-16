from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim

from moe_proj.training.checkpoint import (
    last_checkpoint_path,
    load_training_checkpoint,
    normalize_resume_token,
    resolve_resume_path,
    save_training_checkpoint,
)


class _TinyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = nn.Linear(4, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(x)


def test_last_checkpoint_path() -> None:
    assert last_checkpoint_path("checkpoints/foo.pt") == Path("checkpoints/foo_last.ckpt")
    assert last_checkpoint_path(Path("a/b/model.pth")) == Path("a/b/model_last.ckpt")


def test_normalize_resume_token() -> None:
    assert normalize_resume_token(None) is None
    assert normalize_resume_token(False) is None
    assert normalize_resume_token(True) == "auto"
    assert normalize_resume_token("auto") == "auto"
    assert normalize_resume_token("true") == "auto"
    assert normalize_resume_token("/tmp/x.ckpt") == "/tmp/x.ckpt"


def test_resolve_resume_path() -> None:
    assert resolve_resume_path(resume=None, best_checkpoint_path="a.pt") is None
    assert resolve_resume_path(resume="auto", best_checkpoint_path="a.pt") == Path("a_last.ckpt")
    assert resolve_resume_path(resume="custom.ckpt", best_checkpoint_path="a.pt") == Path(
        "custom.ckpt"
    )


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    model = _TinyNet()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=8)

    for epoch in range(3):
        optimizer.zero_grad()
        loss = model(torch.randn(2, 4)).sum()
        loss.backward()
        optimizer.step()
        if epoch >= 1:
            scheduler.step()

    ckpt_file = tmp_path / "run_last.ckpt"
    save_training_checkpoint(
        ckpt_file,
        epoch=2,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        best_metric=0.75,
        best_metric_key="best_acc",
        config_path="cfg.yaml",
        seed=42,
        extra={"val_global_step": 100},
    )

    model2 = _TinyNet()
    optimizer2 = optim.AdamW(model2.parameters(), lr=1e-3)
    scheduler2 = optim.lr_scheduler.CosineAnnealingLR(optimizer2, T_max=8)

    info = load_training_checkpoint(
        ckpt_file,
        model=model2,
        optimizer=optimizer2,
        scheduler=scheduler2,
        device=torch.device("cpu"),
        best_metric_key="best_acc",
    )

    assert info["epoch"] == 2
    assert info["start_epoch"] == 3
    assert info["best_metric"] == 0.75
    assert info["extra"]["val_global_step"] == 100

    for p1, p2 in zip(model.parameters(), model2.parameters(), strict=True):
        assert torch.allclose(p1, p2)

    assert optimizer.param_groups[0]["lr"] == optimizer2.param_groups[0]["lr"]
    assert scheduler.state_dict()["last_epoch"] == scheduler2.state_dict()["last_epoch"]
