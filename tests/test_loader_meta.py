"""DataLoader 元数据 helper；确保 WebDataset 专用逻辑不污染普通 DataLoader。"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from moe_proj.data.loader_meta import is_webdataset_loader, loader_batch_count
from moe_proj.training.distributed import maybe_set_sampler_epoch


def test_standard_dataloader_uses_len():
    ds = TensorDataset(torch.randn(100, 3), torch.randint(0, 10, (100,)))
    loader = DataLoader(ds, batch_size=32, shuffle=False)
    assert loader_batch_count(loader) == 4
    assert not is_webdataset_loader(loader)


def test_webdataset_loader_uses_num_batches():
    ds = TensorDataset(torch.randn(10, 3))
    loader = DataLoader(ds, batch_size=2)
    loader.loader_kind = "webdataset"  # type: ignore[attr-defined]
    loader.num_batches = 5  # type: ignore[attr-defined]
    assert is_webdataset_loader(loader)
    assert loader_batch_count(loader) == 5


def test_maybe_set_sampler_epoch_skips_random_sampler():
    ds = TensorDataset(torch.randn(16, 3))
    loader = DataLoader(ds, batch_size=4, shuffle=True)
    # RandomSampler 无 set_epoch；不应抛错
    maybe_set_sampler_epoch(loader.sampler, epoch=1)
