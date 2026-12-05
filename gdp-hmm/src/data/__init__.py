"""Datasets + loader builders.

Batch contract (every dataset must return these keys, collated to a batch):
  data  [B, C, D, H, W]  float32  network input
  label [B, 1, D, H, W]  float32  dose / dose_div_factor, already multiplied by Body
  body  [B, 1, D, H, W]  float32  body mask
  id    list[str]
Anything else (oar, ptv, prompt, ...) is optional and available to models and losses.
"""
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from ..utils.registry import DATASETS, import_submodules
from ..utils.torch_utils import seed_worker

import_submodules(__name__)


def build_dataset(cfg, phase):
    return DATASETS.get(cfg.data.name)(cfg.data, phase)


def build_loader(cfg, phase, dataset=None, distributed=False, rank=0, world_size=1):
    ds = dataset if dataset is not None else build_dataset(cfg, phase)
    train = phase == "train"
    bs = cfg.train.batch_size if train else cfg.val.batch_size
    nw = int(cfg.data.get("num_workers", 0))
    sampler = None
    if distributed and train and world_size > 1:
        sampler = DistributedSampler(
            ds, num_replicas=int(world_size), rank=int(rank), shuffle=True, seed=int(cfg.get("seed", 0)), drop_last=False
        )
    return DataLoader(
        ds,
        batch_size=int(bs),
        shuffle=(train and sampler is None),
        sampler=sampler,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0,
        worker_init_fn=seed_worker if nw > 0 else None,
        drop_last=False,
    )


def build_loaders(cfg, distributed=False, rank=0, world_size=1):
    """-> train_loader, val_loader, info (info['in_channels'] is read from a real sample)."""
    train_ds = build_dataset(cfg, "train")
    info = {"in_channels": int(train_ds[0]["data"].shape[0])}
    train_loader = build_loader(
        cfg, "train", train_ds, distributed=distributed, rank=rank, world_size=world_size
    )
    val_loader = build_loader(cfg, "valid")
    info["train_sampler"] = train_loader.sampler if isinstance(train_loader.sampler, DistributedSampler) else None
    return train_loader, val_loader, info
