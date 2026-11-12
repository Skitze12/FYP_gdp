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

from ..utils.registry import DATASETS, import_submodules
from ..utils.torch_utils import seed_worker

import_submodules(__name__)


def build_dataset(cfg, phase):
    return DATASETS.get(cfg.data.name)(cfg.data, phase)


def build_loader(cfg, phase, dataset=None):
    ds = dataset if dataset is not None else build_dataset(cfg, phase)
    train = phase == "train"
    bs = cfg.train.batch_size if train else cfg.val.batch_size
    nw = int(cfg.data.get("num_workers", 0))
    return DataLoader(
        ds,
        batch_size=int(bs),
        shuffle=train,
        num_workers=nw,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=nw > 0,
        worker_init_fn=seed_worker if nw > 0 else None,
        drop_last=False,
    )


def build_loaders(cfg):
    """-> train_loader, val_loader, info (info['in_channels'] is read from a real sample)."""
    train_ds = build_dataset(cfg, "train")
    info = {"in_channels": int(train_ds[0]["data"].shape[0])}
    return build_loader(cfg, "train", train_ds), build_loader(cfg, "valid"), info
