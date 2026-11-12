"""Tiny fake dataset obeying the batch contract. Used for smoke tests / CI / debugging the engine."""
import torch
from torch.utils.data import Dataset

from ..utils.registry import DATASETS


@DATASETS.register("synthetic")
class SyntheticDoseDataset(Dataset):
    def __init__(self, cfg, phase):
        self.n = int(cfg.get("n_train", 8)) if phase == "train" else int(cfg.get("n_val", 4))
        self.size = tuple(cfg.get("size", [16, 16, 16]))
        self.c = int(cfg.get("in_channels", 4))
        self.offset = {"train": 0, "valid": 10_000, "test": 20_000}.get(phase, 0)
        self.phase = phase

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(self.offset + i)
        x = torch.rand(self.c, *self.size, generator=g)
        body = torch.ones(1, *self.size)
        body[:, :1], body[:, -1:] = 0, 0
        label = body * (3.0 * x[0:1] + 2.0 * x[1:2])  # a learnable function of the input
        return {
            "data": x,
            "label": label,
            "body": body,
            "id": f"synthetic_{self.phase}_{i}",
        }
