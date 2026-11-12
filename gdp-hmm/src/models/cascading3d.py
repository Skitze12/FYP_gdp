import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import MODELS
from .base_u_net import UNet3D


@MODELS.register("cascade3d")
class Cascade3D(nn.Module):
    """Coarse-to-fine cascade.

    Stage 1: a small U-Net on the input downsampled by ``coarse_factor`` -> coarse dose (raw logits).
    Stage 2: a U-Net on [input, upsampled coarse dose] -> final dose.
    Returns ``pred`` (final) and ``pred_coarse`` (upsampled coarse; can be supervised with
    ``- {name: l1, weight: 0.5, key: pred_coarse}`` in the loss list).
    """

    def __init__(self, in_channels, out_channels=1, coarse_factor=2, coarse_channels=16, coarse_depth=3,
                 fine_channels=16, fine_depth=4, norm="instance", **_unused):
        super().__init__()
        self.f = coarse_factor
        self.coarse = UNet3D(in_channels, out_channels, coarse_channels, coarse_depth, norm)
        self.fine = UNet3D(in_channels + out_channels, out_channels, fine_channels, fine_depth, norm)

    def forward(self, batch):
        x = batch["data"]
        size = tuple(x.shape[-3:])
        small = F.interpolate(x, size=tuple(max(1, math.ceil(s / self.f)) for s in size), mode="area")
        coarse = self.coarse({"data": small})["pred"]
        coarse_up = F.interpolate(coarse, size=size, mode="trilinear", align_corners=False)
        pred = self.fine({"data": torch.cat([x, coarse_up], dim=1)})["pred"]
        return {"pred": pred, "pred_coarse": coarse_up}
