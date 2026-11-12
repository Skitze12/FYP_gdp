import torch.nn as nn

from ..utils.registry import LOSSES


@LOSSES.register("gradient")
class Gradient3D(nn.Module):
    """L1 between finite differences of prediction and target along D, H, W (keeps dose edges sharp)."""

    def forward(self, pred, target, batch):
        total = 0.0
        for dim in (-3, -2, -1):
            total = total + (pred.diff(dim=dim) - target.diff(dim=dim)).abs().mean()
        return total / 3.0
