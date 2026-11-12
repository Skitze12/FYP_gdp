import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import LOSSES


@LOSSES.register("l1")
class L1(nn.Module):
    """Baseline loss. ``masked: true`` multiplies the prediction by the body mask first."""

    def __init__(self, masked=False, **_unused):
        super().__init__()
        self.masked = masked

    def forward(self, pred, target, batch):
        if self.masked:
            pred = pred * batch["body"].to(pred.dtype)
        return F.l1_loss(pred, target)
