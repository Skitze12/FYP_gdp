import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import LOSSES


@LOSSES.register("mse")
class MSE(nn.Module):
    def __init__(self, masked=False, **_unused):
        super().__init__()
        self.masked = masked

    def forward(self, pred, target, batch):
        if self.masked:
            pred = pred * batch["body"].to(pred.dtype)
        return F.mse_loss(pred, target)
