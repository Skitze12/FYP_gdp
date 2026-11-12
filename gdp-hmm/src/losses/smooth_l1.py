import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import LOSSES


@LOSSES.register("smooth_l1")
class SmoothL1(nn.Module):
    def __init__(self, beta=0.1, **_unused):
        super().__init__()
        self.beta = beta

    def forward(self, pred, target, batch):
        return F.smooth_l1_loss(pred, target, beta=self.beta)
