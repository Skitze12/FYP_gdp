import torch.nn as nn

from ..utils.registry import LOSSES


@LOSSES.register("weighted_l1")
class WeightedL1(nn.Module):
    """L1 with extra weight where the reference dose is high (the evaluation only looks at >5 Gy).

    weight = 1 + alpha * (target > threshold);  threshold is in normalised units (5 Gy / dose_div_factor 10 = 0.5).
    """

    def __init__(self, alpha=1.0, threshold=0.5, **_unused):
        super().__init__()
        self.alpha = alpha
        self.threshold = threshold

    def forward(self, pred, target, batch):
        w = 1.0 + self.alpha * (target > self.threshold).to(pred.dtype)
        return (w * (pred - target).abs()).sum() / w.sum()
