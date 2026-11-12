import torch
import torch.nn as nn

from ..utils.registry import LOSSES


@LOSSES.register("structure_mean")
class StructureMeanDose(nn.Module):
    """L1 between predicted and reference *mean dose per structure* (PTVs / OARs), a cheap clinically
    motivated term. Uses the stacked structures the dataset provides in ``batch['oar']`` (32 ch) and
    ``batch['ptv']`` (3 ch), binarised at 0.5."""

    def __init__(self, mask_keys=("oar", "ptv"), min_voxels=10, **_unused):
        super().__init__()
        self.mask_keys = tuple(mask_keys)
        self.min_voxels = min_voxels

    def forward(self, pred, target, batch):
        p = pred[:, 0].flatten(1)  # B, N
        t = target[:, 0].flatten(1)
        total = pred.sum() * 0.0
        count = pred.new_zeros(())
        for key in self.mask_keys:
            if key not in batch:
                continue
            # toolkit.combine_oar / combine_ptv stack structures as [32|3, D, H, W]; after the MONAI
            # augmentation they are interpolated, and the PTV channels carry prescription/div (not 0/1)
            m = (batch[key] > 0.5).to(p.dtype)
            if m.dim() == 4:
                m = m.unsqueeze(1)
            m = m.flatten(2)  # B, K, N
            n = m.sum(-1)  # B, K
            valid = (n > self.min_voxels).to(p.dtype)
            mp = torch.einsum("bkn,bn->bk", m, p) / n.clamp_min(1.0)
            mt = torch.einsum("bkn,bn->bk", m, t) / n.clamp_min(1.0)
            total = total + ((mp - mt).abs() * valid).sum()
            count = count + valid.sum()
        return total / count.clamp_min(1.0)
