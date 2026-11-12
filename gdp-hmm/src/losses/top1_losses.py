"""Loss terms ported from the training script of a top solution (HybridDoseLoss in its train script), adapted to this project's loss contract
``forward(pred, target, batch) -> scalar`` (registered names: dose_weighted_l1, body_l1, structure_moment, dual_gradient).

The original is  1.0 * WeightedL1 + 1.0 * MaskedL1(body) + 0.1 * MomentLoss + DualGradientL2(edge 0.1 / gamma 25, flat 0.05 / gamma 0), see arm a25_loss_top1_like.

What differs from the original, because the cache holds different data:
  * structure masks come from batch['ptv_lvl'] (one mask per PTV level) and batch['oar_idx'] (one mask per OAR index present) instead of the baseline loader's
    overlapping per-structure stacks; where OARs overlap, the cache keeps only the highest index. The body mask is batch['body'].
  * empty structures are skipped instead of contributing a zero to the mean.
Dose units are the network's (Gy / dose_div_factor). The gradient terms depend on those units: print the loss parts of the first epoch and check that each term has a sensible size.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import LOSSES


@LOSSES.register("dose_weighted_l1")
class DoseWeightedL1(nn.Module):
    """mean(|pred - target| * target / max(target)) + mean(|pred - target|); the maximum is taken over the whole batch, as in the original."""

    def forward(self, pred, target, batch=None):
        diff = (pred - target).abs()
        w = target / (target.max() + 1e-6)
        return (diff * w).mean() + diff.mean()


@LOSSES.register("body_l1")
class BodyL1(nn.Module):
    """L1 averaged over the body voxels only (sum of errors inside the body / number of body voxels)."""

    def forward(self, pred, target, batch):
        body = batch["body"].to(pred.dtype)
        return ((pred - target).abs() * body).sum() / body.sum().clamp(min=1.0)


@LOSSES.register("structure_moment")
class StructureMoment(nn.Module):
    """For every structure mask: |E_pred[d^n] - E_target[d^n]| for n in `moments`, averaged over structures and moments (dose values pooled over the batch)."""

    def __init__(self, moments=(1, 2), include_body=True):
        super().__init__()
        self.moments = tuple(int(m) for m in moments)
        self.include_body = bool(include_body)

    @staticmethod
    def _masks(batch, include_body):
        masks = []
        if include_body:
            masks.append(batch["body"] > 0.5)
        for key in ("ptv_lvl", "oar_idx"):
            if key not in batch:
                raise KeyError(f"structure_moment needs batch['{key}'] (returned by the cached dataset)")
            m = batch[key]
            for v in torch.unique(m):
                if int(v) > 0:
                    masks.append((m == v).unsqueeze(1))
        return masks

    def forward(self, pred, target, batch):
        losses = []
        for mask in self._masks(batch, self.include_body):
            p, t = pred[mask], target[mask]
            if p.numel() == 0:
                continue
            for n in self.moments:
                losses.append((p.pow(n).mean() - t.pow(n).mean()).abs())
        if not losses:
            return pred.sum() * 0.0
        return torch.stack(losses).mean()


def _central_diff(x, dim):
    """Central difference along spatial axis `dim` (0 = D, 1 = H, 2 = W) of a (B, 1, D, H, W) tensor; edges are replicated."""
    pad = [0, 0, 0, 0, 0, 0]
    pad[-2 * dim - 1] = 1
    pad[-2 * dim - 2] = 1
    xp = F.pad(x, pad, mode="replicate")
    n = x.size(dim + 2)
    return (xp.narrow(dim + 2, 2, n) - xp.narrow(dim + 2, 0, n)) / 2.0


@LOSSES.register("dual_gradient")
class DualGradient(nn.Module):
    """Gradient-matching term with two weightings (as DualGradientL2Loss in the original):
    lambda_edge * mean(|g_pred - g_true|^2 * min(|g_true|^gamma_edge, clamp_max)) + lambda_flat * mean(|g_pred - g_true|^2 * min(|g_true|^gamma_flat, clamp_max)).
    With gamma_flat = 0 the second term is a plain gradient-difference penalty everywhere; with gamma_edge = 25 the first one only acts where the true gradient is steep."""

    def __init__(self, gamma_edge=25, gamma_flat=0, lambda_edge=0.1, lambda_flat=0.05, clamp_max=6.0):
        super().__init__()
        self.gamma_edge, self.gamma_flat = gamma_edge, gamma_flat
        self.lambda_edge, self.lambda_flat, self.clamp_max = lambda_edge, lambda_flat, clamp_max

    def _term(self, gp, gg, gamma):
        diff2 = (gp - gg).pow(2).sum(0)
        weight = (gg.pow(2).sum(0).sqrt() + 1e-6).pow(gamma).clamp(max=self.clamp_max)
        return diff2 * weight

    def forward(self, pred, target, batch=None):
        gp = torch.stack([_central_diff(pred, d) for d in range(3)], dim=0)
        gg = torch.stack([_central_diff(target, d) for d in range(3)], dim=0)
        return (self.lambda_edge * self._term(gp, gg, self.gamma_edge) + self.lambda_flat * self._term(gp, gg, self.gamma_flat)).mean()
