"""Clinical & complex-frequency losses for FYP-2 HCF-Net3D:

- ``official_metric1``: exact AAPM 2025 GDP-HMM Metric 1 (evaluation.ipynb Cell 7 / Top-4 PVmed):
      mean_b [ sum(|pred - target| * union_5Gy_body) / sum(ref_5Gy_body) ]
- ``geud_moment``: numerically stable generalized Equivalent Uniform Dose (gEUD) p-norm moments
      (n-th root of mean(d^n), scale-normalized for overflow/gradient safety) over Body, PTV levels, and OARs.
- ``complex_fft``: body-masked 3D real-to-complex Fourier loss (Charbonnier complex L1 capturing joint
      amplitude+phase + log1p-magnitude L1 equalizing low-frequency scatter and high-frequency PTV penumbra).
"""
import torch
import torch.nn as nn

from ..utils.registry import LOSSES


@LOSSES.register("official_metric1")
class OfficialMetric1Loss(nn.Module):
    """Differentiable surrogate of exact official Challenge Metric 1 (in network units = Gy / dose_div).

    Numerator integrates |pred - target| over ((target > thr) | (pred > thr)) & (body > 0.5);
    denominator divides by the reference mask count ((target > thr) & (body > 0.5)).
    """

    def __init__(self, threshold=0.5, **_unused):
        super().__init__()
        self.threshold = float(threshold)

    def forward(self, pred, target, batch):
        pred = pred.float()
        target = target.float()
        body_raw = batch["body"]
        if pred.shape[-3:] != target.shape[-3:]:
            # Native multi-scale deep supervision (/2, /4): downsample target & body to pred's grid (8x-64x faster!)
            target = torch.nn.functional.adaptive_avg_pool3d(target, pred.shape[-3:])
            body = torch.nn.functional.adaptive_avg_pool3d(body_raw.float(), pred.shape[-3:]) > 0.5
        else:
            body = body_raw > 0.5
        ref_mask = (target > self.threshold) & body
        union_mask = ((target > self.threshold) | (pred > self.threshold)) & body
        err = (pred - target).abs() * union_mask.to(pred.dtype)
        den = ref_mask.flatten(1).sum(1).clamp_min(1.0)
        return (err.flatten(1).sum(1) / den).mean()


@LOSSES.register("geud_moment")
class GEUDMomentLoss(nn.Module):
    """Per-sample, per-structure generalized EUD moment matching: |gEUD_n(pred) - gEUD_n(target)|.

    Using scaled p-norms ``scale * (mean(((clamp(d, 0) / scale) + eps)^n))^(1/n)`` keeps every
    moment strictly in linear dose units and eliminates raw d^10 gradient overflow.
    """

    def __init__(self, moments=(1, 2, 6), include_body=True, scale=10.0, eps=1e-4, **_unused):
        super().__init__()
        self.moments = tuple(int(m) for m in moments)
        self.include_body = bool(include_body)
        self.scale = float(scale)
        self.eps = float(eps)

    def _geud(self, vox, n):
        if n == 1:
            return vox.clamp_min(0.0).mean()
        s = vox.clamp_min(0.0) / self.scale + self.eps
        return s.pow(n).mean().pow(1.0 / n) * self.scale

    def _sample_masks(self, batch, b):
        masks = []
        if self.include_body and "body" in batch:
            masks.append(batch["body"][b, 0] > 0.5)
        if "ptv_lvl" in batch or "oar_idx" in batch:
            for key in ("ptv_lvl", "oar_idx"):
                if key not in batch:
                    continue
                m = batch[key][b]
                for v in torch.unique(m):
                    if int(v) > 0:
                        masks.append(m == v)
        else:
            # Fallback for synthetic / non-cached batches carrying stacked masks (B, C, D, H, W)
            for key in ("ptv", "oar"):
                if key not in batch:
                    continue
                m = batch[key][b]
                for c in range(m.shape[0]):
                    mc = m[c] > 0.5
                    if mc.any():
                        masks.append(mc)
        return masks

    def forward(self, pred, target, batch):
        pred = pred.float()
        target = target.float()
        losses = []
        bsz = pred.shape[0]
        for b in range(bsz):
            p_b = pred[b, 0]
            t_b = target[b, 0]
            for mask in self._sample_masks(batch, b):
                if not mask.any():
                    continue
                pv = p_b[mask]
                tv = t_b[mask]
                for n in self.moments:
                    losses.append((self._geud(pv, n) - self._geud(tv, n)).abs())
        if not losses:
            return pred.sum() * 0.0
        return torch.stack(losses).mean()


def _next_7smooth_even(n: int) -> int:
    """Smallest even integer >= n whose prime factors are all in {2, 3, 5, 7} (fast cuFFT radix kernels)."""
    m = int(n) + (int(n) % 2)
    while True:
        v = m
        for p in (2, 3, 5, 7):
            while v % p == 0:
                v //= p
        if v == 1:
            return m
        m += 2


@LOSSES.register("complex_fft")
class ComplexFFTLoss(nn.Module):
    """3D Complex Fourier Spectral Loss (explicitly computed in fp32/complex64 outside AMP autocast).

    Combines:
      1. Joint amplitude+phase Charbonnier complex L1: mean(sqrt(|F(p) - F(t)|^2 + eps))
      2. Log-magnitude spectral L1: mean(|log1p(|F(p)|) - log1p(|F(t)|)|), equalizing low-frequency
         global scatter and high-frequency PTV-to-OAR penumbra gradients.
    """

    def __init__(self, log_mag_weight=0.5, mask_body=True, high_freq_boost=0.0, smooth_pad=True, eps=1e-8, **_unused):
        super().__init__()
        self.log_mag_weight = float(log_mag_weight)
        self.mask_body = bool(mask_body)
        self.high_freq_boost = float(high_freq_boost)
        self.smooth_pad = bool(smooth_pad)
        self.eps = float(eps)

    def _radial_weight(self, shape_dhw, device, dtype):
        d, h, w_half = shape_dhw
        fz = torch.fft.fftfreq(d, device=device, dtype=dtype) * 2.0  # [-1, 1]
        fy = torch.fft.fftfreq(h, device=device, dtype=dtype) * 2.0
        fx = torch.linspace(0.0, 1.0, w_half, device=device, dtype=dtype)
        zz, yy, xx = torch.meshgrid(fz, fy, fx, indexing="ij")
        r = torch.sqrt((zz * zz + yy * yy + xx * xx) / 3.0)  # [0, 1]
        return 1.0 + self.high_freq_boost * r

    def forward(self, pred, target, batch=None):
        with torch.autocast(device_type=pred.device.type, enabled=False):
            p = pred.float()
            t = target.float()
            if self.mask_body and isinstance(batch, dict) and "body" in batch:
                body = (batch["body"] > 0.5).to(p.dtype)
                p = p * body
                t = t * body
            s_fft = tuple(_next_7smooth_even(n) for n in p.shape[-3:]) if self.smooth_pad else None
            fp = torch.fft.rfftn(p, s=s_fft, dim=(-3, -2, -1), norm="ortho")
            ft = torch.fft.rfftn(t, s=s_fft, dim=(-3, -2, -1), norm="ortho")

            diff = fp - ft
            c_err = torch.sqrt(diff.real.square() + diff.imag.square() + self.eps)
            if self.high_freq_boost > 0.0:
                w = self._radial_weight(c_err.shape[-3:], p.device, p.dtype)
                c_err = c_err * w
            loss = c_err.mean()

            if self.log_mag_weight > 0.0:
                mp = torch.sqrt(fp.real.square() + fp.imag.square() + self.eps)
                mt = torch.sqrt(ft.real.square() + ft.imag.square() + self.eps)
                mag_err = (torch.log1p(mp) - torch.log1p(mt)).abs()
                if self.high_freq_boost > 0.0:
                    mag_err = mag_err * w
                loss = loss + self.log_mag_weight * mag_err.mean()
            return loss
