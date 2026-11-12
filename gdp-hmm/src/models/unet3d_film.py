"""U-Net with FiLM conditioning on the technique and the site (registered as ``unet3d_film``).

Same layers as ``unet3d`` plus, after the bottleneck and after every decoder block, a per-channel scale and shift computed from the first
``cond_dims`` entries of ``batch['cond']`` (cond = [isVMAT, site_HaN, site_Lung, cohort one-hot ...], so the default 3 uses technique and site only, never the cohort).
The FiLM layers start at zero (scale 1, shift 0), so at initialisation the network is exactly the plain U-Net and any difference comes from training.
Constructor arguments are those of ``unet3d`` plus ``cond_dims``; ``model.params`` of the baseline config therefore work unchanged.
"""
import torch
import torch.nn as nn

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .base_u_net import UNet3D


@MODELS.register("unet3d_film")
class UNet3DFiLM(UNet3D):
    def __init__(self, in_channels, out_channels=1, base_channels=16, depth=4, norm="instance", dropout=0.0,
                 max_channels=320, cond_dims=3, **_unused):
        super().__init__(in_channels, out_channels, base_channels, depth, norm, dropout, max_channels)
        ch = [min(base_channels * 2**i, max_channels) for i in range(depth + 1)]
        self.cond_dims = int(cond_dims)
        sizes = [ch[depth]] + [ch[i] for i in reversed(range(depth))]          # bottleneck, then every decoder level
        self.film = nn.ModuleList([nn.Linear(self.cond_dims, 2 * c) for c in sizes])
        for lin in self.film:
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def _film(self, x, k, cond):
        gamma, beta = self.film[k](cond).chunk(2, dim=1)
        return x * (1 + gamma[:, :, None, None, None]) + beta[:, :, None, None, None]

    def forward(self, batch):
        if not isinstance(batch, dict) or "cond" not in batch:
            raise KeyError("unet3d_film needs batch['cond'] (the cached dataset returns it)")
        x = batch["data"]
        cond = batch["cond"][:, : self.cond_dims].to(x.dtype)
        x, size = pad_to_multiple(x, 2**self.depth)
        skips = []
        for blk in self.enc[:-1]:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        x = self._film(self.enc[-1](x), 0, cond)
        for k, (up, dec, skip) in enumerate(zip(self.up, self.dec, reversed(skips)), start=1):
            x = up(x)
            x = self._film(dec(torch.cat([skip, x], dim=1)), k, cond)
        return {"pred": crop_to(self.head(x), size)}
