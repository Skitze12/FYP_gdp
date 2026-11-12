"""U-Net with one shared encoder and one decoder + output head per site (registered as ``unet3d_sitedec``).

Each sample is sent through the decoder of its own site: index 0 = head and neck, index 1 = lung, taken from ``batch['cond'][:, 2]``
(cond = [isVMAT, site_HaN, site_Lung, ...]; the cached dataset returns it). Samples of one site are decoded together, so a batch that holds only one
site simply leaves the other decoder untouched. Constructor arguments are those of ``unet3d`` plus ``n_sites`` (2).
"""
import torch
import torch.nn as nn

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .base_u_net import ConvBlock


@MODELS.register("unet3d_sitedec")
class UNet3DSiteDecoders(nn.Module):
    def __init__(self, in_channels, out_channels=1, base_channels=16, depth=4, norm="instance", dropout=0.0,
                 max_channels=320, n_sites=2, **_unused):
        super().__init__()
        self.depth, self.n_sites = depth, int(n_sites)
        ch = [min(base_channels * 2**i, max_channels) for i in range(depth + 1)]
        self.enc = nn.ModuleList([ConvBlock(in_channels, ch[0], norm, dropout)] + [ConvBlock(ch[i], ch[i + 1], norm, dropout) for i in range(depth)])
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
                                 for _ in range(self.n_sites)])
        self.dec = nn.ModuleList([nn.ModuleList([ConvBlock(ch[i] * 2, ch[i], norm) for i in reversed(range(depth))])
                                  for _ in range(self.n_sites)])
        self.head = nn.ModuleList([nn.Conv3d(ch[0], out_channels, 1) for _ in range(self.n_sites)])

    def forward(self, batch):
        if not isinstance(batch, dict) or "cond" not in batch:
            raise KeyError("unet3d_sitedec needs batch['cond'] (the cached dataset returns it)")
        x = batch["data"]
        site = (batch["cond"][:, 2] > 0.5).long().clamp(max=self.n_sites - 1)      # 0 = head and neck, 1 = lung
        x, size = pad_to_multiple(x, 2**self.depth)
        skips = []
        for blk in self.enc[:-1]:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        bottleneck = self.enc[-1](x)
        out = None
        for k in range(self.n_sites):
            idx = (site == k).nonzero(as_tuple=True)[0]
            if idx.numel() == 0:
                continue
            y = bottleneck[idx]
            for up, dec, skip in zip(self.up[k], self.dec[k], reversed(skips)):
                y = dec(torch.cat([skip[idx], up(y)], dim=1))
            y = self.head[k](y)
            if out is None:
                out = y.new_zeros((x.shape[0],) + tuple(y.shape[1:]))
            out = out.index_copy(0, idx, y)
        return {"pred": crop_to(out, size)}
