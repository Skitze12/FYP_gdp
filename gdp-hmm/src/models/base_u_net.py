import torch
import torch.nn as nn

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple


def _norm(kind, ch):
    if kind == "instance":
        return nn.InstanceNorm3d(ch, affine=True)
    if kind == "batch":
        return nn.BatchNorm3d(ch)
    if kind == "group":
        return nn.GroupNorm(min(8, ch), ch)
    if kind == "layer":                                    # one group = normalise over all channels and voxels of a sample
        return nn.GroupNorm(1, ch)
    if kind == "none":
        return nn.Identity()
    if kind.startswith("group") and kind[5:].isdigit():    # group4, group16, group32 ...
        g = min(int(kind[5:]), ch)
        if ch % g:
            raise ValueError(f"norm '{kind}': {ch} channels are not divisible by {g} groups")
        return nn.GroupNorm(g, ch)
    raise ValueError(f"unknown norm '{kind}'")


class ConvBlock(nn.Module):
    def __init__(self, cin, cout, norm="instance", dropout=0.0):
        super().__init__()
        layers = []
        for i, (a, b) in enumerate([(cin, cout), (cout, cout)]):
            layers += [nn.Conv3d(a, b, 3, padding=1, bias=(norm == "none")), _norm(norm, b), nn.LeakyReLU(0.01, inplace=True)]
            if i == 0 and dropout > 0:
                layers.append(nn.Dropout3d(dropout))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


@MODELS.register("unet3d")
class UNet3D(nn.Module):
    """Plain 3D U-Net baseline: [conv-norm-act]x2 blocks, max-pool down, transposed-conv up, concat skips.

    Any input size is accepted (zero-padded to a multiple of 2**depth, cropped back).
    """

    def __init__(self, in_channels, out_channels=1, base_channels=16, depth=4, norm="instance",
                 dropout=0.0, max_channels=320, **_unused):
        super().__init__()
        self.depth = depth
        ch = [min(base_channels * 2**i, max_channels) for i in range(depth + 1)]
        self.enc = nn.ModuleList(
            [ConvBlock(in_channels, ch[0], norm, dropout)] + [ConvBlock(ch[i], ch[i + 1], norm, dropout) for i in range(depth)]
        )  # enc[-1] is the bottleneck
        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList([nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(depth))])
        self.dec = nn.ModuleList([ConvBlock(ch[i] * 2, ch[i], norm) for i in reversed(range(depth))])
        self.head = nn.Conv3d(ch[0], out_channels, 1)

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        x, size = pad_to_multiple(x, 2**self.depth)
        skips = []
        for blk in self.enc[:-1]:
            x = blk(x)
            skips.append(x)
            x = self.pool(x)
        x = self.enc[-1](x)
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([skip, x], dim=1))
        return {"pred": crop_to(self.head(x), size)}
