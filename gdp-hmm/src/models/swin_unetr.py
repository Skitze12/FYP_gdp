import torch.nn as nn

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple


@MODELS.register("swin_unetr")
class SwinUNETRWrapper(nn.Module):
    """MONAI SwinUNETR (pip install monai). Input is padded to a multiple of 32 and cropped back."""

    def __init__(self, in_channels, out_channels=1, feature_size=24, img_size=(96, 128, 144),
                 depths=(2, 2, 2, 2), num_heads=(3, 6, 12, 24), use_checkpoint=True, drop_rate=0.0, **_unused):
        super().__init__()
        try:
            from monai.networks.nets import SwinUNETR
        except ImportError as e:
            raise ImportError("monai not installed: pip install monai") from e
        kw = dict(
            in_channels=in_channels, out_channels=out_channels, feature_size=feature_size,
            depths=tuple(depths), num_heads=tuple(num_heads), use_checkpoint=use_checkpoint, drop_rate=drop_rate,
        )
        try:
            self.net = SwinUNETR(img_size=tuple(img_size), **kw)
        except TypeError:  # newer MONAI versions dropped img_size
            self.net = SwinUNETR(**kw)

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        x, size = pad_to_multiple(x, 32)
        return {"pred": crop_to(self.net(x), size)}
