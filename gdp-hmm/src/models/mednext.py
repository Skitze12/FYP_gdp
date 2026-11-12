import torch.nn as nn

from ..utils.registry import MODELS


@MODELS.register("mednext")
class MedNeXtWrapper(nn.Module):
    """The organizers' baseline backbone (MedNeXt). Needs the ``nnunet_mednext`` package:
    ``pip install -e third_party/gdp_hmm_baseline/mednext``  (or the MIC-DKFZ/MedNeXt repo)."""

    def __init__(self, in_channels, out_channels=1, model_id="S", kernel_size=3, deep_supervision=False, **_unused):
        super().__init__()
        try:
            from nnunet_mednext import create_mednext_v1
        except ImportError as e:
            raise ImportError("nnunet_mednext not installed: pip install -e third_party/gdp_hmm_baseline/mednext") from e
        self.net = create_mednext_v1(
            num_input_channels=in_channels,
            num_classes=out_channels,
            model_id=model_id,
            kernel_size=kernel_size,
            deep_supervision=deep_supervision,
        )

    def forward(self, batch):
        out = self.net(batch["data"] if isinstance(batch, dict) else batch)
        if isinstance(out, (list, tuple)):  # deep supervision: first = full resolution
            return {"pred": out[0], "aux_deep_supervision": list(out[1:])}
        return {"pred": out}
