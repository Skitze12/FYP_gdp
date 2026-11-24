import torch.nn as nn

from ..utils.registry import MODELS


@MODELS.register("mednext")
class MedNeXtWrapper(nn.Module):
    """The organizers' baseline backbone (MedNeXt). Needs the ``nnunet_mednext`` package:
    ``pip install -e third_party/gdp_hmm_baseline/mednext``  (or the MIC-DKFZ/MedNeXt repo).

    MedNeXt keeps many wide activations at full resolution and is far hungrier than the plain U-Net: batch 2 of 128x128x208 does not fit in 20 GB.
    Two remedies: batch 1 with gradient accumulation 2 (same effective batch; the b03 arm does this), and ``checkpoint: true``, which switches on the
    library's block-wise activation checkpointing (about 30% slower, much less memory). If the installed version has no such switch you get a clear error.
    """

    def __init__(self, in_channels, out_channels=1, model_id="S", kernel_size=3, deep_supervision=False, checkpoint=False, **_unused):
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
        if checkpoint:
            if not hasattr(self.net, "outside_block_checkpointing"):
                raise RuntimeError("model.params.checkpoint=true: this nnunet_mednext version has no `outside_block_checkpointing` switch; "
                                   "use train.batch_size=1 train.accum_steps=2 instead")
            self.net.outside_block_checkpointing = True

    def forward(self, batch):
        out = self.net(batch["data"] if isinstance(batch, dict) else batch)
        if isinstance(out, (list, tuple)):  # deep supervision: first = full resolution
            return {"pred": out[0], "aux_deep_supervision": list(out[1:])}
        return {"pred": out}
