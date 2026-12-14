import torch.nn as nn

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple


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
        x = batch["data"] if isinstance(batch, dict) else batch
        orig_size = x.shape[-3:]
        need_pad = any((s % 16) != 0 for s in orig_size)
        if need_pad:
            x, orig_size = pad_to_multiple(x, 16)
        out = self.net(x)
        if isinstance(out, (list, tuple)):  # deep supervision: first = full resolution
            p0 = crop_to(out[0], orig_size) if need_pad else out[0]
            aux_list = []
            res = {"pred": p0}
            for i, aux in enumerate(out[1:], start=1):
                if need_pad:
                    ds_sz = tuple(max(1, s // (2 ** i)) for s in orig_size)
                    aux = crop_to(aux, ds_sz)
                aux_list.append(aux)
                res[f"pred_ds{i}"] = aux
            res["aux_deep_supervision"] = aux_list
            return res
        return {"pred": crop_to(out, orig_size) if need_pad else out}
