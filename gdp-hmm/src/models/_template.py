"""Template for a new model (files starting with '_' are not auto-imported: copy to e.g. fegldn.py).

Contract:
  * constructor gets in_channels, out_channels and whatever is under ``model.params`` in the YAML
  * forward(batch) -> dict; "pred" is mandatory (raw logits - the head applies sigmoid * scale_out)
  * extra outputs named ``pred_*`` share that activation and can be supervised from the loss list;
    other keys (gates, experts' features, ...) are passed through untouched

For a multi-expert network (e.g. FE-GLDN) return the final fused dose as ``pred`` and each expert as
``pred_expert0``, ``pred_expert1``, ... and add one loss entry per expert (``key: pred_expert0``) or
write a dedicated loss file under src/losses/ that reads ``out`` for gates / teacher forcing.
"""
import torch.nn as nn

from ..utils.registry import MODELS


@MODELS.register("my_model")
class MyModel(nn.Module):
    def __init__(self, in_channels, out_channels=1, width=16, **_unused):
        super().__init__()
        self.net = nn.Conv3d(in_channels, out_channels, 3, padding=1)

    def forward(self, batch):
        return {"pred": self.net(batch["data"])}
