"""Template adapter for a top solution (copy to e.g. top1_yasin.py and fill in).

1. Make the solution importable (``sys.path.insert(0, 'third_party/top_solutions/Top1_ID2695_Yasin')``).
2. Build their network and load THEIR weights inside __init__ (so ``test.py --ckpt none`` works).
3. In forward(), convert our batch (batch['data'], batch['prompt'], ...) into whatever they expect and
   return {"pred": dose} in OUR units: dose / data.dose_div_factor, shape [B,1,D,H,W], already
   activated (the adapter is NOT passed through sigmoid: set ``head: {act_sigmoid: false, scale_out: 1.0}``
   in the evaluation config).
If their preprocessing differs from ours (cropping, normalisation) do the conversion here and document it.
"""
import torch.nn as nn

from ...utils.registry import MODELS


@MODELS.register("top1_template")
class Top1Adapter(nn.Module):
    def __init__(self, in_channels, out_channels=1, weights=None, **_unused):
        super().__init__()
        raise NotImplementedError("fill in the adapter for the solution you want to evaluate")

    def forward(self, batch):
        raise NotImplementedError
