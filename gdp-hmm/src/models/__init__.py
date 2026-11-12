"""Model contract:  ``forward(batch: dict) -> dict`` with at least ``{"pred": Tensor[B,1,D,H,W]}``.

Extra outputs named ``pred_*`` get the same activation/scale as ``pred`` and can be used in losses
(``key: pred_coarse``). Any other key is passed through untouched.
Constructor receives ``in_channels`` (inferred from the data) and ``out_channels`` plus ``model.params``.

build_model also reads cfg.head (act_sigmoid / act, scale_out, mask_output, init_output_mean) and cfg.data.oar_mode: with ``onehot`` the network is built with
n_oar_classes - 1 extra input channels and wrapped so that the one-hot OAR channels are created on the GPU from batch['oar_idx'].
"""
from ..utils.registry import MODELS, import_submodules
from .head import ModelWithHead, OneHotOAR

import_submodules(__name__)


def build_model(cfg, in_channels):
    params = dict(cfg.model.get("params", {}) or {})
    data = cfg.get("data", {}) or {}
    onehot = str(data.get("oar_mode", "ordinal")).lower() == "onehot"
    n_classes = int(data.get("n_oar_classes", 30))
    params.setdefault("in_channels", in_channels + (n_classes - 1 if onehot else 0))
    params.setdefault("out_channels", 1)
    net = MODELS.get(cfg.model.name)(**params)
    if onehot:
        net = OneHotOAR(net, n_classes)
    head = cfg.get("head", {}) or {}
    return ModelWithHead(net, bool(head.get("act_sigmoid", True)), float(head.get("scale_out", 1.0)),
                         mask_output=bool(head.get("mask_output", False)), init_output_mean=head.get("init_output_mean", None),
                         act=head.get("act", None))
