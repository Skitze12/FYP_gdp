"""Model contract:  ``forward(batch: dict) -> dict`` with at least ``{"pred": Tensor[B,1,D,H,W]}``.

Extra outputs named ``pred_*`` get the same activation/scale as ``pred`` and can be used in losses
(``key: pred_coarse``). Any other key is passed through untouched.
Constructor receives ``in_channels`` (inferred from the data) and ``out_channels`` plus ``model.params``.

build_model also reads cfg.head (act_sigmoid / act, scale_out, mask_output, init_output_mean) and cfg.data.oar_mode: with ``onehot`` the network is built with
n_oar_classes - 1 extra input channels and wrapped so that the one-hot OAR channels are created on the GPU from batch['oar_idx'].
"""
import inspect

from ..utils.registry import MODELS, import_submodules
from .head import ModelWithHead, OneHotOAR

import_submodules(__name__)


def build_model(cfg, in_channels):
    params = dict(cfg.model.get("params", {}) or {})
    data = cfg.get("data", {}) or {}
    onehot = str(data.get("oar_mode", "ordinal")).lower() == "onehot"
    n_classes = int(data.get("n_oar_classes", 30))
    extra = (n_classes - 1) if onehot else 0
    params.setdefault("in_channels", in_channels + extra)
    params.setdefault("out_channels", 1)
    cls = MODELS.get(cfg.model.name)
    if onehot:
        # OneHotOAR expands channel 2 (oar) -> n_classes channels, shifting body (3->3+extra), ct (4->4+extra), beam (5->5+extra)
        sig = inspect.signature(cls.__init__)
        if "anat_channels" in sig.parameters:
            params["anat_channels"] = int(params.get("anat_channels", 5)) + extra
        if "body_channel" in sig.parameters:
            params.setdefault("body_channel", 3 + extra)
        if "beam_channel" in sig.parameters:
            params.setdefault("beam_channel", 5 + extra)
    net = cls(**params)
    if onehot:
        net = OneHotOAR(net, n_classes)
    head = cfg.get("head", {}) or {}
    return ModelWithHead(net, bool(head.get("act_sigmoid", True)), float(head.get("scale_out", 1.0)),
                         mask_output=bool(head.get("mask_output", False)), init_output_mean=head.get("init_output_mean", None),
                         act=head.get("act", None))
