"""Loss contract:  ``forward(pred, target, batch) -> scalar Tensor``.

Config picks any number of them, each with a weight and an optional output ``key``:

    loss:
      - {name: l1, weight: 1.0}
      - {name: gradient, weight: 0.1}
      - {name: l1, weight: 0.5, key: pred_coarse}           # supervise an auxiliary output
      - {name: weighted_l1, weight: 1.0, params: {alpha: 2.0}}
"""
from ..utils.registry import LOSSES, import_submodules

import_submodules(__name__)
from .composite import CompositeLoss  # noqa: E402


def build_loss(cfg):
    items = cfg.loss
    if isinstance(items, dict):
        items = [items]
    return CompositeLoss(items)
