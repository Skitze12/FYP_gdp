"""Metric contract: ``fn(pred, batch, cfg) -> Tensor[B]`` (one value per case, lower = better by convention).
``pred`` is the model output in network units (dose / dose_div_factor)."""
from ..utils.registry import METRICS, import_submodules

import_submodules(__name__)
