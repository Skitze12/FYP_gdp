from ..utils.registry import METRICS


@METRICS.register("plan_quality")
def plan_quality(pred, batch, cfg):
    """Second challenge metric: plan-quality scorecard. Per the AAPM challenge page it is computed by the
    ORGANIZERS after re-planning with the predicted dose in Varian Eclipse, so it cannot be reproduced
    exactly offline. The only local option is a DVH-criteria proxy (the scorecard definition is in
    evaluation.ipynb / Gao et al. arXiv:2501.11803) - port that here if you want a local surrogate.
    Until then requesting it raises, so a run never silently reports a fake number.
    """
    raise NotImplementedError("plan_quality: port the scorecard from evaluation.ipynb (see docstring)")
