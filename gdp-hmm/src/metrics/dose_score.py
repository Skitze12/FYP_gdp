from ..utils.registry import METRICS


@METRICS.register("dose_score")
def dose_score(pred, batch, cfg):
    """Mean absolute error in Gy inside the body, restricted to the 5 Gy isodose (the challenge's Metric 1:
    "MAE masked by body", README: "masked by the 5 Gy isodose lines and body mask").

    UNVERIFIED: which dose defines the isodose (reference / prediction) is in evaluation.ipynb, which I could
    not read - set ``val.dose_score.mask_from`` after checking it. Computed on the cropped network grid, so it is
    a proxy of the official number (computed on the original grid from the exported ``*_pred.npy``)."""
    div = float(cfg.data.get("dose_div_factor", 10))
    label = batch["label"].float()
    opts = cfg.val.get("dose_score", {}) or {}
    thr = float(opts.get("threshold_gy", 5.0))
    src = str(opts.get("mask_from", "reference"))  # reference | prediction | union
    pred = pred.float()
    iso = (label * div) > thr
    if src == "prediction":
        iso = (pred * div) > thr
    elif src == "union":
        iso = iso | ((pred * div) > thr)
    mask = iso & (batch["body"] > 0.5)
    err = (pred - label).abs() * div * mask
    n = mask.flatten(1).sum(1).clamp_min(1)
    return err.flatten(1).sum(1) / n
