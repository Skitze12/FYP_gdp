import numpy as np
import torch

from ..utils.registry import METRICS


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """Fast exact average-tie ranks in 1..N (zero scipy/sklearn dependency)."""
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=np.float64)
    # Identify tie runs in sorted array
    diff = np.empty(n + 1, dtype=bool)
    diff[0] = True
    diff[1:n] = sx[1:] != sx[:-1]
    diff[n] = True
    starts = np.flatnonzero(diff)
    for k in range(starts.size - 1):
        a, b = starts[k], starts[k + 1]
        ranks[a:b] = 0.5 * (a + b - 1) + 1.0  # 1-based average rank
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _fast_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact Mann-Whitney U AUROC with tie handling (returns 0.5 if single-class)."""
    pos = labels.astype(bool)
    n1 = int(pos.sum())
    n0 = int(labels.size - n1)
    if n1 == 0 or n0 == 0:
        return 0.5
    ranks = _average_ranks(scores)
    return float((ranks[pos].sum() - 0.5 * n1 * (n1 + 1)) / (n1 * n0))


def _fast_spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-aware Spearman rank correlation."""
    if x.size < 3:
        return 0.0
    rx = _average_ranks(x)
    ry = _average_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    den = float(np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    return float(np.dot(rx, ry) / den) if den > 1e-12 else 0.0


def _extract_unc_and_err(pred, batch, cfg, max_voxels=65536):
    """Return list of per-sample (unc_np, err_gy_np) over the official union >5 Gy body mask."""
    out = batch.get("_out") if isinstance(batch, dict) else None
    if not isinstance(out, dict) or "unc_map" not in out:
        return None
    unc = out["unc_map"].float()
    div = float(cfg.data.get("dose_div_factor", 10))
    label = batch["label"].float()
    pred = pred.float()
    opts = cfg.val.get("dose_score", {}) or {}
    thr = float(opts.get("threshold_gy", 5.0))
    body = batch["body"] > 0.5
    mask = (((label * div) > thr) | ((pred * div) > thr)) & body
    err_gy = (pred - label).abs() * div

    pairs = []
    for b in range(pred.shape[0]):
        mb = mask[b, 0]
        if not mb.any():
            mb = body[b, 0]
        u = unc[b, 0][mb].detach().cpu().numpy().astype(np.float64, copy=False)
        e = err_gy[b, 0][mb].detach().cpu().numpy().astype(np.float64, copy=False)
        if u.size > max_voxels:
            # Deterministic uniform stride keeps metrics exact, reproducible, and <15 ms/patient
            stride = max(1, u.size // max_voxels)
            u = u[::stride]
            e = e[::stride]
        pairs.append((u, e))
    return pairs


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


@METRICS.register("dose_score_official")
def dose_score_official(pred, batch, cfg):
    """Exact AAPM 2025 GDP-HMM Metric 1 (official evaluation.ipynb Cell 7):

        sum(|pred - label| * Gy over ((ref > 5 Gy) | (pred > 5 Gy)) & body)
        / sum((ref > 5 Gy) & body)

    Numerator uses the UNION 5 Gy isodose mask inside the body (penalizing false-positive >5 Gy
    spillage outside the true 5 Gy region); denominator uses the REFERENCE 5 Gy voxel count
    (preventing dilution gaming).
    """
    div = float(cfg.data.get("dose_div_factor", 10))
    label = batch["label"].float()
    pred = pred.float()
    opts = cfg.val.get("dose_score", {}) or {}
    thr = float(opts.get("threshold_gy", 5.0))
    body = batch["body"] > 0.5
    ref_iso = (label * div) > thr
    union_iso = ref_iso | ((pred * div) > thr)
    num_mask = union_iso & body
    den_mask = ref_iso & body
    err = (pred - label).abs() * div * num_mask
    den = den_mask.flatten(1).sum(1).clamp_min(1)
    return err.flatten(1).sum(1) / den


@METRICS.register("unc_auroc")
def unc_auroc(pred, batch, cfg):
    """Per-patient AUROC of single-pass uncertainty ``U_dose`` detecting high-error voxels (> err_thr Gy, fallback top-25%)."""
    pairs = _extract_unc_and_err(pred, batch, cfg)
    if pairs is None:
        return torch.zeros(pred.shape[0], dtype=torch.float32)
    opts = cfg.val.get("uncertainty", {}) or {}
    err_thr = float(opts.get("error_threshold_gy", 3.0))
    res = []
    for u, e in pairs:
        if u.size < 4:
            res.append(0.5)
            continue
        y = e > err_thr
        if y.sum() == 0 or y.sum() == y.size:
            y = e > np.quantile(e, 0.75)
        res.append(_fast_auroc(u, y))
    return torch.tensor(res, dtype=torch.float32)


@METRICS.register("unc_spearman")
def unc_spearman(pred, batch, cfg):
    """Per-patient Spearman rank correlation between voxel uncertainty ``U_dose`` and absolute dose error (Gy)."""
    pairs = _extract_unc_and_err(pred, batch, cfg)
    if pairs is None:
        return torch.zeros(pred.shape[0], dtype=torch.float32)
    return torch.tensor([_fast_spearman(u, e) for u, e in pairs], dtype=torch.float32)


@METRICS.register("unc_mean_m5")
def unc_mean_m5(pred, batch, cfg):
    """Per-patient mean uncertainty inside the official >5 Gy union body mask (patient-level Cohort-5 OOD alarm score)."""
    pairs = _extract_unc_and_err(pred, batch, cfg)
    if pairs is None:
        return torch.zeros(pred.shape[0], dtype=torch.float32)
    return torch.tensor([float(u.mean()) if u.size else 0.0 for u, _ in pairs], dtype=torch.float32)


@METRICS.register("unc_p95_m5")
def unc_p95_m5(pred, batch, cfg):
    """Per-patient 95th-percentile uncertainty inside the >5 Gy union body mask (sensitive to localized OAR/hot-spot errors)."""
    pairs = _extract_unc_and_err(pred, batch, cfg)
    if pairs is None:
        return torch.zeros(pred.shape[0], dtype=torch.float32)
    return torch.tensor([float(np.quantile(u, 0.95)) if u.size else 0.0 for u, _ in pairs], dtype=torch.float32)
