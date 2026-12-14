import os

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import METRICS
from ..metrics.dose_score import calibrate_semicircle_std_gy
from ..utils.postprocess import cropped2ori
from ..utils.torch_utils import autocast_ctx, to_device


def save_prediction(save_dir, case_id, pred_b, batch, b, cfg):
    """Official format (see baseline inference.py): ``<id>_pred.npy`` on the ORIGINAL grid, in Gy.
    Falls back to the cropped grid (``<id>.npy``) for datasets without ori_img_size / ori_isocenter."""
    div = float(cfg.data.get("dose_div_factor", 10))
    if bool(cfg.get("val", {}).get("mask_export_body", False)) and "body" in batch:
        pred_b = pred_b * (batch["body"][b, 0] > 0.5).to(pred_b.dtype)
    if "ori_img_size" in batch and "ori_isocenter" in batch:
        x = pred_b[None, None].float()
        in_size, out_size = list(cfg.data.in_size), list(cfg.data.out_size)
        if in_size != out_size:  # same as inference.py
            x = F.interpolate(x, size=in_size, mode="area")
        ori = batch["ori_img_size"][b].cpu().numpy().tolist()
        iso = batch["ori_isocenter"][b].cpu().numpy().tolist()
        arr = cropped2ori(x[0, 0].cpu().numpy(), ori, iso, in_size) * div
        np.save(os.path.join(save_dir, f"{case_id}_pred.npy"), arr.astype(np.float32))
    else:
        np.save(os.path.join(save_dir, f"{case_id}.npy"), (pred_b.float() * div).cpu().numpy().astype(np.float16))


_TTA_VIEWS = {
    "none": ((),),
    "false": ((),),
    "flip_w": ((), (-1,)),
    "flip_h": ((), (-2,)),
    "flip_hw2": ((), (-2, -1)),
    "flip_hw": ((), (-2,), (-1,), (-2, -1)),
}
_TTA_FLIP_KEYS = (
    "data", "body", "beam_plate", "angle_plate", "ptv_lvl", "oar_idx", "oar_bits",
    "custom_oar_roles", "custom_oar_masks", "ptv", "oar",
)


def _parse_tta_views(tta):
    if tta is None or tta is False:
        return _TTA_VIEWS["none"]
    key = "flip_hw" if tta is True else str(tta).strip().lower()
    if key not in _TTA_VIEWS:
        raise ValueError(f"Unknown TTA mode '{tta}'. Expected one of {sorted(_TTA_VIEWS)}")
    return _TTA_VIEWS[key]


def _flip_batch(batch, dims):
    if not dims:
        return batch
    ref_hw = batch["data"].shape[-2:] if isinstance(batch.get("data"), torch.Tensor) else None
    flipped = dict(batch)
    for k in _TTA_FLIP_KEYS:
        v = batch.get(k)
        if torch.is_tensor(v) and v.ndim >= 4 and (ref_hw is None or v.shape[-2:] == ref_hw):
            flipped[k] = torch.flip(v, dims=dims)
    return flipped


def _forward_with_tta(model, batch, device, amp, views):
    if len(views) == 1 and not views[0]:
        with autocast_ctx(device, amp):
            return model(batch)

    acc = {}
    pred_sq_sum = None
    unc_sig_sq_sum = None
    first_out = None
    inv_n = 1.0 / float(len(views))
    for dims in views:
        b_view = _flip_batch(batch, dims)
        with autocast_ctx(device, amp):
            o = model(b_view)
        if not isinstance(o, dict):
            o = {"pred": o}
        if first_out is None:
            first_out = dict(o)
        for k, v in o.items():
            if not torch.is_tensor(v):
                continue
            if k == "pred" or k.startswith("pred_") or k in ("unc_map", "unc_psi", "unc_sigma"):
                vt = torch.flip(v.float(), dims=dims) if (dims and v.ndim >= 4) else v.float()
                if k == "unc_sigma":
                    v2 = vt.square()
                    unc_sig_sq_sum = v2 if unc_sig_sq_sum is None else (unc_sig_sq_sum + v2)
                else:
                    acc[k] = vt if k not in acc else (acc[k] + vt)
                    if k == "pred":
                        p2 = vt.square()
                        pred_sq_sum = p2 if pred_sq_sum is None else (pred_sq_sum + p2)

    merged = dict(first_out)
    for k, v_sum in acc.items():
        merged[k] = v_sum * inv_n
    # Exact Law of Total Variance across TTA views for direct Laplacian scale head: sqrt(E[sigma^2] + Var(pred))
    if unc_sig_sq_sum is not None:
        alea2 = unc_sig_sq_sum * inv_n
        epi2 = (pred_sq_sum * inv_n - merged["pred"].square()).clamp_min(0.0) if pred_sq_sum is not None else 0.0
        merged["unc_sigma"] = torch.sqrt((alea2 + epi2).clamp_min(0.0))
    # Exact Jensen total uncertainty: averaging semicircle vectors Psi_hat across views captures aleatoric + view epistemic variance
    if "unc_psi" in merged and merged["unc_psi"].ndim == 5 and merged["unc_psi"].shape[1] == 2:
        psi = merged["unc_psi"]
        merged["unc_map"] = (1.0 - (psi[:, 0:1].square() + psi[:, 1:2].square())).clamp(0.0, 1.0)
    return merged


@torch.no_grad()
def evaluate(model, loader, cfg, device, metric_names, loss_fn=None, amp="none", limit_batches=None, save_dir=None, tta=None):
    """Runs ``model`` over ``loader`` and returns ``{'mean': {metric: value}, 'cases': [per-case dicts]}``.

    The same function is used for validation during training and by test.py (and therefore for
    every third-party adapter), so numbers are directly comparable.
    """
    model.eval()
    metric_fns = {n: METRICS.get(n) for n in metric_names}
    if tta is None:
        tta = (cfg.get("val", {}) or {}).get("tta", "none")
    views = _parse_tta_views(tta)

    cases, loss_sum, n_cases = [], 0.0, 0
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= int(limit_batches):
            break
        batch = to_device(batch, device)
        out = _forward_with_tta(model, batch, device, amp, views)
        pred = out["pred"].float()
        bsz = pred.shape[0]
        batch_eval = {**batch, "_out": out}
        vals = {n: fn(pred, batch_eval, cfg).detach().cpu() for n, fn in metric_fns.items()}
        if loss_fn is not None:
            loss, _ = loss_fn(out, batch)
            loss_sum += float(loss) * bsz
        ids = batch["id"]
        unc_to_save = None
        if save_dir:
            if out.get("unc_std_gy") is not None:
                unc_to_save = out["unc_std_gy"].float().clamp_min(0.0)
            elif out.get("unc_sigma") is not None:
                div = float(cfg.data.get("dose_div_factor", 10))
                unc_to_save = out["unc_sigma"].float().clamp_min(0.0) * div
            elif out.get("unc_map") is not None:
                val_cfg = cfg.get("val", {}) or {}
                opts_u = val_cfg.get("uncertainty", {}) or {}
                if bool(opts_u.get("calibrate_jacobian", True)):
                    mparams = (cfg.get("model", {}) or {}).get("params", {}) or {}
                    gamma = float(opts_u.get("gamma", mparams.get("unc_gamma", 5.0)))
                    div = float(cfg.data.get("dose_div_factor", 10))
                    unc_to_save = calibrate_semicircle_std_gy(out["unc_map"], pred, gamma=gamma, div=div)
                else:
                    unc_to_save = out["unc_map"].float()
        for b in range(bsz):
            row = {"id": ids[b]}
            row.update({n: float(v[b]) for n, v in vals.items()})
            cases.append(row)
            if save_dir:
                save_prediction(save_dir, ids[b], pred[b, 0], batch, b, cfg)
                if unc_to_save is not None:
                    np.save(
                        os.path.join(save_dir, f"{ids[b]}_unc.npy"),
                        unc_to_save[b, 0].detach().float().cpu().numpy().astype(np.float16),
                    )
        n_cases += bsz

    mean = {}
    if cases:
        for n in metric_names:
            arr = np.asarray([c[n] for c in cases], dtype=np.float64)
            finite = arr[np.isfinite(arr)]
            mean[n] = float(finite.mean()) if finite.size else float("nan")
    if loss_fn is not None and n_cases:
        mean["loss"] = loss_sum / n_cases
    return {"mean": mean, "cases": cases}
