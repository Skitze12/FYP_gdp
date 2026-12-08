import os

import numpy as np
import torch
import torch.nn.functional as F

from ..metrics import METRICS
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


@torch.no_grad()
def evaluate(model, loader, cfg, device, metric_names, loss_fn=None, amp="none", limit_batches=None, save_dir=None):
    """Runs ``model`` over ``loader`` and returns ``{'mean': {metric: value}, 'cases': [per-case dicts]}``.

    The same function is used for validation during training and by test.py (and therefore for
    every third-party adapter), so numbers are directly comparable.
    """
    model.eval()
    metric_fns = {n: METRICS.get(n) for n in metric_names}
    cases, loss_sum, n_cases = [], 0.0, 0
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    for i, batch in enumerate(loader):
        if limit_batches is not None and i >= int(limit_batches):
            break
        batch = to_device(batch, device)
        with autocast_ctx(device, amp):
            out = model(batch)
        pred = out["pred"].float()
        bsz = pred.shape[0]
        batch_eval = {**batch, "_out": out}
        vals = {n: fn(pred, batch_eval, cfg).detach().cpu() for n, fn in metric_fns.items()}
        if loss_fn is not None:
            loss, _ = loss_fn(out, batch)
            loss_sum += float(loss) * bsz
        ids = batch["id"]
        unc_map = out.get("unc_map")
        for b in range(bsz):
            row = {"id": ids[b]}
            row.update({n: float(v[b]) for n, v in vals.items()})
            cases.append(row)
            if save_dir:
                save_prediction(save_dir, ids[b], pred[b, 0], batch, b, cfg)
                if unc_map is not None:
                    np.save(
                        os.path.join(save_dir, f"{ids[b]}_unc.npy"),
                        unc_map[b, 0].detach().float().cpu().numpy().astype(np.float16),
                    )
        n_cases += bsz

    mean = {n: float(np.mean([c[n] for c in cases])) for n in metric_names} if cases else {}
    if loss_fn is not None and n_cases:
        mean["loss"] = loss_sum / n_cases
    return {"mean": mean, "cases": cases}
