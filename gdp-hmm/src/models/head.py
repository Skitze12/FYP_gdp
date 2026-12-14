import math

import torch
import torch.nn as nn


# Exact site-aware QUANTEC/RTOG biological role bit-indices (0-based bit = OAR index - 1)
# HaN (1..30): Serial={Cochlea L/R, Eyes, Lens L/R, OpticNerve L/R, Chiasm, BrachialPlexus, BrainStem_03, Trachea, Mandible, SpinalCord_05}
#              Parallel={Lacrimal, Brain, Esophagus, Lips, Lungs, Larynx, OCavity, Parotid*, PharConst, Submand*, Thyroid}
#              Ring/Avoid={Posterior_Neck, Shoulders}
HAN_SERIAL_BITS = (0, 1, 2, 3, 4, 5, 6, 7, 9, 11, 15, 19, 29)
HAN_PARALLEL_BITS = (8, 10, 12, 13, 14, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28)
HAN_RING_BITS = (16, 17)
# Lung (10..19 -> bits 9..18): Serial={SpinalCord, LAD, BrachialPlexus, GreatVessels, Trachea}
#                              Parallel={Total Lung-GTV, Heart, Esophagus}
#                              Ring/Avoid={PTV_Ring.3-2, Body_Ring0-3}
LUNG_SERIAL_BITS = (11, 13, 15, 16, 17)
LUNG_PARALLEL_BITS = (10, 12, 14)
LUNG_RING_BITS = (9, 18)


def _bitmask_int(bits) -> int:
    m = 0
    for b in bits:
        m |= 1 << int(b)
    return m


HAN_SERIAL_MASK = _bitmask_int(HAN_SERIAL_BITS)
HAN_PARALLEL_MASK = _bitmask_int(HAN_PARALLEL_BITS)
HAN_RING_MASK = _bitmask_int(HAN_RING_BITS)
LUNG_SERIAL_MASK = _bitmask_int(LUNG_SERIAL_BITS)
LUNG_PARALLEL_MASK = _bitmask_int(LUNG_PARALLEL_BITS)
LUNG_RING_MASK = _bitmask_int(LUNG_RING_BITS)


class OneHotOAR(nn.Module):
    """Replaces channel 2 (ordinal OAR) on GPU with 30 binary OAR channels + optional 4 Open-Set Biological Role channels.

    Upgrades over single-winner ``oar_idx``:
      1. Lossless overlapping bitmask unpacking: if ``batch['oar_bits']`` (int32 bitmask, bits 0..29) is provided,
         unpacks ALL overlapping OARs & helper rings simultaneously (0% erasure of PTV_Ring.3-2 / Heart / Lung!).
         Gracefully falls back to ``batch['oar_idx']`` when ``oar_bits`` is absent.
      2. Open-Set Biological Role channels (``open_set_roles=True`` -> +4 channels):
         ``[serial_critical, parallel_mean, avoid_ring, overlap_count]``. At clinical deployment, any brand-new unseen
         organ (e.g., Pacemaker, Hippocampus, Kidney, custom Avoid_Zone) passed via ``batch['custom_oar_roles']``
         (B, 3, D, H, W) merges seamlessly into these role channels!
      3. Per-organ ID dropout during training (``oar_id_dropout=0.15``): randomly hides 15% of specific organ-ID
         channels while keeping their universal biological-role channel ON, explicitly teaching zero-shot sparing of
         unseen institutional contours!
    """

    N_ROLE_CHANNELS = 4

    def __init__(self, net, n_classes=30, channel=2, open_set_roles=False, oar_id_dropout=0.0):
        super().__init__()
        self.net = net
        self.n_classes = int(n_classes)
        self.channel = int(channel)
        self.open_set_roles = bool(open_set_roles)
        self.oar_id_dropout = float(oar_id_dropout)
        self.register_buffer("_bit_masks", (1 << torch.arange(self.n_classes, dtype=torch.int32)).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer("_class_ids", torch.arange(1, self.n_classes + 1, dtype=torch.long).view(1, -1, 1, 1, 1), persistent=False)
        self.register_buffer(
            "_han_role_masks",
            torch.tensor([HAN_SERIAL_MASK, HAN_PARALLEL_MASK, HAN_RING_MASK], dtype=torch.int32).view(1, 3),
            persistent=False,
        )
        self.register_buffer(
            "_lung_role_masks",
            torch.tensor([LUNG_SERIAL_MASK, LUNG_PARALLEL_MASK, LUNG_RING_MASK], dtype=torch.int32).view(1, 3),
            persistent=False,
        )

    @staticmethod
    def _is_lung_mask(batch, bsz, device):
        """Return bool tensor (B,) indicating Lung site (True) vs HaN site (False)."""
        if isinstance(batch, dict) and "cond" in batch:
            cond = batch["cond"].to(device=device)
            if cond.ndim == 2 and cond.shape[1] >= 3:
                return cond[:, 2] > 0.5
        if isinstance(batch, dict) and "prompt" in batch:
            pr = batch["prompt"].to(device=device)
            if pr.ndim == 2 and pr.shape[1] >= 3:
                return pr[:, 2] >= 1.5
        return torch.zeros(bsz, device=device, dtype=torch.bool)

    def forward(self, batch):
        x = batch["data"]
        dev = x.device
        bsz = x.shape[0]
        if "oar_bits" in batch and batch["oar_bits"] is not None:
            bits = batch["oar_bits"].to(device=dev, dtype=torch.int32)
            if bits.ndim == 4:
                bits = bits.unsqueeze(1)
            onehot = ((bits & self._bit_masks) != 0).to(x.dtype)
        else:
            idx = batch["oar_idx"].to(device=dev, dtype=torch.long)
            if idx.ndim == 4:
                idx = idx.unsqueeze(1)
            onehot = (idx == self._class_ids).to(x.dtype)
            # Also synthesize int32 bitmask if open_set_roles requested without oar_bits
            bits = None

        extra_parts = [onehot]
        if self.open_set_roles:
            is_lung = self._is_lung_mask(batch, bsz, dev)
            if bits is not None:
                role_m = torch.where(is_lung.view(bsz, 1), self._lung_role_masks, self._han_role_masks).view(bsz, 3, 1, 1, 1)
                roles3 = ((bits & role_m) != 0).to(x.dtype)
                c_ser, c_par, c_rng = roles3[:, 0:1], roles3[:, 1:2], roles3[:, 2:3]
            else:
                oh_f = onehot
                c_ser = torch.where(
                    is_lung.view(bsz, 1, 1, 1, 1),
                    oh_f[:, list(LUNG_SERIAL_BITS)].amax(dim=1, keepdim=True),
                    oh_f[:, list(HAN_SERIAL_BITS)].amax(dim=1, keepdim=True),
                )
                c_par = torch.where(
                    is_lung.view(bsz, 1, 1, 1, 1),
                    oh_f[:, list(LUNG_PARALLEL_BITS)].amax(dim=1, keepdim=True),
                    oh_f[:, list(HAN_PARALLEL_BITS)].amax(dim=1, keepdim=True),
                )
                c_rng = torch.where(
                    is_lung.view(bsz, 1, 1, 1, 1),
                    oh_f[:, list(LUNG_RING_BITS)].amax(dim=1, keepdim=True),
                    oh_f[:, list(HAN_RING_BITS)].amax(dim=1, keepdim=True),
                )
            overlap_cnt = onehot.sum(dim=1, keepdim=True)
            # Merge any deployment-time unseen institutional organs:
            # supports either explicit batch['custom_oar_roles'] (B, 3, D, H, W) OR unified
            # batch['custom_oar_masks'] (B, K_new, D, H, W) + batch['custom_oar_role_ids'] (K_new in {0,1,2})!
            custom = batch.get("custom_oar_roles") if isinstance(batch, dict) else None
            if custom is not None:
                cu = (custom.to(device=dev) > 0.5).to(x.dtype)
                c_ser = torch.maximum(c_ser, cu[:, 0:1])
                c_par = torch.maximum(c_par, cu[:, 1:2])
                c_rng = torch.maximum(c_rng, cu[:, 2:3])
                overlap_cnt = overlap_cnt + cu.sum(dim=1, keepdim=True)
            elif isinstance(batch, dict) and batch.get("custom_oar_masks") is not None:
                cm = batch["custom_oar_masks"].to(device=dev)
                if cm.ndim == 4:
                    cm = cm.unsqueeze(1)
                cm_b = (cm > 0.5).to(x.dtype)
                k_new = cm_b.shape[1]
                rids = batch.get("custom_oar_role_ids")
                if rids is not None:
                    rids_list = [max(0, min(2, int(v))) for v in torch.as_tensor(rids).reshape(-1).tolist()[:k_new]]
                else:
                    rids_list = [0] * k_new  # Conservative default: Serial Critical
                for j, rid in enumerate(rids_list):
                    mj = cm_b[:, j : j + 1]
                    if rid == 0:
                        c_ser = torch.maximum(c_ser, mj)
                    elif rid == 1:
                        c_par = torch.maximum(c_par, mj)
                    else:
                        c_rng = torch.maximum(c_rng, mj)
                overlap_cnt = overlap_cnt + cm_b.sum(dim=1, keepdim=True)
            roles = torch.cat([c_ser, c_par, c_rng, (overlap_cnt * 0.25).clamp(0.0, 2.0)], dim=1)

            # During training: randomly drop specific organ-ID channels while keeping universal role channels ON!
            if self.training and self.oar_id_dropout > 0.0:
                keep = (torch.rand((bsz, self.n_classes, 1, 1, 1), device=dev) >= self.oar_id_dropout).to(x.dtype)
                onehot = onehot * keep
                extra_parts = [onehot, roles]
            else:
                extra_parts = [onehot, roles]

        b = dict(batch)
        b["data"] = torch.cat([x[:, : self.channel], *extra_parts, x[:, self.channel + 1:]], dim=1)
        return self.net(b)


class ModelWithHead(nn.Module):
    """Wraps any registered model and applies the output activation of the baseline.

    Baseline behaviour (unchanged by default): pred = sigmoid(raw) * scale_out        (head.act_sigmoid / head.scale_out)
    Applied to every output called ``pred`` or ``pred_*`` (auxiliary predictions live in the same units as the final one).

    Optional changes, all OFF by default so the baseline is untouched:
      act               (head.act: relu)               output activation: sigmoid (default, baseline) | relu | linear. With relu/linear set head.scale_out: 1.0, so the
                                                       output stays in network units (dose / dose_div_factor); sigmoid keeps the cap scale_out.
      mask_output       (head.mask_output: true)       multiply the prediction by batch['body']; the target is exactly 0 outside the body (61% of the crop)
      init_output_mean  (head.init_output_mean: 0.86)  set the bias of the single-channel output convolution(s) so that the INITIAL prediction equals this
                                                       value in network units (dose / dose_div_factor). Without it a sigmoid head starts at scale_out / 2.
    """

    def __init__(self, net, act_sigmoid=True, scale_out=1.0, mask_output=False, init_output_mean=None, act=None):
        super().__init__()
        self.net = net
        if act is None:                                      # old interface: act_sigmoid True/False
            act = "sigmoid" if act_sigmoid else "linear"
        act = str(act).lower()
        if act not in ("sigmoid", "relu", "softplus", "linear"):
            raise ValueError(f"head.act must be sigmoid, relu, softplus or linear, got '{act}'")
        self.act = act
        act_sigmoid = act == "sigmoid"
        self.act_sigmoid = act_sigmoid
        self.scale_out = scale_out
        self.mask_output = mask_output
        if init_output_mean is not None:
            self.init_output_bias(float(init_output_mean))

    def init_output_bias(self, mean):
        frac = mean / self.scale_out
        if self.act_sigmoid:
            if not 0.0 < frac < 1.0:
                raise ValueError(f"init_output_mean {mean} must lie strictly between 0 and scale_out {self.scale_out}")
            value = math.log(frac / (1.0 - frac))                 # logit: sigmoid(value) * scale_out == mean
        elif self.act == "softplus":
            if frac <= 0.0:
                raise ValueError(f"init_output_mean {mean} must be > 0 for softplus")
            beta = 2.0
            value = math.log(math.expm1(beta * frac)) / beta      # softplus(value, beta=2) * scale_out == mean
        else:
            value = frac
        n = 0
        for m in self.net.modules():
            if isinstance(m, (nn.Conv3d, nn.ConvTranspose3d)) and m.out_channels == 1 and m.bias is not None:
                nn.init.constant_(m.bias, value)
                n += 1
        if n == 0:
            raise RuntimeError("init_output_mean: no single-channel output convolution with a bias was found in the model; set the bias manually")
        return n

    def forward(self, batch):
        out = self.net(batch)
        if not isinstance(out, dict):
            out = {"pred": out}
        out = dict(out)
        body = None
        if self.mask_output:
            if not isinstance(batch, dict) or "body" not in batch:
                raise KeyError("head.mask_output needs batch['body']")
            body = batch["body"]
        for k, v in out.items():
            if torch.is_tensor(v) and (k == "pred" or k.startswith("pred_")):
                if self.act == "sigmoid":
                    v = torch.sigmoid(v)
                elif self.act == "relu":
                    v = torch.relu(v)
                elif self.act == "softplus":
                    v = torch.nn.functional.softplus(v, beta=2.0)
                v = v * self.scale_out
                if body is not None:
                    if body.shape[-3:] == v.shape[-3:]:
                        v = v * body.to(v.dtype)
                    else:
                        b_ds = torch.nn.functional.adaptive_avg_pool3d(body.float(), v.shape[-3:])
                        v = v * (b_ds > 0.5).to(v.dtype)
                out[k] = v
        return out
