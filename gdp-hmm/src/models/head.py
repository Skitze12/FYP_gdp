import math

import torch
import torch.nn as nn


class OneHotOAR(nn.Module):
    """Replaces the ordinal OAR channel (channel 2 of batch['data']) by one 0/1 channel per OAR index 1..n_classes, built on the GPU from batch['oar_idx']
    (data.oar_mode: onehot). The cache keeps ONE organ index per voxel (the highest where OARs overlap), so overlaps are lost; the same index means different organs in
    head-and-neck (1-30) and lung (10-19), which the network can resolve from the site channels. The wrapped network must be built with in_channels + n_classes - 1."""

    def __init__(self, net, n_classes=30, channel=2):
        super().__init__()
        self.net, self.n_classes, self.channel = net, int(n_classes), int(channel)

    def forward(self, batch):
        x = batch["data"]
        idx = batch["oar_idx"].to(x.device)
        classes = torch.arange(1, self.n_classes + 1, device=x.device, dtype=idx.dtype).view(1, -1, 1, 1, 1)
        onehot = (idx.unsqueeze(1) == classes).to(x.dtype)
        b = dict(batch)
        b["data"] = torch.cat([x[:, : self.channel], onehot, x[:, self.channel + 1:]], dim=1)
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
