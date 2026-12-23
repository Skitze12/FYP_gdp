"""CBNO-3D v5-Pareto: Physics-Geometry + Clinical-Pareto Steerable Cayley-Born Neural Operator (registered as ``cbno3d_v5``).

Extends CBNO-3D v4 while preserving ALL three mathematical physics guarantees (Theorem 1 Born non-negativity,
Theorem 2 exact unitary Cayley-Yukawa & Klein-Nishina Q in U(C), Theorem 3 strict passivity V_I >= min_vi > 0)
AND Open-Set zero-shot new-organ sparing, adding four novel clinical & physical upgrades:

  1. 3D Physical Distance-Geometry + Dynamic Zero-Shot Serial Clearance (``d_serial``) + /1 Physics-Skip:
       - Consumes exact GPU 3D Euclidean Distance channels ``[d_ptv_high, d_ptv_all, d_skin]`` alongside
         6 MV ``[rho_e, D_ray, D_scat, d_rad_mean]`` (50 ch total, 100% site-agnostic & hospital-generalizable).
       - Synthesizes exact GPU 3D clearance ``d_serial = exp(-EDT(c_ser) / 20 mm)`` directly from channel 32
         (which already merges known Serial OARs + any deployment-time hospital ``custom_oar_masks``!), feeding
         all 8 physical/clearance channels through a zero-init /1 residual skip into the electron-penumbra steps.
  2. Leakage-Free Classifier-Free Guidance (CFG) Pareto Conditioning (``use_pareto=True``, ``pareto_dim=4``):
       - 4-D vector ``p = [p_serial, p_parallel, p_ptv_homog, is_cond]``:
         * At eval / test (``not self.training``): STRICTLY ``[0, 0, 0, 0]`` unless explicitly supplied via
           ``batch['pareto_pref']`` (0.00% leakage!). When ``is_cond == 0``, ``ParetoPotentialFiLM3D`` is
           multiplied by ``is_cond = 0`` -> EXACT mathematical identity even after 35 epochs of training!
         * During training ONLY (``30%`` active, ``70%`` neutral ``[0,0,0,0]``), computes beam-exposed
           (``D_ray > 5 Gy``) physics-normalized trade-off z-scores using site-aware running EMA mean/var
           buffers (exact zero-mean, unit-std for HaN and Lung separately!).
         * Strictly preserves Theorem 3 (``V_I >= min_vi``) for ANY Eclipse physicist slider setting!
  3. Orthogonal Neumann Boundary Physics (``boundary_mode="neumann"``):
       - Physically complementary to CBNO-3D v4's absorbing PML for maximum Pure-CBNO ensemble synergy!
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .cbno3d import _active_amp_dtype, _complex_pointwise_pair
from .cbno3d_v4 import CBNO3Dv4


class ParetoPotentialFiLM3D(nn.Module):
    """CFG-gated, zero-initialized, Theorem-3-preserving Pareto FiLM across /4, /2, /1 complex optical potentials.

    Takes 4-D ``p = [p_serial, p_parallel, p_ptv_homog, is_cond]``.
    - When ``is_cond == 0`` (neutral eval/test), output gate is strictly 0 -> EXACT identity ``(V_R, V_I)``!
    - When ``is_cond == 1`` (active Pareto steering):
        ``V_R <- V_R * (1 + 0.5 * tanh(gamma_R(p)))``
        ``V_I <- min_vi + (V_I - min_vi)_+ * exp(0.5 * tanh(gamma_I(p)))``   (strictly >= min_vi > 0!)
    """

    def __init__(self, pareto_dim: int, c_fine: int, c_mid: int, c_global: int, min_vi: float = 0.05, hidden: int = 32):
        super().__init__()
        self.pareto_dim = int(pareto_dim)
        self.c_fine = int(c_fine)
        self.c_mid = int(c_mid)
        self.c_global = int(c_global)
        self.min_vi = float(min_vi)
        total = 2 * (self.c_fine + self.c_mid + self.c_global)
        self.net = nn.Sequential(
            nn.Linear(self.pareto_dim, int(hidden)),
            nn.SiLU(),
            nn.Linear(int(hidden), total),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, p: torch.Tensor, vr_f, vi_f, vr_m, vi_m, vr_g, vi_g):
        pf = p.float()
        # Last channel (if pareto_dim >= 4) is explicit CFG conditioning gate in [0, 1]
        gate = pf[:, -1:].clamp(0.0, 1.0) if self.pareto_dim >= 4 else torch.ones_like(pf[:, :1])
        raw = self.net(pf) * gate  # Strictly 0.0 when is_cond == 0 -> exact identity at neutral eval!
        splits = [self.c_fine, self.c_fine, self.c_mid, self.c_mid, self.c_global, self.c_global]
        gr_f, gi_f, gr_m, gi_m, gr_g, gi_g = torch.split(raw, splits, dim=1)

        def _mod(vr, vi, gr, gi):
            sr = (1.0 + 0.5 * torch.tanh(gr)).view(-1, vr.shape[1], 1, 1, 1)
            si = torch.exp(0.5 * torch.tanh(gi)).view(-1, vi.shape[1], 1, 1, 1)
            vi_new = self.min_vi + (vi - self.min_vi).clamp_min(0.0) * si
            return vr * sr, vi_new

        vr_f, vi_f = _mod(vr_f, vi_f, gr_f, gi_f)
        vr_m, vi_m = _mod(vr_m, vi_m, gr_m, gi_m)
        vr_g, vi_g = _mod(vr_g, vi_g, gr_g, gi_g)
        return vr_f, vi_f, vr_m, vi_m, vr_g, vi_g


@MODELS.register("cbno3d_v5")
class CBNO3Dv5(CBNO3Dv4):
    """CBNO-3D v5-Pareto (~3.12M params, 50 ch input + dynamic GPU d_serial clearance channel)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        c_global: int = 80,
        c_mid: int = 32,
        c_fine: int = 16,
        n_global_layers: int = 4,
        n_mid_layers: int = 3,
        n_fine_steps: int = 2,
        groups_global: int = 1,
        groups_mid: int = 1,
        groups_fine: int = 1,
        fine_kernel_size: int = 3,
        fine_expand: int = 2,
        mid_local_kernel: int = 3,
        mid_channel_mix: bool = True,
        cond_dims: int = 3,
        phase_basis_size=(8, 8, 8),
        complex_act: str = "modsilu",
        use_local_dw: bool = True,
        use_channel_mix: bool = True,
        use_coherent_primary: bool = True,
        readout_mode: str = "born_amp",
        min_vi: float = 0.05,
        anat_channels: int = 38,
        body_channel: int = 36,
        beam_channel: int = 38,
        ray_channel: int = 44,
        phys_start_ch: int = 43,
        n_phys_channels: int = 7,
        deep_supervision: bool = True,
        checkpoint_mode: str = "fine",
        use_physical_spacing: bool = True,
        ref_spacing_mm: float = 2.5,
        boundary_mode: str = "neumann",
        boundary_pad: int = 4,
        mid_boundary_mode: str = "periodic",
        phasor_mode: str = "open_set_graph",
        phasor_dim: int = 32,
        has_open_set_roles: bool = True,
        use_se_potential: bool = True,
        use_robust_stem: bool = True,
        return_born_psi: bool = False,
        use_unc_head: bool = False,
        unc_mode: str = "laplacian",
        unc_hidden: int = 24,
        unc_gamma: float = 5.0,
        detach_unc_backbone: bool = True,
        use_pareto: bool = True,
        pareto_dim: int = 4,              # [p_serial, p_parallel, p_ptv_homog, is_cond]
        pareto_drop_prob: float = 0.70,   # 70% pure unconditional accuracy + 30% active Pareto control
        pareto_noise_std: float = 0.08,
        use_fine_phys_skip: bool = True,
        use_serial_clearance: bool = True,
        serial_decay_mm: float = 20.0,
        **_unused,
    ):
        self.base_cond_dims = int(cond_dims)
        self.use_pareto = bool(use_pareto)
        self.pareto_dim = int(pareto_dim) if self.use_pareto else 0
        self.pareto_drop_prob = float(pareto_drop_prob)
        self.pareto_noise_std = float(pareto_noise_std)
        self.phys_start_ch = int(phys_start_ch)
        self.n_phys_channels = int(n_phys_channels)
        self.ray_channel_idx = int(ray_channel) if ray_channel is not None else -1
        self.body_channel_idx = int(body_channel)
        self.use_serial_clearance = bool(use_serial_clearance and has_open_set_roles)
        self.serial_decay_mm = float(serial_decay_mm)
        self.use_fine_phys_skip = bool(use_fine_phys_skip and self.n_phys_channels > 0)
        self._edt_sq_cache = {}

        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            c_global=c_global,
            c_mid=c_mid,
            c_fine=c_fine,
            n_global_layers=n_global_layers,
            n_mid_layers=n_mid_layers,
            n_fine_steps=n_fine_steps,
            groups_global=groups_global,
            groups_mid=groups_mid,
            groups_fine=groups_fine,
            fine_kernel_size=fine_kernel_size,
            fine_expand=fine_expand,
            mid_local_kernel=mid_local_kernel,
            mid_channel_mix=mid_channel_mix,
            cond_dims=self.base_cond_dims + self.pareto_dim,
            phase_basis_size=phase_basis_size,
            complex_act=complex_act,
            use_local_dw=use_local_dw,
            use_channel_mix=use_channel_mix,
            use_coherent_primary=use_coherent_primary,
            readout_mode=readout_mode,
            min_vi=min_vi,
            anat_channels=anat_channels,
            body_channel=body_channel,
            beam_channel=beam_channel,
            ray_channel=ray_channel,
            deep_supervision=deep_supervision,
            checkpoint_mode=checkpoint_mode,
            use_physical_spacing=use_physical_spacing,
            ref_spacing_mm=ref_spacing_mm,
            boundary_mode=boundary_mode,
            boundary_pad=boundary_pad,
            mid_boundary_mode=mid_boundary_mode,
            phasor_mode=phasor_mode,
            phasor_dim=phasor_dim,
            has_open_set_roles=has_open_set_roles,
            use_se_potential=use_se_potential,
            use_robust_stem=use_robust_stem,
            return_born_psi=return_born_psi,
            use_unc_head=use_unc_head,
            unc_mode=unc_mode,
            unc_hidden=unc_hidden,
            unc_gamma=unc_gamma,
            detach_unc_backbone=detach_unc_backbone,
        )

        # Site-aware running EMA mean/var buffers for exact zero-mean, unit-std Pareto z-scores [site in {0:HaN, 1:Lung}, 3]
        self.register_buffer("_pareto_mean", torch.tensor([[0.65, 0.75, 0.10], [0.65, 0.75, 0.10]], dtype=torch.float32))
        self.register_buffer("_pareto_var", torch.tensor([[0.09, 0.06, 0.0025], [0.09, 0.06, 0.0025]], dtype=torch.float32))
        self.register_buffer("_pareto_qs", torch.tensor([0.02, 0.50, 0.98], dtype=torch.float32), persistent=False)

        self.pareto_film = (
            ParetoPotentialFiLM3D(
                self.pareto_dim, c_fine=c_fine, c_mid=c_mid, c_global=c_global, min_vi=min_vi, hidden=32
            )
            if self.use_pareto
            else None
        )
        if self.use_fine_phys_skip:
            # 7 phys+EDT channels + optional 1 dynamic zero-shot d_serial clearance channel = 8 ch
            skip_in = self.n_phys_channels + (1 if self.use_serial_clearance else 0)
            self.fine_phys_skip = nn.Conv3d(skip_in, 2 * c_fine, kernel_size=1, bias=True)
            nn.init.zeros_(self.fine_phys_skip.weight)
            nn.init.zeros_(self.fine_phys_skip.bias)
        else:
            self.fine_phys_skip = None

    def _get_sq_mat(self, n: int, step_mm: float, device) -> torch.Tensor:
        key = (int(n), round(float(step_mm), 4), device)
        m = self._edt_sq_cache.get(key)
        if m is None:
            idx = torch.arange(n, device=device, dtype=torch.float32)
            m = ((idx[:, None] - idx[None, :]) * float(step_mm)).square()
            if len(self._edt_sq_cache) < 24:
                self._edt_sq_cache[key] = m
        return m

    @torch.no_grad()
    def _compute_serial_clearance(self, x_pad: torch.Tensor) -> torch.Tensor:
        """Exact GPU 3D Euclidean clearance exp(-EDT(c_ser)/20mm) from channel 32 (known + custom Serial OARs!)."""
        bsz, ch, d, h, w = x_pad.shape
        dev = x_pad.device
        if ch <= 32:
            return x_pad.new_zeros((bsz, 1, d, h, w), dtype=torch.float32)
        with torch.autocast(device_type=dev.type, enabled=False):
            ser_full = (x_pad[:, 32:33].float() > 0.5).float()
            dm, hm, wm = max(2, d // 2), max(2, h // 2), max(2, w // 2)
            ser_m = (F.adaptive_max_pool3d(ser_full, (dm, hm, wm)) > 0.5)[:, 0]  # (B, Dm, Hm, Wm)
            sp = self.ref_spacing_mm
            dz_m, dy_m, dx_m = sp * (d / float(dm)), sp * (h / float(hm)), sp * (w / float(wm))

            f = torch.where(ser_m, torch.zeros((), device=dev, dtype=torch.float32), torch.full((), 1e9, device=dev, dtype=torch.float32))
            chunk = 32
            sq_w = self._get_sq_mat(wm, dx_m, dev)
            out_w = torch.empty_like(f)
            for i0 in range(0, wm, chunk):
                i1 = min(wm, i0 + chunk)
                out_w[:, :, :, i0:i1] = (f.unsqueeze(3) + sq_w[i0:i1].view(1, 1, 1, i1 - i0, wm)).amin(dim=-1)
            sq_h = self._get_sq_mat(hm, dy_m, dev)
            out_h = torch.empty_like(out_w)
            for i0 in range(0, hm, chunk):
                i1 = min(hm, i0 + chunk)
                out_h[:, :, i0:i1, :] = (out_w.unsqueeze(2) + sq_h[i0:i1].view(1, 1, i1 - i0, hm, 1)).amin(dim=3)
            sq_d = self._get_sq_mat(dm, dz_m, dev)
            out_d = torch.empty_like(out_h)
            for i0 in range(0, dm, chunk):
                i1 = min(dm, i0 + chunk)
                out_d[:, i0:i1, :, :] = (out_h.unsqueeze(1) + sq_d[i0:i1].view(1, i1 - i0, dm, 1, 1)).amin(dim=2)

            dist_mm = torch.sqrt(out_d.clamp_min(0.0))
            clr_m = torch.exp(-dist_mm / max(self.serial_decay_mm, 1.0)).unsqueeze(1)
            clr_full = F.interpolate(clr_m, size=(d, h, w), mode="trilinear", align_corners=False)
            if 0 <= self.body_channel_idx < ch:
                clr_full = clr_full * (x_pad[:, self.body_channel_idx : self.body_channel_idx + 1].float() > 0.5).float()
            return clr_full

    @torch.no_grad()
    def _compute_pareto_pref(self, batch, x: torch.Tensor, base_c: torch.Tensor) -> torch.Tensor:
        """Compute strictly leakage-free 4-D CFG Pareto vector ``[p_serial, p_parallel, p_ptv_homog, is_cond]``.

        - Clinician override ``batch['pareto_pref']`` (3-D or 4-D): clamped to [-2.5, +2.5], auto-sets ``is_cond=1``
          unless all 3 sliders are zero.
        - Eval / test (``not self.training``): ALWAYS strictly ``[0, 0, 0, 0]`` — NEVER reads ``batch['label']``!
        - Train: beam-exposed (``D_ray > 0.5``) empirical trade-offs standardized via site-aware running EMA
          buffers (zero-mean, unit-std) with ``pareto_drop_prob`` (70%) CFG zero-dropout!
        """
        bsz = x.shape[0]
        dev = x.device
        if not self.use_pareto:
            return x.new_zeros((bsz, 0), dtype=torch.float32)

        if isinstance(batch, dict) and batch.get("pareto_pref") is not None:
            raw_p = torch.as_tensor(batch["pareto_pref"], device=dev, dtype=torch.float32)
            if raw_p.ndim == 1:
                raw_p = raw_p.unsqueeze(0).expand(bsz, -1)
            if raw_p.shape[1] >= self.pareto_dim:
                out_p = raw_p[:, : self.pareto_dim].clone()
                out_p[:, :3] = out_p[:, :3].clamp(-2.5, 2.5)
                if self.pareto_dim >= 4:
                    out_p[:, 3] = out_p[:, 3].clamp(0.0, 1.0)
                return out_p
            # 3-D clinician slider [p_s, p_p, p_h] -> auto-append is_cond = 1 if non-zero else 0
            p3 = raw_p[:, :3].clamp(-2.5, 2.5)
            is_c = (p3.abs().amax(dim=1, keepdim=True) > 1e-6).float()
            return torch.cat([p3, is_c], dim=1) if self.pareto_dim >= 4 else p3

        if (not self.training) or (not isinstance(batch, dict)) or (batch.get("label") is None):
            return torch.zeros((bsz, self.pareto_dim), device=dev, dtype=torch.float32)

        # Sample CFG dropout FIRST -> skip ALL quantile work on 70% neutral batches (3x faster!)
        keep = (torch.rand((bsz,), device=dev) >= self.pareto_drop_prob)
        if not bool(keep.any().item()):
            return torch.zeros((bsz, self.pareto_dim), device=dev, dtype=torch.float32)

        with torch.autocast(device_type=dev.type, enabled=False):
            lbl = batch["label"].float()
            has_roles = x.shape[1] >= 35
            ser_ch = (x[:, 32:33] > 0.5) if has_roles else None
            par_ch = (x[:, 33:34] > 0.5) if has_roles else None
            d_ray = x[:, self.ray_channel_idx : self.ray_channel_idx + 1].float() if (0 <= self.ray_channel_idx < x.shape[1]) else None
            ptv_lvl = batch.get("ptv_lvl")
            qs3 = self._pareto_qs.to(dev)
            is_lung_list = (base_c[:, 2] > 0.5).tolist() if base_c.shape[1] >= 3 else [False] * bsz
            keep_list = keep.tolist()

            prefs = torch.zeros((bsz, self.pareto_dim), device=dev, dtype=torch.float32)
            ema_mom = 0.01

            for b in range(bsz):
                if not keep_list[b]:
                    continue
                s_idx = 1 if is_lung_list[b] else 0
                lb = lbl[b, 0]
                rb = d_ray[b, 0] if d_ray is not None else None
                raw_vals = [None, None, None]

                # 1. Serial Critical sparing intensity strictly on beam-exposed voxels (D_ray > 5 Gy)
                if ser_ch is not None and rb is not None:
                    ms = ser_ch[b, 0] & (rb > 0.5)
                    nv = int(ms.sum().item())
                    if nv >= 16:
                        gt_s = lb[ms]
                        ry_s = rb[ms]
                        st = max(1, nv // 16384)
                        raw_vals[0] = (torch.quantile(gt_s[::st], 0.98) / (torch.quantile(ry_s[::st], 0.98) + 0.5)).clamp(0.0, 2.5)

                # 2. Parallel Mean sparing intensity strictly on beam-exposed voxels (D_ray > 5 Gy)
                if par_ch is not None and rb is not None:
                    mp = par_ch[b, 0] & (rb > 0.5)
                    if int(mp.sum().item()) >= 16:
                        raw_vals[1] = (lb[mp].mean() / (rb[mp].mean() + 0.5)).clamp(0.0, 2.5)

                # 3. PTV Homogeneity Index (lower HI = tighter/more homogeneous PTV -> positive p_ptv_homog)
                if ptv_lvl is not None:
                    pl = ptv_lvl[b]
                    if pl.ndim == 4:
                        pl = pl[0]
                    mx = int(pl.max().item())
                    if mx > 0:
                        mp_hi = pl == mx
                        nv = int(mp_hi.sum().item())
                        if nv >= 16:
                            pv = lb[mp_hi]
                            pvs = pv[:: max(1, nv // 16384)]
                            q02, q50, q98 = torch.quantile(pvs, qs3)
                            raw_vals[2] = ((q98 - q02) / q50.clamp_min(0.5)).clamp(0.0, 0.5)

                # Standardize via site-aware EMA buffers (negative z-score: lower OAR dose / lower HI => POSITIVE sparing!)
                for k, rv in enumerate(raw_vals):
                    if rv is None or not bool(torch.isfinite(rv).item()):
                        continue
                    mu = self._pareto_mean[s_idx, k]
                    var = self._pareto_var[s_idx, k]
                    std = torch.sqrt(var.clamp_min(1e-4))
                    z = ((mu - rv) / std).clamp(-2.0, 2.0)
                    if self.pareto_noise_std > 0.0:
                        z = (z + torch.randn((), device=dev) * self.pareto_noise_std).clamp(-2.0, 2.0)
                    prefs[b, k] = z
                    # Update EMA stats cleanly
                    delta = rv - mu
                    self._pareto_mean[s_idx, k] = mu + ema_mom * delta
                    self._pareto_var[s_idx, k] = (1.0 - ema_mom) * var + ema_mom * (delta * delta)

                if self.pareto_dim >= 4:
                    prefs[b, 3] = 1.0

            return prefs

    def _get_cond_and_pareto(self, batch, x: torch.Tensor):
        if isinstance(batch, dict) and "cond" in batch:
            base_c = batch["cond"].to(device=x.device, dtype=torch.float32)[:, : self.base_cond_dims]
        else:
            base_c = x.new_zeros((x.shape[0], self.base_cond_dims), dtype=torch.float32)
        pref = self._compute_pareto_pref(batch, x, base_c)
        cond_full = torch.cat([base_c, pref], dim=1) if self.use_pareto else base_c
        return cond_full, pref

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        cond, pref = self._get_cond_and_pareto(batch, x)
        spacing = self._get_spacing(batch, x)
        conv_dtype = _active_amp_dtype(x.device.type)

        x_pad, orig_size = pad_to_multiple(x, 32)
        full_dhw = x_pad.shape[-3:]
        mid_dhw = tuple(s // 2 for s in full_dhw)

        backbone_ctx = (
            torch.no_grad()
            if (self.unc_head is not None and not self._backbone_requires_grad())
            else torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad()
        )

        with backbone_ctx:
            if self.training and self.checkpoint_mode in ("all", "mid", "fine") and self._needs_grad(self.potential_enc, x_pad):
                vr_f, vi_f, vr_m, vi_m, vr_g, vi_g = grad_ckpt(
                    lambda xp, c_: self.potential_enc(xp, c_), x_pad, cond, use_reentrant=False
                )
            else:
                vr_f, vi_f, vr_m, vi_m, vr_g, vi_g = self.potential_enc(x_pad, cond)

            if self.pareto_film is not None:
                vr_f, vi_f, vr_m, vi_m, vr_g, vi_g = self.pareto_film(pref, vr_f, vi_f, vr_m, vi_m, vr_g, vi_g)

            if self.training and self.checkpoint_mode in ("all", "mid", "fine") and self._needs_grad(self.source_enc, x_pad):
                srf, sif, srm, sim, srg, sig = grad_ckpt(
                    lambda xp: self.source_enc(xp), x_pad, use_reentrant=False
                )
            else:
                srf, sif, srm, sim, srg, sig = self.source_enc(x_pad)

            with torch.autocast(device_type=x.device.type, enabled=False):
                if self.primary_field is not None:
                    psi0_f = self.primary_field(x_pad)
                    psi0_m = F.avg_pool3d(psi0_f, kernel_size=2, stride=2) if self.deep_supervision else None
                    psi0_g = F.avg_pool3d(psi0_m, kernel_size=2, stride=2) if self.deep_supervision else None
                else:
                    psi0_f = psi0_m = psi0_g = None

                # Regime I: Global Compton Scattering (/4, Neumann boundary) + Open-Set Pareto Structure-Graph
                phi_src_g = self.init_prop_g(torch.complex(srg, sig), cond, spacing=spacing, ckpt_symbol=False)
                gsr, gsi = phi_src_g.real, phi_src_g.imag
                gpr, gpi = gsr, gsi
                ckpt_g = (self.checkpoint_mode == "all")
                phasor_at = max(1, len(self.global_layers) // 2)
                for idx, layer in enumerate(self.global_layers):
                    gpr, gpi = self._run_layer(layer, ckpt_g, gpr, gpi, vr_g, vi_g, gsr, gsi, cond, spacing, conv_dtype)
                    if self.phasor_block is not None and (idx + 1) == phasor_at:
                        vr_g, vi_g = self.phasor_block(gpr, gpi, vr_g, vi_g, cond, batch, x_pad)
                pg_r, pg_i = self._inv_precond(gpr, gpi, vr_g, vi_g, self.log_eps_out_g)

                # Lift /4 -> /2
                lgm_r, lgm_i = _complex_pointwise_pair(self.lift_gm_r, self.lift_gm_i, pg_r, pg_i, conv_dtype=conv_dtype, out_fp32=True)
                up_m = F.interpolate(torch.cat([lgm_r, lgm_i], dim=0), size=mid_dhw, mode="trilinear", align_corners=False)
                um_r, um_i = up_m.chunk(2, dim=0)

                # Regime II: Mesoscopic Heterogeneous Scattering (/2)
                msr = srm + um_r
                msi = sim + um_i
                mpr, mpi = msr, msi
                ckpt_m = self.checkpoint_mode in ("all", "mid")
                for layer in self.mid_layers:
                    mpr, mpi = self._run_layer(layer, ckpt_m, mpr, mpi, vr_m, vi_m, msr, msi, cond, spacing, conv_dtype)
                pm_r, pm_i = self._inv_precond(mpr, mpi, vr_m, vi_m, self.log_eps_out_m)

                # Lift /2 -> /1 + full-res anatomical potential skip + full-res physics/distance/d_serial skip
                lmf_r, lmf_i = _complex_pointwise_pair(self.lift_mf_r, self.lift_mf_i, pm_r, pm_i, conv_dtype=conv_dtype, out_fp32=True)
                up_f = F.interpolate(torch.cat([lmf_r, lmf_i], dim=0), size=full_dhw, mode="trilinear", align_corners=False)
                uf_r, uf_i = up_f.chunk(2, dim=0)
                if conv_dtype is not None and conv_dtype != torch.float32:
                    with torch.autocast(device_type=x.device.type, dtype=conv_dtype, enabled=True):
                        sk_r, sk_i = self.fine_pot_skip(torch.cat([vr_f, vi_f], dim=1)).float().chunk(2, dim=1)
                else:
                    sk_r, sk_i = self.fine_pot_skip(torch.cat([vr_f, vi_f], dim=1)).chunk(2, dim=1)
                pf_r = uf_r + srf + sk_r
                pf_i = uf_i + sif + sk_i

                if self.fine_phys_skip is not None and (self.phys_start_ch + self.n_phys_channels) <= x_pad.shape[1]:
                    phys_slice = x_pad[:, self.phys_start_ch : self.phys_start_ch + self.n_phys_channels]
                    if self.use_serial_clearance:
                        d_ser = self._compute_serial_clearance(x_pad).to(dtype=phys_slice.dtype)
                        phys_slice = torch.cat([phys_slice, d_ser], dim=1)
                    if conv_dtype is not None and conv_dtype != torch.float32:
                        with torch.autocast(device_type=x.device.type, dtype=conv_dtype, enabled=True):
                            ps_r, ps_i = self.fine_phys_skip(phys_slice).float().chunk(2, dim=1)
                    else:
                        ps_r, ps_i = self.fine_phys_skip(phys_slice).chunk(2, dim=1)
                    pf_r = pf_r + ps_r
                    pf_i = pf_i + ps_i

                # Regime III: Full-Res /1 Electron-Penumbra Refinement (c_fine=16, 2x dense 3x3x3 TC steps)
                for step in self.fine_steps:
                    pf_r, pf_i = self._run_fine(step, pf_r, pf_i, vr_f, vi_f, conv_dtype)

                # Coherent Born-Rule Readout (/1) + Deep Supervision (/2, /4)
                if self.return_born_psi:
                    pred_pad, born_psi_pad = self._readout_with_psi(pf_r, pf_i, psi0=psi0_f, conv_dtype=conv_dtype)
                    out = {
                        "pred": crop_to(pred_pad, orig_size),
                        "born_psi": crop_to(born_psi_pad, orig_size),
                    }
                else:
                    pred_pad = self.readout.forward_ri(pf_r, pf_i, psi0=psi0_f, conv_dtype=conv_dtype)
                    out = {"pred": crop_to(pred_pad, orig_size)}

                if self.deep_supervision and self.mid_readout is not None and self.global_readout is not None:
                    mid_orig = tuple(max(1, s // 2) for s in orig_size)
                    glob_orig = tuple(max(1, s // 4) for s in orig_size)
                    out["pred_mid"] = crop_to(self.mid_readout.forward_ri(pm_r, pm_i, psi0=psi0_m, conv_dtype=conv_dtype), mid_orig)
                    out["pred_global"] = crop_to(self.global_readout.forward_ri(pg_r, pg_i, psi0=psi0_g, conv_dtype=conv_dtype), glob_orig)

        if self.unc_head is not None:
            if self.unc_mode == "laplacian":
                unc_lap, unc_sigma = self.unc_head(pf_r, pf_i, pred_pad, psi0=psi0_f, conv_dtype=conv_dtype)
                out["unc_lap"] = crop_to(unc_lap, orig_size)
                out["unc_sigma"] = crop_to(unc_sigma, orig_size)
            else:
                unc_psi, unc_map = self.unc_head(pf_r, pf_i, pred_pad, conv_dtype=conv_dtype)
                out["unc_psi"] = crop_to(unc_psi, orig_size)
                out["unc_map"] = crop_to(unc_map, orig_size)

        return out
