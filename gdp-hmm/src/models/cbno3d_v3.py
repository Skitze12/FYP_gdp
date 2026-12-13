"""CBNO-3D v3: Modular Crossover Cayley-Born Radiative-Planning Neural Operator (registered as ``cbno3d_v3``).

Preserves 100% weight-name compatibility with CBNO-3D v2 (so finished Ep-30 ``cbno3d_v2`` checkpoints load
directly via ``train.init_from`` for 20-minute frozen-backbone probing or warm-started fine-tuning!) while
adding strictly OFAT-toggleable implementations of every Tier-1 & Tier-2 CPN-Net crossover primitive:

  1. P3 — Parallel Semicircle Uncertainty Head (``use_semicircle_unc=True``):
       - Runs strictly in fp32 alongside CoherentBornReadout3D (never replacing L1 MAE Born readout!).
       - Outputs ``unc_psi`` (B, 2, D, H, W) on the closed upper unit disk D̄_+ and exact Jensen variance
         ``unc_map = 1 - |Psi_hat|^2 = 1 - sigma(c)^2`` for single-pass Cohort-5 OOD & hot-spot detection.
  2. P4 — Physical-mm Yukawa Dispersion + Bounded Neumann/PML Boundary (``use_physical_spacing``, ``boundary_mode``):
       - Replaces voxel frequencies w_d with reference-normalized physical frequencies xi_d = w_d * (ref_mm / spacing_d)
         (bit-identical to v2 at spacing == 2.5 mm; Theorem 2 |U_eps(xi)| == 1 & Q^H Q == I preserved identically!).
       - Bounded +4 pad at /4 (32x32x56 -> 40x40x64, 7-smooth cuFFT, ~35 ms, zero T4 OOM): supports
         ``periodic`` | ``neumann`` (reflect pad) | ``pml`` (non-expansive cosine-squared absorbing sponge).
  3. P2 + E7 — Structure-Graph Complex Phasor Attention (``phasor_mode="structure_graph" | "voxel" | "none"``):
       - Zero-CPU-sync GPU mask-pooled complex tokens over PTV levels + present OARs + Body_Rest at /4 (M=35),
         Hermitian phasor self-attention (constructive +1 & destructive -1 clinical TPS trade-offs), and zero-init
         broadcast modulating (V_R, V_I) while strictly keeping V_I >= min_vi > 0 (Theorem 3 intact!).
       - Also supports domain-agnostic all-voxel linear O(N*d^2) PhasorAttn (``phasor_mode="voxel"``) for cross-repo
         universal primitive benchmarks.
  4. P1 + E6 — Internal Redheffer-Mobius Bounded Residual (``use_mobius_res``) & Coarse 3D-SE (``use_se_potential``):
       - Stereographic Poincaré-disk lift + exact Mobius addition (Redheffer slab composition) inside /4 & /2 Born
         layers (fp32, alpha_max=0.8, strictly internal — never on output regression!) + zero-init 3D-SE on /2, /4.
  5. Bonus Mod 4 — ``MobiusDoseCalibrator``:
       - Invertible 1-parameter (or per-OAR) post-hoc Mobius dose-style / Pareto slider with exact identity at dt=0.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .cbno3d import (
    ComplexDWConv3d,
    ComplexFFN3d,
    UnitaryCayleyYukawaPropagator3D,
    _active_amp_dtype,
    _complex_mul,
    _complex_pointwise_pair,
    _get_cbno_fused,
    _gn,
)
from .cbno3d_v2 import (
    CoherentBornReadout3D,
    FastElectronComplexBlock3D,
    MultiScaleComplexPotentialEncoder3D,
    MultiScaleComplexSourceEncoder3D,
    PrimaryIncidentField3D,
    UnitaryCayleyChannelMix,
)
from .complex_layers import ComplexRMSNorm


# ---------------------------------------------------------------------------
# E6: Lightweight Zero-Init 3D Squeeze-and-Excitation Gate (coarse /2 & /4 only)
# ---------------------------------------------------------------------------
class SEBlock3D(nn.Module):
    """Zero-initialized 3D Squeeze-and-Excitation channel gate: ``x * (1 + tanh(MLP(GAP(x))))`` (<0.3 ms on /2, /4)."""

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hid = max(8, int(channels) // int(reduction))
        self.fc1 = nn.Linear(channels, hid, bias=True)
        self.fc2 = nn.Linear(hid, channels, bias=True)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=(-3, -2, -1))
        g = torch.tanh(self.fc2(F.silu(self.fc1(s))))
        return x * (1.0 + g[:, :, None, None, None])


class MultiScalePotentialEncoderV3(MultiScaleComplexPotentialEncoder3D):
    """Weight-compatible upgrade of MultiScaleComplexPotentialEncoder3D with optional zero-init E6 3D-SE on /2 & /4."""

    def __init__(
        self,
        in_channels: int,
        c_fine: int,
        c_mid: int,
        c_global: int,
        cond_dims: int = 3,
        min_vi: float = 0.05,
        use_se: bool = False,
    ):
        super().__init__(
            in_channels=in_channels,
            c_fine=c_fine,
            c_mid=c_mid,
            c_global=c_global,
            cond_dims=cond_dims,
            min_vi=min_vi,
        )
        self.se_mid = SEBlock3D(c_mid * 2) if use_se else None
        self.se_glob = SEBlock3D(c_global * 2) if use_se else None

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        f_feat = self.fine_net(x)
        hm = self.mid_in(f_feat)
        hm = F.gelu(hm + self.mid_res(hm))
        if self.se_mid is not None:
            hm = self.se_mid(hm)
        m_feat = self.mid_out(hm)

        hg = self.glob_in(hm)
        hg = F.gelu(hg + self.glob_res(hg))
        if self.se_glob is not None:
            hg = self.se_glob(hg)
        g_feat = self.glob_out(hg)

        vr_f, vi_f_raw = f_feat.float().chunk(2, dim=1)
        vr_m, vi_m_raw = m_feat.float().chunk(2, dim=1)
        vr_g, vi_g_raw = g_feat.float().chunk(2, dim=1)

        vr_f, vi_f = self.film_f(vr_f, vi_f_raw, cond, self.min_vi)
        vr_m, vi_m = self.film_m(vr_m, vi_m_raw, cond, self.min_vi)
        vr_g, vi_g = self.film_g(vr_g, vi_g_raw, cond, self.min_vi)
        return vr_f, vi_f, vr_m, vi_m, vr_g, vi_g


# ---------------------------------------------------------------------------
# P4: Physical-mm Spacing-Invariant Unitary Propagator + Bounded Neumann / PML
# ---------------------------------------------------------------------------
class PhysicalUnitaryMultiGroupPropagator3D(nn.Module):
    """Exact Unitary 3D Cayley-Yukawa Propagator (Theorem 2 preserved identically!) with P4 upgrades:

      - ``use_physical_spacing=True``: scales voxel frequencies w_d by (ref_spacing_mm / spacing_d) so dispersion
        a_c(xi), drift b_c . xi, and Fourier-Slice phase_basis(xi) are invariant across scanner spacings (0.8-3.9 mm),
        while remaining bit-identical to v2 at spacing == [2.5, 2.5, 2.5] mm!
      - ``boundary_mode="periodic" | "neumann" | "pml"`` with bounded ``boundary_pad=4`` (40x40x64 at /4, 7-smooth!).
    """

    def __init__(
        self,
        channels: int,
        cond_dims: int = 3,
        phase_basis_size=(8, 8, 8),
        use_channel_mix: bool = False,
        use_physical_spacing: bool = False,
        ref_spacing_mm: float = 2.5,
        boundary_mode: str = "periodic",
        boundary_pad: int = 4,
    ):
        super().__init__()
        self.base = UnitaryCayleyYukawaPropagator3D(channels, cond_dims=cond_dims, phase_basis_size=phase_basis_size)
        self.channel_mix = UnitaryCayleyChannelMix(channels) if use_channel_mix else None
        self.use_physical_spacing = bool(use_physical_spacing)
        self.ref_spacing_mm = float(ref_spacing_mm)
        self.boundary_mode = str(boundary_mode).lower()
        self.boundary_pad = max(0, int(boundary_pad))
        if self.boundary_mode not in ("periodic", "neumann", "pml"):
            raise ValueError(f"boundary_mode must be periodic|neumann|pml, got '{boundary_mode}'")
        self._pml_cache = {}

    def get_eps(self) -> torch.Tensor:
        return self.base.get_eps()

    def _pml_window(self, shape_dhw, pad: int, device, dtype):
        """Separable 3D cosine-squared absorbing sponge: 1.0 in interior, smoothly decaying in the p-voxel margin."""
        key = (shape_dhw, pad, device, dtype)
        win = self._pml_cache.get(key)
        if win is None:
            d, h, w = shape_dhw
            parts = []
            for n in (d, h, w):
                m = torch.ones(n, device=device, dtype=dtype)
                if pad > 0 and n > 2 * pad:
                    # Distances 1..pad outward from interior boundary -> cos^2 in (0, 1)
                    ramp = torch.cos(
                        torch.linspace(1.0, float(pad), pad, device=device, dtype=dtype)
                        * (0.5 * math.pi / float(pad + 1))
                    ).square()
                    m[:pad] = ramp.flip(0)
                    m[-pad:] = ramp
                parts.append(m)
            win = (parts[0].view(1, 1, d, 1, 1) * parts[1].view(1, 1, 1, h, 1) * parts[2].view(1, 1, 1, 1, w))
            if len(self._pml_cache) < 8:
                self._pml_cache[key] = win
        return win

    def compute_physical_symbol(self, shape_dhw, cond: torch.Tensor, spacing: torch.Tensor, device, dtype):
        """Return exact unitary (ur, ui) with ur^2 + ui^2 == 1 at physical frequencies xi_d = w_d * (ref_mm / sp_d)."""
        base = self.base
        if not self.use_physical_spacing or spacing is None:
            return base.compute_symbol(shape_dhw, cond, device, dtype)

        c = cond[:, : base.cond_dims].to(device=device, dtype=dtype)
        mod = base.cond_mlp(c).chunk(8, dim=1)  # each (B, C)

        alpha = (F.softplus(base.log_alpha.unsqueeze(0) + mod[0]) + 0.05)[:, :, None, None, None]
        sz = (F.softplus(base.log_s[:, 0].unsqueeze(0) + mod[1]) + 0.01)[:, :, None, None, None]
        sy = (F.softplus(base.log_s[:, 1].unsqueeze(0) + mod[2]) + 0.01)[:, :, None, None, None]
        sx = (F.softplus(base.log_s[:, 2].unsqueeze(0) + mod[3]) + 0.01)[:, :, None, None, None]
        bz = (base.drift_b[:, 0].unsqueeze(0) + mod[4])[:, :, None, None, None]
        by = (base.drift_b[:, 1].unsqueeze(0) + mod[5])[:, :, None, None, None]
        bx = (base.drift_b[:, 2].unsqueeze(0) + mod[6])[:, :, None, None, None]
        pgain = (1.0 + mod[7])[:, :, None, None, None]

        # Physical scale factor per sample & axis: ref_mm / spacing_mm (clamped to [0.3, 10.0] mm for safety)
        sp = spacing.to(device=device, dtype=dtype).clamp(0.3, 10.0)  # (B, 3) = (dz, dy, dx)
        if sp.shape[0] == 1 and c.shape[0] > 1:
            sp = sp.expand(c.shape[0], 3)
        fz_s = (self.ref_spacing_mm / sp[:, 0]).view(-1, 1, 1, 1, 1)
        fy_s = (self.ref_spacing_mm / sp[:, 1]).view(-1, 1, 1, 1, 1)
        fx_s = (self.ref_spacing_mm / sp[:, 2]).view(-1, 1, 1, 1, 1)

        wz, wy, wx, wz2, wy2, wx2 = base._freq_grid(shape_dhw, device, dtype)

        # Physical Yukawa dispersion a_c(xi) > 0 via 1D broadcast (zero 3D meshgrid overhead!)
        a = ((alpha + (sz * fz_s.square()) * wz2) + (sy * fy_s.square()) * wy2) + (sx * fx_s.square()) * wx2
        eps = base.get_eps().view(1, -1, 1, 1, 1)

        # Physical Fourier-Slice angular phase basis sampled in physical xi coordinates ([-1, 1] normalized)
        d, h, w = shape_dhw
        bsz = c.shape[0]
        # Grid coordinates in (x, y, z) order for 5D F.grid_sample on centered phase_basis
        # Use fftshift'd frequencies so grid_sample aligns identically with ifftshift(interpolate(...)) at spacing=ref!
        gx = (torch.fft.fftshift(wx.reshape(w)) * (1.0 / math.pi)).view(1, 1, 1, w) * fx_s.view(bsz, 1, 1, 1)
        gy = (torch.fft.fftshift(wy.reshape(h)) * (1.0 / math.pi)).view(1, 1, h, 1) * fy_s.view(bsz, 1, 1, 1)
        gz = (torch.fft.fftshift(wz.reshape(d)) * (1.0 / math.pi)).view(1, d, 1, 1) * fz_s.view(bsz, 1, 1, 1)
        gx = gx.clamp(-1.0, 1.0).expand(bsz, d, h, w)
        gy = gy.clamp(-1.0, 1.0).expand(bsz, d, h, w)
        gz = gz.clamp(-1.0, 1.0).expand(bsz, d, h, w)
        grid = torch.stack([gx, gy, gz], dim=-1)  # (B, D, H, W, 3)
        pb = base.phase_basis.to(dtype).expand(bsz, -1, -1, -1, -1)
        p_grid = F.grid_sample(pb, grid, mode="bilinear", padding_mode="border", align_corners=True)
        p_grid = torch.fft.ifftshift(p_grid, dim=(-3, -2, -1))

        phi = (((bz * fz_s) * wz + (by * fy_s) * wy) + (bx * fx_s) * wx) + pgain * p_grid

        _, cayley_fn = _get_cbno_fused()
        return cayley_fn(a, eps, phi)

    def forward(
        self,
        z: torch.Tensor,
        cond: torch.Tensor,
        spacing: torch.Tensor = None,
        ckpt_symbol: bool = True,
    ) -> torch.Tensor:
        p = self.boundary_pad if self.boundary_mode != "periodic" else 0
        if p > 0:
            # Ensure reflect pad never exceeds axis length - 1 on tiny synthetic unit-test volumes
            p = min(p, min(z.shape[-3:]) - 1)
        if p > 0:
            pad6 = (p, p, p, p, p, p)
            if self.boundary_mode == "neumann":
                zr = F.pad(z.real, pad6, mode="reflect")
                zi = F.pad(z.imag, pad6, mode="reflect")
                z_work = torch.complex(zr, zi)
            else:  # pml: zero-pad + cosine-squared absorbing sponge (strictly non-expansive!)
                zr = F.pad(z.real, pad6, mode="constant", value=0.0)
                zi = F.pad(z.imag, pad6, mode="constant", value=0.0)
                win = self._pml_window(zr.shape[-3:], p, z.device, z.real.dtype)
                z_work = torch.complex(zr * win, zi * win)
        else:
            z_work = z

        z_k = torch.fft.fftn(z_work, dim=(-3, -2, -1), norm="ortho")
        shape_dhw = z_work.shape[-3:]
        dev, dt = z_work.device, z_work.real.dtype
        if ckpt_symbol and self.training and torch.is_grad_enabled() and any(
            param.requires_grad for param in self.base.parameters()
        ):
            if spacing is not None and self.use_physical_spacing:
                ur, ui = grad_ckpt(
                    lambda c_, sp_: self.compute_physical_symbol(shape_dhw, c_, sp_, dev, dt),
                    cond,
                    spacing,
                    use_reentrant=False,
                )
            else:
                ur, ui = grad_ckpt(
                    lambda c_: self.compute_physical_symbol(shape_dhw, c_, None, dev, dt),
                    cond,
                    use_reentrant=False,
                )
        else:
            ur, ui = self.compute_physical_symbol(shape_dhw, cond, spacing, dev, dt)

        pr, pi = _complex_mul(ur, ui, z_k.real, z_k.imag)
        if self.channel_mix is not None:
            pr, pi = self.channel_mix.forward_ri(pr, pi)
        out = torch.fft.ifftn(torch.complex(pr, pi), dim=(-3, -2, -1), norm="ortho")

        if p > 0:
            if self.boundary_mode == "pml":
                # Interior of win is identically 1.0; cropping discards the damped PML sponge cleanly
                pass
            out = out[..., p:-p, p:-p, p:-p]
        return out


# ---------------------------------------------------------------------------
# P1: Internal Redheffer-Mobius Bounded Complex Residual (strictly fp32, /4 & /2)
# ---------------------------------------------------------------------------
def _redheffer_mobius_update(
    phi_r: torch.Tensor,
    phi_i: torch.Tensor,
    upd_r: torch.Tensor,
    upd_i: torch.Tensor,
    sigma: torch.Tensor,
    alpha_max: float = 0.8,
    min_one_minus_r2: float = 0.04,
):
    """Exact Redheffer-Mobius disk composition with stereographic lift back to physical wave scale.

    Lift:    z = phi / sqrt(|phi|^2 + sigma^2) in D       (|z| < 1)
    Step:    a = alpha_max * tanh(|u| / sigma) * u / (|u| + eps) in D   (|a| < alpha_max <= 0.8)
    Mobius:  z_new = (z + a) / (1 + conj(a) * z) in D     (exact Redheffer star product!)
    Unlift:  phi_new = sigma * z_new / sqrt(max(1 - |z_new|^2, min_one_minus_r2))

    Properties:
      - Exact identity at u = 0 for all normal activations (|phi| < 4.9 * sigma).
      - Strictly bounded against extreme hot-spot outliers (capped smoothly at sigma / sqrt(min_one_minus_r2)).
      - Zero 1/|z|^3 vanishing gradients since |1 + conj(a) z| >= 1 - alpha_max = 0.2 strictly!
    """
    eps = 1e-6
    sig2 = sigma.square()
    inv_norm_phi = (phi_r.square() + phi_i.square() + sig2).rsqrt()
    zr = phi_r * inv_norm_phi
    zi = phi_i * inv_norm_phi

    # Delta u = upd - phi (zero when upd == phi -> exact identity!)
    dr = upd_r - phi_r
    di = upd_i - phi_i
    d_mag = torch.sqrt(dr.square() + di.square() + 1e-12)
    scale_a = alpha_max * torch.tanh(d_mag / sigma) / (d_mag + eps)
    ar = dr * scale_a
    ai = di * scale_a

    # Complex Mobius addition: num = z + a, den = 1 + conj(a) * z = (1 + ar*zr + ai*zi) + i*(ar*zi - ai*zr)
    nr = zr + ar
    ni = zi + ai
    den_r = 1.0 + (ar * zr + ai * zi)
    den_i = ar * zi - ai * zr
    inv_den2 = (den_r.square() + den_i.square()).clamp_min(1e-6).reciprocal()
    zn_r = (nr * den_r + ni * den_i) * inv_den2
    zn_i = (ni * den_r - nr * den_i) * inv_den2

    one_m_r2 = (1.0 - (zn_r.square() + zn_i.square())).clamp_min(min_one_minus_r2)
    unlift = sigma * one_m_r2.rsqrt()
    return zn_r * unlift, zn_i * unlift


class CayleyBornV3Layer3D(nn.Module):
    """Weight-compatible upgrade of CayleyBornV2Layer3D with P4 physical/BC propagator & optional P1 MobiusRes."""

    def __init__(
        self,
        channels: int,
        cond_dims: int = 3,
        groups: int = 2,
        phase_basis_size=(8, 8, 8),
        complex_act: str = "modsilu",
        use_local_dw: bool = True,
        use_channel_mix: bool = False,
        use_physical_spacing: bool = False,
        ref_spacing_mm: float = 2.5,
        boundary_mode: str = "periodic",
        boundary_pad: int = 4,
        use_mobius_res: bool = False,
        mobius_alpha_max: float = 0.8,
    ):
        super().__init__()
        self.propagator = PhysicalUnitaryMultiGroupPropagator3D(
            channels,
            cond_dims=cond_dims,
            phase_basis_size=phase_basis_size,
            use_channel_mix=use_channel_mix,
            use_physical_spacing=use_physical_spacing,
            ref_spacing_mm=ref_spacing_mm,
            boundary_mode=boundary_mode,
            boundary_pad=boundary_pad,
        )
        self.ffn = ComplexFFN3d(channels, groups=groups, complex_act=complex_act)
        self.local_dw = ComplexDWConv3d(channels, kernel_size=3) if use_local_dw else None
        self.local_alpha = nn.Parameter(torch.full((channels,), 0.1)) if use_local_dw else None

        self.v_scale_r = nn.Parameter(torch.ones(channels))
        self.v_scale_i = nn.Parameter(torch.zeros(channels))
        self.src_beta = nn.Parameter(torch.full((channels,), 0.25))
        self.eta_logit = nn.Parameter(torch.zeros(channels))

        self.use_mobius_res = bool(use_mobius_res)
        self.mobius_alpha_max = float(mobius_alpha_max)
        if self.use_mobius_res:
            self.mobius_log_sigma = nn.Parameter(torch.full((channels,), 0.5))  # softplus(0.5)+0.25 ~ 1.22

    def forward_ri(
        self,
        phi_r: torch.Tensor,
        phi_i: torch.Tensor,
        vr: torch.Tensor,
        vi: torch.Tensor,
        src_r: torch.Tensor,
        src_i: torch.Tensor,
        cond: torch.Tensor,
        spacing: torch.Tensor = None,
        conv_dtype=None,
        ckpt_symbol: bool = True,
    ):
        eps = self.propagator.get_eps().view(1, -1, 1, 1, 1)
        vr_l = vr * self.v_scale_r.view(1, -1, 1, 1, 1)
        vi_l = vi * (F.softplus(self.v_scale_i).view(1, -1, 1, 1, 1) + 0.05)

        reflect_fn, _ = _get_cbno_fused()
        zr, zi = reflect_fn(vr_l, vi_l, eps, phi_r, phi_i)

        z_prop = self.propagator(torch.complex(zr, zi), cond, spacing=spacing, ckpt_symbol=ckpt_symbol)

        beta = self.src_beta.view(1, -1, 1, 1, 1)
        zlr = z_prop.real + beta * src_r
        zli = z_prop.imag + beta * src_i
        if self.local_dw is not None:
            lr, li = self.local_dw.forward_ri(zr, zi, conv_dtype=conv_dtype)
            a = self.local_alpha.view(1, -1, 1, 1, 1)
            zlr = zlr + a * lr
            zli = zli + a * li

        fr, fi = self.ffn.forward_ri(zlr, zli, conv_dtype=conv_dtype)
        eta = torch.sigmoid(self.eta_logit).view(1, -1, 1, 1, 1)
        upd_r = (1.0 - eta) * phi_r + eta * (zlr + fr)
        upd_i = (1.0 - eta) * phi_i + eta * (zli + fi)
        if self.use_mobius_res:
            sigma = (F.softplus(self.mobius_log_sigma) + 0.25).view(1, -1, 1, 1, 1)
            return _redheffer_mobius_update(phi_r, phi_i, upd_r, upd_i, sigma, alpha_max=self.mobius_alpha_max)
        return upd_r, upd_i


# ---------------------------------------------------------------------------
# P2 + E7: Structure-Graph & All-Voxel Complex Phasor Attention at /4 (< 1 ms)
# ---------------------------------------------------------------------------
class _ComplexTokenLinear(nn.Module):
    """Exact complex linear layer for token sequences (B, M, C_in) -> (B, M, C_out)."""

    def __init__(self, c_in: int, c_out: int, zero_init: bool = False):
        super().__init__()
        self.wr = nn.Linear(c_in, c_out, bias=True)
        self.wi = nn.Linear(c_in, c_out, bias=True)
        if zero_init:
            nn.init.zeros_(self.wr.weight)
            nn.init.zeros_(self.wi.weight)
            nn.init.zeros_(self.wr.bias)
            nn.init.zeros_(self.wi.bias)
        else:
            std = 1.0 / math.sqrt(2.0 * c_in)
            nn.init.normal_(self.wr.weight, 0.0, std)
            nn.init.normal_(self.wi.weight, 0.0, std)
            nn.init.zeros_(self.wr.bias)
            nn.init.zeros_(self.wi.bias)

    def forward(self, xr: torch.Tensor, xi: torch.Tensor):
        return self.wr(xr) - self.wi(xi), self.wr(xi) + self.wi(xr)


class StructureGraphPhasorBlock3D(nn.Module):
    """P2 + E7: Mask-Pooled Structure-Graph Complex Phasor Attention at /4 (< 1 ms, < 5 MB VRAM).

    Solves non-local inverse TPS trade-offs (PTV <-> OAR compromises) with zero CPU syncs:
      1. Vectorized GPU ``scatter_add_`` pools /4 complex field over M=35 clinical slots
         [0: Air (ignored), 1: Body_Rest, 2..4: PTV levels 1..3, 5..34: OAR indices 1..30].
      2. Runs Hermitian Complex Phasor Self-Attention (constructive +1 & destructive -1 interference).
      3. Broadcasts zero-init FiLM shifts to (V_R, V_I) at /4 while strictly enforcing V_I >= min_vi (Theorem 3!).
    """

    NUM_SLOTS = 35  # 0=air, 1=body_rest, 2..4=PTV 1..3, 5..34=OAR 1..30

    def __init__(self, channels: int, d_attn: int = 32, cond_dims: int = 3, min_vi: float = 0.05, tau: float = 1e-4):
        super().__init__()
        self.channels = int(channels)
        self.d_attn = int(d_attn)
        self.cond_dims = int(cond_dims)
        self.min_vi = float(min_vi)
        self.tau = float(tau)

        self.slot_emb_r = nn.Parameter(torch.zeros(1, self.NUM_SLOTS, channels))
        self.slot_emb_i = nn.Parameter(torch.zeros(1, self.NUM_SLOTS, channels))
        nn.init.normal_(self.slot_emb_r, 0.0, 0.02)
        nn.init.normal_(self.slot_emb_i, 0.0, 0.02)

        self.meta_mlp = nn.Sequential(
            nn.Linear(1 + self.cond_dims, 32),
            nn.SiLU(),
            nn.Linear(32, channels * 2),
        )
        nn.init.zeros_(self.meta_mlp[-1].weight)
        nn.init.zeros_(self.meta_mlp[-1].bias)

        self.q_proj = _ComplexTokenLinear(channels, d_attn)
        self.k_proj = _ComplexTokenLinear(channels, d_attn)
        self.v_proj = _ComplexTokenLinear(channels, channels)
        self.out_proj = _ComplexTokenLinear(channels, channels)

        # Zero-init potential FiLM readout: exact identity at Step 0, strict Theorem-3 V_I >= min_vi!
        self.to_v_film = nn.Linear(channels * 2, channels * 2)
        nn.init.zeros_(self.to_v_film.weight)
        nn.init.zeros_(self.to_v_film.bias)

    @staticmethod
    def _build_slot_map(batch, x_pad, glob_dhw):
        """Zero-sync GPU slot ID map of shape (B, Dg, Hg, Wg) in 0..34, voxel-aligned with x_pad (pad_to_multiple 32)."""
        bsz = x_pad.shape[0]
        dev = x_pad.device
        # Body mask at /4 (pad to exact same multiple-of-32 grid as x_pad before /4 downsampling!)
        if isinstance(batch, dict) and "body" in batch:
            body_raw, _ = pad_to_multiple(batch["body"].to(device=dev, dtype=torch.float32), 32)
            body_g = F.interpolate(body_raw, size=glob_dhw, mode="nearest")[:, 0] > 0.5
        elif x_pad.shape[1] >= 4:
            body_g = F.interpolate(x_pad[:, 3:4].float(), size=glob_dhw, mode="nearest")[:, 0] > 0.5
        else:
            body_g = torch.ones((bsz, *glob_dhw), device=dev, dtype=torch.bool)

        slots = body_g.long()  # 0=air, 1=body_rest

        # OAR slots 5..34
        if isinstance(batch, dict) and "oar_idx" in batch:
            oar = batch["oar_idx"].to(device=dev, dtype=torch.float32)
            if oar.ndim == 4:
                oar = oar.unsqueeze(1)
            oar_pad, _ = pad_to_multiple(oar, 32)
            oar_g = F.interpolate(oar_pad, size=glob_dhw, mode="nearest")[:, 0].long().clamp(0, 30)
            slots = torch.where(oar_g > 0, oar_g + 4, slots)

        # PTV level slots 2..4 (highest priority)
        if isinstance(batch, dict) and "ptv_lvl" in batch:
            ptv = batch["ptv_lvl"].to(device=dev, dtype=torch.float32)
            if ptv.ndim == 4:
                ptv = ptv.unsqueeze(1)
            ptv_pad, _ = pad_to_multiple(ptv, 32)
            ptv_g = F.interpolate(ptv_pad, size=glob_dhw, mode="nearest")[:, 0].long().clamp(0, 3)
            slots = torch.where(ptv_g > 0, ptv_g + 1, slots)
        else:
            # Graceful fallback for synthetic unit tests: derive PTV slot 2 from channel 0
            ptv_g = F.interpolate(x_pad[:, 0:1].float(), size=glob_dhw, mode="nearest")[:, 0] > 0.5
            slots = torch.where(ptv_g, torch.full_like(slots, 2), slots)

        return slots  # (B, Dg, Hg, Wg) in 0..34

    def forward(
        self,
        phi_r: torch.Tensor,
        phi_i: torch.Tensor,
        vr_g: torch.Tensor,
        vi_g: torch.Tensor,
        cond: torch.Tensor,
        batch,
        x_pad: torch.Tensor,
    ):
        b, c, dg, hg, wg = phi_r.shape
        n = dg * hg * wg
        m = self.NUM_SLOTS

        slots = self._build_slot_map(batch, x_pad, (dg, hg, wg))  # (B, Dg, Hg, Wg)
        s_flat = slots.reshape(b, n)  # (B, N)
        idx_c = s_flat.unsqueeze(1).expand(b, c, n)  # (B, C, N)

        # Vectorized zero-sync mask pooling into (B, M, C)
        sum_r = torch.zeros((b, c, m), device=phi_r.device, dtype=torch.float32)
        sum_i = torch.zeros((b, c, m), device=phi_r.device, dtype=torch.float32)
        cnt = torch.zeros((b, 1, m), device=phi_r.device, dtype=torch.float32)

        sum_r.scatter_add_(2, idx_c, phi_r.float().reshape(b, c, n))
        sum_i.scatter_add_(2, idx_c, phi_i.float().reshape(b, c, n))
        cnt.scatter_add_(2, s_flat.unsqueeze(1), torch.ones((b, 1, n), device=phi_r.device, dtype=torch.float32))

        # Exclude slot 0 (air) from active attention mask
        present = (cnt[:, 0, :] > 0.5)  # (B, M)
        present[:, 0] = False
        den = cnt.clamp_min(1.0)
        tr = (sum_r / den).transpose(1, 2)  # (B, M, C)
        ti = (sum_i / den).transpose(1, 2)

        # Add structure identity embedding + log-volume/modality metadata
        log_vol = torch.log1p(cnt[:, 0, :]).unsqueeze(-1) / math.log(float(n) + 1.0)  # (B, M, 1)
        c_exp = cond[:, : self.cond_dims].to(device=phi_r.device, dtype=torch.float32).unsqueeze(1).expand(b, m, self.cond_dims)
        mr, mi = self.meta_mlp(torch.cat([log_vol, c_exp], dim=-1)).chunk(2, dim=-1)
        tr = tr + self.slot_emb_r + mr
        ti = ti + self.slot_emb_i + mi

        # Hermitian Complex Phasor Self-Attention (allows constructive +1 & destructive -1 interference!)
        qr, qi = self.q_proj(tr, ti)  # (B, M, d)
        kr, ki = self.k_proj(tr, ti)
        vr_t, vi_t = self.v_proj(tr, ti)  # (B, M, C)

        # <q_m, k_n> = (qr*kr + qi*ki) + i*(qr*ki - qi*kr)
        att_r = torch.bmm(qr, kr.transpose(1, 2)) + torch.bmm(qi, ki.transpose(1, 2))  # (B, M, M)
        att_i = torch.bmm(qr, ki.transpose(1, 2)) - torch.bmm(qi, kr.transpose(1, 2))

        pmask = present.float()  # (B, M)
        att_r = att_r * pmask.unsqueeze(1)
        att_i = att_i * pmask.unsqueeze(1)

        q_norm = torch.sqrt(qr.square().sum(dim=-1, keepdim=True) + qi.square().sum(dim=-1, keepdim=True) + 1e-8)  # (B, M, 1)
        k_norm = torch.sqrt(kr.square().sum(dim=-1) + ki.square().sum(dim=-1) + 1e-8) * pmask  # (B, M)
        k_sum = k_norm.sum(dim=-1, keepdim=True).unsqueeze(-1)  # (B, 1, 1)
        norm_den = (q_norm * k_sum + self.tau).reciprocal()
        att_r = att_r * norm_den
        att_i = att_i * norm_den

        # Complex weighted sum: (att_r + i*att_i) @ (vr_t + i*vi_t)
        ur = torch.bmm(att_r, vr_t) - torch.bmm(att_i, vi_t)
        ui = torch.bmm(att_r, vi_t) + torch.bmm(att_i, vr_t)
        ur, ui = self.out_proj(ur, ui)

        # Zero-init FiLM shifts per structure slot, zeroed cleanly on air slot 0
        film = self.to_v_film(torch.cat([ur, ui], dim=-1)) * pmask.unsqueeze(-1)  # (B, M, 2C)
        d_vr, d_vi = film.chunk(2, dim=-1)  # each (B, M, C)

        # Gather back to /4 spatial grid: (B, C, M) gather (B, C, N) -> (B, C, Dg, Hg, Wg)
        d_vr_vox = torch.gather(d_vr.transpose(1, 2), 2, idx_c).reshape(b, c, dg, hg, wg)
        d_vi_vox = torch.gather(d_vi.transpose(1, 2), 2, idx_c).reshape(b, c, dg, hg, wg)

        # Modulate spatial potential while strictly preserving Theorem 3 (V_I >= min_vi > 0) & Step-0 identity!
        vr_new = vr_g * (1.0 + torch.tanh(d_vr_vox))
        vi_new = self.min_vi + (vi_g - self.min_vi).clamp_min(0.0) * torch.exp(torch.tanh(d_vi_vox))
        return vr_new, vi_new


class VoxelComplexPhasorBlock3D(nn.Module):
    """Pure P2 Universal Linear O(N*d^2) Complex Phasor Attention at /4 (benchmark control vs StructureGraph)."""

    def __init__(self, channels: int, d_attn: int = 32, tau: float = 1e-4):
        super().__init__()
        self.channels = int(channels)
        self.d_attn = int(d_attn)
        self.tau = float(tau)
        self.norm = ComplexRMSNorm(channels)
        self.q_r = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.q_i = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.k_r = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.k_i = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.v_r = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.v_i = nn.Conv3d(channels, d_attn, kernel_size=1)
        self.out_r = nn.Conv3d(d_attn, channels, kernel_size=1)
        self.out_i = nn.Conv3d(d_attn, channels, kernel_size=1)
        # Zero-init output projection -> exact identity at Step 0
        nn.init.zeros_(self.out_r.weight)
        nn.init.zeros_(self.out_i.weight)
        nn.init.zeros_(self.out_r.bias)
        nn.init.zeros_(self.out_i.bias)

    def forward(self, phi_r: torch.Tensor, phi_i: torch.Tensor, conv_dtype=None):
        b, c, dg, hg, wg = phi_r.shape
        n = dg * hg * wg
        d = self.d_attn
        nr, ni = self.norm.forward_ri(phi_r, phi_i, out_dtype=conv_dtype)
        qr, qi = _complex_pointwise_pair(self.q_r, self.q_i, nr, ni, conv_dtype=conv_dtype, out_fp32=True)
        kr, ki = _complex_pointwise_pair(self.k_r, self.k_i, nr, ni, conv_dtype=conv_dtype, out_fp32=True)
        vr, vi = _complex_pointwise_pair(self.v_r, self.v_i, nr, ni, conv_dtype=conv_dtype, out_fp32=True)

        qr_f, qi_f = qr.reshape(b, d, n), qi.reshape(b, d, n)
        kr_f, ki_f = kr.reshape(b, d, n), ki.reshape(b, d, n)
        vr_f, vi_f = vr.reshape(b, d, n), vi.reshape(b, d, n)

        # Global complex memory Phi = sum_j conj(k_j) v_j^T in C^{d x d}
        # conj(k) * v = (kr*vr + ki*vi) + i*(kr*vi - ki*vr)
        mem_r = torch.bmm(kr_f, vr_f.transpose(1, 2)) + torch.bmm(ki_f, vi_f.transpose(1, 2))  # (B, d, d)
        mem_i = torch.bmm(kr_f, vi_f.transpose(1, 2)) - torch.bmm(ki_f, vr_f.transpose(1, 2))

        # Query readout y_i = q_i^T Phi / (||q_i|| * ||sum_j conj(k_j)|| + tau)
        yr = torch.bmm(mem_r.transpose(1, 2), qr_f) - torch.bmm(mem_i.transpose(1, 2), qi_f)  # (B, d, N)
        yi = torch.bmm(mem_r.transpose(1, 2), qi_f) + torch.bmm(mem_i.transpose(1, 2), qr_f)

        q_norm = torch.sqrt(qr_f.square().sum(dim=1, keepdim=True) + qi_f.square().sum(dim=1, keepdim=True) + 1e-8)
        ks_r = kr_f.sum(dim=2, keepdim=True)
        ks_i = ki_f.sum(dim=2, keepdim=True)
        k_sum_norm = torch.sqrt(ks_r.square().sum(dim=1, keepdim=True) + ks_i.square().sum(dim=1, keepdim=True) + 1e-8)
        den = (q_norm * k_sum_norm + self.tau).reciprocal()
        yr = (yr * den).reshape(b, d, dg, hg, wg)
        yi = (yi * den).reshape(b, d, dg, hg, wg)

        dr, di = _complex_pointwise_pair(self.out_r, self.out_i, yr, yi, conv_dtype=conv_dtype, out_fp32=True)
        return phi_r + dr, phi_i + di


# ---------------------------------------------------------------------------
# P3: Parallel Semicircle Uncertainty Head (Zero-Harm to CoherentBornReadout3D)
# ---------------------------------------------------------------------------
class SemicircleUncertaintyHead3D(nn.Module):
    """P3 Universal Primitive: Parallel Polar Semicircle Uncertainty Readout on /1 wavefield (< 1.5 ms, ~7.4K params).

    Takes ``[pf_r, pf_i, pred.detach()]`` (so uncertainty loss never corrupts L1 Born readout!) and predicts:
      - ``unc_psi = sigma(c) * (tanh(ell) + i * sech(ell))`` in the closed upper unit disk D̄_+ (fp32)
      - ``unc_map = 1 - |unc_psi|^2 == 1 - sigma(c)^2`` in (0, 1) (exact Jensen conditional variance proxy!)
    """

    def __init__(self, c_fine: int, hidden: int = 16, gamma: float = 5.0, detach_backbone: bool = False):
        super().__init__()
        self.gamma = float(gamma)
        self.detach_backbone = bool(detach_backbone)
        in_ch = 2 * int(c_fine) + 1
        self.conv1 = nn.Conv3d(in_ch, int(hidden), kernel_size=3, padding=1, bias=True)
        self.conv2 = nn.Conv3d(int(hidden), 2, kernel_size=1, bias=True)
        # Initialize ell near 0 and confidence c_logit near 0.5 so U_dose starts around ~0.6 (healthy gradients)
        nn.init.normal_(self.conv2.weight, 0.0, 0.02)
        nn.init.constant_(self.conv2.bias, 0.0)
        with torch.no_grad():
            self.conv2.bias[1] = 0.5

    def forward(self, pf_r: torch.Tensor, pf_i: torch.Tensor, pred: torch.Tensor, conv_dtype=None):
        if self.detach_backbone:
            pf_r, pf_i = pf_r.detach(), pf_i.detach()
        # Normalize detached dose anchor to O(1) for clean feature conditioning
        p_norm = torch.tanh(pred.detach().float().clamp_min(0.0) / self.gamma)
        feat = torch.cat([pf_r.float(), pf_i.float(), p_norm], dim=1)
        if conv_dtype is not None and conv_dtype != torch.float32:
            with torch.autocast(device_type=feat.device.type, dtype=conv_dtype, enabled=True):
                h = F.silu(self.conv1(feat))
        else:
            h = F.silu(self.conv1(feat))
        # Strict fp32 for polar semicircle geometry (CPN-Net Rule #1!)
        with torch.autocast(device_type=feat.device.type, enabled=False):
            lc = self.conv2(h.float())
            ell = lc[:, 0:1].clamp(-8.0, 8.0)
            conf = torch.sigmoid(lc[:, 1:2])
            tanh_l = torch.tanh(ell)
            sech_l = torch.cosh(ell).reciprocal()
            psi_r = conf * tanh_l
            psi_i = conf * sech_l
            unc_psi = torch.cat([psi_r, psi_i], dim=1)
            unc_map = (1.0 - conf.square()).clamp(0.0, 1.0)
        return unc_psi, unc_map


class LaplacianUncertaintyHead3D(nn.Module):
    """Direct Heteroscedastic Laplacian NLL Uncertainty Head on /1 wavefield (~26K params, < 2 ms, < 1 GB frozen).

    Eliminates both the D=0 semicircle cusp and tanh Jacobian curvature distortion by predicting log-scale
    ``log_b = log(E[|D - D_hat| | X])`` directly in linear dose units from ``[pf_r, pf_i, pred, ||grad pred||, pred - psi0]``.
    Outputs:
      - ``unc_lap = [pred.detach(), log_b]`` (B, 2, D, H, W) in fp32 for ``LaplacianUncertaintyLoss``
      - ``unc_sigma = exp(log_b)``           (B, 1, D, H, W) expected MAE in network units (multiply by dose_div -> Gy)
    """

    def __init__(
        self,
        c_fine: int,
        hidden: int = 24,
        detach_backbone: bool = True,
        min_log_sigma: float = -4.5,
        max_log_sigma: float = 2.0,
    ):
        super().__init__()
        self.detach_backbone = bool(detach_backbone)
        self.min_log_sigma = float(min_log_sigma)
        self.max_log_sigma = float(max_log_sigma)
        in_ch = 2 * int(c_fine) + 3
        hid = int(hidden)
        self.conv1 = nn.Conv3d(in_ch, hid, kernel_size=3, padding=1, bias=False)
        self.gn1 = _gn(hid)
        self.conv2 = nn.Conv3d(hid, hid, kernel_size=3, padding=1, bias=False)
        self.gn2 = _gn(hid)
        self.out_conv = nn.Conv3d(hid, 1, kernel_size=1, bias=True)
        nn.init.normal_(self.out_conv.weight, 0.0, 0.01)
        nn.init.constant_(self.out_conv.bias, math.log(0.20))  # ~2.0 Gy initial predicted MAE

    @staticmethod
    def _grad_mag(x: torch.Tensor) -> torch.Tensor:
        """Fast replicate-boundary 3D gradient magnitude ||grad(x)||_2 (highlights steep penumbra & OAR cliffs)."""
        dz = F.pad(x, (0, 0, 0, 0, 1, 1), mode="replicate")
        dz = 0.5 * (dz[:, :, 2:, :, :] - dz[:, :, :-2, :, :])
        dy = F.pad(x, (0, 0, 1, 1, 0, 0), mode="replicate")
        dy = 0.5 * (dy[:, :, :, 2:, :] - dy[:, :, :, :-2, :])
        dx = F.pad(x, (1, 1, 0, 0, 0, 0), mode="replicate")
        dx = 0.5 * (dx[:, :, :, :, 2:] - dx[:, :, :, :, :-2])
        return torch.log1p(torch.sqrt(dz.square() + dy.square() + dx.square() + 1e-8))

    def forward(
        self,
        pf_r: torch.Tensor,
        pf_i: torch.Tensor,
        pred: torch.Tensor,
        psi0: torch.Tensor = None,
        conv_dtype=None,
    ):
        if self.detach_backbone:
            pf_r, pf_i = pf_r.detach(), pf_i.detach()
        pred_d = pred.detach().float()
        p_norm = pred_d * (1.0 / 7.0)
        g_mag = self._grad_mag(pred_d)
        delta_p0 = (pred_d - psi0.detach().float()) * (1.0 / 7.0) if psi0 is not None else torch.zeros_like(pred_d)
        feat = torch.cat([pf_r.float(), pf_i.float(), p_norm, g_mag, delta_p0], dim=1)

        if conv_dtype is not None and conv_dtype != torch.float32:
            with torch.autocast(device_type=feat.device.type, dtype=conv_dtype, enabled=True):
                h = F.silu(self.gn1(self.conv1(feat)))
                h = h + F.silu(self.gn2(self.conv2(h)))
        else:
            h = F.silu(self.gn1(self.conv1(feat)))
            h = h + F.silu(self.gn2(self.conv2(h)))

        with torch.autocast(device_type=feat.device.type, enabled=False):
            log_sigma = self.out_conv(h.float()).clamp(self.min_log_sigma, self.max_log_sigma)
            unc_sigma = torch.exp(log_sigma)
            unc_lap = torch.cat([pred_d, log_sigma], dim=1)
        return unc_lap, unc_sigma


# ---------------------------------------------------------------------------
# Bonus Mod 4: Invertible Mobius Dose-Style / Pareto Calibration Slider
# ---------------------------------------------------------------------------
class MobiusDoseCalibrator(nn.Module):
    """Mod 4 Deployment Utility: Invertible 1-parameter (or per-structure) Mobius dose-style / Pareto calibrator.

    Maps dose ``D >= 0`` onto the upper unit semicircle ``S^1_+`` via ``s(D) = 2*tanh(D/gamma) - 1``, applies
    the exact disk automorphism ``M_a(Psi) = (Psi + a) / (1 + a*Psi)`` with ``a = tanh(dt / 2) in (-1, 1)``,
    and inverts smoothly back to physical dose ``D_cal >= 0``.

    Guaranteed properties:
      - Exact zero-shift identity at ``dt = 0`` (``D_cal == D`` to ~1e-6).
      - Exact invertibility: ``M_{-a}(M_a(Psi)) == Psi`` to ~1e-6.
      - Strict positivity & half-disk closure: ``|M_a(Psi)| == 1``, ``Im(M_a(Psi)) >= 0``, ``D_cal >= 0``.
    """

    def __init__(self, gamma: float = 5.0, n_structures: int = 0):
        super().__init__()
        self.gamma = float(gamma)
        self.n_structures = int(n_structures)
        self.delta_t = nn.Parameter(torch.zeros(1))
        self.struct_delta_t = nn.Parameter(torch.zeros(self.n_structures + 1)) if self.n_structures > 0 else None

    def shift_semicircle(self, s: torch.Tensor, dt: torch.Tensor):
        """Exact real-a Mobius automorphism on upper unit semicircle: returns (s_new, im_new)."""
        s = s.double().clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        im = torch.sqrt((1.0 - s.square()).clamp_min(0.0))
        a = torch.tanh(0.5 * dt.double())
        # M_a(s + i*im) = [(s + a) + i*im] / [(1 + a*s) + i*(a*im)]
        nr = s + a
        ni = im
        dr = 1.0 + a * s
        di = a * im
        inv_d2 = (dr.square() + di.square()).reciprocal()
        sr_new = (nr * dr + ni * di) * inv_d2
        si_new = (ni * dr - nr * di) * inv_d2
        return sr_new.clamp(-1.0 + 1e-7, 1.0 - 1e-7), si_new.clamp_min(0.0)

    def forward(self, dose: torch.Tensor, struct_idx: torch.Tensor = None, inverse: bool = False) -> torch.Tensor:
        with torch.autocast(device_type=dose.device.type, enabled=False):
            d = dose.float()
            pos_mask = d > 0.0
            dt = self.delta_t.to(device=d.device, dtype=torch.float64)
            if self.struct_delta_t is not None and struct_idx is not None:
                idx = struct_idx.to(device=d.device, dtype=torch.long).clamp(0, self.n_structures)
                if idx.ndim == d.ndim - 1:
                    idx = idx.unsqueeze(1)
                dt = dt + self.struct_delta_t.to(device=d.device, dtype=torch.float64)[idx]
            if inverse:
                dt = -dt
            s = 2.0 * torch.tanh(d.double().clamp_min(0.0) / self.gamma) - 1.0
            s_new, _ = self.shift_semicircle(s, dt)
            u = (0.5 * (s_new + 1.0)).clamp(0.0, 1.0 - 1e-7)
            d_cal = (self.gamma * torch.atanh(u)).to(dose.dtype)
            return torch.where(pos_mask, d_cal, torch.zeros_like(d_cal))


# ---------------------------------------------------------------------------
# Primary Incident Field with explicit channel indices (safe under OneHotOAR!)
# ---------------------------------------------------------------------------
class PrimaryIncidentFieldV3(nn.Module):
    """Exact state_dict parity with PrimaryIncidentField3D (raw_a_ptv, raw_a_beam),
    with configurable body_channel / beam_channel (OneHotOAR safe!) AND optional zero-init
    6 MV ray-traced primary dose fusion (``ray_channel``) for exact Step-0 warm-start parity."""

    def __init__(self, in_channels: int, body_channel: int = 3, beam_channel: int = 5, ray_channel: int = None):
        super().__init__()
        self.body_channel = int(body_channel)
        self.beam_channel = int(beam_channel)
        self.ray_channel = int(ray_channel) if ray_channel is not None else None
        self.has_phys_channels = int(in_channels) > max(self.body_channel, self.beam_channel)
        self.raw_a_ptv = nn.Parameter(torch.tensor(0.30))
        self.raw_a_beam = nn.Parameter(torch.tensor(-0.85))
        self.a_ray = nn.Parameter(torch.zeros(())) if (self.ray_channel is not None and self.ray_channel < int(in_channels)) else None

    def forward(self, x_pad: torch.Tensor) -> torch.Tensor:
        a_ptv = F.softplus(self.raw_a_ptv)
        a_beam = F.softplus(self.raw_a_beam)
        if self.has_phys_channels:
            ptv_rx = torch.maximum(x_pad[:, 0:1].float(), x_pad[:, 1:2].float()).clamp_min(0.0)
            body = (x_pad[:, self.body_channel : self.body_channel + 1].float() > 0.5).float()
            beam = x_pad[:, self.beam_channel : self.beam_channel + 1].float().clamp_min(0.0)
            base = a_ptv * ptv_rx + a_beam * beam
            if self.a_ray is not None:
                d_ray = x_pad[:, self.ray_channel : self.ray_channel + 1].float().clamp_min(0.0)
                base = (base + self.a_ray * d_ray).clamp_min(0.0)
            return base * body
        return a_ptv * x_pad[:, 0:1].float().clamp_min(0.0) + 0.0 * a_beam


# ---------------------------------------------------------------------------
# CBNO-3D v3 Main Model (100% v2-weight-compatible + modular OFAT switches)
# ---------------------------------------------------------------------------
@MODELS.register("cbno3d_v3")
class CBNO3Dv3(nn.Module):
    """Multi-Scale Coherent Cayley-Born Neural Operator v3 with modular OFAT CPN-Net crossovers (P1-P4, E6-E7)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        c_global: int = 64,
        c_mid: int = 24,
        c_fine: int = 8,
        n_global_layers: int = 4,
        n_mid_layers: int = 2,
        n_fine_steps: int = 1,
        groups_global: int = 2,
        groups_mid: int = 1,
        groups_fine: int = 1,
        cond_dims: int = 3,
        anat_channels: int = 5,
        body_channel: int = 3,
        beam_channel: int = 5,
        ray_channel: int = None,
        phase_basis_size=(8, 8, 8),
        complex_act: str = "modsilu",
        use_local_dw: bool = True,
        use_channel_mix: bool = True,
        use_coherent_primary: bool = True,
        min_vi: float = 0.05,
        readout_mode: str = "born_amp",
        deep_supervision: bool = True,
        use_checkpoint: bool = True,
        checkpoint_mode: str = "fine",
        # --- Modular OFAT CPN-Net Crossover Switches (all default OFF -> exact v2 anchor!) ---
        use_semicircle_unc: bool = False,
        unc_mode: str = "semicircle",
        unc_gamma: float = 5.0,
        unc_hidden: int = 16,
        detach_unc_backbone: bool = False,
        use_physical_spacing: bool = False,
        ref_spacing_mm: float = 2.5,
        boundary_mode: str = "periodic",
        boundary_pad: int = 4,
        mid_boundary_mode: str = "periodic",
        phasor_mode: str = "none",
        phasor_dim: int = 32,
        use_mobius_res: bool = False,
        mobius_alpha_max: float = 0.8,
        use_se_potential: bool = False,
        return_born_psi: bool = False,
        **_unused,
    ):
        super().__init__()
        self.c_global = int(c_global)
        self.c_mid = int(c_mid)
        self.c_fine = int(c_fine)
        self.cond_dims = int(cond_dims)
        self.deep_supervision = bool(deep_supervision)
        self.use_coherent_primary = bool(use_coherent_primary)
        self.use_semicircle_unc = bool(use_semicircle_unc)
        self.unc_mode = str(unc_mode).lower()
        if self.unc_mode not in ("semicircle", "laplacian"):
            raise ValueError(f"unc_mode must be semicircle|laplacian, got '{unc_mode}'")
        self.use_physical_spacing = bool(use_physical_spacing)
        self.ref_spacing_mm = float(ref_spacing_mm)
        self.return_born_psi = bool(return_born_psi)
        self.phasor_mode = str(phasor_mode).lower()
        if self.phasor_mode not in ("none", "structure_graph", "voxel"):
            raise ValueError(f"phasor_mode must be none|structure_graph|voxel, got '{phasor_mode}'")

        if checkpoint_mode is None:
            self.checkpoint_mode = "fine" if use_checkpoint else "none"
        else:
            self.checkpoint_mode = str(checkpoint_mode).lower()
            if self.checkpoint_mode not in ("all", "mid", "fine", "none"):
                raise ValueError(f"checkpoint_mode must be all|mid|fine|none, got '{checkpoint_mode}'")

        # Encoders (exact v2 parameter names!)
        self.potential_enc = MultiScalePotentialEncoderV3(
            in_channels,
            c_fine=c_fine,
            c_mid=c_mid,
            c_global=c_global,
            cond_dims=cond_dims,
            min_vi=min_vi,
            use_se=use_se_potential,
        )
        self.source_enc = MultiScaleComplexSourceEncoder3D(
            in_channels, c_fine=c_fine, c_mid=c_mid, c_global=c_global, anat_channels=anat_channels
        )
        self.primary_field = (
            PrimaryIncidentFieldV3(
                in_channels, body_channel=body_channel, beam_channel=beam_channel, ray_channel=ray_channel
            )
            if self.use_coherent_primary
            else None
        )

        # Regime I: Global Compton Photon Scattering (/4) + P4 physical-mm & bounded Neumann/PML + P1 optional MobiusRes
        self.init_prop_g = PhysicalUnitaryMultiGroupPropagator3D(
            c_global,
            cond_dims=cond_dims,
            phase_basis_size=phase_basis_size,
            use_channel_mix=use_channel_mix,
            use_physical_spacing=use_physical_spacing,
            ref_spacing_mm=ref_spacing_mm,
            boundary_mode=boundary_mode,
            boundary_pad=boundary_pad,
        )
        self.global_layers = nn.ModuleList(
            [
                CayleyBornV3Layer3D(
                    channels=c_global,
                    cond_dims=cond_dims,
                    groups=groups_global,
                    phase_basis_size=phase_basis_size,
                    complex_act=complex_act,
                    use_local_dw=use_local_dw,
                    use_channel_mix=use_channel_mix,
                    use_physical_spacing=use_physical_spacing,
                    ref_spacing_mm=ref_spacing_mm,
                    boundary_mode=boundary_mode,
                    boundary_pad=boundary_pad,
                    use_mobius_res=use_mobius_res,
                    mobius_alpha_max=mobius_alpha_max,
                )
                for _ in range(int(n_global_layers))
            ]
        )
        self.log_eps_out_g = nn.Parameter(torch.zeros(c_global))

        # P2 + E7: Optional Complex Phasor Attention at /4 (placed mid-cascade after global_layers[1] so it modulates V_g!)
        if self.phasor_mode == "structure_graph":
            self.phasor_block = StructureGraphPhasorBlock3D(
                channels=c_global, d_attn=phasor_dim, cond_dims=cond_dims, min_vi=min_vi
            )
        elif self.phasor_mode == "voxel":
            self.phasor_block = VoxelComplexPhasorBlock3D(channels=c_global, d_attn=phasor_dim)
        else:
            self.phasor_block = None

        # Lift /4 -> /2
        self.lift_gm_r = nn.Conv3d(c_global, c_mid, kernel_size=1, bias=False)
        self.lift_gm_i = nn.Conv3d(c_global, c_mid, kernel_size=1, bias=False)
        std_gm = 1.0 / math.sqrt(2.0 * c_global)
        nn.init.normal_(self.lift_gm_r.weight, 0.0, std_gm)
        nn.init.normal_(self.lift_gm_i.weight, 0.0, std_gm)

        # Regime II: Mesoscopic Heterogeneous Scattering (/2; Guardrail #2: default periodic on /2 to never OOM T4)
        self.mid_layers = nn.ModuleList(
            [
                CayleyBornV3Layer3D(
                    channels=c_mid,
                    cond_dims=cond_dims,
                    groups=groups_mid,
                    phase_basis_size=phase_basis_size,
                    complex_act=complex_act,
                    use_local_dw=use_local_dw,
                    use_channel_mix=False,
                    use_physical_spacing=use_physical_spacing,
                    ref_spacing_mm=ref_spacing_mm,
                    boundary_mode=mid_boundary_mode,
                    boundary_pad=boundary_pad,
                    use_mobius_res=use_mobius_res,
                    mobius_alpha_max=mobius_alpha_max,
                )
                for _ in range(int(n_mid_layers))
            ]
        )
        self.log_eps_out_m = nn.Parameter(torch.zeros(c_mid))

        # Lift /2 -> /1
        self.lift_mf_r = nn.Conv3d(c_mid, c_fine, kernel_size=1, bias=False)
        self.lift_mf_i = nn.Conv3d(c_mid, c_fine, kernel_size=1, bias=False)
        std_mf = 1.0 / math.sqrt(2.0 * c_mid)
        nn.init.normal_(self.lift_mf_r.weight, 0.0, std_mf)
        nn.init.normal_(self.lift_mf_i.weight, 0.0, std_mf)

        # Regime III: Un-Pooled Electron Penumbra (/1)
        self.fine_steps = nn.ModuleList(
            [FastElectronComplexBlock3D(c_fine, groups=groups_fine, complex_act=complex_act) for _ in range(int(n_fine_steps))]
        )

        # Coherent Born-Rule Readouts (/1 primary + optional /2, /4 deep supervision)
        self.readout = CoherentBornReadout3D(c_fine, mode=readout_mode)
        self.mid_readout = CoherentBornReadout3D(c_mid, mode=readout_mode) if self.deep_supervision else None
        self.global_readout = CoherentBornReadout3D(c_global, mode=readout_mode) if self.deep_supervision else None

        # P3: Optional Parallel Uncertainty Head (named ``unc_head`` for clean trainable_prefixes!)
        if self.use_semicircle_unc:
            if self.unc_mode == "laplacian":
                self.unc_head = LaplacianUncertaintyHead3D(
                    c_fine=c_fine, hidden=unc_hidden, detach_backbone=detach_unc_backbone
                )
            else:
                self.unc_head = SemicircleUncertaintyHead3D(
                    c_fine=c_fine, hidden=unc_hidden, gamma=unc_gamma, detach_backbone=detach_unc_backbone
                )
        else:
            self.unc_head = None

    def _get_cond(self, batch, x):
        if isinstance(batch, dict) and "cond" in batch:
            return batch["cond"].to(device=x.device, dtype=torch.float32)
        return x.new_zeros((x.shape[0], self.cond_dims), dtype=torch.float32)

    def _get_spacing(self, batch, x):
        if not self.use_physical_spacing:
            return None
        if isinstance(batch, dict) and "spacing" in batch:
            sp = batch["spacing"].to(device=x.device, dtype=torch.float32)
            if sp.ndim == 1:
                sp = sp.unsqueeze(0).expand(x.shape[0], -1)
            return sp
        return x.new_full((x.shape[0], 3), self.ref_spacing_mm, dtype=torch.float32)

    @staticmethod
    def _needs_grad(mod, *tensors):
        if not torch.is_grad_enabled():
            return False
        if any(torch.is_tensor(t) and t.requires_grad for t in tensors):
            return True
        return any(p.requires_grad for p in mod.parameters())

    @staticmethod
    def _inv_precond(pr, pi, vr, vi, log_eps_out):
        eps_out = (F.softplus(log_eps_out) + 0.1).view(1, -1, 1, 1, 1)
        vip = vi + eps_out
        inv_den = (vr.square() + vip.square()).reciprocal()
        return (pr * vr + pi * vip) * inv_den, (pi * vr - pr * vip) * inv_den

    def _run_layer(self, layer, do_ckpt, pr, pi, vr, vi, sr, si, cond, spacing, conv_dtype):
        if do_ckpt and self.training and self._needs_grad(layer, pr, pi, vr, vi, sr, si):
            if spacing is not None:
                def _fn(pr_, pi_, vr_, vi_, sr_, si_, c_, sp_):
                    return layer.forward_ri(
                        pr_, pi_, vr_, vi_, sr_, si_, c_, spacing=sp_, conv_dtype=conv_dtype, ckpt_symbol=False
                    )
                return grad_ckpt(_fn, pr, pi, vr, vi, sr, si, cond, spacing, use_reentrant=False)

            def _fn(pr_, pi_, vr_, vi_, sr_, si_, c_):
                return layer.forward_ri(
                    pr_, pi_, vr_, vi_, sr_, si_, c_, spacing=None, conv_dtype=conv_dtype, ckpt_symbol=False
                )
            return grad_ckpt(_fn, pr, pi, vr, vi, sr, si, cond, use_reentrant=False)

        ckpt_sym = (pr.shape[-1] >= 96) and self._needs_grad(layer.propagator.base, pr)
        return layer.forward_ri(
            pr, pi, vr, vi, sr, si, cond, spacing=spacing, conv_dtype=conv_dtype, ckpt_symbol=ckpt_sym
        )

    def _run_fine(self, step, pr, pi, vr, vi, conv_dtype):
        if self.training and self.checkpoint_mode in ("all", "mid", "fine") and self._needs_grad(step, pr, pi, vr, vi):
            def _fn(pr_, pi_, vr_, vi_):
                return step.forward_ri(pr_, pi_, vr_, vi_, conv_dtype=conv_dtype)
            return grad_ckpt(_fn, pr, pi, vr, vi, use_reentrant=False)
        return step.forward_ri(pr, pi, vr, vi, conv_dtype=conv_dtype)

    def _backbone_requires_grad(self) -> bool:
        for name, p in self.named_parameters():
            if not name.startswith("unc_head.") and p.requires_grad:
                return True
        return False

    def _readout_with_psi(self, psi_r: torch.Tensor, psi_i: torch.Tensor, psi0: torch.Tensor = None, conv_dtype=None):
        """Exact CoherentBornReadout3D forward also returning the weighted complex Born vector [Re(psi), Im(psi)]."""
        rd = self.readout
        zr, zi = rd.mixer.forward_ri(psi_r, psi_i, conv_dtype=conv_dtype, out_fp32=True)
        g = rd.scat_gain.view(1, -1, 1, 1, 1)
        zr = zr * g
        zi = zi * g
        if psi0 is not None:
            z0r = zr[:, :1] + psi0
            zr = torch.cat([z0r, zr[:, 1:]], dim=1) if zr.shape[1] > 1 else z0r
        w = F.softplus(rd.log_w).view(1, -1, 1, 1, 1)
        wr = w * zr
        wi = w * zi
        energy = (wr.square() + wi.square()).sum(dim=1, keepdim=True)
        pred = energy if rd.mode == "born_intensity" else (torch.sqrt(energy + rd.eps) - math.sqrt(rd.eps))
        return pred, torch.cat([wr, wi], dim=1)

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        cond = self._get_cond(batch, x)
        spacing = self._get_spacing(batch, x)
        conv_dtype = _active_amp_dtype(x.device.type)

        # Pad to multiple of 32 -> /1=128x128x224, /2=64x64x112, /4=32x32x56 (all 7-smooth for cuFFT!)
        x_pad, orig_size = pad_to_multiple(x, 32)
        full_dhw = x_pad.shape[-3:]
        mid_dhw = tuple(s // 2 for s in full_dhw)

        # Fast-path for frozen-backbone probing (V3_p3_probe): skip backbone autograd completely (~3x faster, <3 GB VRAM!)
        backbone_ctx = (
            torch.no_grad()
            if (self.unc_head is not None and not self._backbone_requires_grad())
            else torch.enable_grad() if torch.is_grad_enabled() else torch.no_grad()
        )

        with backbone_ctx:
            # 1. Encode multi-scale potentials & primary complex sources
            if self.training and self.checkpoint_mode in ("all", "mid") and self._needs_grad(self.potential_enc, x_pad):
                vr_f, vi_f, vr_m, vi_m, vr_g, vi_g = grad_ckpt(
                    lambda xp, c_: self.potential_enc(xp, c_), x_pad, cond, use_reentrant=False
                )
            else:
                vr_f, vi_f, vr_m, vi_m, vr_g, vi_g = self.potential_enc(x_pad, cond)

            srf, sif, srm, sim, srg, sig = self.source_enc(x_pad)

            with torch.autocast(device_type=x.device.type, enabled=False):
                # 0th-order physical primary wavefield Psi_0(r) across scales (/1, /2, /4)
                if self.primary_field is not None:
                    psi0_f = self.primary_field(x_pad)
                    psi0_m = F.avg_pool3d(psi0_f, kernel_size=2, stride=2) if self.deep_supervision else None
                    psi0_g = F.avg_pool3d(psi0_m, kernel_size=2, stride=2) if self.deep_supervision else None
                else:
                    psi0_f = psi0_m = psi0_g = None

                # 2. Regime I: Global Compton Photon Scattering on /4 grid (c_global=64)
                phi_src_g = self.init_prop_g(torch.complex(srg, sig), cond, spacing=spacing, ckpt_symbol=False)
                gsr, gsi = phi_src_g.real, phi_src_g.imag
                gpr, gpi = gsr, gsi
                ckpt_g = (self.checkpoint_mode == "all")
                phasor_at = max(1, len(self.global_layers) // 2)  # inject P2/E7 mid-cascade (after global_layers[1])
                for idx, layer in enumerate(self.global_layers):
                    gpr, gpi = self._run_layer(layer, ckpt_g, gpr, gpi, vr_g, vi_g, gsr, gsi, cond, spacing, conv_dtype)
                    if self.phasor_block is not None and (idx + 1) == phasor_at:
                        if self.phasor_mode == "structure_graph":
                            vr_g, vi_g = self.phasor_block(gpr, gpi, vr_g, vi_g, cond, batch, x_pad)
                        else:
                            gpr, gpi = self.phasor_block(gpr, gpi, conv_dtype=conv_dtype)
                pg_r, pg_i = self._inv_precond(gpr, gpi, vr_g, vi_g, self.log_eps_out_g)

                # Lift /4 -> /2 and fuse with /2 source
                lgm_r, lgm_i = _complex_pointwise_pair(self.lift_gm_r, self.lift_gm_i, pg_r, pg_i, conv_dtype=conv_dtype, out_fp32=True)
                up_m = F.interpolate(torch.cat([lgm_r, lgm_i], dim=0), size=mid_dhw, mode="trilinear", align_corners=False)
                um_r, um_i = up_m.chunk(2, dim=0)

                # 3. Regime II: Mesoscopic Heterogeneous Scattering on /2 grid (c_mid=24)
                msr = srm + um_r
                msi = sim + um_i
                mpr, mpi = msr, msi
                ckpt_m = self.checkpoint_mode in ("all", "mid")
                for layer in self.mid_layers:
                    mpr, mpi = self._run_layer(layer, ckpt_m, mpr, mpi, vr_m, vi_m, msr, msi, cond, spacing, conv_dtype)
                pm_r, pm_i = self._inv_precond(mpr, mpi, vr_m, vi_m, self.log_eps_out_m)

                # Lift /2 -> /1 and fuse with un-pooled /1 source
                lmf_r, lmf_i = _complex_pointwise_pair(self.lift_mf_r, self.lift_mf_i, pm_r, pm_i, conv_dtype=conv_dtype, out_fp32=True)
                up_f = F.interpolate(torch.cat([lmf_r, lmf_i], dim=0), size=full_dhw, mode="trilinear", align_corners=False)
                uf_r, uf_i = up_f.chunk(2, dim=0)
                pf_r = uf_r + srf
                pf_i = uf_i + sif

                # 4. Regime III: Un-Pooled Electron-Penumbra Refinement (/1, c_fine=8)
                for step in self.fine_steps:
                    pf_r, pf_i = self._run_fine(step, pf_r, pf_i, vr_f, vi_f, conv_dtype)

                # 5. Coherent Born-Rule Readout (/1) + Native-Resolution 3-Scale Deep Supervision (/2, /4)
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
                    pred_m = self.mid_readout.forward_ri(pm_r, pm_i, psi0=psi0_m, conv_dtype=conv_dtype)
                    out["pred_mid"] = crop_to(pred_m, mid_orig)

                    pred_g = self.global_readout.forward_ri(pg_r, pg_i, psi0=psi0_g, conv_dtype=conv_dtype)
                    out["pred_global"] = crop_to(pred_g, glob_orig)

        # 6. P3 Parallel Uncertainty Head (outside backbone_ctx so frozen-backbone probe trains cleanly!)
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
