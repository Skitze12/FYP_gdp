"""Complex-plane and 3D Fourier building blocks for HCF-Net3D.

Engineering guarantees:
- Every FFT and complex operation runs inside ``torch.autocast(..., enabled=False)`` in fp32 / complex64,
  preventing cuFFT crashes under ``amp: bf16`` and non-power-of-2 crop sizes (e.g. 128x128x208, 160x160x224).
- All complex learnable parameters are stored as real float32 tensors (and biases/scales as 1D tensors so
  ``builders.build_optimizer`` automatically puts them in the ``no_decay`` group), ensuring full compatibility
  with AdamW, GradScaler, gradient clipping, and checkpoint resume.
- Complex modulus uses ``sqrt(re^2 + im^2 + eps_sq)`` (never ``torch.abs(z)``) so backward gradients remain
  strictly finite at ``z = 0``.
"""
import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F


def _maybe_compile(fn):
    """Compile a pure elementwise CUDA helper with TorchInductor when available, else return eager fn."""
    if os.environ.get("CBNO_NO_COMPILE", "0") == "1" or not torch.cuda.is_available():
        return fn
    if not hasattr(torch, "compile"):
        return fn
    try:
        # Prevent recompile_limit(8) fallback across (bs=2 train, bs=1 val/tail) x 3 scales (/4, /2, /1) x dtypes
        dynamo = getattr(torch, "_dynamo", None)
        if dynamo is not None and hasattr(dynamo, "config"):
            if getattr(dynamo.config, "cache_size_limit", 8) < 64:
                dynamo.config.cache_size_limit = 64
        return torch.compile(fn, dynamic=True)
    except Exception:  # noqa: BLE001
        return fn


def _modsilu_fp16_eager(zr: torch.Tensor, zi: torch.Tensor, bias: torch.Tensor):
    zr_s = zr.clamp(-32.0, 32.0)
    zi_s = zi.clamp(-32.0, 32.0)
    mag = torch.sqrt(zr_s.square() + zi_s.square() + 1e-4)
    gate = torch.sigmoid(mag + bias.to(zr.dtype).view(1, -1, 1, 1, 1))
    return zr * gate, zi * gate


def _modsilu_fp32_eager(zr: torch.Tensor, zi: torch.Tensor, bias: torch.Tensor, eps_sq: float):
    mag = torch.sqrt(zr.square() + zi.square() + eps_sq)
    gate = torch.sigmoid(mag + bias.to(zr.dtype).view(1, -1, 1, 1, 1))
    return zr * gate, zi * gate


def _rmsnorm_ri_eager(zr: torch.Tensor, zi: torch.Tensor, weight: torch.Tensor, eps: float):
    ms = (zr.square() + zi.square()).mean(dim=(-3, -2, -1), keepdim=True)
    scale = weight.view(1, -1, 1, 1, 1) * torch.rsqrt(ms + eps)
    return zr * scale, zi * scale


_modsilu_fp16_fn = None
_modsilu_fp32_fn = None
_rmsnorm_ri_fn = None


def _get_compiled_elementwise():
    global _modsilu_fp16_fn, _modsilu_fp32_fn, _rmsnorm_ri_fn
    if _modsilu_fp16_fn is None:
        _modsilu_fp16_fn = _maybe_compile(_modsilu_fp16_eager)
        _modsilu_fp32_fn = _maybe_compile(_modsilu_fp32_eager)
        _rmsnorm_ri_fn = _maybe_compile(_rmsnorm_ri_eager)
    return _modsilu_fp16_fn, _modsilu_fp32_fn, _rmsnorm_ri_fn


def complex_abs(z: torch.Tensor, eps_sq: float = 1e-8) -> torch.Tensor:
    """Smooth complex modulus sqrt(re^2 + im^2 + eps_sq) with finite Wirtinger gradient at z = 0."""
    return torch.sqrt(z.real.square() + z.imag.square() + eps_sq)


# --------------------------------------------------------------------------- complex activations
class ModSiLU(nn.Module):
    """Smooth, C^inf, phase-preserving complex generalization of SiLU/Swish:

        f(z) = z * sigmoid(|z| + b_c)

    Properties:
    - Exact phase preservation: arg(f(z)) == arg(z) since sigmoid(...) > 0 is real.
    - Reduces to standard SiLU(x) = x * sigmoid(x) on the non-negative real axis when b_c = 0.
    - Zero division by |z| and zero origin discontinuity at z = 0.
    """

    def __init__(self, channels: int, init_bias: float = 0.0, eps_sq: float = 1e-8):
        super().__init__()
        self.bias = nn.Parameter(torch.full((channels,), float(init_bias)))
        self.eps_sq = float(eps_sq)

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor):
        f16, f32, _ = _get_compiled_elementwise()
        if zr.dtype == torch.float16:
            return f16(zr, zi, self.bias)
        return f32(zr, zi, self.bias, self.eps_sq)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        yr, yi = self.forward_ri(z.real, z.imag)
        return torch.complex(yr, yi)


class ModReLU(nn.Module):
    """Phase-preserving magnitude-thresholding activation (Arjovsky et al.):

        f(z) = relu(|z| + b_c) * (z / |z|)
    """

    def __init__(self, channels: int, init_bias: float = -0.05, eps_sq: float = 1e-8):
        super().__init__()
        self.bias = nn.Parameter(torch.full((channels,), float(init_bias)))
        self.eps_sq = float(eps_sq)

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor):
        eps_sq = 1e-4 if zr.dtype == torch.float16 else self.eps_sq
        mag = torch.sqrt(zr.float().square() + zi.float().square() + eps_sq)
        b = self.bias.view(1, -1, 1, 1, 1)
        scale = (F.relu(mag + b) / mag).to(zr.dtype)
        return zr * scale, zi * scale

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        yr, yi = self.forward_ri(z.real, z.imag)
        return torch.complex(yr, yi)


class ComplexCardioid(nn.Module):
    """Phase-selective smooth complex activation (Virtue et al.) with learnable preferred phase phi_c:

        f(z) = 0.5 * (1 + cos(arg(z) - phi_c)) * z

    Implemented via cos(arg(z) - phi) = (re*cos(phi) + im*sin(phi)) / sqrt(|z|^2 + eps_sq) to avoid
    any atan2 singularity at z = 0.
    """

    def __init__(self, channels: int, eps_sq: float = 1e-8):
        super().__init__()
        self.phi = nn.Parameter(torch.zeros(channels))
        self.eps_sq = float(eps_sq)

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor):
        zrf, zif = zr.float(), zi.float()
        mag = torch.sqrt(zrf.square() + zif.square() + self.eps_sq)
        phi = self.phi.view(1, -1, 1, 1, 1)
        cos_diff = (zrf * torch.cos(phi) + zif * torch.sin(phi)) / mag
        gate = (0.5 * (1.0 + cos_diff)).to(zr.dtype)
        return zr * gate, zi * gate

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        yr, yi = self.forward_ri(z.real, z.imag)
        return torch.complex(yr, yi)


class CReLU(nn.Module):
    """Phase-breaking split ReLU: ReLU(Re(z)) + i * ReLU(Im(z)). Included as a negative ablation control."""

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor):
        return F.relu(zr), F.relu(zi)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.complex(F.relu(z.real), F.relu(z.imag))


def build_complex_act(kind: str, channels: int) -> nn.Module:
    kind = str(kind).lower()
    if kind == "modsilu":
        return ModSiLU(channels)
    if kind == "modrelu":
        return ModReLU(channels)
    if kind == "cardioid":
        return ComplexCardioid(channels)
    if kind == "crelu":
        return CReLU()
    raise ValueError(f"unknown complex_act '{kind}' (allowed: modsilu, modrelu, cardioid, crelu)")


# --------------------------------------------------------------------------- complex normalization
class ComplexRMSNorm(nn.Module):
    """Batch-size-independent, phase-preserving RMS normalization over 3D complex feature maps.

    Dividing by a positive real scalar preserves both exact complex phase arg(z) and the DC-to-AC ratio
    (unlike mean-centering, which shifts the zero-frequency integral dose component).
    """

    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.eps = float(eps)

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor, out_dtype=None):
        _, _, rms_fn = _get_compiled_elementwise()
        yr, yi = rms_fn(zr, zi, self.weight, self.eps)
        if out_dtype is not None and out_dtype != yr.dtype:
            return yr.to(out_dtype), yi.to(out_dtype)
        return yr, yi

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        yr, yi = self.forward_ri(z.real, z.imag)
        return torch.complex(yr, yi)


# --------------------------------------------------------------------------- spectral & complex ops
class ComplexSpectralDepthwise3d(nn.Module):
    """Resolution-invariant continuous 3D complex transfer function H_c(w) in k-space.

    Stores a compact centered basis of shape (C, 2, kd, kh, kw), trilinearly interpolated to any
    rfftn grid (D, H, W//2 + 1) and shifted with ifftshift along (D, H) so DC aligns smoothly at (0, 0, 0).
    Initialized near (1 + 0i) so it begins as an identity pass-through.
    """

    def __init__(self, channels: int, basis_size=(8, 8, 8)):
        super().__init__()
        kd, kh, kw = (int(v) for v in basis_size)
        basis = torch.zeros(channels, 2, kd, kh, kw)
        basis[:, 0].fill_(1.0)
        basis.add_(torch.randn_like(basis) * 0.01)
        self.basis = nn.Parameter(basis)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        d, h, w_half = z.shape[-3:]
        # Interpolate real & imag channels smoothly across centered (kd, kh) and monotonic [0..Nyq] kw
        grid = F.interpolate(self.basis, size=(d, h, w_half), mode="trilinear", align_corners=True)
        grid = torch.fft.ifftshift(grid, dim=(-3, -2))
        hr = grid[:, 0].unsqueeze(0)
        hi = grid[:, 1].unsqueeze(0)
        # Exact complex multiply: (hr + i*hi) * (zr + i*zi)
        out_r = z.real * hr - z.imag * hi
        out_i = z.real * hi + z.imag * hr
        return torch.complex(out_r, out_i)


class ComplexFiLM3d(nn.Module):
    """Cohort-free modality-aware complex modulation in 3D k-space.

    Maps cond = [isVMAT, isHaN, isLung] to per-channel complex scale/phase rotation + shift, plus
    an optional radial frequency tilt (exploiting the Fourier Slice Theorem separation between
    anisotropic static IMRT spokes and azimuthally isotropic VMAT rings).
    Strictly zero-initialized so the block starts as an exact identity.
    """

    def __init__(self, channels: int, cond_dims: int = 3, hidden: int = 32, radial_mod: bool = True):
        super().__init__()
        self.channels = int(channels)
        self.cond_dims = int(cond_dims)
        self.radial_mod = bool(radial_mod)
        out_dim = channels * (6 if self.radial_mod else 4)
        self.fc1 = nn.Linear(self.cond_dims, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)
        self._radial_cache = {}

    def _radial_grid(self, shape_dhw, device, dtype):
        key = (shape_dhw, device, dtype)
        r = self._radial_cache.get(key)
        if r is None:
            d, h, w_half = shape_dhw
            fz = torch.fft.fftfreq(d, device=device, dtype=dtype) * 2.0
            fy = torch.fft.fftfreq(h, device=device, dtype=dtype) * 2.0
            fx = torch.linspace(0.0, 1.0, w_half, device=device, dtype=dtype)
            zz, yy, xx = torch.meshgrid(fz, fy, fx, indexing="ij")
            r = torch.sqrt((zz * zz + yy * yy + xx * xx) / 3.0).view(1, 1, d, h, w_half)
            if len(self._radial_cache) < 8:
                self._radial_cache[key] = r
        return r

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        c = cond[:, : self.cond_dims].float()
        params = self.fc2(self.act(self.fc1(c)))
        chunks = params.chunk(6 if self.radial_mod else 4, dim=1)
        gr = chunks[0][:, :, None, None, None]
        gi = chunks[1][:, :, None, None, None]
        br = chunks[2][:, :, None, None, None]
        bi = chunks[3][:, :, None, None, None]
        if self.radial_mod:
            r = self._radial_grid(z.shape[-3:], z.device, z.real.dtype)
            sr = chunks[4][:, :, None, None, None]
            si = chunks[5][:, :, None, None, None]
            gr = gr + sr * r
            gi = gi + si * r
        ar = 1.0 + gr
        ai = gi
        out_r = z.real * ar - z.imag * ai + br
        out_i = z.real * ai + z.imag * ar + bi
        return torch.complex(out_r, out_i)


class BlockDiagComplexLinear(nn.Module):
    """AFNO-style block-diagonal complex channel mixer over all 3D frequencies.

    Splits C channels into G groups of d = C // G, applying exact complex linear mixing per group:
        (W_r + i*W_i) (Z_r + i*Z_i) + (b_r + i*b_i)
    Uses Complex-Glorot / Rayleigh variance scaling: Var(W_r) = Var(W_i) = 1 / (2 * d).
    """

    def __init__(self, channels: int, groups: int = 8):
        super().__init__()
        g = min(int(groups), channels)
        while g > 1 and (channels % g) != 0:
            g -= 1
        self.channels = int(channels)
        self.groups = g
        self.group_dim = channels // g
        std = 1.0 / math.sqrt(2.0 * self.group_dim)
        self.weight_r = nn.Parameter(torch.randn(g, self.group_dim, self.group_dim) * std)
        self.weight_i = nn.Parameter(torch.randn(g, self.group_dim, self.group_dim) * std)
        self.bias_r = nn.Parameter(torch.zeros(channels))
        self.bias_i = nn.Parameter(torch.zeros(channels))

    def forward_ri(self, zr: torch.Tensor, zi: torch.Tensor, conv_dtype=None, out_fp32: bool = True):
        b, c, d, h, w = zr.shape
        n = d * h * w
        g, gd = self.groups, self.group_dim
        dt = conv_dtype if conv_dtype is not None else zr.dtype
        zr_c = zr if zr.dtype == dt else zr.to(dt)
        zi_c = zi if zi.dtype == dt else zi.to(dt)
        z_cat = torch.cat([zr_c.reshape(b, c, n), zi_c.reshape(b, c, n)], dim=0)
        wr = self.weight_r.reshape(c, gd, 1).to(dt)
        wi = self.weight_i.reshape(c, gd, 1).to(dt)
        u = F.conv1d(z_cat, wr, groups=g)
        v = F.conv1d(z_cat, wi, groups=g)
        u_r, u_i = u.chunk(2, dim=0)
        v_r, v_i = v.chunk(2, dim=0)
        out_r = (u_r - v_i).reshape(b, c, d, h, w)
        out_i = (u_i + v_r).reshape(b, c, d, h, w)
        if out_fp32 and out_r.dtype != torch.float32:
            out_r = out_r.float() + self.bias_r.view(1, -1, 1, 1, 1)
            out_i = out_i.float() + self.bias_i.view(1, -1, 1, 1, 1)
        else:
            out_r = out_r + self.bias_r.to(out_r.dtype).view(1, -1, 1, 1, 1)
            out_i = out_i + self.bias_i.to(out_i.dtype).view(1, -1, 1, 1, 1)
        return out_r, out_i

    def forward(self, z: torch.Tensor, conv_dtype=None) -> torch.Tensor:
        out_r, out_i = self.forward_ri(z.real, z.imag, conv_dtype=conv_dtype, out_fp32=True)
        return torch.complex(out_r, out_i)


# --------------------------------------------------------------------------- hybrid block
class HCFBlock3D(nn.Module):
    """Hybrid Spatial + Complex-Fourier 3D Block.

    Runs ``spatial_block(x)`` in native precision (bf16/fp32) alongside a global 3D Complex-Fourier
    operator in fp32/complex64, fused via learnable LayerScale ``alpha_spec`` (init 0.1).

    Supports clean ablation modes via ``spectral_mode``:
    - ``complex`` (default): full complex transfer kernel + ComplexRMSNorm + ComplexFiLM + phase-preserving act + BlockDiagComplexLinear
    - ``real_matched``: parameter-matched real spatial residual branch (no FFT, no complex plane) for Phase-2 scientific control
    - ``none``: pure spatial pass-through
    """

    def __init__(
        self,
        spatial_block: nn.Module,
        in_channels: int,
        out_channels: int,
        cond_dims: int = 3,
        spec_ratio: float = 0.5,
        basis_size=(8, 8, 8),
        groups: int = 8,
        complex_act: str = "modsilu",
        use_film: bool = True,
        radial_mod: bool = True,
        fft_pad: int = 0,
        alpha_init: float = 0.1,
        spectral_mode: str = "complex",
    ):
        super().__init__()
        self.spatial_block = spatial_block
        self.spectral_mode = str(spectral_mode).lower()
        self.use_film = bool(use_film)
        self.fft_pad = int(fft_pad)

        c_spec = max(8, int(round(out_channels * float(spec_ratio))))
        c_spec = ((c_spec + 7) // 8) * 8  # align to multiple of 8 for clean grouping
        self.c_spec = c_spec

        if self.spectral_mode == "complex":
            self.spec_down = nn.Conv3d(out_channels, c_spec, kernel_size=1, bias=False)
            self.spec_kernel = ComplexSpectralDepthwise3d(c_spec, basis_size=basis_size)
            self.spec_norm = ComplexRMSNorm(c_spec)
            self.spec_film = ComplexFiLM3d(c_spec, cond_dims=cond_dims, radial_mod=radial_mod) if self.use_film else None
            self.spec_act = build_complex_act(complex_act, c_spec)
            self.spec_mix = BlockDiagComplexLinear(c_spec, groups=groups)
            self.spec_up = nn.Conv3d(c_spec, out_channels, kernel_size=1, bias=False)
            self.alpha_spec = nn.Parameter(torch.full((out_channels,), float(alpha_init)))
        elif self.spectral_mode == "real_matched":
            # Parameter-matched real spatial residual control (no FFT, no complex plane)
            self.ctrl_down = nn.Conv3d(out_channels, c_spec, kernel_size=1, bias=False)
            self.ctrl_dw = nn.Conv3d(c_spec, c_spec, kernel_size=5, padding=2, groups=c_spec, bias=False)
            self.ctrl_norm = nn.GroupNorm(min(8, c_spec), c_spec)
            self.ctrl_film = nn.Linear(cond_dims, 2 * c_spec) if self.use_film else None
            if self.ctrl_film is not None:
                nn.init.zeros_(self.ctrl_film.weight)
                nn.init.zeros_(self.ctrl_film.bias)
            self.ctrl_act = nn.SiLU(inplace=True)
            self.ctrl_pw1 = nn.Conv3d(c_spec, c_spec * 2, kernel_size=1, bias=True)
            self.ctrl_pw2 = nn.Conv3d(c_spec * 2, out_channels, kernel_size=1, bias=False)
            self.alpha_spec = nn.Parameter(torch.full((out_channels,), float(alpha_init)))
        elif self.spectral_mode == "none":
            pass
        else:
            raise ValueError(f"unknown spectral_mode '{spectral_mode}' (allowed: complex, real_matched, none)")

    def _spectral_forward(self, y_loc: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        x_s = self.spec_down(y_loc)
        orig_dtype = x_s.dtype
        with torch.autocast(device_type=x_s.device.type, enabled=False):
            x_f = x_s.float()
            p = self.fft_pad
            if p > 0:
                x_f = F.pad(x_f, (p, p, p, p, p, p), mode="constant", value=0.0)
            s_dhw = x_f.shape[-3:]
            z = torch.fft.rfftn(x_f, dim=(-3, -2, -1), norm="ortho")
            z1 = self.spec_kernel(z)
            z1 = self.spec_norm(z1)
            if self.spec_film is not None and cond is not None:
                z1 = self.spec_film(z1, cond)
            z1 = self.spec_act(z1)
            z_out = self.spec_mix(z1) + z  # complex residual in k-space
            out_f = torch.fft.irfftn(z_out, s=s_dhw, dim=(-3, -2, -1), norm="ortho")
            if p > 0:
                out_f = out_f[..., p:-p, p:-p, p:-p]
        y_spec = self.spec_up(out_f.to(orig_dtype))
        return y_spec * self.alpha_spec.view(1, -1, 1, 1, 1)

    def _real_ctrl_forward(self, y_loc: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.ctrl_norm(self.ctrl_dw(self.ctrl_down(y_loc)))
        if self.ctrl_film is not None and cond is not None:
            g, b = self.ctrl_film(cond[:, : self.ctrl_film.in_features].to(h.dtype)).chunk(2, dim=1)
            h = h * (1.0 + g[:, :, None, None, None]) + b[:, :, None, None, None]
        h = self.ctrl_pw2(self.ctrl_act(self.ctrl_pw1(self.ctrl_act(h))))
        return h * self.alpha_spec.view(1, -1, 1, 1, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        y_loc = self.spatial_block(x)
        if self.spectral_mode == "complex":
            return y_loc + self._spectral_forward(y_loc, cond)
        if self.spectral_mode == "real_matched":
            return y_loc + self._real_ctrl_forward(y_loc, cond)
        return y_loc


# --------------------------------------------------------------------------- optional complex skip gate & complex stem
class ComplexSkipGate3D(nn.Module):
    """Frequency-selective complex gate modulating encoder skip S using decoder context U (+ cond).

    Predicts per-channel complex attenuation + subtle phase alignment + radial passband tilt on rfftn(S),
    blended residually (alpha init 0.1, gate zero-initialized -> exact pass-through at step 0).
    """

    def __init__(self, channels: int, cond_dims: int = 3, alpha_init: float = 0.1):
        super().__init__()
        self.channels = int(channels)
        self.cond_dims = int(cond_dims)
        self.mlp = nn.Sequential(
            nn.Linear(channels + cond_dims, max(32, channels // 2)),
            nn.SiLU(),
            nn.Linear(max(32, channels // 2), channels * 3),  # [mag_logit, phase_angle, radial_slope]
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.alpha = nn.Parameter(torch.full((channels,), float(alpha_init)))

    def forward(self, skip: torch.Tensor, dec_ctx: torch.Tensor, cond: torch.Tensor = None) -> torch.Tensor:
        orig_dtype = skip.dtype
        with torch.autocast(device_type=skip.device.type, enabled=False):
            s_f = skip.float()
            u_pool = dec_ctx.float().mean(dim=(-3, -2, -1))
            if cond is not None:
                c = cond[:, : self.cond_dims].float()
            else:
                c = u_pool.new_zeros((u_pool.shape[0], self.cond_dims))
            g_mag, g_phi, g_rad = self.mlp(torch.cat([u_pool, c], dim=1)).chunk(3, dim=1)
            z = torch.fft.rfftn(s_f, dim=(-3, -2, -1), norm="ortho")
            d, h, w_half = z.shape[-3:]
            fz = torch.fft.fftfreq(d, device=s_f.device, dtype=s_f.dtype) * 2.0
            fy = torch.fft.fftfreq(h, device=s_f.device, dtype=s_f.dtype) * 2.0
            fx = torch.linspace(0.0, 1.0, w_half, device=s_f.device, dtype=s_f.dtype)
            zz, yy, xx = torch.meshgrid(fz, fy, fx, indexing="ij")
            r = torch.sqrt((zz * zz + yy * yy + xx * xx) / 3.0).view(1, 1, d, h, w_half)

            mag_gate = torch.sigmoid(g_mag[:, :, None, None, None] + g_rad[:, :, None, None, None] * r) * 2.0 - 1.0
            # Centered around 0 so residual alpha * irfftn(delta_z) starts at 0
            phi = (math.pi / 4.0) * torch.tanh(g_phi[:, :, None, None, None])
            mr = mag_gate * torch.cos(phi)
            mi = mag_gate * torch.sin(phi)
            dz = torch.complex(z.real * mr - z.imag * mi, z.real * mi + z.imag * mr)
            delta = torch.fft.irfftn(dz, s=s_f.shape[-3:], dim=(-3, -2, -1), norm="ortho")
        return skip + delta.to(orig_dtype) * self.alpha.view(1, -1, 1, 1, 1)


class ComplexBeamStem3D(nn.Module):
    """Optional spatial complex-plane lifting stem.

    Pairs anatomical channels (first ``anat_channels`` = optptv, ptv, oar, body, ct) as the real part
    and radiation/beam/prompt channels (remaining channels) as the imaginary part, applying a single
    compact 3D complex convolution + ComplexRMSNorm + ModSiLU before outputting ``out_channels`` real features.
    """

    def __init__(self, in_channels: int, out_channels: int, anat_channels: int = 5, complex_act: str = "modsilu"):
        super().__init__()
        self.anat_channels = min(int(anat_channels), max(1, in_channels - 1))
        self.rad_channels = max(1, in_channels - self.anat_channels)
        c_half = max(4, out_channels // 2)
        self.c_half = c_half
        self.proj_anat = nn.Conv3d(self.anat_channels, c_half, kernel_size=1, bias=False)
        self.proj_rad = nn.Conv3d(self.rad_channels, c_half, kernel_size=1, bias=False)
        # True complex 3x3x3 conv: (W_r + i*W_i) * (U + i*V)
        self.conv_r = nn.Conv3d(c_half, c_half, kernel_size=3, padding=1, bias=False)
        self.conv_i = nn.Conv3d(c_half, c_half, kernel_size=3, padding=1, bias=False)
        std = 1.0 / math.sqrt(2.0 * c_half * 27.0)
        nn.init.normal_(self.conv_r.weight, 0.0, std)
        nn.init.normal_(self.conv_i.weight, 0.0, std)
        self.norm = ComplexRMSNorm(c_half)
        self.act = build_complex_act(complex_act, c_half)
        self.out_proj = nn.Conv3d(c_half * 2, out_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_anat = x[:, : self.anat_channels]
        x_rad = x[:, self.anat_channels :] if x.shape[1] > self.anat_channels else x[:, -1:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            u = self.proj_anat(x_anat.float())
            v = self.proj_rad(x_rad.float())
            yr = self.conv_r(u) - self.conv_i(v)
            yi = self.conv_r(v) + self.conv_i(u)
            z = self.act(self.norm(torch.complex(yr, yi)))
            merged = torch.cat([z.real, z.imag], dim=1)
        return self.out_proj(merged).to(orig_dtype)
