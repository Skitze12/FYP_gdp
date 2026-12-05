"""HCF-UNet3D: Hybrid Complex-Fourier 3D U-Net (registered as ``hcf_unet3d``).

Built directly on the winning FYP-1 depth-5 3D U-Net (``b02_unet_d5``) so every Phase-2 ablation
isolates the exact causal impact of the Complex-Fourier operator:
  - Stages 0..min_spectral_stage-1: fast local 3D ConvBlocks in native precision (bf16/fp32)
  - Stages min_spectral_stage..depth (encoder, bottleneck, decoder): ``HCFBlock3D`` pairing local spatial
    convolutions with a resolution-invariant 3D Complex-Fourier transfer operator + Complex-FiLM + modSiLU
  - Optional ``ComplexSkipGate3D`` on deep skip connections and optional ``ComplexBeamStem3D`` at input
  - Clean scientific control switches: ``spectral_mode: real_matched`` (parameter-matched real spatial control)
    and ``complex_act: crelu`` (phase-breaking control).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .base_u_net import ConvBlock
from .complex_layers import ComplexBeamStem3D, ComplexSkipGate3D, HCFBlock3D


@MODELS.register("hcf_unet3d")
class HCFUNet3D(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        base_channels: int = 16,
        depth: int = 5,
        norm: str = "instance",
        dropout: float = 0.0,
        max_channels: int = 320,
        cond_dims: int = 3,
        min_spectral_stage: int = 2,
        spectral_mode: str = "complex",
        complex_act: str = "modsilu",
        spec_ratio: float = 0.5,
        basis_size=(8, 8, 8),
        bottleneck_basis_size=(4, 4, 4),
        groups: int = 8,
        use_film: bool = True,
        radial_mod: bool = True,
        fft_pad: int = 0,
        alpha_init: float = 0.1,
        use_skip_gate: bool = True,
        use_complex_stem: bool = False,
        anat_channels: int = 5,
        deep_supervision: bool = False,
        **_unused,
    ):
        super().__init__()
        self.depth = int(depth)
        self.cond_dims = int(cond_dims)
        self.min_spectral_stage = int(min_spectral_stage)
        self.spectral_mode = str(spectral_mode).lower()
        self.use_skip_gate = bool(use_skip_gate) and (self.spectral_mode == "complex")
        self.use_complex_stem = bool(use_complex_stem)
        self.deep_supervision = bool(deep_supervision)

        ch = [min(base_channels * (2 ** i), max_channels) for i in range(self.depth + 1)]
        self.channels = ch

        if self.use_complex_stem:
            self.complex_stem = ComplexBeamStem3D(
                in_channels, ch[0], anat_channels=anat_channels, complex_act=complex_act
            )
            enc0_in = ch[0]
        else:
            self.complex_stem = None
            enc0_in = in_channels

        def _make_stage(cin, cout, stage_idx, drop=0.0):
            spatial = ConvBlock(cin, cout, norm=norm, dropout=drop)
            if stage_idx >= self.min_spectral_stage and self.spectral_mode != "none":
                bsize = bottleneck_basis_size if stage_idx == self.depth else basis_size
                return HCFBlock3D(
                    spatial_block=spatial,
                    in_channels=cin,
                    out_channels=cout,
                    cond_dims=self.cond_dims,
                    spec_ratio=spec_ratio,
                    basis_size=bsize,
                    groups=groups,
                    complex_act=complex_act,
                    use_film=use_film,
                    radial_mod=radial_mod,
                    fft_pad=fft_pad if stage_idx == self.min_spectral_stage else 0,
                    alpha_init=alpha_init,
                    spectral_mode=self.spectral_mode,
                )
            return spatial

        self.enc = nn.ModuleList(
            [_make_stage(enc0_in, ch[0], 0, dropout)]
            + [_make_stage(ch[i], ch[i + 1], i + 1, dropout) for i in range(self.depth)]
        )
        self.enc_is_hcf = [isinstance(m, HCFBlock3D) for m in self.enc]

        self.pool = nn.MaxPool3d(2)
        self.up = nn.ModuleList(
            [nn.ConvTranspose3d(ch[i + 1], ch[i], 2, stride=2) for i in reversed(range(self.depth))]
        )
        self.dec = nn.ModuleList(
            [_make_stage(ch[i] * 2, ch[i], i, 0.0) for i in reversed(range(self.depth))]
        )
        self.dec_is_hcf = [isinstance(m, HCFBlock3D) for m in self.dec]

        self.skip_gates = nn.ModuleList(
            [
                ComplexSkipGate3D(ch[i], cond_dims=self.cond_dims, alpha_init=alpha_init)
                if (self.use_skip_gate and i >= self.min_spectral_stage)
                else nn.Identity()
                for i in reversed(range(self.depth))
            ]
        )

        self.head = nn.Conv3d(ch[0], out_channels, kernel_size=1)
        if self.deep_supervision:
            # Auxiliary supervision heads on decoder levels 1 and 2 (1/2 and 1/4 res, upsampled to full res)
            self.ds_levels = [i for i in (self.depth - 2, self.depth - 3) if i >= 0]
            self.ds_heads = nn.ModuleList([nn.Conv3d(ch[self.depth - 1 - idx], out_channels, 1) for idx in self.ds_levels])
        else:
            self.ds_levels = []
            self.ds_heads = nn.ModuleList()

    def _get_cond(self, batch, x):
        if isinstance(batch, dict) and "cond" in batch:
            return batch["cond"].to(device=x.device, dtype=torch.float32)
        return x.new_zeros((x.shape[0], self.cond_dims), dtype=torch.float32)

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        cond = self._get_cond(batch, x)
        x, size = pad_to_multiple(x, 2 ** self.depth)

        if self.complex_stem is not None:
            x = self.complex_stem(x)

        skips = []
        for blk, is_hcf in zip(self.enc[:-1], self.enc_is_hcf[:-1]):
            x = blk(x, cond) if is_hcf else blk(x)
            skips.append(x)
            x = self.pool(x)

        x = self.enc[-1](x, cond) if self.enc_is_hcf[-1] else self.enc[-1](x)

        ds_feats = {}
        for dec_idx, (up, gate, dec, is_hcf, skip) in enumerate(
            zip(self.up, self.skip_gates, self.dec, self.dec_is_hcf, reversed(skips))
        ):
            x = up(x)
            if isinstance(gate, ComplexSkipGate3D):
                skip = gate(skip, x, cond)
            h = torch.cat([skip, x], dim=1)
            x = dec(h, cond) if is_hcf else dec(h)
            if self.deep_supervision and dec_idx in self.ds_levels:
                ds_feats[dec_idx] = x

        out = {"pred": crop_to(self.head(x), size)}
        if self.deep_supervision:
            for k, (dec_idx, head) in enumerate(zip(self.ds_levels, self.ds_heads), start=1):
                aux = head(ds_feats[dec_idx])
                aux = F.interpolate(aux, size=x.shape[-3:], mode="trilinear", align_corners=False)
                out[f"pred_ds{k}"] = crop_to(aux, size)
        return out
