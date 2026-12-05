"""HCF-MedNeXt3D: Lightweight Hybrid Complex-Fourier MedNeXt-3D (registered as ``hcf_mednext3d``).

Self-contained pure-PyTorch MedNeXt-v1 inverted-bottleneck residual encoder-decoder (inspired by
MICCAI 2023 MedNeXt and Top-3 rcgao's lightweight 18 MB champion) enhanced with ``HCFBlock3D``
(global Complex-Fourier spectral operators + Complex-FiLM + modSiLU) at mid-to-deep stages.

Key features:
- Zero external ``nnunet_mednext`` dependency.
- Supports ``use_checkpoint: true`` (gradient checkpointing per stage) to train cleanly at 160x160x224 on 20-24 GB GPUs.
- Supports ``deep_supervision: true`` (emitting ``pred_ds1``, ``pred_ds2`` compatible with ``ModelWithHead`` & ``CompositeLoss``).
- Includes ``upkern_load_from_small(small_state_dict)`` for Top-1/Top-2 style 3x3x3 -> 5x5x5 spatial kernel inflation.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt

from ..utils.registry import MODELS
from ._utils import crop_to, pad_to_multiple
from .complex_layers import ComplexBeamStem3D, ComplexSkipGate3D, HCFBlock3D


class MedNeXtBlock3D(nn.Module):
    """MedNeXt v1 residual inverted-bottleneck block: DWConv -> GroupNorm -> Expand 1x1x1 -> GELU -> Compress 1x1x1 + Skip."""

    def __init__(self, in_channels: int, out_channels: int, exp_r: int = 2, kernel_size: int = 3, do_res: bool = True):
        super().__init__()
        self.do_res = bool(do_res) and (in_channels == out_channels)
        self.conv1 = nn.Conv3d(
            in_channels, in_channels, kernel_size=kernel_size, stride=1,
            padding=kernel_size // 2, groups=in_channels,
        )
        self.norm = nn.GroupNorm(num_groups=min(in_channels, 8), num_channels=in_channels)
        self.conv2 = nn.Conv3d(in_channels, exp_r * in_channels, kernel_size=1, stride=1, padding=0)
        self.act = nn.GELU()
        self.conv3 = nn.Conv3d(exp_r * in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv3(self.act(self.conv2(self.norm(self.conv1(x)))))
        return (x + h) if self.do_res else h


class MedNeXtDownBlock3D(nn.Module):
    """MedNeXt v1 strided residual downsampling block."""

    def __init__(self, in_channels: int, out_channels: int, exp_r: int = 2, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.Conv3d(
            in_channels, in_channels, kernel_size=kernel_size, stride=2,
            padding=kernel_size // 2, groups=in_channels,
        )
        self.norm = nn.GroupNorm(num_groups=min(in_channels, 8), num_channels=in_channels)
        self.conv2 = nn.Conv3d(in_channels, exp_r * in_channels, kernel_size=1)
        self.act = nn.GELU()
        self.conv3 = nn.Conv3d(exp_r * in_channels, out_channels, kernel_size=1)
        self.res_conv = nn.Conv3d(in_channels, out_channels, kernel_size=1, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_conv(x) + self.conv3(self.act(self.conv2(self.norm(self.conv1(x)))))


class MedNeXtUpBlock3D(nn.Module):
    """MedNeXt v1 strided transposed residual upsampling block."""

    def __init__(self, in_channels: int, out_channels: int, exp_r: int = 2, kernel_size: int = 3):
        super().__init__()
        self.conv1 = nn.ConvTranspose3d(
            in_channels, in_channels, kernel_size=kernel_size, stride=2,
            padding=kernel_size // 2, output_padding=1, groups=in_channels,
        )
        self.norm = nn.GroupNorm(num_groups=min(in_channels, 8), num_channels=in_channels)
        self.conv2 = nn.Conv3d(in_channels, exp_r * in_channels, kernel_size=1)
        self.act = nn.GELU()
        self.conv3 = nn.Conv3d(exp_r * in_channels, out_channels, kernel_size=1)
        self.res_conv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.res_conv(x) + self.conv3(self.act(self.conv2(self.norm(self.conv1(x)))))


def upkern_load_from_small(model: nn.Module, small_state_dict: dict) -> nn.Module:
    """Trilinearly upsample depthwise k^3 kernels from a pretrained smaller-kernel checkpoint (e.g., 3x3x3 -> 5x5x5)."""
    cur = model.state_dict()
    loaded = {}
    for k, v in cur.items():
        if k not in small_state_dict:
            loaded[k] = v
            continue
        sv = small_state_dict[k]
        if sv.shape == v.shape:
            loaded[k] = sv
        elif sv.ndim == 5 and v.ndim == 5 and sv.shape[:2] == v.shape[:2]:
            loaded[k] = F.interpolate(sv.float(), size=v.shape[2:], mode="trilinear", align_corners=False).to(v.dtype)
        else:
            loaded[k] = v
    model.load_state_dict(loaded)
    return model


@MODELS.register("hcf_mednext3d")
class HCFMedNeXt3D(nn.Module):
    """Lightweight MedNeXt-3D + Complex-Fourier Hybrid Network."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 1,
        init_filters: int = 16,
        kernel_size: int = 3,
        exp_r=(2, 3, 4, 4, 4),
        blocks_down=(2, 2, 2, 2),
        blocks_bottleneck: int = 2,
        blocks_up=(2, 2, 2, 2),
        cond_dims: int = 3,
        min_spectral_stage: int = 2,
        spectral_mode: str = "complex",
        complex_act: str = "modsilu",
        spec_ratio: float = 0.5,
        basis_size=(8, 8, 8),
        bottleneck_basis_size=(6, 6, 6),
        groups: int = 8,
        use_film: bool = True,
        radial_mod: bool = True,
        fft_pad: int = 0,
        alpha_init: float = 0.1,
        use_skip_gate: bool = True,
        use_complex_stem: bool = False,
        anat_channels: int = 5,
        deep_supervision: bool = False,
        use_checkpoint: bool = False,
        **_unused,
    ):
        super().__init__()
        self.depth = len(blocks_down)
        self.cond_dims = int(cond_dims)
        self.min_spectral_stage = int(min_spectral_stage)
        self.spectral_mode = str(spectral_mode).lower()
        self.use_skip_gate = bool(use_skip_gate) and (self.spectral_mode == "complex")
        self.deep_supervision = bool(deep_supervision)
        self.use_checkpoint = bool(use_checkpoint)

        exp_r = list(exp_r)
        if len(exp_r) < self.depth + 1:
            exp_r = exp_r + [exp_r[-1]] * (self.depth + 1 - len(exp_r))
        ch = [int(init_filters) * (2 ** i) for i in range(self.depth + 1)]
        self.channels = ch

        if use_complex_stem:
            self.stem = ComplexBeamStem3D(in_channels, ch[0], anat_channels=anat_channels, complex_act=complex_act)
        else:
            self.stem = nn.Conv3d(in_channels, ch[0], kernel_size=1)

        def _make_stage(c, n_blocks, r, stage_idx):
            spatial = nn.Sequential(*[MedNeXtBlock3D(c, c, exp_r=r, kernel_size=kernel_size) for _ in range(n_blocks)])
            if stage_idx >= self.min_spectral_stage and self.spectral_mode != "none":
                bsize = bottleneck_basis_size if stage_idx == self.depth else basis_size
                return HCFBlock3D(
                    spatial_block=spatial,
                    in_channels=c,
                    out_channels=c,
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

        self.enc_stages = nn.ModuleList(
            [_make_stage(ch[i], blocks_down[i], exp_r[i], i) for i in range(self.depth)]
        )
        self.enc_is_hcf = [isinstance(m, HCFBlock3D) for m in self.enc_stages]
        self.down_blocks = nn.ModuleList(
            [MedNeXtDownBlock3D(ch[i], ch[i + 1], exp_r=exp_r[i], kernel_size=kernel_size) for i in range(self.depth)]
        )
        self.bottleneck = _make_stage(ch[self.depth], blocks_bottleneck, exp_r[self.depth], self.depth)
        self.bn_is_hcf = isinstance(self.bottleneck, HCFBlock3D)

        self.up_blocks = nn.ModuleList(
            [MedNeXtUpBlock3D(ch[i + 1], ch[i], exp_r=exp_r[i], kernel_size=kernel_size) for i in reversed(range(self.depth))]
        )
        self.skip_gates = nn.ModuleList(
            [
                ComplexSkipGate3D(ch[i], cond_dims=self.cond_dims, alpha_init=alpha_init)
                if (self.use_skip_gate and i >= self.min_spectral_stage)
                else nn.Identity()
                for i in reversed(range(self.depth))
            ]
        )
        self.dec_stages = nn.ModuleList(
            [_make_stage(ch[i], blocks_up[self.depth - 1 - i], exp_r[i], i) for i in reversed(range(self.depth))]
        )
        self.dec_is_hcf = [isinstance(m, HCFBlock3D) for m in self.dec_stages]

        self.head = nn.Conv3d(ch[0], out_channels, kernel_size=1)
        if self.deep_supervision:
            self.ds_levels = [i for i in (self.depth - 2, self.depth - 3) if i >= 0]
            self.ds_heads = nn.ModuleList([nn.Conv3d(ch[self.depth - 1 - idx], out_channels, 1) for idx in self.ds_levels])
        else:
            self.ds_levels = []
            self.ds_heads = nn.ModuleList()

    def _run(self, mod, is_hcf, x, cond):
        if self.use_checkpoint and self.training:
            if is_hcf:
                return grad_ckpt(mod, x, cond, use_reentrant=False)
            return grad_ckpt(mod, x, use_reentrant=False)
        return mod(x, cond) if is_hcf else mod(x)

    def _get_cond(self, batch, x):
        if isinstance(batch, dict) and "cond" in batch:
            return batch["cond"].to(device=x.device, dtype=torch.float32)
        return x.new_zeros((x.shape[0], self.cond_dims), dtype=torch.float32)

    def forward(self, batch):
        x = batch["data"] if isinstance(batch, dict) else batch
        cond = self._get_cond(batch, x)
        x, size = pad_to_multiple(x, 2 ** self.depth)

        x = self.stem(x)
        skips = []
        for stage, is_hcf, down in zip(self.enc_stages, self.enc_is_hcf, self.down_blocks):
            x = self._run(stage, is_hcf, x, cond)
            skips.append(x)
            x = down(x)

        x = self._run(self.bottleneck, self.bn_is_hcf, x, cond)

        ds_feats = {}
        for dec_idx, (up, gate, stage, is_hcf, skip) in enumerate(
            zip(self.up_blocks, self.skip_gates, self.dec_stages, self.dec_is_hcf, reversed(skips))
        ):
            x = up(x)
            if isinstance(gate, ComplexSkipGate3D):
                skip = gate(skip, x, cond)
            x = x + skip  # MedNeXt additive residual skip (saves 50% decoder memory vs concat)
            x = self._run(stage, is_hcf, x, cond)
            if self.deep_supervision and dec_idx in self.ds_levels:
                ds_feats[dec_idx] = x

        out = {"pred": crop_to(self.head(x), size)}
        if self.deep_supervision:
            for k, (dec_idx, head) in enumerate(zip(self.ds_levels, self.ds_heads), start=1):
                aux = head(ds_feats[dec_idx])
                aux = F.interpolate(aux, size=x.shape[-3:], mode="trilinear", align_corners=False)
                out[f"pred_ds{k}"] = crop_to(aux, size)
        return out
