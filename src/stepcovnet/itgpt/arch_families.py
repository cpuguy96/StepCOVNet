"""Orthogonal Stage-1 placement model families with mask-safe audio context.

Provides three complementary Stage-1 48-slot beat-grid placement families
sharing the exact :meth:`forward_with_aux`, :meth:`forward_with_hold_probs`,
:meth:`forward_logits`, :meth:`forward`, and :meth:`model_config` contract of
:class:`stepcovnet.itgpt.models.ItgptPlacementModel`:

- :class:`ItgptPlacementV2`: Enhanced ITGPT with on-the-fly ``AudioContext``,
  BPM-only early FiLM (honoring ``EXP-20261125-01``), bottlenecked ``[diff, bpm]``
  AdaLN-Zero conditioning at ``level5``/``level6``, stochastic depth, masked
  hierarchical attention, and a cross-conditioned ``24 -> 48`` sub-beat skip.
- :class:`Stage1SubBeatUNetBiGRU`: Lightweight ``~4.1M`` continuous sub-beat
  dilated 1D U-Net + 3-layer BiGRU for sharp ``16th_off``/``24th`` transients
  and high ensemble diversity.
- :class:`Stage1Conformer` and :class:`Stage1BiGLAConformer`: Translation-equivariant
  RoPE Macaron-Conformer and ``O(L)`` 2:1 Bidirectional GLA + RoPE-Conformer
  architectures for full-song macro phrasing.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import _placement_common as pc
from stepcovnet import runtime
from stepcovnet.ddcl import constants as ddcl_constants
from stepcovnet.itgpt import (
    audio_context,
    constants,
    encoders,
    global_style,
    transformer,
)
from stepcovnet.selection import deltanet, gla_model

_init_linear_or_conv = pc.init_xavier_uniform

ARCH_ITGPT_V2 = "itgpt_v2"
ARCH_SUBBEAT_UNET_BIGRU = "subbeat_unet_bigru"
ARCH_CONFORMER = "conformer"
ARCH_BIGLA_CONFORMER = "bigla_conformer"
ARCH_DELTANET_CONFORMER = constants.MODEL_ARCH_DELTANET_CONFORMER
ARCH_UNET_BIGLA = constants.MODEL_ARCH_UNET_BIGLA
ARCH_UNET_DELTANET = constants.MODEL_ARCH_UNET_DELTANET
ARCH_STAGE1_AXIAL_2D = constants.MODEL_ARCH_STAGE1_AXIAL_2D
ARCH_STAGE1_SELECTIVE_SSM = constants.MODEL_ARCH_STAGE1_SELECTIVE_SSM
SUPPORTED_ARCHES = (
    ARCH_ITGPT_V2,
    ARCH_SUBBEAT_UNET_BIGRU,
    ARCH_CONFORMER,
    ARCH_BIGLA_CONFORMER,
    ARCH_DELTANET_CONFORMER,
    ARCH_UNET_BIGLA,
    ARCH_UNET_DELTANET,
    ARCH_STAGE1_AXIAL_2D,
    ARCH_STAGE1_SELECTIVE_SSM,
)


def _build_bigla_conformer_blocks(
    d_model: int,
    n_heads: int,
    cond_dim: int,
    *,
    n_layers: int,
    conformer_interval: int,
    gla_chunk_size: int,
    dropout_rate: float,
    drop_path_rate: float,
    force_conformer: bool = False,
    use_deltanet: bool = False,
) -> nn.ModuleList:
    """Build interleaved Bidirectional GLA/DeltaNet and RoPE-Conformer blocks.

    Args:
        d_model: Beat-level hidden width.
        n_heads: Attention/recurrence head count dividing ``d_model``.
        cond_dim: Conditioning bottleneck width.
        n_layers: Total number of blocks.
        conformer_interval: Insert a RoPE-Conformer block every ``k`` layers
            (``0`` uses bidirectional recurrence for all layers).
        gla_chunk_size: Chunk length for Bidirectional GLA or DeltaNet.
        dropout_rate: Intra-block dropout rate.
        drop_path_rate: Linearly scaled stochastic depth rate at final block.
        force_conformer: Use RoPE-Conformer for every layer when True.
        use_deltanet: Use Bidirectional WY Gated DeltaNet instead of GLA for
            non-Conformer layers when True.

    Returns:
        :class:`torch.nn.ModuleList` of ``n_layers`` beat-level blocks.
    """
    dp_rates = [
        drop_path_rate * float(idx) / float(max(1, n_layers - 1))
        if n_layers > 1
        else drop_path_rate
        for idx in range(n_layers)
    ]
    blocks: list[nn.Module] = []
    for idx in range(n_layers):
        use_conformer = force_conformer or (
            conformer_interval > 0 and (idx + 1) % conformer_interval == 0
        )
        if use_conformer:
            blocks.append(
                _AdaLNZeroConformerBlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=9,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
        elif use_deltanet:
            blocks.append(
                _AdaLNZeroBiDeltaBlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=7,
                    chunk_size=gla_chunk_size,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
        else:
            blocks.append(
                _AdaLNZeroBiGLABlock(
                    d_model,
                    n_heads,
                    cond_dim,
                    conv_kernel_size=7,
                    chunk_size=gla_chunk_size,
                    dropout=dropout_rate,
                    drop_path=dp_rates[idx],
                )
            )
    return nn.ModuleList(blocks)


def _fp32_linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    """Apply ``layer`` strictly in float32 even inside an autocast context.

    Args:
        x: Input activation tensor.
        layer: Linear projection layer.

    Returns:
        Float32 linear output tensor.
    """
    dev_type = (
        x.device.type if x.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return nn_func.linear(
            x.float(),
            layer.weight.float(),
            layer.bias.float() if layer.bias is not None else None,
        )


def _depthwise_conv1d(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
    """Run depthwise ``Conv1d`` safely on CUDA ``float16`` long sequences.

    PyTorch/cuDNN ``float16`` depthwise ``Conv1d`` can raise
    ``cudaErrorIllegalAddress`` during forward or backward on long sub-beat
    sequences (``L >= 16752``). Running ``nn_func.conv1d`` in ``float32`` with
    CUDA autocast disabled works uniformly for both eager and ``torch.compile``
    (forward and backward) without graph breaks.

    Args:
        conv: Depthwise ``nn.Conv1d`` module.
        x: Input tensor ``(B, C, L)``.

    Returns:
        Convolved tensor with the same dtype as ``x``.
    """
    if x.is_cuda and x.dtype == torch.float16:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            bias = conv.bias.float() if conv.bias is not None else None
            out = nn_func.conv1d(
                x.float(),
                conv.weight.float(),
                bias,
                stride=conv.stride,  # type: ignore[arg-type]
                padding=conv.padding,  # type: ignore[arg-type]
                dilation=conv.dilation,  # type: ignore[arg-type]
                groups=conv.groups,
            )
        return out.to(x.dtype)
    return conv(x)


def _expand_beat_mask(beat_mask: torch.Tensor, factor: int) -> torch.Tensor:
    """Expand ``(B, T)`` beat mask into ``(B, T * factor, 1)`` float mask.

    Args:
        beat_mask: Boolean valid-beat mask ``(B, T)``.
        factor: Sub-beat frames per beat (e.g. ``1``, ``6``, or ``24``).

    Returns:
        Float32 mask tensor of shape ``(B, T * factor, 1)``.
    """
    batch_size, n_beats = beat_mask.shape
    return (
        beat_mask.to(dtype=torch.float32)
        .unsqueeze(-1)
        .expand(batch_size, n_beats, factor)
        .reshape(batch_size, n_beats * factor, 1)
    )


def _build_sdpa_mask(valid_mask: torch.Tensor) -> torch.Tensor:
    """Build boolean SDPA attention mask preventing padded-key leakage.

    Keeps the diagonal active for padded query positions so softmax never
    produces NaNs on all-masked rows.

    Args:
        valid_mask: Boolean valid-token mask ``(B, L)``.

    Returns:
        Boolean attention mask of shape ``(B, 1, L, L)``.
    """
    batch_size, seq_len = valid_mask.shape
    vm = valid_mask.to(dtype=torch.bool)
    diag = torch.eye(seq_len, device=vm.device, dtype=torch.bool).view(
        1, 1, seq_len, seq_len
    )
    return vm.view(batch_size, 1, 1, seq_len) | (
        diag & (~vm.view(batch_size, 1, seq_len, 1))
    )


class DropPath(nn.Module):
    """Per-sample stochastic depth residual drop.

    Attributes:
        drop_prob: Probability of dropping a residual branch during training.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= float(drop_prob) < 1.0:
            raise ValueError(f"drop_prob must be in [0, 1), got {drop_prob}")
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth scaling during training.

        Args:
            x: Residual branch activation tensor ``(B, ...)``.

        Returns:
            Scaled residual tensor of the same shape as ``x``.
        """
        if not self.training or self.drop_prob == 0.0:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (int(x.shape[0]),) + (1,) * (x.ndim - 1)
        random_tensor = (
            torch.rand(shape, dtype=torch.float32, device=x.device) < keep_prob
        ).to(x.dtype) / keep_prob
        return x * random_tensor


class _ScalarCondEncoder(nn.Module):
    """Project normalized ``bpm`` and ``difficulty`` scalars to bottleneck vectors.

    Attributes:
        cond_dim: Output bottleneck vector width.
        bpm_min: Lower clamp bound for BPM normalization.
        bpm_max: Upper clamp bound for BPM normalization.
        diff_min: Lower clamp bound for difficulty normalization.
        diff_max: Upper clamp bound for difficulty normalization.
    """

    def __init__(
        self,
        cond_dim: int,
        *,
        diff_min: float,
        diff_max: float,
        bpm_min: float = constants.MIN_BPM,
        bpm_max: float = constants.MAX_BPM,
    ) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.diff_min = float(diff_min)
        self.diff_max = float(diff_max)
        self.bpm_min = float(bpm_min)
        self.bpm_max = float(bpm_max)
        hidden = max(16, self.cond_dim // 2)
        self.bpm_mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.cond_dim),
        )
        self.diff_mlp = nn.Sequential(
            nn.Linear(1, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.cond_dim),
        )
        self.joint_mlp = nn.Sequential(
            nn.Linear(self.cond_dim * 2, self.cond_dim),
            nn.GELU(),
            nn.Linear(self.cond_dim, self.cond_dim),
        )
        for mod in (self.bpm_mlp, self.diff_mlp, self.joint_mlp):
            for layer in mod:
                if isinstance(layer, nn.Linear):
                    _init_linear_or_conv(layer)

    def forward(
        self, bpm: torch.Tensor, difficulty: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode BPM-only and joint ``[diff, bpm]`` conditioning vectors.

        Args:
            bpm: Chart BPM tensor ``(B, 1)``.
            difficulty: Chart difficulty/density tensor ``(B, 1)``.

        Returns:
            Tuple ``(bpm_cond, joint_cond)`` with shape ``(B, cond_dim)``.
        """
        bpm_scaled = torch.clamp(
            (bpm.float().view(-1, 1) - self.bpm_min) / (self.bpm_max - self.bpm_min),
            0.0,
            1.0,
        )
        diff_scaled = torch.clamp(
            (difficulty.float().view(-1, 1) - self.diff_min)
            / (self.diff_max - self.diff_min),
            0.0,
            1.0,
        )
        bpm_cond = self.bpm_mlp(bpm_scaled)
        diff_cond = self.diff_mlp(diff_scaled)
        joint_cond = self.joint_mlp(torch.cat([diff_cond, bpm_cond], dim=-1))
        return bpm_cond, joint_cond


class _ZeroInitFiLM(nn.Module):
    """Zero-initialized mask-safe Feature-wise Linear Modulation.

    Attributes:
        cond_dim: Input conditioning vector width.
        feat_dim: Target feature channel width.
    """

    def __init__(self, cond_dim: int, feat_dim: int) -> None:
        super().__init__()
        self.cond_dim = int(cond_dim)
        self.feat_dim = int(feat_dim)
        self.proj = nn.Linear(self.cond_dim, self.feat_dim * 2)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Modulate ``x`` with zero-init FiLM while preserving masked zeros.

        Args:
            x: Activation tensor ``(B, L, feat_dim)``.
            cond: Conditioning tensor ``(B, cond_dim)``.
            mask: Optional float/bool mask ``(B, L, 1)`` or ``(B, L)``.

        Returns:
            Modulated tensor of shape ``(B, L, feat_dim)``.
        """
        scale, shift = self.proj(cond.to(x.dtype)).unsqueeze(1).chunk(2, dim=-1)
        out = x * (1.0 + scale) + shift
        if mask is not None:
            m = mask.unsqueeze(-1) if mask.ndim == 2 else mask
            out = out * m.to(out.dtype)
        return out


class _MaskedDilatedConvBlock(nn.Module):
    """Mask-safe residual dilated 1D depthwise-separable convolution block.

    Attributes:
        channels: Hidden channel width.
        kernel_size: Temporal convolution kernel size.
        dilation: Temporal dilation factor.
    """

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dilation = int(dilation)
        padding = (self.kernel_size - 1) * self.dilation // 2
        self.norm = transformer.ItgptRmsNorm(self.channels)
        self.dw = nn.Conv1d(
            self.channels,
            self.channels,
            kernel_size=self.kernel_size,
            padding=padding,
            dilation=self.dilation,
            groups=self.channels,
            bias=False,
        )
        self.pw1 = nn.Conv1d(
            self.channels, self.channels * 2, kernel_size=1, bias=False
        )
        self.pw2 = nn.Conv1d(
            self.channels * 2, self.channels, kernel_size=1, bias=False
        )
        self.drop = nn.Dropout(float(dropout))
        for layer in (self.dw, self.pw1, self.pw2):
            _init_linear_or_conv(layer)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply masked dilated residual convolution to ``(B, L, C)``.

        Args:
            x: Input sequence ``(B, L, C)``.
            mask: Float mask ``(B, L, 1)`` (1 on real frames, 0 on padded).

        Returns:
            Updated tensor ``(B, L, C)`` zeroed on padded positions.
        """
        m = mask.to(x.dtype)
        h = (self.norm(x) * m).transpose(1, 2)
        h = _depthwise_conv1d(self.dw, h) * m.transpose(1, 2)
        h = nn_func.gelu(self.pw1(h))
        h = self.pw2(h).transpose(1, 2)
        return (x + self.drop(h)) * m


class _TransientSubBeatEncoder(nn.Module):
    """Depthwise-separable Sub-Beat Conv1D + FiLM encoder for ``inputs["transient"]``.

    Supports both 24-frame (``(B, T, 24, 32)``) and beat-phase-synced 48-slot
    (``(B, T, 48, 32)``) sidecars. For 48-slot inputs, downsamples ``48 -> 24``
    via an avg/max stride-2 blend into the 24-frame stem AND encodes native
    48-slot features via a dedicated Depthwise-Separable Conv1D + zero-biased
    FiLM/residual logit head. Zero-bias projections and ``transient_nz`` masking
    guarantee exact ``0.0`` output modulation whenever ``transient == 0`` or
    ``~beat_mask``.

    Attributes:
        sub_width: Output channel width matching the 24-frame sub-beat stem.
        transient_dim: Input channel width of precomputed transient sidecars.
    """

    _SLOT48_PARAM_KEYS: tuple[str, ...] = (
        "slot48_in_proj.weight",
        "slot48_dw_conv.weight",
        "slot48_pw_proj.weight",
        "slot48_norm.scale",
        "slot48_film_proj.weight",
        "slot48_res_proj.weight",
        "slot48_logit_head.weight",
    )

    def __init__(
        self,
        sub_width: int,
        *,
        transient_dim: int = ddcl_constants.TRANSIENT_FEATURE_DIM,
        kernel_size: int = 5,
    ) -> None:
        super().__init__()
        self.sub_width = int(sub_width)
        self.transient_dim = int(transient_dim)
        self.in_proj = nn.Linear(self.transient_dim, self.sub_width, bias=False)
        self.dw_conv = nn.Conv1d(
            self.sub_width,
            self.sub_width,
            kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2,
            groups=self.sub_width,
            bias=False,
        )
        self.pw_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.norm = transformer.ItgptRmsNorm(self.sub_width)
        self.film_proj = nn.Linear(self.sub_width, 2 * self.sub_width, bias=False)
        self.res_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.res_scale = nn.Parameter(torch.zeros(()))
        _init_linear_or_conv(self.in_proj)
        _init_linear_or_conv(self.dw_conv)
        _init_linear_or_conv(self.pw_proj)
        _init_linear_or_conv(self.res_proj)
        nn.init.zeros_(self.film_proj.weight)

        # Native 48-slot Depthwise-Separable Conv1D + zero-biased FiLM/residual head.
        self.slot48_in_proj = nn.Linear(self.transient_dim, self.sub_width, bias=False)
        self.slot48_dw_conv = nn.Conv1d(
            self.sub_width,
            self.sub_width,
            kernel_size=int(kernel_size),
            padding=int(kernel_size) // 2,
            groups=self.sub_width,
            bias=False,
        )
        self.slot48_pw_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_norm = transformer.ItgptRmsNorm(self.sub_width)
        self.slot48_film_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_res_proj = nn.Linear(self.sub_width, self.sub_width, bias=False)
        self.slot48_logit_head = nn.Linear(self.sub_width, 1, bias=False)
        _init_linear_or_conv(self.slot48_in_proj)
        _init_linear_or_conv(self.slot48_dw_conv)
        _init_linear_or_conv(self.slot48_pw_proj)
        _init_linear_or_conv(self.slot48_res_proj)
        nn.init.zeros_(self.slot48_film_proj.weight)
        nn.init.zeros_(self.slot48_logit_head.weight)
        self.register_load_state_dict_pre_hook(self._backfill_legacy_slot48_state_dict)

    @staticmethod
    def _backfill_legacy_slot48_state_dict(
        module: nn.Module,
        state_dict: dict[str, torch.Tensor],
        prefix: str,
        local_metadata: dict[str, object],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        """Backfill ``slot48_*`` keys when loading legacy 24-frame checkpoints."""
        del local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        if f"{prefix}in_proj.weight" not in state_dict:
            return
        if any(
            f"{prefix}{key}" in state_dict
            for key in _TransientSubBeatEncoder._SLOT48_PARAM_KEYS
        ):
            return
        own_state = module.state_dict()
        for key in _TransientSubBeatEncoder._SLOT48_PARAM_KEYS:
            state_dict[f"{prefix}{key}"] = own_state[key].detach().clone()

    @staticmethod
    def _downsample_48_to_24(transient: torch.Tensor) -> torch.Tensor:
        """Downsample ``(B, T, 48, C)`` to ``(B, T, 24, C)`` via avg/max stride-2."""
        batch_size, n_beats, _, feat_dim = transient.shape
        pairs = transient.reshape(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, 2, feat_dim
        )
        return 0.5 * (pairs.mean(dim=3) + pairs.amax(dim=3))

    def _encode_dws_conv(
        self,
        transient: torch.Tensor,
        *,
        in_proj: nn.Linear,
        dw_conv: nn.Conv1d,
        pw_proj: nn.Linear,
        norm: transformer.ItgptRmsNorm,
        active_b: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Run masked zero-bias depthwise-separable Conv1D on ``(B, T, F, C)``."""
        batch_size, n_beats, n_frames, _ = transient.shape
        active_f = _expand_beat_mask(active_b, n_frames).to(dtype=out_dtype)
        t_in = in_proj(transient.to(dtype=out_dtype)).reshape(
            batch_size, n_beats * n_frames, self.sub_width
        )
        t_in = t_in * active_f
        t_conv = _depthwise_conv1d(dw_conv, t_in.transpose(1, 2)).transpose(1, 2)
        t_conv = t_conv * active_f
        t_flat = norm(t_in + nn_func.gelu(pw_proj(t_conv))) * active_f
        return t_flat.reshape(batch_size, n_beats, n_frames, self.sub_width)

    def forward(
        self,
        h_sub: torch.Tensor,
        transient: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fuse ``(B, T, 24|48, 32)`` transients into ``(B*T, 24, sub_width)``.

        Args:
            h_sub: Sub-beat stem hidden features ``(B * T, 24, sub_width)``.
            transient: Beat-aligned transient features ``(B, T, 24|48, 32)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(h_fused, t_feat)`` where ``h_fused`` has shape
            ``(B * T, 24, sub_width)`` and ``t_feat`` has shape
            ``(B, T, 24, sub_width)`` (exact ``0.0`` where ``transient == 0``).

        Raises:
            ValueError: If ``transient.shape[2]`` is neither 24 nor 48.
        """
        n_frames_in = int(transient.shape[2])
        if n_frames_in == constants.N_SLOTS:
            t_24 = self._downsample_48_to_24(transient)
        elif n_frames_in == constants.CNN_FRAMES_OUT:
            t_24 = transient
        else:
            raise ValueError(f"Expected transient frames 24 or 48, got {n_frames_in}")
        batch_size, n_beats, n_frames, _ = t_24.shape
        n_rows = batch_size * n_beats
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = t_24.abs().amax(dim=(-2, -1)) > 0.0
        active_b = m_b & t_nz
        m_sub = _expand_beat_mask(m_b, 1).reshape(n_rows, 1, 1).to(dtype=h_sub.dtype)
        active_row = active_b.reshape(n_rows, 1, 1).to(dtype=h_sub.dtype)

        t_feat = self._encode_dws_conv(
            t_24,
            in_proj=self.in_proj,
            dw_conv=self.dw_conv,
            pw_proj=self.pw_proj,
            norm=self.norm,
            active_b=active_b,
            out_dtype=h_sub.dtype,
        )
        t_rows = t_feat.reshape(n_rows, n_frames, self.sub_width) * active_row

        gamma, beta = self.film_proj(t_rows).chunk(2, dim=-1)
        res = self.res_scale.to(dtype=h_sub.dtype) * self.res_proj(t_rows)
        fused = (h_sub * (1.0 + torch.tanh(gamma)) + beta + res) * m_sub
        return fused, t_feat

    def encode_with_slot48(
        self,
        h_sub: torch.Tensor,
        transient: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Encode 24-frame stem fusion and optional native 48-slot features.

        Args:
            h_sub: Sub-beat stem hidden features ``(B * T, 24, sub_width)``.
            transient: Beat-aligned features ``(B, T, 24|48, 32)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(h_fused, t_feat24, t_feat48)`` where ``t_feat48`` has shape
            ``(B, T, 48, sub_width)`` when ``transient.shape[2] == 48`` and
            ``None`` otherwise.
        """
        fused, t_feat24 = self.forward(h_sub, transient, beat_mask)
        if int(transient.shape[2]) != constants.N_SLOTS:
            return fused, t_feat24, None
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = transient.abs().amax(dim=(-2, -1)) > 0.0
        active_b = m_b & t_nz
        t_feat48 = self._encode_dws_conv(
            transient,
            in_proj=self.slot48_in_proj,
            dw_conv=self.slot48_dw_conv,
            pw_proj=self.slot48_pw_proj,
            norm=self.slot48_norm,
            active_b=active_b,
            out_dtype=h_sub.dtype,
        )
        return fused, t_feat24, t_feat48

    def slot48_zero_grad_tie(self) -> torch.Tensor:
        """Return a scalar ``0.0`` tensor tying all native 48-slot parameters.

        Ensures DDP / gradient-completeness checks see finite gradients on
        ``slot48_*`` weights during 24-frame runs without altering logits.
        """
        acc = (
            self.slot48_in_proj.weight.float().sum()
            + self.slot48_dw_conv.weight.float().sum()
            + self.slot48_pw_proj.weight.float().sum()
            + self.slot48_norm.scale.float().sum()
            + self.slot48_film_proj.weight.float().sum()
            + self.slot48_res_proj.weight.float().sum()
            + self.slot48_logit_head.weight.float().sum()
        )
        return acc * 0.0

    def slot48_logit_delta(
        self,
        h_sub24: torch.Tensor,
        transient_feat48: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute native 48-slot zero-biased FiLM + residual logit delta.

        Args:
            h_sub24: Sub-beat hidden features ``(B, T, 24, sub_width)``.
            transient_feat48: Encoded 48-slot features ``(B, T, 48, sub_width)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Float32 logit delta ``(B, T, 48)``, exact ``0.0`` when
            ``transient_feat48 == 0`` or ``~beat_mask``.
        """
        batch_size, n_beats, _, _ = transient_feat48.shape
        m_b = beat_mask.to(dtype=torch.bool)
        t_nz = transient_feat48.abs().amax(dim=(-2, -1)) > 0.0
        active_b = m_b & t_nz
        active_48 = _expand_beat_mask(active_b, constants.N_SLOTS).reshape(
            batch_size, n_beats, constants.N_SLOTS, 1
        )
        active_48_dtype = active_48.to(dtype=h_sub24.dtype)
        h_up48 = (
            h_sub24.unsqueeze(3)
            .expand(
                batch_size,
                n_beats,
                constants.CNN_FRAMES_OUT,
                2,
                self.sub_width,
            )
            .reshape(batch_size, n_beats, constants.N_SLOTS, self.sub_width)
        )
        t48 = transient_feat48.to(dtype=h_sub24.dtype) * active_48_dtype
        gamma48 = torch.tanh(self.slot48_film_proj(t48))
        res48 = self.slot48_res_proj(t48)
        mod48 = nn_func.gelu((h_up48 * gamma48 + res48) * active_48_dtype)
        mod48 = mod48 * active_48_dtype
        delta = _fp32_linear(mod48, self.slot48_logit_head).squeeze(-1)
        return delta * active_48.squeeze(-1).float()


class _SubBeatSkipHead(nn.Module):
    """Cross-conditioned ``24 -> 48`` sub-beat residual slot refinement head.

    Combines 24-frame intra-beat features with global beat context and masked
    temporal depthwise conv(s) across ``T * 24`` frames (optionally multi-scale
    ``d=1`` + ``d=2`` and ``[diff, bpm]`` FiLM-conditioned), ending in a
    zero-init ``d_skip -> 2`` projection reshaped to 48 slots per beat.

    Attributes:
        d_sub: Input sub-beat feature width.
        d_global: Input global beat feature width.
        d_skip: Internal skip bottleneck width.
        multiscale: Whether to combine ``dilation=1`` and ``dilation=2`` convs.
        use_film: Whether to apply zero-init ``[diff, bpm]`` FiLM gating.
        transient_dim: Optional transient feature width fused before skip head.
    """

    def __init__(
        self,
        d_sub: int,
        d_global: int,
        *,
        d_skip: int = 64,
        n_frames: int = constants.CNN_FRAMES_OUT,
        multiscale: bool = False,
        use_film: bool = False,
        cond_dim: int = 64,
        transient_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_sub = int(d_sub)
        self.d_global = int(d_global)
        self.d_skip = int(d_skip)
        self.n_frames = int(n_frames)
        self.multiscale = bool(multiscale)
        self.use_film = bool(use_film)
        self.transient_dim = int(transient_dim)
        self.sub_proj = nn.Linear(self.d_sub, self.d_skip)
        self.global_proj = nn.Linear(self.d_global, self.d_skip)
        self.phase_emb = nn.Embedding(self.n_frames, self.d_skip)
        self.dw_conv = nn.Conv1d(
            self.d_skip,
            self.d_skip,
            kernel_size=5,
            padding=2,
            groups=self.d_skip,
            bias=False,
        )
        self.dw_conv_d2: nn.Conv1d | None = (
            nn.Conv1d(
                self.d_skip,
                self.d_skip,
                kernel_size=5,
                padding=4,
                dilation=2,
                groups=self.d_skip,
                bias=False,
            )
            if self.multiscale
            else None
        )
        self.skip_film: _ZeroInitFiLM | None = (
            _ZeroInitFiLM(int(cond_dim), self.d_skip) if self.use_film else None
        )
        self.transient_proj: nn.Linear | None = None
        self.transient_film: nn.Linear | None = None
        if self.transient_dim > 0:
            self.transient_proj = nn.Linear(self.transient_dim, self.d_skip, bias=False)
            self.transient_film = nn.Linear(self.transient_dim, self.d_skip, bias=False)
            nn.init.zeros_(self.transient_proj.weight)
            nn.init.zeros_(self.transient_film.weight)
        self.norm = transformer.ItgptRmsNorm(self.d_skip)
        self.mlp = nn.Linear(self.d_skip, self.d_skip)
        self.skip_head = nn.Linear(self.d_skip, 2)
        _init_linear_or_conv(self.sub_proj)
        _init_linear_or_conv(self.global_proj)
        nn.init.normal_(self.phase_emb.weight, mean=0.0, std=0.02)
        _init_linear_or_conv(self.dw_conv)
        if self.dw_conv_d2 is not None:
            _init_linear_or_conv(self.dw_conv_d2)
        _init_linear_or_conv(self.mlp)
        nn.init.zeros_(self.skip_head.weight)
        nn.init.zeros_(self.skip_head.bias)

    def forward(
        self,
        h_sub24: torch.Tensor,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor,
        cond: torch.Tensor | None = None,
        transient_feat: torch.Tensor | None = None,
        transient_feat48: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute float32 ``(B, T, 48)`` sub-beat residual logits.

        Args:
            h_sub24: Sub-beat features ``(B, T, 24, d_sub)``.
            global_h: Global beat features ``(B, T, d_global)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            cond: Optional conditioning vector ``(B, cond_dim)`` for FiLM.
            transient_feat: Optional encoded 24-frame transient features
                ``(B, T, 24, transient_dim)``.
            transient_feat48: Optional encoded 48-slot transient features
                ``(B, T, 48, transient_dim)``.

        Returns:
            Float32 residual slot logits of shape ``(B, T, 48)``.
        """
        batch_size, n_beats, n_frames, _ = h_sub24.shape
        valid_f = _expand_beat_mask(beat_mask, n_frames)
        vf_dtype = valid_f.to(h_sub24.dtype)
        m_sub = beat_mask.to(dtype=h_sub24.dtype).view(batch_size, n_beats, 1, 1)
        phase_idx = torch.arange(n_frames, dtype=torch.long, device=h_sub24.device)
        phase = self.phase_emb(phase_idx).to(h_sub24.dtype).view(1, 1, n_frames, -1)
        sub_feat = self.sub_proj(h_sub24)
        glob_feat = self.global_proj(global_h.to(h_sub24.dtype)).unsqueeze(2)
        fused = sub_feat + glob_feat + phase
        if self.transient_proj is not None and transient_feat is not None:
            fused = fused + self.transient_proj(transient_feat.to(h_sub24.dtype))
        fused = fused * m_sub
        fused_flat = fused.reshape(batch_size, n_beats * n_frames, self.d_skip)
        conv_in = (fused_flat * vf_dtype).transpose(1, 2)
        conv_sum = _depthwise_conv1d(self.dw_conv, conv_in)
        if self.dw_conv_d2 is not None:
            conv_sum = conv_sum + _depthwise_conv1d(self.dw_conv_d2, conv_in)
        conv_out = conv_sum.transpose(1, 2) * vf_dtype
        skip_feat = (fused_flat + conv_out) * vf_dtype
        if self.transient_film is not None and transient_feat is not None:
            t_flat = (
                transient_feat.to(skip_feat.dtype).reshape(
                    batch_size, n_beats * n_frames, self.transient_dim
                )
                * vf_dtype
            )
            skip_feat = (
                skip_feat * (1.0 + torch.tanh(self.transient_film(t_flat))) * vf_dtype
            )
        if self.skip_film is not None and cond is not None:
            skip_feat = self.skip_film(skip_feat, cond, mask=vf_dtype)
        hidden = nn_func.gelu(self.mlp(self.norm(skip_feat)))
        hidden = hidden * vf_dtype.to(hidden.dtype)
        slot_logits = _fp32_linear(hidden, self.skip_head).reshape(
            batch_size, n_beats, n_frames * 2
        )
        if (
            self.transient_proj is not None
            and self.transient_film is not None
            and transient_feat48 is not None
        ):
            t48 = transient_feat48.to(dtype=hidden.dtype)
            active_48_b = (t48.abs().amax(dim=(-2, -1)) > 0.0) & beat_mask.to(
                dtype=torch.bool
            )
            active_48 = _expand_beat_mask(active_48_b, constants.N_SLOTS).reshape(
                batch_size, n_beats, constants.N_SLOTS, 1
            )
            active_48_dtype = active_48.to(dtype=hidden.dtype)
            t48_masked = t48 * active_48_dtype
            hidden_48 = (
                hidden.reshape(batch_size, n_beats, n_frames, 1, self.d_skip)
                .expand(batch_size, n_beats, n_frames, 2, self.d_skip)
                .reshape(batch_size, n_beats, constants.N_SLOTS, self.d_skip)
            )
            delta_h48 = (
                hidden_48 * torch.tanh(self.transient_film(t48_masked))
                + self.transient_proj(t48_masked)
            ) * active_48_dtype
            delta_pair = delta_h48.reshape(
                batch_size, n_beats, n_frames, 2, self.d_skip
            )
            dev_type = (
                hidden.device.type
                if hidden.device.type in ("cuda", "cpu", "tpu", "xla")
                else "cpu"
            )
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                skip_w = self.skip_head.weight.float().view(1, 1, 1, 2, self.d_skip)
                delta_logits48 = (delta_pair.float() * skip_w).sum(dim=-1).reshape(
                    batch_size, n_beats, constants.N_SLOTS
                ) * active_48.squeeze(-1).float()
            slot_logits = slot_logits + delta_logits48
        return slot_logits


class _MaskedMultiHeadSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention with optional RoPE and mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        use_rope: bool = False,
        rope_base: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        self.use_rope = bool(use_rope)
        if self.use_rope and self.head_dim % 2 != 0:
            raise ValueError(
                f"RoPE requires even head_dim, got {self.head_dim} "
                f"(d_model={d_model}, n_heads={n_heads})"
            )
        self.q_proj = nn.Linear(self.d_model, self.d_model)
        self.k_proj = nn.Linear(self.d_model, self.d_model)
        self.v_proj = nn.Linear(self.d_model, self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            _init_linear_or_conv(proj)
        if self.use_rope:
            inv_freq = 1.0 / (
                float(rope_base)
                ** (
                    torch.arange(0, self.head_dim, 2, dtype=torch.float32)
                    / float(self.head_dim)
                )
            )
            self.register_buffer("inv_freq", inv_freq, persistent=False)
        else:
            self.register_buffer("inv_freq", None, persistent=False)

    def _apply_rope(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 1D rotary positional embedding to ``(B, H, L, head_dim)``."""
        seq_len = int(x.shape[2])
        inv_freq = cast(torch.Tensor, self.inv_freq)
        pos = torch.arange(seq_len, device=x.device, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq.float())
        cos = angles.cos().to(x.dtype).view(1, 1, seq_len, -1)
        sin = angles.sin().to(x.dtype).view(1, 1, seq_len, -1)
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        rot_even = x_even * cos - x_odd * sin
        rot_odd = x_even * sin + x_odd * cos
        return torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)

    def forward(
        self,
        inputs: torch.Tensor,
        *,
        attn_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply bidirectional SDPA with optional RoPE and attention mask.

        Args:
            inputs: ``(B, L, d_model)``.
            attn_mask: Optional boolean SDPA mask ``(B, 1, L, L)``.

        Returns:
            Output tensor ``(B, L, d_model)``.
        """
        batch_size, seq_len, _ = inputs.shape
        q = (
            self.q_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            self.k_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(inputs)
            .view(batch_size, seq_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        if self.use_rope:
            q = self._apply_rope(q)
            k = self._apply_rope(k)
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = (
            attn_out.transpose(1, 2)
            .contiguous()
            .view(batch_size, seq_len, self.d_model)
        )
        return self.out_proj(merged)


class _MaskedHierarchicalAttnBlock(nn.Module):
    """Mask-safe chunked intra-beat/inter-beat attention block for ITGPT-v2.

    Attributes:
        d_model: Feature width.
        frames_per_beat: Frames per beat (``24`` or ``6``).
        beats_per_chunk: Beats attending together per chunk.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        frames_per_beat: int,
        beats_per_chunk: int,
        max_chunks: int = 2048,
        cond_dim: int = 0,
        use_chunk_pos_emb: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.frames_per_beat = int(frames_per_beat)
        self.beats_per_chunk = int(beats_per_chunk)
        self.cond_dim = int(cond_dim)
        self.use_chunk_pos_emb = bool(use_chunk_pos_emb)
        total_frames = self.beats_per_chunk * self.frames_per_beat
        self.pos_emb = nn.Parameter(
            torch.empty(1, total_frames, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.chunk_pos_emb: nn.Embedding | None = None
        if self.use_chunk_pos_emb:
            self.chunk_pos_emb = nn.Embedding(max_chunks, self.d_model)
            nn.init.trunc_normal_(
                self.chunk_pos_emb.weight, mean=0.0, std=0.02, a=-0.04, b=0.04
            )
        self.norm1 = transformer.ItgptRmsNorm(self.d_model)
        self.attn = _MaskedMultiHeadSelfAttention(self.d_model, n_heads, dropout)
        self.attn_norm = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.norm2 = transformer.ItgptRmsNorm(self.d_model)
        self.ada_proj: nn.Linear | None = None
        if self.cond_dim > 0:
            self.ada_proj = nn.Linear(self.cond_dim, 6 * self.d_model)
            nn.init.zeros_(self.ada_proj.weight)
            nn.init.zeros_(self.ada_proj.bias)
            # Non-zero initial residual gates ensure step-1 gradients to all params.
            with torch.no_grad():
                self.ada_proj.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
                self.ada_proj.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def forward(
        self,
        h_beat: torch.Tensor,
        *,
        batch_size: int,
        n_beats: int,
        beat_mask: torch.Tensor,
        cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply chunked attention with zero padding leakage across beats.

        Args:
            h_beat: ``(B * T, frames_per_beat, d_model)``.
            batch_size: Batch size ``B``.
            n_beats: Padded beat count ``T`` (multiple of ``beats_per_chunk``).
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            cond: Optional conditioning vector ``(B, cond_dim)`` for AdaLN-Zero.

        Returns:
            Masked tensor ``(B * T, frames_per_beat, d_model)``.
        """
        chunk = self.beats_per_chunk
        frames = self.frames_per_beat
        num_chunks = n_beats // chunk
        n_chunk_rows = batch_size * num_chunks
        n_beat_rows = batch_size * n_beats

        m_beat = beat_mask.to(dtype=h_beat.dtype).view(n_beat_rows, 1, 1)
        hidden = self.norm1(h_beat) * m_beat
        hidden = hidden.reshape(
            batch_size, num_chunks, chunk * frames, self.d_model
        ).reshape(n_chunk_rows, chunk * frames, self.d_model)

        chunk_valid = (
            beat_mask.to(dtype=torch.bool)
            .view(batch_size, num_chunks, chunk, 1)
            .expand(batch_size, num_chunks, chunk, frames)
            .reshape(n_chunk_rows, chunk * frames)
        )
        cv_f = chunk_valid.to(dtype=hidden.dtype).unsqueeze(-1)
        hidden = (hidden + self.pos_emb.to(hidden.dtype)) * cv_f

        if self.chunk_pos_emb is not None:
            chunk_idx = torch.arange(num_chunks, dtype=torch.long, device=hidden.device)
            chunk_emb = self.chunk_pos_emb(chunk_idx).to(hidden.dtype)
            chunk_emb = (
                chunk_emb.unsqueeze(0)
                .expand(batch_size, num_chunks, self.d_model)
                .reshape(n_chunk_rows, 1, self.d_model)
            )
            hidden = (hidden + chunk_emb) * cv_f

        attn_mask = _build_sdpa_mask(chunk_valid) if chunk > 1 else None

        if self.ada_proj is not None and cond is not None:
            mods = (
                self.ada_proj(cond.to(hidden.dtype))
                .view(batch_size, 1, 1, 6 * self.d_model)
                .expand(batch_size, num_chunks, 1, 6 * self.d_model)
                .reshape(n_chunk_rows, 1, 6 * self.d_model)
            )
            s1, b1, g1, s2, b2, g2 = mods.chunk(6, dim=-1)
            h_attn_in = (hidden * (1.0 + s1) + b1) * cv_f
            attended = hidden + g1 * (self.attn(h_attn_in, attn_mask=attn_mask) * cv_f)
            h_ffn_in = (self.attn_norm(attended) * (1.0 + s2) + b2) * cv_f
            out = attended + g2 * (self.ffn(h_ffn_in) * cv_f)
        else:
            attended = hidden + self.attn(hidden, attn_mask=attn_mask) * cv_f
            out = attended + self.ffn(self.attn_norm(attended) * cv_f) * cv_f

        out = (
            out.reshape(batch_size, num_chunks, chunk, frames, self.d_model).reshape(
                n_beat_rows, frames, self.d_model
            )
            * m_beat
        )
        return self.norm2(out) * m_beat


class _AdaLNZeroTransformerBlock(nn.Module):
    """Pre-norm Transformer encoder block with AdaLN-Zero, DropPath, and mask."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        dropout: float,
        drop_path: float = 0.0,
        *,
        use_rope: bool = True,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm1 = transformer.ItgptRmsNorm(self.d_model)
        self.attn = _MaskedMultiHeadSelfAttention(
            self.d_model, n_heads, dropout, use_rope=use_rope
        )
        self.norm2 = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.drop_path = DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 6 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            self.ada_proj.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.ada_proj.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply masked AdaLN-Zero attention + FFN with DropPath.

        Args:
            x: Input sequence ``(B, L, d_model)``.
            cond: Bottlenecked condition ``(B, cond_dim)``.
            valid_mask: Boolean valid-token mask ``(B, L)``.
            attn_mask: Boolean SDPA mask ``(B, 1, L, L)``.

        Returns:
            Updated masked sequence ``(B, L, d_model)``.
        """
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        s1, b1, g1, s2, b2, g2 = (
            self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(6, dim=-1)
        )
        h1 = (self.norm1(x) * (1.0 + s1) + b1) * vm_f
        x = (
            x + self.drop_path(g1 * (self.attn(h1, attn_mask=attn_mask) * vm_f))
        ) * vm_f
        h2 = (self.norm2(x) * (1.0 + s2) + b2) * vm_f
        return (x + self.drop_path(g2 * (self.ffn(h2) * vm_f))) * vm_f


class _ConformerConvModule(nn.Module):
    """Mask-safe Conformer depthwise-separable GLU conv module."""

    def __init__(
        self,
        d_model: int,
        *,
        kernel_size: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.kernel_size = int(kernel_size)
        padding = (self.kernel_size - 1) // 2
        self.pw_in = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=self.kernel_size,
            padding=padding,
            groups=self.d_model,
            bias=False,
        )
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.pw_out = nn.Linear(self.d_model, self.d_model, bias=False)
        self.drop = nn.Dropout(float(dropout))
        _init_linear_or_conv(self.pw_in)
        _init_linear_or_conv(self.dw)
        _init_linear_or_conv(self.pw_out)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply masked Conformer conv module to ``(B, L, d_model)``.

        Args:
            x: Pre-normalized sequence ``(B, L, d_model)``.
            mask: Float mask ``(B, L, 1)``.

        Returns:
            Output tensor ``(B, L, d_model)`` zeroed on padded beats.
        """
        m = mask.to(x.dtype)
        val, gate = self.pw_in(x).chunk(2, dim=-1)
        h = (val * torch.sigmoid(gate)) * m
        h = _depthwise_conv1d(self.dw, h.transpose(1, 2)).transpose(1, 2) * m
        h = nn_func.silu(self.norm(h)) * m
        return self.drop(self.pw_out(h)) * m


class _AdaLNZeroConformerBlock(nn.Module):
    """Macaron RoPE-Conformer block with AdaLN-Zero conditioning and DropPath."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 9,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_ff1 = transformer.ItgptRmsNorm(self.d_model)
        self.ff1 = transformer.ItgptFFN(self.d_model, dropout)
        self.norm_attn = transformer.ItgptRmsNorm(self.d_model)
        self.attn = _MaskedMultiHeadSelfAttention(
            self.d_model, n_heads, dropout, use_rope=True
        )
        self.norm_conv = transformer.ItgptRmsNorm(self.d_model)
        self.conv = _ConformerConvModule(
            self.d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.norm_ff2 = transformer.ItgptRmsNorm(self.d_model)
        self.ff2 = transformer.ItgptFFN(self.d_model, dropout)
        self.final_norm = transformer.ItgptRmsNorm(self.d_model)
        self.drop_path = DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 12 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            for gate_idx in (2, 5, 8, 11):
                self.ada_proj.bias[
                    gate_idx * self.d_model : (gate_idx + 1) * self.d_model
                ].fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Macaron FFN -> RoPE-Attention -> Conv -> Macaron FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Boolean SDPA mask ``(B, 1, T, T)``.

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        (
            s_ff1,
            b_ff1,
            g_ff1,
            s_at,
            b_at,
            g_at,
            s_cv,
            b_cv,
            g_cv,
            s_ff2,
            b_ff2,
            g_ff2,
        ) = self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(12, dim=-1)

        h1 = (self.norm_ff1(x) * (1.0 + s_ff1) + b_ff1) * vm_f
        x = (x + self.drop_path(0.5 * g_ff1 * (self.ff1(h1) * vm_f))) * vm_f

        h2 = (self.norm_attn(x) * (1.0 + s_at) + b_at) * vm_f
        x = (
            x + self.drop_path(g_at * (self.attn(h2, attn_mask=attn_mask) * vm_f))
        ) * vm_f

        h3 = (self.norm_conv(x) * (1.0 + s_cv) + b_cv) * vm_f
        x = (x + self.drop_path(g_cv * self.conv(h3, vm_f))) * vm_f

        h4 = (self.norm_ff2(x) * (1.0 + s_ff2) + b_ff2) * vm_f
        x = (x + self.drop_path(0.5 * g_ff2 * (self.ff2(h4) * vm_f))) * vm_f
        return self.final_norm(x) * vm_f


class _BaseAdaLNZeroBiConformerBlock(nn.Module):
    """Shared AdaLN-Zero bidirectional sequence mixer -> Conformer Conv -> FFN."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.norm_conv = transformer.ItgptRmsNorm(self.d_model)
        self.conv = _ConformerConvModule(
            self.d_model, kernel_size=conv_kernel_size, dropout=dropout
        )
        self.norm_ff = transformer.ItgptRmsNorm(self.d_model)
        self.ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.final_norm = transformer.ItgptRmsNorm(self.d_model)
        self.drop_path = DropPath(drop_path)
        self.ada_proj = nn.Linear(int(cond_dim), 9 * self.d_model)
        nn.init.zeros_(self.ada_proj.weight)
        nn.init.zeros_(self.ada_proj.bias)
        with torch.no_grad():
            for gate_idx in (2, 5, 8):
                self.ada_proj.bias[
                    gate_idx * self.d_model : (gate_idx + 1) * self.d_model
                ].fill_(1.0)

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward and backward sequence mixer branches on normalized input."""
        raise NotImplementedError

    def _forward_with_norm(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        norm_mixer: nn.Module,
    ) -> torch.Tensor:
        """Apply AdaLN-Zero bidirectional mixer -> Conformer Conv -> FFN."""
        vm_f = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = (
            self.ada_proj(cond.to(x.dtype)).unsqueeze(1).chunk(9, dim=-1)
        )

        h1 = (norm_mixer(x) * (1.0 + s1) + b1) * vm_f
        fwd_out, bwd_out = self._apply_bi_mixer(h1, valid_mask)
        bi_out = 0.5 * (fwd_out + bwd_out) * vm_f
        x = (x + self.drop_path(g1 * bi_out)) * vm_f

        h2 = (self.norm_conv(x) * (1.0 + s2) + b2) * vm_f
        x = (x + self.drop_path(g2 * self.conv(h2, vm_f))) * vm_f

        h3 = (self.norm_ff(x) * (1.0 + s3) + b3) * vm_f
        x = (x + self.drop_path(g3 * (self.ffn(h3) * vm_f))) * vm_f
        return self.final_norm(x) * vm_f


class _AdaLNZeroBiGLABlock(_BaseAdaLNZeroBiConformerBlock):
    """Bidirectional Chunked GLA + Conformer Conv + FFN block with AdaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        chunk_size: int = 16,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_gla = transformer.ItgptRmsNorm(self.d_model)
        self.gla_fwd = gla_model.ChunkedGatedLinearAttention(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.gla_bwd = gla_model.ChunkedGatedLinearAttention(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run head-packed forward and backward GLA branches."""
        return gla_model.bidirectional_chunked_gla_forward(
            self.gla_fwd,
            self.gla_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional GLA -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_gla,
        )


class _AdaLNZeroBiDeltaBlock(_BaseAdaLNZeroBiConformerBlock):
    """Bidirectional WY Gated DeltaNet + Conformer Conv + FFN block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        conv_kernel_size: int = 7,
        chunk_size: int = 32,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_delta = transformer.ItgptRmsNorm(self.d_model)
        self.delta_fwd = deltanet.ChunkedGatedDeltaNet(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.delta_bwd = deltanet.ChunkedGatedDeltaNet(
            d_model=self.d_model,
            n_heads=n_heads,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run head-packed forward and backward WY Gated DeltaNet branches."""
        return deltanet.bidirectional_gated_deltanet_forward(
            self.delta_fwd,
            self.delta_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional WY Gated DeltaNet -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_delta,
        )


class _MaskedConvHead(nn.Module):
    """Mask-safe depthwise/pointwise beat conv head with ``bias=False``."""

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = transformer.ItgptRmsNorm(d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=3,
            padding=1,
            groups=d_model,
            bias=False,
        )
        self.pw = nn.Conv1d(d_model, d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(dropout)
        _init_linear_or_conv(self.dw)
        _init_linear_or_conv(self.pw)

    def forward(self, inputs: torch.Tensor, beat_mask: torch.Tensor) -> torch.Tensor:
        """Add a masked local depthwise/pointwise conv residual.

        Args:
            inputs: Beat features ``(B, T, d_model)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Masked beat features ``(B, T, d_model)``.
        """
        m = beat_mask.to(dtype=inputs.dtype).unsqueeze(-1)
        hidden = (self.norm(inputs) * m).transpose(1, 2)
        hidden = _depthwise_conv1d(self.dw, hidden) * m.transpose(1, 2)
        hidden = self.pw(nn_func.gelu(hidden)).transpose(1, 2)
        return (inputs + self.drop(hidden)) * m


class _BaseStage1PlacementModel(nn.Module):
    """Shared frontend, AudioContext, conditioning, and aux heads for Stage-1 models."""

    beat_mert: encoders.ItgptBeatMertEncoder | None
    beat_cnn: encoders.ItgptBeatCNNEncoder | None
    beat_act_proj: nn.Linear | None
    sub_ctx_proj: nn.Linear | None
    beat_ctx_proj: nn.Linear | None
    song_progress_proj: nn.Linear | None
    beat_aux: encoders.ItgptBeatAuxHead | None
    hold_event: encoders.ItgptHoldEventHead | None
    vocab_head: nn.Linear | None
    card_head: nn.Linear | None
    trans_head: nn.Linear | None
    beat_vocab_patterns: torch.Tensor | None
    beat_vocab_size: int
    beat_cardinality_head: bool
    beat_transition_head: bool
    draft_proj: nn.Linear | None
    self_cond_prob: float
    self_cond_dropout: float
    self_cond_mask_top_ratio: float
    use_global_song_style: bool
    global_style_refiner: global_style.GlobalSongStyleRefiner | None

    @staticmethod
    def build_self_cond_draft_probs(
        logits: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        *,
        dropout_p: float = 0.0,
        mask_top_ratio: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute audio-gated Pass-1 draft probabilities and MaskGIT mask.

        When ``mask_top_ratio > 0.0``, ranks active (``beat_mask & audio_nonzero``)
        beats by summed 48-slot Bernoulli entropy without ``.item()`` calls and
        zeros the top ``ceil(mask_top_ratio * n_active)`` uncertain beats,
        leaving only confident anchor beats unmasked.

        Args:
            logits: Pass-1 48-slot logits ``(B, T, 48)``.
            inputs: Model input dict containing ``audio`` and optional ``beat_mask``.
            dropout_p: Optional dropout probability applied during Pass-2 train.
            mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy valid
                beats to mask out (``0.0`` disables MaskGIT anchor masking).

        Returns:
            Tuple ``(draft_probs, remasked_uncertain_mask)`` where
            ``draft_probs`` is ``(B, T, 48)`` zeroed on padded/zero-audio/masked
            beats and ``remasked_uncertain_mask`` is boolean ``(B, T)`` when
            ``mask_top_ratio > 0.0`` else ``None``.

        Raises:
            ValueError: If ``mask_top_ratio`` is outside ``[0, 1)``.
        """
        ratio = float(mask_top_ratio)
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"self_cond_mask_top_ratio must be in [0, 1), got {mask_top_ratio}"
            )
        audio = inputs["audio"]
        beat_mask, _ = audio_context.resolve_beat_mask_with_hint(inputs, audio)
        audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
        active_bool = beat_mask.to(dtype=torch.bool) & audio_nonzero
        p_raw = torch.sigmoid(logits.float()).detach()
        remasked_uncertain: torch.Tensor | None = None
        if ratio > 0.0:
            p_clip = p_raw.clamp(1e-6, 1.0 - 1e-6)
            beat_entropy = -(
                p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip)
            ).sum(dim=-1)
            score = torch.where(
                active_bool,
                beat_entropy + 1.0,
                torch.zeros_like(beat_entropy),
            )
            order = torch.argsort(score, dim=-1, descending=True, stable=True)
            rank = torch.argsort(order, dim=-1)
            n_active = active_bool.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
            k_mask = torch.ceil(ratio * n_active).to(dtype=rank.dtype)
            remasked_uncertain = active_bool & (rank < k_mask)
            keep_mask = active_bool & ~remasked_uncertain
        else:
            keep_mask = active_bool
        p_draft = (p_raw * keep_mask.to(dtype=torch.float32).unsqueeze(-1)).to(
            dtype=logits.dtype
        )
        if dropout_p > 0.0:
            p_draft = nn_func.dropout(p_draft, p=dropout_p, training=True)
        return p_draft, remasked_uncertain

    def _init_self_conditioning(
        self,
        *,
        beat_width: int,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
    ) -> None:
        """Initialize zero-init 2-pass draft projection only when enabled.

        Args:
            beat_width: Beat-resolution hidden width injected before the
                beat backbone.
            self_cond_prob: Probability of 2-pass refinement during training.
                When ``0.0``, no extra parameters are registered.
            self_cond_dropout: Dropout rate on Pass-1 probabilities during
                training.
            self_cond_mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy
                valid beats zeroed out in Pass-2 ``draft_probs`` (MaskGIT).

        Raises:
            ValueError: If ``self_cond_prob`` is outside ``[0, 1]`` or
                ``self_cond_dropout`` / ``self_cond_mask_top_ratio`` is outside
                ``[0, 1)``.
        """
        prob = float(self_cond_prob)
        drop = float(self_cond_dropout)
        ratio = float(self_cond_mask_top_ratio)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"self_cond_prob must be in [0, 1], got {self_cond_prob}")
        if not 0.0 <= drop < 1.0:
            raise ValueError(
                f"self_cond_dropout must be in [0, 1), got {self_cond_dropout}"
            )
        if not 0.0 <= ratio < 1.0:
            raise ValueError(
                f"self_cond_mask_top_ratio must be in [0, 1), got {self_cond_mask_top_ratio}"
            )
        self.self_cond_prob = prob
        self.self_cond_dropout = drop
        self.self_cond_mask_top_ratio = ratio
        if prob > 0.0:
            # 48 slot probs + [sum(p_draft), max(p_draft)] beat summary = 50 dims.
            self.draft_proj = nn.Linear(constants.N_SLOTS + 2, beat_width, bias=False)
            nn.init.zeros_(self.draft_proj.weight)
        else:
            self.draft_proj = None

    def _apply_draft_conditioning(
        self,
        global_h: torch.Tensor,
        draft_probs: torch.Tensor | None,
        beat_mask: torch.Tensor,
        audio: torch.Tensor,
    ) -> torch.Tensor:
        """Add audio-gated projected draft slot probabilities + beat summary.

        Args:
            global_h: Beat hidden states ``(B, T, beat_width)``.
            draft_probs: Optional Pass-1 slot probabilities ``(B, T, 48)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            audio: Input audio tensor ``(B, T, ...)`` used to zero-gate
                ``draft_probs`` on exact-zero beats so post-training ``zeros``
                grounding remains exact.

        Returns:
            Conditioned hidden states masked on padded beats.
        """
        if self.draft_proj is None or draft_probs is None:
            return global_h
        audio_nonzero = audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        active_mask = (
            (beat_mask.to(dtype=torch.bool) & audio_nonzero)
            .to(dtype=global_h.dtype)
            .unsqueeze(-1)
        )
        p_masked = draft_probs.to(dtype=global_h.dtype) * active_mask
        p_sum = p_masked.sum(dim=-1, keepdim=True)
        p_max = p_masked.amax(dim=-1, keepdim=True)
        draft_feat = torch.cat([p_masked, p_sum, p_max], dim=-1)
        return (global_h + self.draft_proj(draft_feat)) * m_beat

    def _run_with_self_conditioning(
        self,
        inputs: dict[str, torch.Tensor],
        forward_once: Callable[
            [torch.Tensor | None], tuple[torch.Tensor, dict[str, torch.Tensor] | None]
        ],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run 1-pass or deterministic eval 2-pass self-conditioned forward.

        During training, callers (such as ``trainers.train_placement``) pass
        ``draft_probs`` explicitly on Pass 2 outside ``torch.compile`` so
        Dynamo compiles single static graphs with zero RNG graph breaks. During
        eval (``not self.training``), ``draft_probs=None`` automatically executes
        deterministic Pass 1 -> Pass 2.

        Args:
            inputs: Model input dictionary containing ``audio`` and optional mask.
            forward_once: Single-pass callable taking optional ``draft_probs``.
            draft_probs: Optional explicit Pass-1 probability tensor ``(B, T, 48)``.

        Returns:
            Final ``(logits, aux)`` tuple from Pass 1 or Pass 2.
        """
        if self.self_cond_prob <= 0.0 or self.draft_proj is None:
            return forward_once(None)
        if draft_probs is not None:
            return forward_once(draft_probs)
        if self.training:
            return forward_once(None)
        with torch.no_grad():
            logits_1, _ = forward_once(None)
        p_draft, _ = self.build_self_cond_draft_probs(
            logits_1,
            inputs,
            dropout_p=0.0,
            mask_top_ratio=self.self_cond_mask_top_ratio,
        )
        return forward_once(p_draft)

    def _validate_and_init_common(
        self,
        *,
        sub_width: int,
        beat_width: int,
        cnn_hidden: int,
        dropout_rate: float,
        audio_feature_type: str,
        n_frames_per_beat: int,
        feature_dim: int,
        n_mert_layers: int,
        mert_time_mask_max_frames: int,
        mert_channel_dropout: float,
        mert_time_mask_preserve_downbeat: bool,
        beat_aux_head: bool,
        difficulty_source: str,
        use_song_progress: bool,
        use_beat_this_activations: bool,
        beat_this_channels: str,
        hold_event_head: bool,
        hold_event_temporal_conv: bool,
        use_audio_context: bool,
        cond_dim: int,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
    ) -> None:
        """Validate common placement arguments and build shared submodules.

        Raises:
            ValueError: If any audio, conditioning, or dropout parameter is invalid.
        """
        if audio_feature_type not in ddcl_constants.AUDIO_FEATURE_TYPES:
            raise ValueError(
                "audio_feature_type must be one of "
                f"{ddcl_constants.AUDIO_FEATURE_TYPES}, got {audio_feature_type!r}"
            )
        if (
            audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT
            and n_frames_per_beat != constants.CNN_FRAMES_OUT
        ):
            raise ValueError(
                "MERT placement requires n_frames_per_beat == "
                f"{constants.CNN_FRAMES_OUT}, got {n_frames_per_beat}"
            )
        if feature_dim < 1:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")
        if n_mert_layers < 1:
            raise ValueError(f"n_mert_layers must be positive, got {n_mert_layers}")
        if mert_time_mask_max_frames < 0:
            raise ValueError(
                "mert_time_mask_max_frames must be >= 0, "
                f"got {mert_time_mask_max_frames}"
            )
        if not 0.0 <= mert_channel_dropout < 1.0:
            raise ValueError(
                f"mert_channel_dropout must be in [0, 1), got {mert_channel_dropout}"
            )
        if difficulty_source not in constants.DIFFICULTY_SOURCES:
            raise ValueError(
                "difficulty_source must be one of "
                f"{constants.DIFFICULTY_SOURCES}, got {difficulty_source!r}"
            )
        if beat_this_channels not in constants.BEAT_THIS_CHANNEL_MODES:
            raise ValueError(
                "beat_this_channels must be one of "
                f"{constants.BEAT_THIS_CHANNEL_MODES}, got {beat_this_channels!r}"
            )
        if cond_dim < 4:
            raise ValueError(f"cond_dim must be >= 4, got {cond_dim}")

        self.cnn_hidden = int(cnn_hidden)
        self.dropout_rate = float(dropout_rate)
        self.audio_feature_type = str(audio_feature_type)
        self.n_frames_per_beat = int(n_frames_per_beat)
        self.feature_dim = int(feature_dim)
        self.n_mert_layers = int(n_mert_layers)
        self.mert_time_mask_max_frames = int(mert_time_mask_max_frames)
        self.mert_channel_dropout = float(mert_channel_dropout)
        self.mert_time_mask_preserve_downbeat = bool(mert_time_mask_preserve_downbeat)
        self.beat_aux_head = bool(beat_aux_head)
        self.difficulty_source = str(difficulty_source)
        self.use_song_progress = bool(use_song_progress)
        self.use_beat_this_activations = bool(use_beat_this_activations)
        self.beat_this_channels = str(beat_this_channels)
        self.hold_event_head = bool(hold_event_head)
        self.hold_event_temporal_conv = bool(hold_event_temporal_conv)
        self.use_audio_context = bool(use_audio_context)
        self.use_transient_stream = bool(use_transient_stream)
        self.use_acoustic_novelty = bool(use_acoustic_novelty)
        self.cond_dim = int(cond_dim)

        self.beat_cnn = None
        self.beat_mert = None
        if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            self.beat_mert = encoders.ItgptBeatMertEncoder(
                self.feature_dim,
                sub_width,
                dropout_rate=self.dropout_rate,
                n_mert_layers=self.n_mert_layers,
                mert_time_mask_max_frames=self.mert_time_mask_max_frames,
                mert_channel_dropout=self.mert_channel_dropout,
                mert_time_mask_preserve_downbeat=self.mert_time_mask_preserve_downbeat,
            )
        else:
            self.beat_cnn = encoders.ItgptBeatCNNEncoder(sub_width, self.cnn_hidden)

        self.beat_act_proj = None
        if self.use_beat_this_activations:
            act_in_dim = (
                ddcl_constants.BEAT_THIS_ACT_DIM
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BOTH
                else 1
            )
            self.beat_act_proj = nn.Linear(act_in_dim, sub_width)
            nn.init.zeros_(self.beat_act_proj.weight)
            nn.init.zeros_(self.beat_act_proj.bias)

        self.sub_ctx_proj = None
        self.beat_ctx_proj = None
        if self.use_audio_context:
            self.sub_ctx_proj = nn.Linear(audio_context.SUBBEAT_CONTEXT_DIM, sub_width)
            nn.init.zeros_(self.sub_ctx_proj.weight)
            nn.init.zeros_(self.sub_ctx_proj.bias)
            self.beat_ctx_proj = nn.Linear(audio_context.BEAT_CONTEXT_DIM, beat_width)
            nn.init.zeros_(self.beat_ctx_proj.weight)
            nn.init.zeros_(self.beat_ctx_proj.bias)

        self.transient_stem: _TransientSubBeatEncoder | None = (
            _TransientSubBeatEncoder(sub_width) if self.use_transient_stream else None
        )
        self.novelty_proj: nn.Linear | None = None
        if self.use_acoustic_novelty:
            self.novelty_proj = nn.Linear(
                audio_context.NOVELTY_CONTEXT_DIM, beat_width, bias=False
            )
            nn.init.zeros_(self.novelty_proj.weight)

        self.song_progress_proj = None
        if self.use_song_progress:
            self.song_progress_proj = nn.Linear(2, beat_width)
            nn.init.zeros_(self.song_progress_proj.weight)
            nn.init.zeros_(self.song_progress_proj.bias)

        diff_min, diff_max = (
            (constants.MIN_DENSITY, constants.MAX_DENSITY)
            if self.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
            else (constants.MIN_DIFFICULTY, constants.MAX_DIFFICULTY)
        )
        self.cond_encoder = _ScalarCondEncoder(
            self.cond_dim,
            diff_min=diff_min,
            diff_max=diff_max,
        )
        self.beat_aux = (
            encoders.ItgptBeatAuxHead(beat_width, constants.N_SLOTS)
            if self.beat_aux_head
            else None
        )
        self.hold_event = (
            encoders.ItgptHoldEventHead(
                beat_width,
                constants.N_SLOTS,
                temporal_conv=self.hold_event_temporal_conv,
            )
            if self.hold_event_head
            else None
        )
        vocab_k = int(beat_vocab_size)
        if vocab_k < 0:
            raise ValueError(f"beat_vocab_size must be >= 0, got {beat_vocab_size}")
        self.beat_vocab_size = vocab_k
        self.beat_cardinality_head = bool(beat_cardinality_head or vocab_k > 0)
        self.vocab_head = None
        self.card_head = None
        if self.beat_vocab_size > 0:
            self.vocab_head = nn.Linear(
                beat_width, self.beat_vocab_size + 2, bias=False
            )
            _init_linear_or_conv(self.vocab_head)
            self.register_buffer(
                "beat_vocab_patterns",
                torch.zeros(
                    self.beat_vocab_size + 1, constants.N_SLOTS, dtype=torch.float32
                ),
            )
        else:
            self.beat_vocab_patterns = None
        if self.beat_cardinality_head:
            self.card_head = nn.Linear(beat_width, 6, bias=False)
            _init_linear_or_conv(self.card_head)
        self.beat_transition_head = bool(beat_transition_head)
        self.trans_head = None
        if self.beat_transition_head:
            self.trans_head = nn.Linear(3 * beat_width, 1, bias=False)
            _init_linear_or_conv(self.trans_head)
        self.draft_proj = None
        self.self_cond_prob = 0.0
        self.self_cond_dropout = 0.40
        self.self_cond_mask_top_ratio = 0.0
        self.use_global_song_style = False
        self.global_style_refiner = None

    def _init_global_song_style(
        self,
        *,
        beat_width: int,
        use_global_song_style: bool = False,
    ) -> None:
        """Initialize optional Moonshot #14C whole-song style refiner.

        Args:
            beat_width: Beat-resolution hidden width ``d_model`` or ``d_beat``.
            use_global_song_style: Enable :class:`GlobalSongStyleRefiner` when
                True (``False`` registers zero extra parameters).
        """
        self.use_global_song_style = bool(use_global_song_style)
        if self.use_global_song_style:
            self.global_style_refiner = global_style.GlobalSongStyleRefiner(
                beat_width,
                n_slots=constants.N_SLOTS,
            )
        else:
            self.global_style_refiner = None

    def set_beat_vocab_patterns(self, patterns: torch.Tensor) -> None:
        """Populate the registered ``beat_vocab_patterns`` buffer in place.

        Args:
            patterns: Binary tensor of shape ``(beat_vocab_size + 1, 48)``.

        Raises:
            RuntimeError: If ``beat_vocab_size == 0`` (buffer not registered).
            ValueError: If ``patterns`` shape does not match ``(K + 1, 48)``.
        """
        if self.beat_vocab_patterns is None:
            raise RuntimeError(
                "Cannot set beat_vocab_patterns when beat_vocab_size == 0"
            )
        expected = tuple(self.beat_vocab_patterns.shape)
        if tuple(patterns.shape) != expected:
            raise ValueError(
                f"Expected beat_vocab_patterns shape {expected}, "
                f"got {tuple(patterns.shape)}"
            )
        self.beat_vocab_patterns.copy_(
            patterns.to(
                device=self.beat_vocab_patterns.device,
                dtype=self.beat_vocab_patterns.dtype,
            )
        )

    def _encode_subbeat_inputs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Encode sub-beat audio frames, optional audio context, and transient stream.

        Args:
            inputs: Model input dictionary containing ``audio``, ``bpm``,
                and ``difficulty`` (and optional ``transient``).

        Returns:
            Tuple ``(h_sub, beat_ctx, beat_mask, all_valid_hint, transient_feat,
            transient_feat48)`` where ``h_sub`` has shape ``(B * T, 24, sub_width)``
            (masked to 0 on padded beats), ``beat_ctx`` is ``(B, T, 16)`` or
            ``None``, ``beat_mask`` is boolean ``(B, T)``, ``all_valid_hint``
            indicates whether all beats are guaranteed valid without syncing,
            ``transient_feat`` is ``(B, T, 24, sub_width)`` or ``None``, and
            ``transient_feat48`` is ``(B, T, 48, sub_width)`` or ``None``.

        Raises:
            RuntimeError: If the configured audio encoder is missing.
        """
        audio = inputs["audio"]
        batch_size = int(audio.shape[0])
        n_beats = int(audio.shape[1])
        n_beat_rows = batch_size * n_beats
        beat_mask, all_valid_hint = audio_context.resolve_beat_mask_with_hint(
            inputs, audio
        )
        m_sub = beat_mask.to(dtype=torch.bool).view(n_beat_rows, 1, 1)

        if self.audio_feature_type == ddcl_constants.AUDIO_FEATURE_MERT:
            if self.beat_mert is None:
                raise RuntimeError("beat_mert encoder is not initialized")
            tail = (
                (self.n_mert_layers, self.feature_dim)
                if self.n_mert_layers > 1
                else (self.feature_dim,)
            )
            mert_in = audio.reshape(n_beat_rows, self.n_frames_per_beat, *tail)
            hidden = self.beat_mert(mert_in)
        else:
            if self.beat_cnn is None:
                raise RuntimeError("beat_cnn encoder is not initialized")
            conv_in = audio.reshape(
                n_beat_rows,
                constants.N_FRAMES_PER_BEAT,
                constants.N_MELS,
                constants.N_CHANNELS,
            )
            hidden = self.beat_cnn(conv_in)

        if self.beat_act_proj is not None and "beat_act" in inputs:
            raw_act = inputs["beat_act"]
            if raw_act.shape[-1] == ddcl_constants.BEAT_THIS_ACT_DIM:
                if self.beat_this_channels == constants.BEAT_THIS_CHANNELS_BEAT:
                    raw_act = raw_act[..., 0:1]
                elif self.beat_this_channels == constants.BEAT_THIS_CHANNELS_DOWNBEAT:
                    raw_act = raw_act[..., 1:2]
            beat_act = raw_act.reshape(
                n_beat_rows,
                constants.CNN_FRAMES_OUT,
                self.beat_act_proj.in_features,
            )
            hidden = hidden + self.beat_act_proj(beat_act.to(hidden.dtype))

        beat_ctx: torch.Tensor | None = None
        if self.use_audio_context and self.sub_ctx_proj is not None:
            beat_ctx, subbeat_ctx = audio_context.extract_audio_context(
                audio, beat_mask
            )
            sub_flat = subbeat_ctx.reshape(
                n_beat_rows,
                constants.CNN_FRAMES_OUT,
                audio_context.SUBBEAT_CONTEXT_DIM,
            )
            hidden = hidden + self.sub_ctx_proj(sub_flat.to(hidden.dtype))

        transient_feat: torch.Tensor | None = None
        transient_feat48: torch.Tensor | None = None
        if self.transient_stem is not None and "transient" in inputs:
            hidden, transient_feat, transient_feat48 = (
                self.transient_stem.encode_with_slot48(
                    hidden, inputs["transient"], beat_mask
                )
            )

        hidden = hidden * m_sub.to(hidden.dtype)
        return (
            hidden,
            beat_ctx,
            beat_mask,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        )

    def _add_slot48_transient_logits(
        self,
        logits: torch.Tensor,
        h_sub24: torch.Tensor,
        transient_feat48: torch.Tensor | None,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Inject native 48-slot transient FiLM/residual delta into final slot logits."""
        if self.transient_stem is not None:
            if transient_feat48 is not None:
                logits = logits + self.transient_stem.slot48_logit_delta(
                    h_sub24, transient_feat48, beat_mask
                )
            else:
                logits = logits + self.transient_stem.slot48_zero_grad_tie()
        return logits

    def _add_beat_audio_context(
        self,
        global_h: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        beat_ctx: torch.Tensor | None,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse beat-level audio context and optional multi-lag novelty."""
        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        if self.beat_ctx_proj is not None and beat_ctx is not None:
            global_h = (
                global_h + self.beat_ctx_proj(beat_ctx.to(global_h.dtype))
            ) * m_beat
        if self.use_acoustic_novelty and self.novelty_proj is not None:
            novelty = audio_context.extract_acoustic_novelty(inputs["audio"], beat_mask)
            global_h = (
                global_h + self.novelty_proj(novelty.to(global_h.dtype))
            ) * m_beat
        return global_h

    def _common_model_config(self) -> dict[str, object]:
        """Return common placement constructor kwargs shared by all families."""
        cfg: dict[str, object] = {
            "cnn_hidden": self.cnn_hidden,
            "dropout_rate": self.dropout_rate,
            "cond_dim": self.cond_dim,
            "audio_feature_type": self.audio_feature_type,
            "n_frames_per_beat": self.n_frames_per_beat,
            "feature_dim": self.feature_dim,
            "n_mert_layers": self.n_mert_layers,
            "mert_time_mask_max_frames": self.mert_time_mask_max_frames,
            "mert_channel_dropout": self.mert_channel_dropout,
            "mert_time_mask_preserve_downbeat": self.mert_time_mask_preserve_downbeat,
            "beat_aux_head": self.beat_aux_head,
            "difficulty_source": self.difficulty_source,
            "use_song_progress": self.use_song_progress,
            "use_beat_this_activations": self.use_beat_this_activations,
            "beat_this_channels": self.beat_this_channels,
            "hold_event_head": self.hold_event_head,
            "hold_event_temporal_conv": self.hold_event_temporal_conv,
            "use_audio_context": self.use_audio_context,
        }
        if self.use_transient_stream:
            cfg["use_transient_stream"] = self.use_transient_stream
        if self.use_acoustic_novelty:
            cfg["use_acoustic_novelty"] = self.use_acoustic_novelty
        if self.beat_vocab_size > 0:
            cfg["beat_vocab_size"] = self.beat_vocab_size
        if self.beat_cardinality_head:
            cfg["beat_cardinality_head"] = self.beat_cardinality_head
        if self.beat_transition_head:
            cfg["beat_transition_head"] = self.beat_transition_head
        if self.use_global_song_style:
            cfg["use_global_song_style"] = self.use_global_song_style
        return cfg

    def _add_song_progress(
        self,
        global_h: torch.Tensor,
        inputs: dict[str, torch.Tensor],
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Add mask-safe song progress projection when enabled."""
        if self.song_progress_proj is None:
            return global_h
        del inputs
        # Always compute mask-safe progress from beat_mask so padded beats never shift real progress.
        progress = audio_context.masked_song_progress(beat_mask)
        m = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        return (global_h + self.song_progress_proj(progress.to(global_h.dtype))) * m

    def _apply_aux_heads(
        self,
        logits: torch.Tensor,
        global_h: torch.Tensor,
        *,
        audio: torch.Tensor | None = None,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Apply optional aux heads and whole-song style refinement."""
        aux: dict[str, torch.Tensor] | None = None
        dev_type = (
            global_h.device.type
            if global_h.device.type in ("cuda", "cpu", "tpu", "xla")
            else "cpu"
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            logits_fp32 = logits.float()
            h_fp32 = global_h.float()
            if self.beat_aux is not None:
                beat_active_logit, beat_count_pred, slot_delta = self.beat_aux(h_fp32)
                logits_fp32 = logits_fp32 + slot_delta
                aux = {
                    "beat_active_logit": beat_active_logit,
                    "beat_count_pred": beat_count_pred,
                }
            if self.hold_event is not None:
                hs_logits, he_logits, hold_slot_delta = self.hold_event(h_fp32)
                logits_fp32 = logits_fp32 + hold_slot_delta
                if aux is None:
                    aux = {}
                aux["hold_start_logits"] = hs_logits
                aux["hold_end_logits"] = he_logits
            if self.vocab_head is not None:
                if aux is None:
                    aux = {}
                aux["beat_vocab_logits"] = self.vocab_head(h_fp32)
            if self.card_head is not None:
                if aux is None:
                    aux = {}
                aux["beat_card_logits"] = self.card_head(h_fp32)
            if self.trans_head is not None:
                if aux is None:
                    aux = {}
                batch_size = int(h_fp32.shape[0])
                n_beats = int(h_fp32.shape[1])
                if n_beats <= 1:
                    trans_logits = torch.zeros(
                        (batch_size, n_beats),
                        dtype=torch.float32,
                        device=h_fp32.device,
                    )
                else:
                    h_curr = h_fp32[:, 1:, :]
                    h_prev = h_fp32[:, :-1, :]
                    pair_feat = torch.cat([h_curr, h_prev, h_curr * h_prev], dim=-1)
                    pair_logits = self.trans_head(pair_feat).squeeze(-1)
                    zero_t0 = torch.zeros(
                        (batch_size, 1), dtype=torch.float32, device=h_fp32.device
                    )
                    trans_logits = torch.cat([zero_t0, pair_logits], dim=1)
                if audio is not None:
                    audio_nz = (
                        audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
                    ).to(dtype=torch.float32)
                    trans_logits = trans_logits * audio_nz
                aux["beat_transition_logits"] = trans_logits
            if self.global_style_refiner is not None:
                beat_mask_eff = (
                    beat_mask.to(dtype=torch.bool)
                    if beat_mask is not None
                    else torch.ones(
                        logits_fp32.shape[:2],
                        dtype=torch.bool,
                        device=logits_fp32.device,
                    )
                )
                audio_nz = (
                    audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0
                    if audio is not None
                    else beat_mask_eff
                )
                logits_fp32, draft_slot_logits = self.global_style_refiner(
                    h_fp32,
                    logits_fp32,
                    beat_mask_eff,
                    audio_nz,
                )
                if aux is None:
                    aux = {}
                aux["draft_slot_logits"] = draft_slot_logits
        return logits_fp32, aux

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        raise NotImplementedError

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run model and return float32 logits plus optional aux dictionary."""
        raise NotImplementedError

    def forward_with_hold_probs(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Run encoder and return ``(any_probs, hold_start_probs, hold_end_probs)``.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Tuple ``(probs, hold_start_probs, hold_end_probs)`` in float32,
            where hold probability tensors are ``None`` when
            ``hold_event_head=False``.
        """
        logits, aux = self.forward_with_aux(inputs)
        probs = torch.sigmoid(logits)
        if aux is None or "hold_start_logits" not in aux:
            return probs, None, None
        return (
            probs,
            torch.sigmoid(aux["hold_start_logits"]),
            torch.sigmoid(aux["hold_end_logits"]),
        )

    def forward_logits(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run encoder and return float32 48-slot logits.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Float32 logits tensor of shape ``(batch, beats, 48)``.
        """
        logits, _ = (
            self.forward_with_aux(inputs, draft_probs=draft_probs)
            if draft_probs is not None
            else self.forward_with_aux(inputs)
        )
        return logits

    def forward(self, inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run encoder and return float32 48-slot probabilities.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.

        Returns:
            Float32 probabilities tensor of shape ``(batch, beats, 48)``.
        """
        return torch.sigmoid(self.forward_logits(inputs))


class ItgptPlacementV2(_BaseStage1PlacementModel):
    """Enhanced ITGPT-v2 hierarchical transformer placement network.

    Improvements over :class:`stepcovnet.itgpt.models.ItgptPlacementModel`:
    - On-the-fly mask-safe :mod:`stepcovnet.itgpt.audio_context` features
      (sub-beat cosine/L2 flux + beat-level song-centered SSM/motif/Foote).
    - BPM-only zero-init early FiLM before ``level1`` (keeping ``difficulty``
      out of ``level1-4``, honoring ``EXP-20261125-01``).
    - Bottlenecked ``[diff, bpm]`` AdaLN-Zero conditioning in ``level5`` and
      ``level6`` plus linearly increasing stochastic depth (``drop_path_rate``).
    - Mask-safe chunked attention across ``level2-5`` and ``level6`` (zero
      padding leakage).
    - Cross-conditioned ``24 -> 48`` sub-beat residual skip head.

    Attributes:
        d_model: Transformer width.
        n_heads: Attention head count.
        n_enc_layers: Global ``level6`` encoder depth.
        drop_path_rate: Maximum stochastic depth rate at final ``level6`` block.
        cond_dim: Bottleneck conditioning dimension.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_enc_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        max_beats: int = constants.MAX_BEATS,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        chunk_phase_aug_max_shift: int = 0,
        use_rope: bool = True,
        use_abs_pos: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if use_rope and (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {d_model // n_heads}"
            )
        if n_enc_layers < 1:
            raise ValueError(f"n_enc_layers must be at least 1, got {n_enc_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if int(chunk_phase_aug_max_shift) < 0:
            raise ValueError(
                "chunk_phase_aug_max_shift must be >= 0, "
                f"got {chunk_phase_aug_max_shift}"
            )

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_enc_layers = int(n_enc_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.max_beats = int(max_beats)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)
        self.chunk_phase_aug_max_shift = int(chunk_phase_aug_max_shift)
        self.use_rope = bool(use_rope)
        self.use_abs_pos = bool(use_abs_pos)

        self._validate_and_init_common(
            sub_width=self.d_model,
            beat_width=self.d_model,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        self.early_bpm_film = _ZeroInitFiLM(self.cond_dim, self.d_model)
        diff_min, diff_max = (
            (constants.MIN_DENSITY, constants.MAX_DENSITY)
            if self.difficulty_source == constants.DIFFICULTY_SOURCE_DENSITY
            else (constants.MIN_DIFFICULTY, constants.MAX_DIFFICULTY)
        )
        self.diff_proj = encoders.ItgptConditionProj(self.d_model, diff_min, diff_max)
        self.bpm_proj = encoders.ItgptConditionProj(
            self.d_model, constants.MIN_BPM, constants.MAX_BPM
        )

        self.level1 = _MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=1,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level2 = _MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=4,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level3 = _MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=16,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.level4 = _MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=constants.CNN_FRAMES_OUT,
            beats_per_chunk=32,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.frame_compress = transformer.ItgptGatedCompression(
            4 * self.d_model, self.d_model
        )
        self.level5 = _MaskedHierarchicalAttnBlock(
            self.d_model,
            self.n_heads,
            self.dropout_rate,
            frames_per_beat=6,
            beats_per_chunk=64,
            cond_dim=self.cond_dim,
            use_chunk_pos_emb=self.use_abs_pos,
        )
        self.beat_compress = transformer.ItgptGatedCompression(
            6 * self.d_model, self.d_model
        )
        self.level6_pos: nn.Embedding | None = None
        if self.use_abs_pos:
            self.level6_pos = nn.Embedding(self.max_beats + 200, self.d_model)
            nn.init.normal_(self.level6_pos.weight, mean=0.0, std=0.02)

        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_enc_layers - 1))
            if self.n_enc_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_enc_layers)
        ]
        self.level6 = nn.ModuleList(
            [
                _AdaLNZeroTransformerBlock(
                    self.d_model,
                    self.n_heads,
                    self.cond_dim,
                    self.dropout_rate,
                    drop_path=dp_rates[idx],
                    use_rope=self.use_rope,
                )
                for idx in range(self.n_enc_layers)
            ]
        )
        self.conv_head = _MaskedConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        _init_linear_or_conv(self.onset_head)
        self.subbeat_skip: _SubBeatSkipHead | None = (
            _SubBeatSkipHead(
                self.d_model,
                self.d_model,
                d_skip=self.d_skip,
                n_frames=constants.CNN_FRAMES_OUT,
                multiscale=self.subbeat_skip_multiscale,
                use_film=self.subbeat_skip_film,
                cond_dim=self.cond_dim,
                transient_dim=(self.d_model if self.use_transient_stream else 0),
            )
            if self.use_subbeat_skip
            else None
        )
        self._init_self_conditioning(
            beat_width=self.d_model,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one ITGPT-v2 pass conditioned on optional Pass-1 draft probs."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        bpm_cond, joint_cond = self.cond_encoder(inputs["bpm"], inputs["difficulty"])

        # BPM-only early FiLM before hierarchical frame processing.
        hidden_bt = hidden.reshape(
            batch_size, n_beats * constants.CNN_FRAMES_OUT, self.d_model
        )
        valid_sub = _expand_beat_mask(beat_mask, constants.CNN_FRAMES_OUT)
        hidden_bt = self.early_bpm_film(hidden_bt, bpm_cond, mask=valid_sub)
        hidden = hidden_bt.reshape(
            batch_size * n_beats, constants.CNN_FRAMES_OUT, self.d_model
        )

        # Optional train-time chunk-phase randomization + internal 64-beat alignment.
        # Guard against TPU compilation where torch.randint(...).item() forces a
        # CPU scalar graph break.
        left_shift = (
            int(torch.randint(0, self.chunk_phase_aug_max_shift + 1, ()).item())
            if (
                self.training
                and self.chunk_phase_aug_max_shift > 0
                and not runtime.is_tpu_device(hidden.device)
            )
            else 0
        )
        total_len = left_shift + n_beats
        rem = total_len % constants.CHUNK_ALIGN
        right_pad = (constants.CHUNK_ALIGN - rem) if rem != 0 else 0
        if left_shift > 0 or right_pad > 0:
            hidden_4d = hidden.reshape(
                batch_size, n_beats, constants.CNN_FRAMES_OUT, self.d_model
            )
            hidden_4d = nn_func.pad(hidden_4d, (0, 0, 0, 0, left_shift, right_pad))
            hidden = hidden_4d.reshape(
                batch_size * (total_len + right_pad),
                constants.CNN_FRAMES_OUT,
                self.d_model,
            )
            hier_mask = nn_func.pad(beat_mask, (left_shift, right_pad), value=False)
            n_hier = total_len + right_pad
        else:
            hier_mask = beat_mask
            n_hier = n_beats

        hidden = self.level1(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level2(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level3(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        hidden = self.level4(
            hidden, batch_size=batch_size, n_beats=n_hier, beat_mask=hier_mask
        )
        h_sub24 = hidden.reshape(
            batch_size, n_hier, constants.CNN_FRAMES_OUT, self.d_model
        )[:, left_shift : left_shift + n_beats]

        hidden = hidden.reshape(batch_size * n_hier, 6, 4 * self.d_model)
        hidden = self.frame_compress(hidden)
        hidden = self.level5(
            hidden,
            batch_size=batch_size,
            n_beats=n_hier,
            beat_mask=hier_mask,
            cond=joint_cond,
        )
        global_h = self.beat_compress(
            hidden.reshape(batch_size * n_hier, 6 * self.d_model)
        ).reshape(batch_size, n_hier, self.d_model)[
            :, left_shift : left_shift + n_beats
        ]

        m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
        global_h = global_h * m_beat
        global_h = self._add_beat_audio_context(global_h, inputs, beat_ctx, beat_mask)

        if self.level6_pos is not None:
            beat_idx = torch.arange(n_beats, dtype=torch.long, device=global_h.device)
            global_h = (
                global_h + self.level6_pos(beat_idx).to(global_h.dtype).unsqueeze(0)
            ) * m_beat
        global_h = self._add_song_progress(global_h, inputs, beat_mask)
        global_h = self._apply_draft_conditioning(
            global_h, draft_probs, beat_mask, inputs["audio"]
        )

        diff_tok = self.diff_proj(inputs["difficulty"]).to(global_h.dtype)
        bpm_tok = self.bpm_proj(inputs["bpm"]).to(global_h.dtype)
        seq_h = torch.cat([diff_tok, bpm_tok, global_h], dim=1)
        cond_valid = torch.ones(
            (batch_size, 2), dtype=torch.bool, device=global_h.device
        )
        seq_mask = torch.cat([cond_valid, beat_mask], dim=1)
        seq_attn_mask = _build_sdpa_mask(seq_mask)
        for block in self.level6:
            seq_h = block(
                seq_h,
                joint_cond,
                valid_mask=seq_mask,
                attn_mask=seq_attn_mask,
            )
        global_h = seq_h[:, 2:, :] * m_beat
        global_h = self.conv_head(global_h, beat_mask)

        logits = _fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            logits = logits + self.subbeat_skip(
                h_sub24,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_sub24, transient_feat48, beat_mask
        )
        return self._apply_aux_heads(
            logits, global_h, audio=inputs["audio"], beat_mask=beat_mask
        )

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run forward pass (with optional draft probabilities) and return logits + aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": ARCH_ITGPT_V2,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_enc_layers": self.n_enc_layers,
            "d_skip": self.d_skip,
            "drop_path_rate": self.drop_path_rate,
            "max_beats": self.max_beats,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            "chunk_phase_aug_max_shift": self.chunk_phase_aug_max_shift,
            "use_rope": self.use_rope,
            "use_abs_pos": self.use_abs_pos,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class _BaseSubBeatUNetFamily(_BaseStage1PlacementModel):
    """Shared continuous ``T*24 -> T*6 -> T -> T*6 -> T*24`` Sub-Beat U-Net base."""

    d_sub24: int
    d_sub6: int
    d_beat: int

    def _init_subbeat_unet(
        self,
        *,
        d_sub24: int,
        d_sub6: int,
        d_beat: int,
        cnn_hidden: int,
        dropout_rate: float,
        cond_dim: int,
        audio_feature_type: str,
        n_frames_per_beat: int,
        feature_dim: int,
        n_mert_layers: int,
        mert_time_mask_max_frames: int,
        mert_channel_dropout: float,
        mert_time_mask_preserve_downbeat: bool,
        beat_aux_head: bool,
        difficulty_source: str,
        use_song_progress: bool,
        use_beat_this_activations: bool,
        beat_this_channels: str,
        hold_event_head: bool,
        hold_event_temporal_conv: bool,
        use_audio_context: bool,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_global_song_style: bool = False,
    ) -> None:
        """Validate U-Net dimensions and construct encoder/decoder layers."""
        if d_sub24 < 4 or d_sub6 < 4 or d_beat < 4 or d_beat % 2 != 0:
            raise ValueError(
                f"d_sub24/d_sub6/d_beat must be >= 4 and d_beat even, got "
                f"{d_sub24}, {d_sub6}, {d_beat}"
            )
        self.d_sub24 = int(d_sub24)
        self.d_sub6 = int(d_sub6)
        self.d_beat = int(d_beat)

        self._validate_and_init_common(
            sub_width=self.d_sub24,
            beat_width=self.d_beat,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        # Encoder: T*24 -> T*6 -> T
        self.enc24_blocks = nn.ModuleList(
            [
                _MaskedDilatedConvBlock(
                    self.d_sub24, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                _MaskedDilatedConvBlock(
                    self.d_sub24, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.down24_to_6 = nn.Conv1d(
            self.d_sub24, self.d_sub6, kernel_size=4, stride=4, bias=False
        )
        self.enc6_blocks = nn.ModuleList(
            [
                _MaskedDilatedConvBlock(
                    self.d_sub6, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                _MaskedDilatedConvBlock(
                    self.d_sub6, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.down6_to_1 = nn.Conv1d(
            self.d_sub6, self.d_beat, kernel_size=6, stride=6, bias=False
        )
        self.bottleneck_film = _ZeroInitFiLM(self.cond_dim, self.d_beat)

        # Decoder: T -> T*6 -> T*24
        self.up1_to_6 = nn.ConvTranspose1d(
            self.d_beat, self.d_sub6, kernel_size=6, stride=6, bias=False
        )
        self.fuse6 = nn.Linear(2 * self.d_sub6, self.d_sub6)
        self.dec6_block = _MaskedDilatedConvBlock(
            self.d_sub6, kernel_size=5, dilation=1, dropout=self.dropout_rate
        )
        self.up6_to_24 = nn.ConvTranspose1d(
            self.d_sub6, self.d_sub24, kernel_size=4, stride=4, bias=False
        )
        self.fuse24 = nn.Linear(2 * self.d_sub24, self.d_sub24)
        self.transient_skip_proj: nn.Linear | None = None
        self.transient_skip_film: nn.Linear | None = None
        if self.use_transient_stream:
            self.transient_skip_proj = nn.Linear(self.d_sub24, self.d_sub24, bias=False)
            self.transient_skip_film = nn.Linear(self.d_sub24, self.d_sub24, bias=False)
            nn.init.zeros_(self.transient_skip_proj.weight)
            nn.init.zeros_(self.transient_skip_film.weight)
        self.dec24_film = _ZeroInitFiLM(self.cond_dim, self.d_sub24)
        self.dec24_block = _MaskedDilatedConvBlock(
            self.d_sub24, kernel_size=5, dilation=1, dropout=self.dropout_rate
        )
        self.dec24_norm = transformer.ItgptRmsNorm(self.d_sub24)
        self.subbeat_head = nn.Linear(self.d_sub24, 2)
        self.beat_resid_head = nn.Linear(self.d_beat, constants.N_SLOTS)
        for layer in (
            self.down24_to_6,
            self.down6_to_1,
            self.up1_to_6,
            self.fuse6,
            self.up6_to_24,
            self.fuse24,
            self.subbeat_head,
        ):
            _init_linear_or_conv(layer)
        nn.init.zeros_(self.beat_resid_head.weight)
        nn.init.zeros_(self.beat_resid_head.bias)

    def _encode_subbeat_unet(
        self, inputs: dict[str, torch.Tensor]
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Run U-Net encoder down to beat resolution and return skip tensors."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        _, joint_cond = self.cond_encoder(inputs["bpm"], inputs["difficulty"])

        m_24 = _expand_beat_mask(beat_mask, constants.CNN_FRAMES_OUT).to(hidden.dtype)
        m_6 = _expand_beat_mask(beat_mask, 6).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)

        h24 = hidden.reshape(
            batch_size, n_beats * constants.CNN_FRAMES_OUT, self.d_sub24
        )
        for blk in self.enc24_blocks:
            h24 = blk(h24, m_24)
        skip24 = h24

        h6 = self.down24_to_6((h24 * m_24).transpose(1, 2)).transpose(1, 2) * m_6
        for blk in self.enc6_blocks:
            h6 = blk(h6, m_6)
        skip6 = h6

        hb = self.down6_to_1((h6 * m_6).transpose(1, 2)).transpose(1, 2) * m_1
        hb = self._add_beat_audio_context(hb, inputs, beat_ctx, beat_mask)
        hb = self._add_song_progress(hb, inputs, beat_mask)
        hb = self.bottleneck_film(hb, joint_cond, mask=m_1)
        return (
            hb,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        )

    def _decode_subbeat_unet(
        self,
        global_h: torch.Tensor,
        skip24: torch.Tensor,
        skip6: torch.Tensor,
        beat_mask: torch.Tensor,
        m_1: torch.Tensor,
        m_6: torch.Tensor,
        m_24: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        audio: torch.Tensor | None = None,
        transient_feat: torch.Tensor | None = None,
        transient_feat48: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run U-Net decoder from beat bottleneck back to 48-slot logits + aux."""
        batch_size, n_beats = beat_mask.shape
        d6 = self.up1_to_6((global_h * m_1).transpose(1, 2)).transpose(1, 2) * m_6
        d6 = self.fuse6(torch.cat([d6, skip6], dim=-1)) * m_6
        d6 = self.dec6_block(d6, m_6)

        d24 = self.up6_to_24((d6 * m_6).transpose(1, 2)).transpose(1, 2) * m_24
        d24 = self.fuse24(torch.cat([d24, skip24], dim=-1)) * m_24
        if (
            self.transient_skip_proj is not None
            and self.transient_skip_film is not None
            and transient_feat is not None
        ):
            t_flat = (
                transient_feat.to(dtype=d24.dtype).reshape(
                    batch_size, n_beats * constants.CNN_FRAMES_OUT, self.d_sub24
                )
                * m_24
            )
            d24 = (
                d24 * (1.0 + torch.tanh(self.transient_skip_film(t_flat)))
                + self.transient_skip_proj(t_flat)
            ) * m_24
        d24 = self.dec24_film(d24, joint_cond, mask=m_24)
        d24 = self.dec24_block(d24, m_24)
        d24 = self.dec24_norm(d24) * m_24

        sub_logits = _fp32_linear(d24, self.subbeat_head).reshape(
            batch_size, n_beats, constants.N_SLOTS
        )
        beat_resid = _fp32_linear(global_h, self.beat_resid_head)
        logits = sub_logits + beat_resid
        logits = self._add_slot48_transient_logits(
            logits,
            d24.reshape(batch_size, n_beats, constants.CNN_FRAMES_OUT, self.d_sub24),
            transient_feat48,
            beat_mask,
        )
        return self._apply_aux_heads(logits, global_h, audio=audio, beat_mask=beat_mask)


class Stage1SubBeatUNetBiGRU(_BaseSubBeatUNetFamily):
    """Orthogonal Family B: Continuous sub-beat 1D U-Net + 3-layer BiGRU.

    Operates continuously across ``T * 24 -> T * 6 -> T -> T * 6 -> T * 24``
    without chunk boundaries, pairing dilated sub-beat convs with a packed
    3-layer bidirectional GRU bottleneck and ``[diff, bpm]`` FiLM conditioning.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Bottleneck beat width (``2 * gru_hidden``).
        gru_layers: Number of stacked bidirectional GRU layers.
        cond_dim: Conditioning bottleneck width.
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = 320,
        gru_layers: int = 3,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        cond_dim: int = 64,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        if gru_layers < 1:
            raise ValueError(f"gru_layers must be >= 1, got {gru_layers}")
        self.gru_layers = int(gru_layers)

        self._init_subbeat_unet(
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            cond_dim=cond_dim,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        # Bottleneck: 3-layer BiGRU
        self.gru = nn.GRU(
            self.d_beat,
            self.d_beat // 2,
            num_layers=self.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=self.dropout_rate if self.gru_layers > 1 else 0.0,
        )
        self.bottleneck_norm = transformer.ItgptRmsNorm(self.d_beat)
        self.bottleneck_proj = nn.Linear(self.d_beat, self.d_beat)
        _init_linear_or_conv(self.bottleneck_proj)

    def _run_masked_bigru(
        self,
        x: torch.Tensor,
        beat_mask: torch.Tensor,
        *,
        all_valid_hint: bool = False,
    ) -> torch.Tensor:
        """Run BiGRU cleanly without padded-beat backward leakage."""
        batch_size, n_beats, _ = x.shape
        m_beat = beat_mask.to(dtype=x.dtype).unsqueeze(-1)
        x_masked = x * m_beat
        if (
            all_valid_hint
            or n_beats == 0
            or x.device.type in ("xla", "tpu")
            or torch.compiler.is_compiling()
        ):
            out, _ = self.gru(x_masked)
            return out * m_beat

        if batch_size == 1:
            n_real = int(beat_mask[0].long().sum().item())
            if n_real == 0:
                return torch.zeros_like(x_masked)
            if n_real == n_beats:
                out, _ = self.gru(x_masked)
                return out * m_beat
            if bool(beat_mask[0, :n_real].all().item()):
                out_real, _ = self.gru(x_masked[:, :n_real, :])
                return nn_func.pad(out_real, (0, 0, 0, n_beats - n_real))

        lengths = beat_mask.long().sum(dim=1).clamp(min=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            x_masked, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=n_beats
        )
        return out * m_beat

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Sub-Beat U-Net + BiGRU and return float32 logits plus aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Unused optional draft probabilities (for API parity).

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        del draft_probs
        (
            hb,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            all_valid_hint,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_unet(inputs)

        gru_out = self._run_masked_bigru(hb, beat_mask, all_valid_hint=all_valid_hint)
        global_h = (
            hb + nn_func.gelu(self.bottleneck_proj(self.bottleneck_norm(gru_out)))
        ) * m_1

        return self._decode_subbeat_unet(
            global_h,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            audio=inputs["audio"],
            transient_feat=transient_feat,
            transient_feat48=transient_feat48,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        return {
            "arch": ARCH_SUBBEAT_UNET_BIGRU,
            "d_sub24": self.d_sub24,
            "d_sub6": self.d_sub6,
            "d_beat": self.d_beat,
            "gru_layers": self.gru_layers,
            **self._common_model_config(),
        }


class _BaseHybridUNetMixer(_BaseSubBeatUNetFamily):
    """Shared Sub-Beat 1D U-Net + BiGLA/BiDeltaNet-Conformer bottleneck base."""

    def _init_hybrid_unet_mixer(
        self,
        *,
        arch_name: str,
        use_deltanet: bool,
        d_sub24: int,
        d_sub6: int,
        d_beat: int,
        n_heads: int,
        n_layers: int,
        cnn_hidden: int,
        dropout_rate: float,
        drop_path_rate: float,
        cond_dim: int,
        conformer_interval: int,
        gla_chunk_size: int,
        audio_feature_type: str,
        n_frames_per_beat: int,
        feature_dim: int,
        n_mert_layers: int,
        mert_time_mask_max_frames: int,
        mert_channel_dropout: float,
        mert_time_mask_preserve_downbeat: bool,
        beat_aux_head: bool,
        difficulty_source: str,
        use_song_progress: bool,
        use_beat_this_activations: bool,
        beat_this_channels: str,
        hold_event_head: bool,
        hold_event_temporal_conv: bool,
        use_audio_context: bool,
        beat_vocab_size: int,
        beat_cardinality_head: bool,
        beat_transition_head: bool,
        self_cond_prob: float,
        self_cond_dropout: float,
        self_cond_mask_top_ratio: float,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        use_global_song_style: bool = False,
    ) -> None:
        if n_heads < 1 or d_beat % n_heads != 0:
            raise ValueError(f"n_heads must divide d_beat, got {n_heads}, {d_beat}")
        if (d_beat // n_heads) % 2 != 0:
            raise ValueError(f"head_dim must be even for RoPE, got {d_beat // n_heads}")
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if conformer_interval < 0:
            raise ValueError(
                f"conformer_interval must be >= 0, got {conformer_interval}"
            )
        if gla_chunk_size < 1:
            raise ValueError(f"gla_chunk_size must be >= 1, got {gla_chunk_size}")

        self._hybrid_arch_name = arch_name
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.conformer_interval = int(conformer_interval)
        self.gla_chunk_size = int(gla_chunk_size)

        self._init_subbeat_unet(
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            cond_dim=cond_dim,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )
        self._init_self_conditioning(
            beat_width=self.d_beat,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_beat,
            use_global_song_style=use_global_song_style,
        )
        self.blocks = _build_bigla_conformer_blocks(
            self.d_beat,
            self.n_heads,
            self.cond_dim,
            n_layers=self.n_layers,
            conformer_interval=self.conformer_interval,
            gla_chunk_size=self.gla_chunk_size,
            dropout_rate=self.dropout_rate,
            drop_path_rate=self.drop_path_rate,
            use_deltanet=use_deltanet,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Sub-Beat U-Net + BiGLA/BiDeltaNet pass with optional draft probs."""
        (
            hb,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_unet(inputs)
        global_h = self._apply_draft_conditioning(
            hb, draft_probs, beat_mask, inputs["audio"]
        )
        attn_mask = _build_sdpa_mask(beat_mask)
        for blk in self.blocks:
            global_h = blk(
                global_h,
                joint_cond,
                valid_mask=beat_mask,
                attn_mask=attn_mask,
            )
        return self._decode_subbeat_unet(
            global_h,
            skip24,
            skip6,
            beat_mask,
            m_1,
            m_6,
            m_24,
            joint_cond,
            audio=inputs["audio"],
            transient_feat=transient_feat,
            transient_feat48=transient_feat48,
        )

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Hybrid U-Net placement model and return float32 logits plus aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": self._hybrid_arch_name,
            "d_sub24": self.d_sub24,
            "d_sub6": self.d_sub6,
            "d_beat": self.d_beat,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "conformer_interval": self.conformer_interval,
            "gla_chunk_size": self.gla_chunk_size,
            "self_cond_prob": self.self_cond_prob,
            "self_cond_dropout": self.self_cond_dropout,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0 and self.self_cond_mask_top_ratio > 0.0:
            cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class Stage1HybridUNetBiGLA(_BaseHybridUNetMixer):
    """Hybrid Moonshot: Continuous Sub-Beat 1D U-Net + BiGLA-Conformer bottleneck.

    Fuses :class:`Stage1SubBeatUNetBiGRU`'s ``T * 24 -> T * 6 -> T -> T * 6 ->
    T * 24`` dilated depthwise-separable U-Net (exact translation equivariance
    and full 24-frame onset/hold decoder) with ``n_layers`` interleaved
    ``_AdaLNZeroBiGLABlock`` / ``_AdaLNZeroConformerBlock`` layers at beat
    resolution ``T``, plus optional 2-pass self-conditioned refinement.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Beat-level bottleneck width.
        n_heads: Attention/GLA head count dividing ``d_beat``.
        n_layers: Number of BiGLA/Conformer bottleneck blocks.
        drop_path_rate: Stochastic depth rate at final bottleneck block.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiGLA).
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 16,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
    ) -> None:
        super().__init__()
        self._init_hybrid_unet_mixer(
            arch_name=ARCH_UNET_BIGLA,
            use_deltanet=False,
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )


class Stage1HybridUNetDeltaNet(_BaseHybridUNetMixer):
    """Wave-6 Moonshot #6B: Sub-Beat 1D U-Net + WY Gated DeltaNet bottleneck.

    Combines :class:`Stage1SubBeatUNetBiGRU`'s continuous ``T*24 -> T*6 -> T``
    sub-beat U-Net with interleaved :class:`_AdaLNZeroBiDeltaBlock` (default
    ``gla_chunk_size=32``) and RoPE-Conformer (``conformer_interval=3``) layers.

    Attributes:
        d_sub24: Channel width at 24 frames/beat resolution.
        d_sub6: Channel width at 6 frames/beat resolution.
        d_beat: Beat-level bottleneck width.
        n_heads: Attention/DeltaNet head count dividing ``d_beat``.
        n_layers: Number of BiDeltaNet/Conformer bottleneck blocks.
        drop_path_rate: Stochastic depth rate at final bottleneck block.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiDeltaNet).
        gla_chunk_size: WY chunk size for :class:`ChunkedGatedDeltaNet` (default ``32``).
    """

    def __init__(
        self,
        *,
        d_sub24: int = 192,
        d_sub6: int = 256,
        d_beat: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 32,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        self._init_hybrid_unet_mixer(
            arch_name=ARCH_UNET_DELTANET,
            use_deltanet=True,
            d_sub24=d_sub24,
            d_sub6=d_sub6,
            d_beat=d_beat,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            use_global_song_style=use_global_song_style,
        )


class _BaseConformerFamily(_BaseStage1PlacementModel):
    """Shared frontend, block backbone, and ``24 -> 48`` skip for Family C."""

    def _init_conformer_family(
        self,
        *,
        arch_name: str,
        d_model: int,
        n_heads: int,
        n_layers: int,
        cnn_hidden: int,
        dropout_rate: float,
        drop_path_rate: float,
        cond_dim: int,
        d_skip: int,
        conformer_interval: int,
        gla_chunk_size: int,
        audio_feature_type: str,
        n_frames_per_beat: int,
        feature_dim: int,
        n_mert_layers: int,
        mert_time_mask_max_frames: int,
        mert_channel_dropout: float,
        mert_time_mask_preserve_downbeat: bool,
        beat_aux_head: bool,
        difficulty_source: str,
        use_song_progress: bool,
        use_beat_this_activations: bool,
        beat_this_channels: str,
        hold_event_head: bool,
        hold_event_temporal_conv: bool,
        use_audio_context: bool,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_global_song_style: bool = False,
    ) -> None:
        if d_model < 4 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {d_model // n_heads}"
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if conformer_interval < 0:
            raise ValueError(
                f"conformer_interval must be >= 0, got {conformer_interval}"
            )

        self._arch_name = arch_name
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.conformer_interval = int(conformer_interval)
        self.gla_chunk_size = int(gla_chunk_size)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)

        self._validate_and_init_common(
            sub_width=self.d_model,
            beat_width=self.d_model,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        self.sub_frontend = nn.ModuleList(
            [
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
            ]
        )
        self.pool24 = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=constants.CNN_FRAMES_OUT,
            stride=constants.CNN_FRAMES_OUT,
            bias=False,
        )
        _init_linear_or_conv(self.pool24)
        self.pool_norm = transformer.ItgptRmsNorm(self.d_model)

        self.blocks = _build_bigla_conformer_blocks(
            self.d_model,
            self.n_heads,
            self.cond_dim,
            n_layers=self.n_layers,
            conformer_interval=self.conformer_interval,
            gla_chunk_size=self.gla_chunk_size,
            dropout_rate=self.dropout_rate,
            drop_path_rate=self.drop_path_rate,
            force_conformer=(self._arch_name == ARCH_CONFORMER),
            use_deltanet=(self._arch_name == ARCH_DELTANET_CONFORMER),
        )
        self.conv_head = _MaskedConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        _init_linear_or_conv(self.onset_head)
        self.subbeat_skip: _SubBeatSkipHead | None = (
            _SubBeatSkipHead(
                self.d_model,
                self.d_model,
                d_skip=self.d_skip,
                n_frames=constants.CNN_FRAMES_OUT,
                multiscale=self.subbeat_skip_multiscale,
                use_film=self.subbeat_skip_film,
                cond_dim=self.cond_dim,
                transient_dim=(self.d_model if self.use_transient_stream else 0),
            )
            if self.use_subbeat_skip
            else None
        )
        self._init_self_conditioning(
            beat_width=self.d_model,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_model,
            use_global_song_style=use_global_song_style,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Conformer / BiGLA-Conformer pass with optional draft probs."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        _, joint_cond = self.cond_encoder(inputs["bpm"], inputs["difficulty"])

        m_24 = _expand_beat_mask(beat_mask, constants.CNN_FRAMES_OUT).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        h24 = hidden.reshape(
            batch_size, n_beats * constants.CNN_FRAMES_OUT, self.d_model
        )
        for blk in self.sub_frontend:
            h24 = blk(h24, m_24)
        h_sub24 = h24.reshape(
            batch_size, n_beats, constants.CNN_FRAMES_OUT, self.d_model
        )

        global_h = (
            self.pool_norm(self.pool24((h24 * m_24).transpose(1, 2)).transpose(1, 2))
            * m_1
        )
        global_h = self._add_beat_audio_context(global_h, inputs, beat_ctx, beat_mask)
        global_h = self._add_song_progress(global_h, inputs, beat_mask)
        global_h = self._apply_draft_conditioning(
            global_h, draft_probs, beat_mask, inputs["audio"]
        )

        attn_mask = _build_sdpa_mask(beat_mask)
        for blk in self.blocks:
            global_h = blk(
                global_h,
                joint_cond,
                valid_mask=beat_mask,
                attn_mask=attn_mask,
            )
        global_h = self.conv_head(global_h, beat_mask)

        logits = _fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            logits = logits + self.subbeat_skip(
                h_sub24,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_sub24, transient_feat48, beat_mask
        )
        return self._apply_aux_heads(
            logits, global_h, audio=inputs["audio"], beat_mask=beat_mask
        )

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Conformer / BiGLA-Conformer and return float32 logits plus aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )


class Stage1Conformer(_BaseConformerFamily):
    """Orthogonal Family C: RoPE Macaron-Conformer with AdaLN-Zero and 24->48 skip.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention heads.
        n_layers: Number of Macaron RoPE-Conformer blocks.
        drop_path_rate: Stochastic depth rate at final block.
        cond_dim: Bottleneck conditioning width.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=ARCH_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=1,
            gla_chunk_size=16,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        return {
            "arch": ARCH_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }


class Stage1BiGLAConformer(_BaseConformerFamily):
    """Orthogonal Family C-Alt: 2:1 Bidirectional GLA + RoPE-Conformer hybrid.

    Alternates 2 Bidirectional :class:`ChunkedGatedLinearAttention` + Conv
    blocks (``O(L)`` linear recurrence) with 1 RoPE-Conformer block (when
    ``conformer_interval=3``), or pure Bidirectional GLA when
    ``conformer_interval=0``.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention heads.
        n_layers: Total block depth.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks (``0`` for pure BiGLA).
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 16,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=ARCH_BIGLA_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": ARCH_BIGLA_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "conformer_interval": self.conformer_interval,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.gla_chunk_size != 16:
            cfg["gla_chunk_size"] = self.gla_chunk_size
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class Stage1DeltaConformer(_BaseConformerFamily):
    """Orthogonal Family D: 2:1 Bidirectional WY Gated DeltaNet + Conformer.

    Alternates 2 Bidirectional :class:`ChunkedGatedDeltaNet` + Conv blocks
    (``O(L)`` Delta-rule state tracking) with 1 RoPE-Conformer block (when
    ``conformer_interval=3``), or pure Bidirectional DeltaNet when
    ``conformer_interval=0``.

    Attributes:
        d_model: Model hidden width.
        n_heads: Attention/DeltaNet heads.
        n_layers: Total block depth.
        conformer_interval: Insert RoPE-Conformer every ``k`` blocks
            (``0`` for pure Bi-DeltaNet).
        gla_chunk_size: WY chunk size for :class:`ChunkedGatedDeltaNet`
            (default ``32``).
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 32,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        self._init_conformer_family(
            arch_name=ARCH_DELTANET_CONFORMER,
            d_model=d_model,
            n_heads=n_heads,
            n_layers=n_layers,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            cond_dim=cond_dim,
            d_skip=d_skip,
            conformer_interval=conformer_interval,
            gla_chunk_size=gla_chunk_size,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            use_subbeat_skip=use_subbeat_skip,
            subbeat_skip_multiscale=subbeat_skip_multiscale,
            subbeat_skip_film=subbeat_skip_film,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
            use_global_song_style=use_global_song_style,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": ARCH_DELTANET_CONFORMER,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "conformer_interval": self.conformer_interval,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.gla_chunk_size != 32:
            cfg["gla_chunk_size"] = self.gla_chunk_size
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


class _LocalGridWindowAttention(nn.Module):
    """Cross-window SDPA from beat ``t`` (24 slots) to ``[t-1, t, t+1]`` (72 slots).

    Zero-bias Q/K/V/O projections and Q/K-only relative phase embeddings
    preserve exact intra-beat temporal asymmetry across the 72-frame window
    while guaranteeing ``output == 0`` whenever ``kv_in == 0``.

    Attributes:
        d_model: Feature channel width.
        n_heads: Attention head count dividing ``d_model``.
        head_dim: Per-head channel width.
        n_frames: Sub-beat frames per beat (default ``24``).
        dropout: Attention weight dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        n_frames: int = constants.CNN_FRAMES_OUT,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.n_frames = int(n_frames)
        self.dropout = float(dropout)
        self.q_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        for proj in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            _init_linear_or_conv(proj)
        self.q_pos_emb = nn.Parameter(
            torch.empty(1, self.n_frames, self.d_model, dtype=torch.float32)
        )
        self.k_pos_emb = nn.Parameter(
            torch.empty(1, 3 * self.n_frames, self.d_model, dtype=torch.float32)
        )
        nn.init.normal_(self.q_pos_emb, mean=0.0, std=0.02)
        nn.init.normal_(self.k_pos_emb, mean=0.0, std=0.02)

    def forward(
        self,
        q_in: torch.Tensor,
        kv_in: torch.Tensor,
        *,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Attend from 24 query slots to 72 local ``±1`` beat window slots.

        Args:
            q_in: Query beat frames ``(B * T, 24, d_model)``.
            kv_in: Windowed ``[t-1, t, t+1]`` frames ``(B * T, 72, d_model)``.
            attn_mask: Boolean SDPA mask ``(B * T, 1, 24, 72)``.

        Returns:
            Attended sub-beat features ``(B * T, 24, d_model)``.
        """
        n_rows, q_len, _ = q_in.shape
        kv_len = int(kv_in.shape[1])
        q = (
            (self.q_proj(q_in) + self.q_pos_emb.to(dtype=q_in.dtype))
            .view(n_rows, q_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        k = (
            (self.k_proj(kv_in) + self.k_pos_emb.to(dtype=kv_in.dtype))
            .view(n_rows, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.v_proj(kv_in)
            .view(n_rows, kv_len, self.n_heads, self.head_dim)
            .transpose(1, 2)
        )
        dropout_p = self.dropout if self.training else 0.0
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=False,
        )
        merged = attn_out.transpose(1, 2).contiguous().view(n_rows, q_len, self.d_model)
        return self.out_proj(merged)


class _PhaseAlignedBarConv(nn.Module):
    """Mask-safe phase-aligned dilated conv along ``T_beats`` per sub-beat slot.

    Operates on ``(B * 24, d_model, T)`` with ``dilation=4`` so each sub-beat
    slot ``f in 0..23`` compares directly with the exact same phase ``±4``
    beats away (1-bar groove recurrence) at full 24-frame resolution.

    Attributes:
        d_model: Channel width.
        dilation: Beat-axis dilation factor (default ``4``).
    """

    def __init__(
        self,
        d_model: int,
        *,
        dilation: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.dilation = int(dilation)
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=3,
            padding=self.dilation,
            dilation=self.dilation,
            groups=self.d_model,
            bias=False,
        )
        self.pw = nn.Conv1d(self.d_model, self.d_model, kernel_size=1, bias=False)
        self.drop = nn.Dropout(float(dropout))
        _init_linear_or_conv(self.dw)
        _init_linear_or_conv(self.pw)

    def forward(
        self,
        h_2d: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply phase-aligned bar convolution to ``(B, T, 24, d_model)``.

        Args:
            h_2d: 2D grid tensor ``(B, T, 24, d_model)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Updated 2D tensor ``(B, T, 24, d_model)`` zeroed on padded beats.
        """
        batch_size, n_beats, n_frames, _ = h_2d.shape
        m_2d = beat_mask.to(dtype=h_2d.dtype).view(batch_size, n_beats, 1, 1)
        m_bt = (
            beat_mask.to(dtype=h_2d.dtype)
            .unsqueeze(1)
            .expand(batch_size, n_frames, n_beats)
            .reshape(batch_size * n_frames, 1, n_beats)
        )
        x_bt = (
            (self.norm(h_2d) * m_2d)
            .permute(0, 2, 3, 1)
            .reshape(batch_size * n_frames, self.d_model, n_beats)
        )
        conv = _depthwise_conv1d(self.dw, x_bt) * m_bt
        conv = self.pw(nn_func.gelu(conv)) * m_bt
        delta = conv.reshape(batch_size, n_frames, self.d_model, n_beats).permute(
            0, 3, 1, 2
        )
        return (h_2d + self.drop(delta)) * m_2d


class _Axial2DBlock(nn.Module):
    """True 2D Beat x Sub-beat Axial Factored block.

    Alternates:
    1. Continuous ``T * 24`` masked depthwise-separable sub-beat conv.
    2. Local-Grid ``±1`` beat window attention (24 query slots -> 72 window
       slots) + FFN with ``[diff, bpm]`` AdaLN-Zero and DropPath.
    3. Phase-aligned 2D bar conv across ``T_beats`` per sub-beat slot.
    4. Phase-preserving ``24 -> 1`` pool -> Inter-beat DeltaNet / RoPE-Conformer
       across ``T_beats`` -> phase-gated ``1 -> 24`` cross-modulation.

    Attributes:
        d_model: Feature channel width.
        n_heads: Attention/DeltaNet head count dividing ``d_model``.
        cond_dim: Conditioning bottleneck width.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        cond_dim: int,
        *,
        use_conformer: bool = False,
        gla_chunk_size: int = 32,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.cond_dim = int(cond_dim)
        self.sub_conv = _MaskedDilatedConvBlock(
            self.d_model, kernel_size=5, dilation=1, dropout=dropout
        )
        self.norm_sub_attn = transformer.ItgptRmsNorm(self.d_model)
        self.local_grid_attn = _LocalGridWindowAttention(
            self.d_model, self.n_heads, dropout, n_frames=constants.CNN_FRAMES_OUT
        )
        self.norm_sub_ffn = transformer.ItgptRmsNorm(self.d_model)
        self.sub_ffn = transformer.ItgptFFN(self.d_model, dropout)
        self.ada_sub = nn.Linear(self.cond_dim, 6 * self.d_model)
        nn.init.zeros_(self.ada_sub.weight)
        nn.init.zeros_(self.ada_sub.bias)
        with torch.no_grad():
            self.ada_sub.bias[2 * self.d_model : 3 * self.d_model].fill_(1.0)
            self.ada_sub.bias[5 * self.d_model : 6 * self.d_model].fill_(1.0)

        self.bar_conv = _PhaseAlignedBarConv(self.d_model, dilation=4, dropout=dropout)
        self.phase_pool_dw = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=constants.CNN_FRAMES_OUT,
            groups=self.d_model,
            bias=False,
        )
        self.phase_pool_norm = transformer.ItgptRmsNorm(self.d_model)
        self.phase_pool_pw = nn.Linear(self.d_model, self.d_model, bias=False)
        _init_linear_or_conv(self.phase_pool_dw)
        _init_linear_or_conv(self.phase_pool_pw)

        self.inter_beat_block: nn.Module = (
            _AdaLNZeroConformerBlock(
                self.d_model,
                self.n_heads,
                self.cond_dim,
                conv_kernel_size=9,
                dropout=dropout,
                drop_path=drop_path,
            )
            if use_conformer
            else _AdaLNZeroBiDeltaBlock(
                self.d_model,
                self.n_heads,
                self.cond_dim,
                conv_kernel_size=7,
                chunk_size=gla_chunk_size,
                dropout=dropout,
                drop_path=drop_path,
            )
        )
        self.beat_to_sub = nn.Linear(self.d_model, self.d_model, bias=False)
        self.sub_bcast_gate = nn.Linear(self.d_model, self.d_model, bias=False)
        self.phase_bcast_emb = nn.Parameter(
            torch.empty(1, 1, constants.CNN_FRAMES_OUT, self.d_model)
        )
        _init_linear_or_conv(self.beat_to_sub)
        _init_linear_or_conv(self.sub_bcast_gate)
        nn.init.normal_(self.phase_bcast_emb, mean=0.0, std=0.02)
        self.drop_path = DropPath(drop_path)

    def forward(
        self,
        h_2d: torch.Tensor,
        joint_cond: torch.Tensor,
        *,
        beat_mask: torch.Tensor,
        beat_attn_mask: torch.Tensor,
        win_attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply one 2D Sub-beat Local-Grid + Inter-Beat Axial block.

        Args:
            h_2d: 2D grid activations ``(B, T, 24, d_model)``.
            joint_cond: Conditioning bottleneck ``(B, cond_dim)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.
            beat_attn_mask: Boolean SDPA mask ``(B, 1, T, T)``.
            win_attn_mask: Boolean window SDPA mask ``(B * T, 1, 24, 72)``.

        Returns:
            Updated 2D grid activations ``(B, T, 24, d_model)``.
        """
        batch_size, n_beats, n_frames, _ = h_2d.shape
        m_2d = beat_mask.to(dtype=h_2d.dtype).view(batch_size, n_beats, 1, 1)
        m_1 = beat_mask.to(dtype=h_2d.dtype).unsqueeze(-1)
        m_24 = _expand_beat_mask(beat_mask, n_frames).to(h_2d.dtype)

        # 1. Continuous T*24 sub-beat conv across beat boundaries.
        h_2d = self.sub_conv(
            h_2d.reshape(batch_size, n_beats * n_frames, self.d_model), m_24
        ).reshape(batch_size, n_beats, n_frames, self.d_model)

        # 2. Local-Grid ±1 beat window attention (24 -> 72) + FFN with AdaLN-Zero.
        s1, b1, g1, s2, b2, g2 = (
            self.ada_sub(joint_cond.to(h_2d.dtype))
            .view(batch_size, 1, 1, 6 * self.d_model)
            .chunk(6, dim=-1)
        )
        h_norm = (self.norm_sub_attn(h_2d) * (1.0 + s1) + b1) * m_2d
        h_pad = nn_func.pad(h_norm, (0, 0, 0, 0, 1, 1))
        h_win = torch.cat([h_pad[:, :-2], h_pad[:, 1:-1], h_pad[:, 2:]], dim=2)
        attn_out = (
            self.local_grid_attn(
                h_norm.reshape(batch_size * n_beats, n_frames, self.d_model),
                h_win.reshape(batch_size * n_beats, 3 * n_frames, self.d_model),
                attn_mask=win_attn_mask,
            ).reshape(batch_size, n_beats, n_frames, self.d_model)
            * m_2d
        )
        h_2d = (h_2d + self.drop_path(g1 * attn_out)) * m_2d
        h_ffn_in = (self.norm_sub_ffn(h_2d) * (1.0 + s2) + b2) * m_2d
        h_2d = (h_2d + self.drop_path(g2 * (self.sub_ffn(h_ffn_in) * m_2d))) * m_2d

        # 3. Phase-aligned 2D bar conv (slot f at beat t <-> t ± 4).
        h_2d = self.bar_conv(h_2d, beat_mask)

        # 4. Inter-beat DeltaNet / Conformer across T_beats + phase-gated broadcast.
        h_pool = (
            self.phase_pool_dw(
                (h_2d * m_2d)
                .reshape(batch_size * n_beats, n_frames, self.d_model)
                .transpose(1, 2)
            )
            .squeeze(-1)
            .reshape(batch_size, n_beats, self.d_model)
        )
        h_beat = self.phase_pool_pw(self.phase_pool_norm(h_pool)) * m_1
        h_beat_out = self.inter_beat_block(
            h_beat,
            joint_cond,
            valid_mask=beat_mask,
            attn_mask=beat_attn_mask,
        )
        bcast_gate = torch.sigmoid(
            self.sub_bcast_gate(h_2d) + self.phase_bcast_emb.to(dtype=h_2d.dtype)
        )
        bcast = self.beat_to_sub(h_beat_out).unsqueeze(2) * bcast_gate
        return (h_2d + self.drop_path(bcast)) * m_2d


class Stage1Axial2DNet(_BaseStage1PlacementModel):
    """Orthogonal Family #8: True 2D Beat x Sub-beat Axial Factored Network.

    Alternates Sub-beat / Local-Grid ``±1`` beat window attention + continuous
    conv with phase-aligned bar conv and Inter-Beat DeltaNet / RoPE-Conformer
    blocks across ``T_beats``, fusing the 24-frame transient stream at full
    ``T_beats x 24`` resolution before any pooling.

    Attributes:
        d_model: Hidden channel width.
        n_heads: Attention/DeltaNet head count dividing ``d_model``.
        n_layers: Number of 2D Axial blocks.
        drop_path_rate: Maximum stochastic depth rate at final block.
        cond_dim: Conditioning bottleneck width.
        d_skip: Sub-beat ``24 -> 48`` skip bottleneck width.
        conformer_interval: Insert RoPE-Conformer on inter-beat axis every ``k``
            blocks (``0`` uses BiDeltaNet on every block).
        gla_chunk_size: WY chunk size for inter-beat :class:`ChunkedGatedDeltaNet`.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        conformer_interval: int = 3,
        gla_chunk_size: int = 32,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 4 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"n_heads must divide d_model, got {n_heads}, {d_model}")
        if (d_model // n_heads) % 2 != 0:
            raise ValueError(
                f"head_dim must be even for RoPE, got {d_model // n_heads}"
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if conformer_interval < 0:
            raise ValueError(
                f"conformer_interval must be >= 0, got {conformer_interval}"
            )
        if gla_chunk_size < 1:
            raise ValueError(f"gla_chunk_size must be >= 1, got {gla_chunk_size}")

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.conformer_interval = int(conformer_interval)
        self.gla_chunk_size = int(gla_chunk_size)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)

        self._validate_and_init_common(
            sub_width=self.d_model,
            beat_width=self.d_model,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        self.early_bpm_film = _ZeroInitFiLM(self.cond_dim, self.d_model)
        self.sub_frontend = nn.ModuleList(
            [
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
            ]
        )
        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_layers - 1))
            if self.n_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [
                _Axial2DBlock(
                    self.d_model,
                    self.n_heads,
                    self.cond_dim,
                    use_conformer=(
                        self.conformer_interval > 0
                        and (idx + 1) % self.conformer_interval == 0
                    ),
                    gla_chunk_size=self.gla_chunk_size,
                    dropout=self.dropout_rate,
                    drop_path=dp_rates[idx],
                )
                for idx in range(self.n_layers)
            ]
        )
        self.pool24 = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=constants.CNN_FRAMES_OUT,
            stride=constants.CNN_FRAMES_OUT,
            bias=False,
        )
        _init_linear_or_conv(self.pool24)
        self.pool_norm = transformer.ItgptRmsNorm(self.d_model)
        self.conv_head = _MaskedConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        _init_linear_or_conv(self.onset_head)
        self.subbeat_skip: _SubBeatSkipHead | None = (
            _SubBeatSkipHead(
                self.d_model,
                self.d_model,
                d_skip=self.d_skip,
                n_frames=constants.CNN_FRAMES_OUT,
                multiscale=self.subbeat_skip_multiscale,
                use_film=self.subbeat_skip_film,
                cond_dim=self.cond_dim,
                transient_dim=(self.d_model if self.use_transient_stream else 0),
            )
            if self.use_subbeat_skip
            else None
        )
        self._init_self_conditioning(
            beat_width=self.d_model,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_model,
            use_global_song_style=use_global_song_style,
        )
        n_f = constants.CNN_FRAMES_OUT
        win_self_diag = torch.cat(
            [
                torch.zeros((n_f, n_f), dtype=torch.bool),
                torch.eye(n_f, dtype=torch.bool),
                torch.zeros((n_f, n_f), dtype=torch.bool),
            ],
            dim=1,
        ).view(1, 1, n_f, 3 * n_f)
        self.register_buffer("_win_self_diag", win_self_diag, persistent=False)

    def _build_window_attn_mask(self, beat_mask: torch.Tensor) -> torch.Tensor:
        """Build ``(B * T, 1, 24, 72)`` boolean mask for ``±1`` beat windows.

        Args:
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Boolean attention mask preventing padded-key leakage and NaNs.
        """
        batch_size, n_beats = beat_mask.shape
        n_f = constants.CNN_FRAMES_OUT
        m_b = beat_mask.to(dtype=torch.bool)
        m_pad = nn_func.pad(m_b, (1, 1), value=False)
        win_valid = torch.stack([m_pad[:, :-2], m_pad[:, 1:-1], m_pad[:, 2:]], dim=2)
        kv_valid = (
            win_valid.unsqueeze(-1)
            .expand(batch_size, n_beats, 3, n_f)
            .reshape(batch_size * n_beats, 1, 1, 3 * n_f)
        )
        q_valid = m_b.reshape(batch_size * n_beats, 1, 1, 1)
        self_diag = cast(torch.Tensor, self._win_self_diag).to(device=m_b.device)
        return kv_valid | (self_diag & (~q_valid))

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one 2D Axial pass conditioned on optional Pass-1 draft probs."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        n_f = constants.CNN_FRAMES_OUT
        bpm_cond, joint_cond = self.cond_encoder(inputs["bpm"], inputs["difficulty"])

        m_24 = _expand_beat_mask(beat_mask, n_f).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        m_2d = beat_mask.to(dtype=hidden.dtype).view(batch_size, n_beats, 1, 1)

        h24 = hidden.reshape(batch_size, n_beats * n_f, self.d_model)
        h24 = self.early_bpm_film(h24, bpm_cond, mask=m_24)
        for blk in self.sub_frontend:
            h24 = blk(h24, m_24)

        beat_inject = torch.zeros(
            (batch_size, n_beats, self.d_model),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        beat_inject = self._add_beat_audio_context(
            beat_inject, inputs, beat_ctx, beat_mask
        )
        beat_inject = self._add_song_progress(beat_inject, inputs, beat_mask)
        beat_inject = self._apply_draft_conditioning(
            beat_inject, draft_probs, beat_mask, inputs["audio"]
        )
        h_2d = (
            h24.reshape(batch_size, n_beats, n_f, self.d_model)
            + beat_inject.unsqueeze(2)
        ) * m_2d

        beat_attn_mask = _build_sdpa_mask(beat_mask)
        win_attn_mask = self._build_window_attn_mask(beat_mask)
        for blk in self.blocks:
            h_2d = blk(
                h_2d,
                joint_cond,
                beat_mask=beat_mask,
                beat_attn_mask=beat_attn_mask,
                win_attn_mask=win_attn_mask,
            )

        h_flat = (h_2d * m_2d).reshape(batch_size, n_beats * n_f, self.d_model)
        global_h = (
            self.pool_norm(self.pool24(h_flat.transpose(1, 2)).transpose(1, 2)) * m_1
        )
        global_h = self.conv_head(global_h, beat_mask)

        logits = _fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            logits = logits + self.subbeat_skip(
                h_2d,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_2d, transient_feat48, beat_mask
        )
        return self._apply_aux_heads(
            logits, global_h, audio=inputs["audio"], beat_mask=beat_mask
        )

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Stage1Axial2DNet and return float32 logits plus optional aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": ARCH_STAGE1_AXIAL_2D,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "conformer_interval": self.conformer_interval,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.gla_chunk_size != 32:
            cfg["gla_chunk_size"] = self.gla_chunk_size
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


def selective_ssm_recurrent_ref(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_log: torch.Tensor,
    b_in: torch.Tensor,
    c_out: torch.Tensor,
    d_skip: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute exact sequential ``O(L)`` diagonal selective SSM recurrence in fp32.

    Evaluates ``h_t = exp(delta_t * A) * h_{t-1} + delta_t * B_t * u_t`` and
    ``y_t = sum_n(h_{t,n} * C_{t,n}) + D * u_t`` step by step as numerical
    ground truth for :func:`_chunked_diagonal_ssm_scan`.

    Args:
        u: Input sequence ``(B, L, D_inner)``.
        delta: Positive discretization step ``(B, L, D_inner)``.
        a_log: Log-magnitude diagonal decay ``(D_inner, D_state)`` or
            ``(B, D_inner, D_state)``.
        b_in: Input-dependent B tensor ``(B, L, D_state)``.
        c_out: Input-dependent C tensor ``(B, L, D_state)``.
        d_skip: Per-channel skip weight ``(D_inner,)`` or ``(B, D_inner)``.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Float32 output sequence of shape ``(B, L, D_inner)``.
    """
    batch_size, seq_len, d_inner = u.shape
    if seq_len == 0:
        return u.float()
    d_state = int(b_in.shape[-1])
    dev_type = (
        u.device.type if u.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        uf = u.float()
        df = delta.float()
        bf = b_in.float()
        cf = c_out.float()
        a_mat = -torch.exp(a_log.float())
        if a_mat.ndim == 2:
            a_mat = a_mat.unsqueeze(0).expand(batch_size, d_inner, d_state)
        d_vec = d_skip.float()
        if d_vec.ndim == 1:
            d_vec = d_vec.unsqueeze(0).expand(batch_size, d_inner)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.float32).unsqueeze(-1)
            uf = uf * vm
            df = df * vm
            bf = bf * vm
            cf = cf * vm
        state = u.new_zeros((batch_size, d_inner, d_state), dtype=torch.float32)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            dt_t = df[:, t, :]
            a_t = torch.exp((dt_t.unsqueeze(-1) * a_mat).clamp(min=-60.0, max=0.0))
            b_t = (dt_t * uf[:, t, :]).unsqueeze(-1) * bf[:, t, :].unsqueeze(-2)
            state = a_t * state + b_t
            y_t = (state * cf[:, t, :].unsqueeze(-2)).sum(dim=-1) + d_vec * uf[:, t, :]
            outs.append(y_t)
        return torch.stack(outs, dim=1)


def _chunked_diagonal_ssm_scan(
    u: torch.Tensor,
    delta: torch.Tensor,
    a_log: torch.Tensor,
    b_in: torch.Tensor,
    c_out: torch.Tensor,
    d_skip: torch.Tensor,
    *,
    chunk_size: int = 16,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run loop-free 2-level Kogge-Stone parallel diagonal SSM scan in fp32.

    Pure-PyTorch associative prefix scan supporting ``torch.compile(fullgraph=True)``,
    TPU XLA, and CUDA ``bf16``/``fp16`` autocast without external CUDA kernels.

    Args:
        u: Input sequence ``(B, L, D_inner)``.
        delta: Positive discretization step ``(B, L, D_inner)``.
        a_log: Log-magnitude diagonal decay ``(D_inner, D_state)`` or
            ``(B, D_inner, D_state)``.
        b_in: Input-dependent B tensor ``(B, L, D_state)``.
        c_out: Input-dependent C tensor ``(B, L, D_state)``.
        d_skip: Per-channel skip weight ``(D_inner,)`` or ``(B, D_inner)``.
        chunk_size: Positive intra-chunk scan size.
        valid_mask: Optional boolean mask ``(B, L)``.

    Returns:
        Float32 output sequence of shape ``(B, L, D_inner)``.
    """
    batch_size, seq_len, d_inner = u.shape
    if seq_len == 0:
        return u.float()
    d_state = int(b_in.shape[-1])
    c = max(1, int(chunk_size))
    pad = (c - (seq_len % c)) % c
    dev_type = (
        u.device.type if u.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        uf = u.float()
        df = delta.float()
        bf = b_in.float()
        cf = c_out.float()
        a_mat = -torch.exp(a_log.float())
        if a_mat.ndim == 2:
            a_mat = a_mat.unsqueeze(0).expand(batch_size, d_inner, d_state)
        d_vec = d_skip.float()
        if d_vec.ndim == 1:
            d_vec = d_vec.unsqueeze(0).expand(batch_size, d_inner)

        if valid_mask is not None:
            vm = valid_mask.to(dtype=torch.float32).unsqueeze(-1)
            uf = uf * vm
            df = df * vm
            bf = bf * vm
            cf = cf * vm

        if pad > 0:
            uf = nn_func.pad(uf, (0, 0, 0, pad))
            df = nn_func.pad(df, (0, 0, 0, pad))
            bf = nn_func.pad(bf, (0, 0, 0, pad))
            cf = nn_func.pad(cf, (0, 0, 0, pad))

        total_len = seq_len + pad
        num_chunks = total_len // c

        log_a = df.unsqueeze(-1) * a_mat.unsqueeze(1)
        a_step = torch.exp(log_a.clamp(min=-60.0, max=0.0))
        b_step = (df * uf).unsqueeze(-1) * bf.unsqueeze(-2)

        a_intra = a_step.view(batch_size, num_chunks, c, d_inner, d_state)
        b_intra = b_step.view(batch_size, num_chunks, c, d_inner, d_state)
        offset = 1
        while offset < c:
            a_l = a_intra[:, :, :-offset]
            b_l = b_intra[:, :, :-offset]
            a_r = a_intra[:, :, offset:]
            b_r = b_intra[:, :, offset:]
            a_comb = a_r * a_l
            b_comb = a_r * b_l + b_r
            a_intra = torch.cat([a_intra[:, :, :offset], a_comb], dim=2)
            b_intra = torch.cat([b_intra[:, :, :offset], b_comb], dim=2)
            offset *= 2

        p_chunk = a_intra[:, :, -1]
        h_chunk = b_intra[:, :, -1]
        if num_chunks > 1:
            a_inter = p_chunk
            b_inter = h_chunk
            offset = 1
            while offset < num_chunks:
                a_l = a_inter[:, :-offset]
                b_l = b_inter[:, :-offset]
                a_r = a_inter[:, offset:]
                b_r = b_inter[:, offset:]
                a_comb = a_r * a_l
                b_comb = a_r * b_l + b_r
                a_inter = torch.cat([a_inter[:, :offset], a_comb], dim=1)
                b_inter = torch.cat([b_inter[:, :offset], b_comb], dim=1)
                offset *= 2
            h_before = torch.cat(
                [torch.zeros_like(b_inter[:, :1]), b_inter[:, :-1]], dim=1
            )
        else:
            h_before = torch.zeros_like(h_chunk)

        h_all = a_intra * h_before.unsqueeze(2) + b_intra
        h_flat = h_all.reshape(batch_size, total_len, d_inner, d_state)[:, :seq_len]
        y_scan = (h_flat * cf[:, :seq_len].unsqueeze(-2)).sum(dim=-1)
        return y_scan + uf[:, :seq_len] * d_vec.unsqueeze(1)


class _SelectiveSSM(nn.Module):
    """Directional Mamba-style Selective State-Space layer with zero grounding.

    All linear and convolutional projections except ``dt_proj`` omit bias and
    post-scan normalization uses zero-bias :class:`ItgptRmsNorm`, guaranteeing
    exact ``0.00e+00`` outputs whenever ``x == 0``.

    Attributes:
        d_model: Model channel width.
        d_inner: Expanded inner state channel width.
        d_state: Diagonal state dimension per inner channel.
        dt_rank: Low-rank projection width for ``Delta(x)``.
        d_conv: Causal depthwise conv kernel width.
        chunk_size: Associative scan chunk length.
    """

    def __init__(
        self,
        d_model: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        chunk_size: int = 16,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_inner = int(d_model) * int(expand)
        self.dt_rank = max(16, self.d_model // 8)
        self.d_conv = int(d_conv)
        self.chunk_size = int(chunk_size)

        self.in_proj = nn.Linear(self.d_model, 2 * self.d_inner, bias=False)
        self.dw_conv = nn.Conv1d(
            self.d_inner,
            self.d_inner,
            kernel_size=self.d_conv,
            padding=self.d_conv - 1,
            groups=self.d_inner,
            bias=False,
        )
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + 2 * self.d_state, bias=False
        )
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)
        a_init = (
            torch.arange(1, self.d_state + 1, dtype=torch.float32)
            .unsqueeze(0)
            .expand(self.d_inner, -1)
        )
        self.a_log = nn.Parameter(torch.log(a_init))
        self.d_skip = nn.Parameter(torch.ones(self.d_inner, dtype=torch.float32))
        self.out_norm = transformer.ItgptRmsNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=False)
        self.out_drop = nn.Dropout(float(dropout))

        _init_linear_or_conv(self.in_proj)
        _init_linear_or_conv(self.dw_conv)
        _init_linear_or_conv(self.x_proj)
        _init_linear_or_conv(self.dt_proj)
        _init_linear_or_conv(self.out_proj)
        dt = torch.exp(torch.linspace(math.log(0.001), math.log(0.1), self.d_inner))
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        if self.dt_proj.bias is not None:
            with torch.no_grad():
                self.dt_proj.bias.copy_(inv_dt)

    def _prep(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Project input sequence into ``(u, z_gate, delta, b_in, c_out)``."""
        _, seq_len, _ = x.shape
        x_ssm, z_gate = self.in_proj(x).chunk(2, dim=-1)
        if valid_mask is not None:
            vm = valid_mask.to(dtype=x.dtype).unsqueeze(-1)
            x_ssm = x_ssm * vm
            z_gate = z_gate * vm
        conv_out = _depthwise_conv1d(self.dw_conv, x_ssm.transpose(1, 2))[
            :, :, :seq_len
        ].transpose(1, 2)
        u = nn_func.silu(conv_out)
        if valid_mask is not None:
            u = u * valid_mask.to(dtype=u.dtype).unsqueeze(-1)
        x_dbl = self.x_proj(u)
        dt_in, b_in, c_out = x_dbl.split(
            [self.dt_rank, self.d_state, self.d_state], dim=-1
        )
        delta = nn_func.softplus(self.dt_proj(dt_in).float())
        return u, z_gate, delta, b_in, c_out

    def _finish_output(
        self,
        y_scan: torch.Tensor,
        z_gate: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply RMSNorm, SiLU output gate, and output linear projection."""
        y_gated = self.out_norm(y_scan).to(dtype=z_gate.dtype) * nn_func.silu(z_gate)
        if valid_mask is not None:
            y_gated = y_gated * valid_mask.to(dtype=y_gated.dtype).unsqueeze(-1)
        return self.out_drop(self.out_proj(y_gated))

    def forward(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
        recurrent: bool = False,
    ) -> torch.Tensor:
        """Run causal Selective SSM scan.

        Args:
            x: Input sequence ``(B, L, d_model)``.
            valid_mask: Optional boolean valid-token mask ``(B, L)``.
            recurrent: Use exact step-by-step recurrence when True.

        Returns:
            Output tensor ``(B, L, d_model)``.
        """
        if int(x.shape[1]) == 0:
            return x
        u, z_gate, delta, b_in, c_out = self._prep(x, valid_mask=valid_mask)
        if recurrent:
            y_scan = selective_ssm_recurrent_ref(
                u, delta, self.a_log, b_in, c_out, self.d_skip, valid_mask=valid_mask
            )
        else:
            y_scan = _chunked_diagonal_ssm_scan(
                u,
                delta,
                self.a_log,
                b_in,
                c_out,
                self.d_skip,
                chunk_size=self.chunk_size,
                valid_mask=valid_mask,
            )
        return self._finish_output(y_scan, z_gate, valid_mask=valid_mask)


def _bidirectional_selective_ssm_forward(
    ssm_fwd: _SelectiveSSM,
    ssm_bwd: _SelectiveSSM,
    x: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run forward and backward Selective SSM scans in one batch-packed call.

    Args:
        ssm_fwd: Forward causal :class:`_SelectiveSSM`.
        ssm_bwd: Backward causal :class:`_SelectiveSSM`.
        x: Input sequence ``(B, L, d_model)``.
        valid_mask: Optional boolean valid-token mask ``(B, L)``.

    Returns:
        Tuple ``(y_fwd, y_bwd)`` aligned with forward sequence order.
    """
    batch_size, seq_len, _ = x.shape
    if seq_len == 0:
        return x, x
    bwd_in = torch.flip(x, dims=[1])
    m_rev = torch.flip(valid_mask, dims=[1]) if valid_mask is not None else None
    uf, zf, dtf, bf, cf = ssm_fwd._prep(x, valid_mask=valid_mask)
    ub, zb, dtb, bb, cb = ssm_bwd._prep(bwd_in, valid_mask=m_rev)

    a_pack = torch.cat(
        [
            ssm_fwd.a_log.unsqueeze(0).expand(batch_size, -1, -1),
            ssm_bwd.a_log.unsqueeze(0).expand(batch_size, -1, -1),
        ],
        dim=0,
    )
    d_pack = torch.cat(
        [
            ssm_fwd.d_skip.unsqueeze(0).expand(batch_size, -1),
            ssm_bwd.d_skip.unsqueeze(0).expand(batch_size, -1),
        ],
        dim=0,
    )
    vm_pack = (
        torch.cat([valid_mask, cast(torch.Tensor, m_rev)], dim=0)
        if valid_mask is not None
        else None
    )
    y_pack = _chunked_diagonal_ssm_scan(
        torch.cat([uf, ub], dim=0),
        torch.cat([dtf, dtb], dim=0),
        a_pack,
        torch.cat([bf, bb], dim=0),
        torch.cat([cf, cb], dim=0),
        d_pack,
        chunk_size=ssm_fwd.chunk_size,
        valid_mask=vm_pack,
    )
    y_f, y_b = y_pack.split(batch_size, dim=0)
    out_fwd = ssm_fwd._finish_output(y_f, zf, valid_mask=valid_mask)
    out_bwd = torch.flip(ssm_bwd._finish_output(y_b, zb, valid_mask=m_rev), dims=[1])
    return out_fwd, out_bwd


class _AdaLNZeroBiSSMBlock(_BaseAdaLNZeroBiConformerBlock):
    """Bidirectional Selective SSM + Conformer Conv + FFN block with AdaLN-Zero."""

    def __init__(
        self,
        d_model: int,
        cond_dim: int,
        *,
        d_state: int = 16,
        expand: int = 2,
        d_conv: int = 4,
        chunk_size: int = 16,
        conv_kernel_size: int = 7,
        dropout: float = 0.1,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__(
            d_model,
            cond_dim,
            conv_kernel_size=conv_kernel_size,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.norm_ssm = transformer.ItgptRmsNorm(self.d_model)
        self.ssm_fwd = _SelectiveSSM(
            self.d_model,
            d_state=d_state,
            expand=expand,
            d_conv=d_conv,
            chunk_size=chunk_size,
            dropout=dropout,
        )
        self.ssm_bwd = _SelectiveSSM(
            self.d_model,
            d_state=d_state,
            expand=expand,
            d_conv=d_conv,
            chunk_size=chunk_size,
            dropout=dropout,
        )

    def _apply_bi_mixer(
        self,
        h1: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run batch-packed forward and backward Selective SSM branches."""
        return _bidirectional_selective_ssm_forward(
            self.ssm_fwd,
            self.ssm_bwd,
            h1,
            valid_mask=valid_mask,
        )

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        *,
        valid_mask: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Apply Bidirectional Selective SSM -> Conformer Conv -> FFN.

        Args:
            x: Beat features ``(B, T, d_model)``.
            cond: Conditioning vector ``(B, cond_dim)``.
            valid_mask: Boolean valid-beat mask ``(B, T)``.
            attn_mask: Unused SDPA mask (kept for uniform block dispatch).

        Returns:
            Updated beat features ``(B, T, d_model)``.
        """
        del attn_mask
        return self._forward_with_norm(
            x,
            cond,
            valid_mask=valid_mask,
            norm_mixer=self.norm_ssm,
        )


class Stage1SelectiveSSM(_BaseStage1PlacementModel):
    """Orthogonal Family #9: Pure-PyTorch Bidirectional Selective SSM.

    Pairs a multi-scale dilated sub-beat frontend with ``n_layers``
    :class:`_AdaLNZeroBiSSMBlock` layers executing input-dependent selective
    diagonal state-space scans (``Delta(x), B(x), C(x)``) via loop-free
    2-level Kogge-Stone associative scans, plus ``24 -> 48`` sub-beat skip.

    Attributes:
        d_model: Hidden width.
        n_heads: Kept for uniform constructor parity with Stage-1 families.
        n_layers: Number of Bidirectional Selective SSM blocks.
        drop_path_rate: Stochastic depth rate at final block.
        d_skip: Sub-beat ``24 -> 48`` skip bottleneck width.
        ssm_d_state: Diagonal state dimension per inner channel.
        ssm_expand: Inner channel expansion factor.
        ssm_chunk_size: Associative scan chunk size.
        ssm_d_conv: Causal depthwise conv kernel width inside each SSM.
    """

    def __init__(
        self,
        *,
        d_model: int = constants.D_MODEL,
        n_heads: int = constants.N_HEADS,
        n_layers: int = constants.N_ENC_LAYERS,
        cnn_hidden: int = constants.CNN_HIDDEN,
        dropout_rate: float = constants.DROPOUT_RATE,
        drop_path_rate: float = 0.10,
        cond_dim: int = 64,
        d_skip: int = 64,
        ssm_d_state: int = 16,
        ssm_expand: int = 2,
        ssm_chunk_size: int = 16,
        ssm_d_conv: int = 4,
        audio_feature_type: str = ddcl_constants.AUDIO_FEATURE_MERT,
        n_frames_per_beat: int = constants.CNN_FRAMES_OUT,
        feature_dim: int = ddcl_constants.MERT_FEATURE_DIM,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        beat_aux_head: bool = False,
        difficulty_source: str = constants.DIFFICULTY_SOURCE_METER,
        use_song_progress: bool = False,
        use_beat_this_activations: bool = False,
        beat_this_channels: str = constants.BEAT_THIS_CHANNELS_BOTH,
        hold_event_head: bool = False,
        hold_event_temporal_conv: bool = False,
        use_audio_context: bool = True,
        use_transient_stream: bool = False,
        use_acoustic_novelty: bool = False,
        beat_vocab_size: int = 0,
        beat_cardinality_head: bool = False,
        beat_transition_head: bool = False,
        use_subbeat_skip: bool = True,
        subbeat_skip_multiscale: bool = False,
        subbeat_skip_film: bool = False,
        self_cond_prob: float = 0.0,
        self_cond_dropout: float = 0.40,
        self_cond_mask_top_ratio: float = 0.0,
        use_global_song_style: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 4 or n_heads < 1:
            raise ValueError(
                f"d_model must be >= 4 and n_heads >= 1, got {d_model}, {n_heads}"
            )
        if n_layers < 1:
            raise ValueError(f"n_layers must be >= 1, got {n_layers}")
        if not 0.0 <= float(drop_path_rate) < 1.0:
            raise ValueError(f"drop_path_rate must be in [0, 1), got {drop_path_rate}")
        if d_skip < 4:
            raise ValueError(f"d_skip must be >= 4, got {d_skip}")
        if ssm_d_state < 1 or ssm_expand < 1 or ssm_chunk_size < 1 or ssm_d_conv < 1:
            raise ValueError(
                "ssm_d_state, ssm_expand, ssm_chunk_size, and ssm_d_conv must be >= 1"
            )

        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.n_layers = int(n_layers)
        self.drop_path_rate = float(drop_path_rate)
        self.d_skip = int(d_skip)
        self.ssm_d_state = int(ssm_d_state)
        self.ssm_expand = int(ssm_expand)
        self.ssm_chunk_size = int(ssm_chunk_size)
        self.ssm_d_conv = int(ssm_d_conv)
        self.use_subbeat_skip = bool(use_subbeat_skip)
        self.subbeat_skip_multiscale = bool(subbeat_skip_multiscale)
        self.subbeat_skip_film = bool(subbeat_skip_film)

        self._validate_and_init_common(
            sub_width=self.d_model,
            beat_width=self.d_model,
            cnn_hidden=cnn_hidden,
            dropout_rate=dropout_rate,
            audio_feature_type=audio_feature_type,
            n_frames_per_beat=n_frames_per_beat,
            feature_dim=feature_dim,
            n_mert_layers=n_mert_layers,
            mert_time_mask_max_frames=mert_time_mask_max_frames,
            mert_channel_dropout=mert_channel_dropout,
            mert_time_mask_preserve_downbeat=mert_time_mask_preserve_downbeat,
            beat_aux_head=beat_aux_head,
            difficulty_source=difficulty_source,
            use_song_progress=use_song_progress,
            use_beat_this_activations=use_beat_this_activations,
            beat_this_channels=beat_this_channels,
            hold_event_head=hold_event_head,
            hold_event_temporal_conv=hold_event_temporal_conv,
            use_audio_context=use_audio_context,
            use_transient_stream=use_transient_stream,
            use_acoustic_novelty=use_acoustic_novelty,
            cond_dim=cond_dim,
            beat_vocab_size=beat_vocab_size,
            beat_cardinality_head=beat_cardinality_head,
            beat_transition_head=beat_transition_head,
        )

        self.sub_frontend = nn.ModuleList(
            [
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=1, dropout=self.dropout_rate
                ),
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=2, dropout=self.dropout_rate
                ),
                _MaskedDilatedConvBlock(
                    self.d_model, kernel_size=5, dilation=4, dropout=self.dropout_rate
                ),
            ]
        )
        self.pool24 = nn.Conv1d(
            self.d_model,
            self.d_model,
            kernel_size=constants.CNN_FRAMES_OUT,
            stride=constants.CNN_FRAMES_OUT,
            bias=False,
        )
        _init_linear_or_conv(self.pool24)
        self.pool_norm = transformer.ItgptRmsNorm(self.d_model)

        dp_rates = [
            self.drop_path_rate * float(idx) / float(max(1, self.n_layers - 1))
            if self.n_layers > 1
            else self.drop_path_rate
            for idx in range(self.n_layers)
        ]
        self.blocks = nn.ModuleList(
            [
                _AdaLNZeroBiSSMBlock(
                    self.d_model,
                    self.cond_dim,
                    d_state=self.ssm_d_state,
                    expand=self.ssm_expand,
                    d_conv=self.ssm_d_conv,
                    chunk_size=self.ssm_chunk_size,
                    conv_kernel_size=7,
                    dropout=self.dropout_rate,
                    drop_path=dp_rates[idx],
                )
                for idx in range(self.n_layers)
            ]
        )
        self.conv_head = _MaskedConvHead(self.d_model, self.dropout_rate)
        self.onset_head = nn.Linear(self.d_model, constants.N_SLOTS)
        _init_linear_or_conv(self.onset_head)
        self.subbeat_skip: _SubBeatSkipHead | None = (
            _SubBeatSkipHead(
                self.d_model,
                self.d_model,
                d_skip=self.d_skip,
                n_frames=constants.CNN_FRAMES_OUT,
                multiscale=self.subbeat_skip_multiscale,
                use_film=self.subbeat_skip_film,
                cond_dim=self.cond_dim,
                transient_dim=(self.d_model if self.use_transient_stream else 0),
            )
            if self.use_subbeat_skip
            else None
        )
        self._init_self_conditioning(
            beat_width=self.d_model,
            self_cond_prob=self_cond_prob,
            self_cond_dropout=self_cond_dropout,
            self_cond_mask_top_ratio=self_cond_mask_top_ratio,
        )
        self._init_global_song_style(
            beat_width=self.d_model,
            use_global_song_style=use_global_song_style,
        )

    def _forward_with_draft(
        self,
        inputs: dict[str, torch.Tensor],
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run one Selective SSM pass conditioned on optional Pass-1 draft probs."""
        (
            hidden,
            beat_ctx,
            beat_mask,
            _,
            transient_feat,
            transient_feat48,
        ) = self._encode_subbeat_inputs(inputs)
        batch_size, n_beats = beat_mask.shape
        n_f = constants.CNN_FRAMES_OUT
        _, joint_cond = self.cond_encoder(inputs["bpm"], inputs["difficulty"])

        m_24 = _expand_beat_mask(beat_mask, n_f).to(hidden.dtype)
        m_1 = beat_mask.to(dtype=hidden.dtype).unsqueeze(-1)
        h24 = hidden.reshape(batch_size, n_beats * n_f, self.d_model)
        for blk in self.sub_frontend:
            h24 = blk(h24, m_24)
        h_sub24 = h24.reshape(batch_size, n_beats, n_f, self.d_model)

        global_h = (
            self.pool_norm(self.pool24((h24 * m_24).transpose(1, 2)).transpose(1, 2))
            * m_1
        )
        global_h = self._add_beat_audio_context(global_h, inputs, beat_ctx, beat_mask)
        global_h = self._add_song_progress(global_h, inputs, beat_mask)
        global_h = self._apply_draft_conditioning(
            global_h, draft_probs, beat_mask, inputs["audio"]
        )

        dummy_attn_mask = beat_mask[:, :1]
        for blk in self.blocks:
            global_h = blk(
                global_h,
                joint_cond,
                valid_mask=beat_mask,
                attn_mask=dummy_attn_mask,
            )
        global_h = self.conv_head(global_h, beat_mask)

        logits = _fp32_linear(global_h, self.onset_head)
        if self.subbeat_skip is not None:
            logits = logits + self.subbeat_skip(
                h_sub24,
                global_h,
                beat_mask,
                cond=joint_cond,
                transient_feat=transient_feat,
                transient_feat48=transient_feat48,
            )
        logits = self._add_slot48_transient_logits(
            logits, h_sub24, transient_feat48, beat_mask
        )
        return self._apply_aux_heads(
            logits, global_h, audio=inputs["audio"], beat_mask=beat_mask
        )

    def forward_with_aux(
        self,
        inputs: dict[str, torch.Tensor],
        *,
        draft_probs: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
        """Run Stage1SelectiveSSM and return float32 logits plus optional aux.

        Args:
            inputs: Dict with ``audio``, ``bpm``, and ``difficulty`` tensors.
            draft_probs: Optional Pass-1 draft probabilities ``(B, T, 48)``.

        Returns:
            Tuple ``(logits, aux)`` with ``logits`` of shape ``(B, T, 48)``.
        """
        return self._run_with_self_conditioning(
            inputs,
            lambda draft: self._forward_with_draft(inputs, draft),
            draft_probs=draft_probs,
        )

    def model_config(self) -> dict[str, object]:
        """Return JSON-serializable constructor kwargs for checkpointing."""
        cfg: dict[str, object] = {
            "arch": ARCH_STAGE1_SELECTIVE_SSM,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_layers": self.n_layers,
            "drop_path_rate": self.drop_path_rate,
            "d_skip": self.d_skip,
            "ssm_d_state": self.ssm_d_state,
            "ssm_expand": self.ssm_expand,
            "ssm_chunk_size": self.ssm_chunk_size,
            "ssm_d_conv": self.ssm_d_conv,
            "use_subbeat_skip": self.use_subbeat_skip,
            "subbeat_skip_multiscale": self.subbeat_skip_multiscale,
            "subbeat_skip_film": self.subbeat_skip_film,
            **self._common_model_config(),
        }
        if self.self_cond_prob > 0.0:
            cfg["self_cond_prob"] = self.self_cond_prob
            cfg["self_cond_dropout"] = self.self_cond_dropout
            if self.self_cond_mask_top_ratio > 0.0:
                cfg["self_cond_mask_top_ratio"] = self.self_cond_mask_top_ratio
        return cfg


ARCH_REGISTRY: dict[str, type[_BaseStage1PlacementModel]] = {
    ARCH_ITGPT_V2: ItgptPlacementV2,
    ARCH_SUBBEAT_UNET_BIGRU: Stage1SubBeatUNetBiGRU,
    ARCH_CONFORMER: Stage1Conformer,
    ARCH_BIGLA_CONFORMER: Stage1BiGLAConformer,
    ARCH_DELTANET_CONFORMER: Stage1DeltaConformer,
    ARCH_UNET_BIGLA: Stage1HybridUNetBiGLA,
    ARCH_UNET_DELTANET: Stage1HybridUNetDeltaNet,
    ARCH_STAGE1_AXIAL_2D: Stage1Axial2DNet,
    ARCH_STAGE1_SELECTIVE_SSM: Stage1SelectiveSSM,
}
STAGE1_ARCH_FAMILIES = ARCH_REGISTRY


def build_arch_model(arch: str, **kwargs: object) -> _BaseStage1PlacementModel:
    """Instantiate one of the Stage-1 architecture families by name.

    Args:
        arch: Architecture name from :data:`SUPPORTED_ARCHES`.
        **kwargs: Constructor keyword arguments forwarded to the model class.

    Returns:
        Instantiated model sharing the Stage-1 placement contract.

    Raises:
        ValueError: If ``arch`` is not in :data:`SUPPORTED_ARCHES`.
    """
    cls = ARCH_REGISTRY.get(str(arch))
    if cls is None:
        raise ValueError(
            f"Unsupported Stage-1 arch {arch!r}; expected one of {SUPPORTED_ARCHES}"
        )
    return cls(**kwargs)  # type: ignore[arg-type]
