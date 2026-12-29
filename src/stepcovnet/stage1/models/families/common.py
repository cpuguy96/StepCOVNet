"""Shared architecture constants, masking helpers, FiLM, DropPath, and dilated conv heads."""

from __future__ import annotations

from typing import cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer

init_linear_or_conv = pc.init_xavier_uniform
mark_dynamic_dims = runtime.mark_dynamic_dims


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


def fp32_linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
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


def depthwise_conv1d(conv: nn.Conv1d, x: torch.Tensor) -> torch.Tensor:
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
    if x.is_cuda and (
        x.dtype == torch.float16
        or (
            torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        )
    ):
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


def any_nonzero(x: torch.Tensor, *, start_dim: int = 2) -> torch.Tensor:
    """Return bool mask marking rows with any non-zero value from ``start_dim``.

    Mathematically equivalent to ``x.abs().amax(dim=tuple(range(start_dim, x.ndim))) > 0``
    for finite tensors while avoiding full-size ``abs()`` allocations
    (saving ~805 MiB at ``B=4, T=1024, 48f, D=2048`` fp16) and executing in
    one reduction pass (exact-zero preserving including ``-0.0``, NaN-propagating,
    CPU/CUDA/TPU-safe, and ``torch.compile``-safe).

    Args:
        x: Input tensor of any floating, integer, or bool dtype.
        start_dim: Leading dimension index to start reducing from (inclusive).

    Returns:
        Boolean tensor of shape ``x.shape[:start_dim]``.
    """
    out = x
    for _ in range(max(0, x.ndim - int(start_dim))):
        out = out.any(dim=-1)
    return out if out.dtype == torch.bool else out.ne(0)


def dilated_conv1d_last_channel(
    conv: nn.Conv1d,
    x: torch.Tensor,
) -> torch.Tensor:
    """Apply symmetric dilated ``nn.Conv1d`` along ``dim=1`` with channels last.

    Eliminates NLC-to-NCHW transposes and cuDNN ``conv1D_NCHW_wgrad_general``
    fallbacks while preserving exact ``state_dict`` keys and using GEMMs.

    Args:
        conv: Dense ``nn.Conv1d`` with ``groups == 1`` and ``stride == (1,)``.
        x: Channel-last tensor ``(B, L, C_in)``.

    Returns:
        Convolved tensor ``(B, L, C_out)`` matching ``x`` dtype.
    """
    k = int(conv.kernel_size[0])
    d = int(conv.dilation[0])
    pad = int(conv.padding[0])
    seq_len = int(x.shape[1])
    xp = nn_func.pad(x, (0, 0, pad, pad)) if pad > 0 else x
    w = conv.weight.to(dtype=x.dtype)
    acc = nn_func.linear(xp[:, :seq_len], w[:, :, 0])
    for idx in range(1, k):
        off = idx * d
        acc = acc + nn_func.linear(xp[:, off : off + seq_len], w[:, :, idx])
    if conv.bias is not None:
        acc = acc + conv.bias.to(dtype=x.dtype)
    return acc


def depthwise_conv_last_channel(
    conv: nn.Conv1d,
    x: torch.Tensor,
    *,
    causal: bool = False,
) -> torch.Tensor:
    """Apply dilated depthwise ``Conv1d`` along ``dim=1`` with channels last.

    Avoids NLC-to-NCHW transposes, PyTorch/cuDNN ``float16`` long-sequence
    ``cudaErrorIllegalAddress`` bugs, and ``depthwise_conv1d`` ``float32``
    round-trips while preserving exact ``state_dict`` keys and math parity.

    Args:
        conv: Depthwise ``nn.Conv1d`` with ``groups == in_channels == out_channels``
            and ``stride == (1,)``.
        x: Channel-last tensor ``(B, L, C)`` or ``(B, L, F, C)``.
        causal: If ``True``, apply left-only padding matching ``conv(x)[:, :L]``.

    Returns:
        Convolved tensor matching ``x`` shape and dtype.
    """
    k = int(conv.kernel_size[0])
    d = int(conv.dilation[0])
    pad = int(conv.padding[0])
    pad_right = 0 if causal else pad
    seq_len = int(x.shape[1])
    pad_spec = (0, 0, 0, 0, pad, pad_right) if x.ndim == 4 else (0, 0, pad, pad_right)
    xp = nn_func.pad(x, pad_spec)
    w = conv.weight.squeeze(1).to(dtype=x.dtype)
    acc = xp[:, :seq_len] * w[:, 0]
    for idx in range(1, k):
        off = idx * d
        acc = acc + xp[:, off : off + seq_len] * w[:, idx]
    if conv.bias is not None:
        acc = acc + conv.bias.to(dtype=x.dtype)
    return acc


def pool_subbeat_conv1d(
    h_sub: torch.Tensor,
    conv: nn.Conv1d,
    *,
    m_sub: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply non-overlapping ``k=stride=n_frames`` ``Conv1d`` pool via matmul.

    Mathematically identical to ``conv((h * m_sub).transpose(1, 2)).transpose(1, 2)``
    while preserving ``state_dict`` keys and avoiding both NCHW transposes and
    PyTorch's slow ``conv1D_NCHW_wgrad_general`` backward fallback.

    Args:
        h_sub: Sub-beat tensor ``(B, T, n_frames, D_in)`` or ``(B, T * n_frames, D_in)``.
        conv: Non-overlapping ``nn.Conv1d`` with ``kernel_size == stride == (n_frames,)``.
        m_sub: Optional mask broadcastable to ``h_sub``.

    Returns:
        Pooled beat tensor ``(B, T, D_out)``.
    """
    n_f = int(conv.kernel_size[0])
    d_out = int(conv.out_channels)
    d_in = int(conv.in_channels)
    h_masked = h_sub * m_sub if m_sub is not None else h_sub
    b = int(h_masked.shape[0])
    t = int(h_masked.shape[1]) if h_masked.ndim == 4 else int(h_masked.shape[1]) // n_f
    if int(conv.groups) == d_in and d_out == d_in:
        pool_w = conv.weight.squeeze(1).transpose(0, 1).to(dtype=h_masked.dtype)
        out = (h_masked.reshape(b, t, n_f, d_in) * pool_w).sum(dim=2)
        if conv.bias is not None:
            out = out + conv.bias.to(dtype=out.dtype)
        return out
    # conv.weight is (D_out, D_in, n_f); permute to (D_out, n_f, D_in) to match
    # frame-major flattened input (B, T, n_f * D_in).
    pool_w = conv.weight.permute(0, 2, 1).reshape(d_out, n_f * d_in).to(h_masked.dtype)
    bias = conv.bias.to(h_masked.dtype) if conv.bias is not None else None
    return nn_func.linear(h_masked.reshape(b, t, n_f * d_in), pool_w, bias)


def unpool_subbeat_conv_transpose1d(
    h: torch.Tensor,
    conv_t: nn.ConvTranspose1d,
    *,
    m_sub: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply non-overlapping ``k=stride=n_frames`` ``ConvTranspose1d`` via matmul.

    Mathematically identical to ``conv_t(h.transpose(1, 2)).transpose(1, 2) * m_sub``
    while preserving ``state_dict`` keys and avoiding both NCHW transposes and
    PyTorch's slower ``ConvTranspose1d`` backward path.

    Args:
        h: Input tensor ``(B, T, D_in)``.
        conv_t: Non-overlapping ``nn.ConvTranspose1d`` with
            ``kernel_size == stride == (n_frames,)`` and ``padding == (0,)``.
        m_sub: Optional output mask broadcastable to ``(B, T * n_frames, D_out)``.

    Returns:
        Upsampled tensor ``(B, T * n_frames, D_out)``.
    """
    n_f = int(conv_t.kernel_size[0])
    d_in = int(conv_t.in_channels)
    d_out = int(conv_t.out_channels)
    b, t, _ = h.shape
    # conv_t.weight has shape (D_in, D_out, n_f); reshape to (n_f * D_out, D_in).
    up_w = conv_t.weight.permute(2, 1, 0).reshape(n_f * d_out, d_in).to(h.dtype)
    bias = conv_t.bias.to(h.dtype) if conv_t.bias is not None else None
    out = nn_func.linear(h, up_w)
    if bias is not None:
        out = out.view(b, t, n_f, d_out) + bias
    out = out.reshape(b, t * n_f, d_out)
    if m_sub is not None:
        out = out * m_sub
    return out


def fused_cat_linear(
    first: torch.Tensor,
    second: torch.Tensor,
    layer: nn.Linear,
    *,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``layer(torch.cat([first, second], dim=-1))`` without allocating cat.

    Eliminates the full-size ``torch.cat`` forward activation (and its backward
    save) while preserving exact ``state_dict`` keys and numerical parity.

    Args:
        first: Leading feature tensor ``(..., D1)``.
        second: Trailing feature tensor ``(..., D2)``.
        layer: Linear layer with ``in_features == D1 + D2``.
        mask: Optional output mask broadcastable to ``(..., D_out)``.

    Returns:
        Projected tensor ``(..., D_out)``.
    """
    d1 = int(first.shape[-1])
    w_l, w_r = layer.weight.to(first.dtype).split((d1, int(second.shape[-1])), dim=1)
    bias = layer.bias.to(first.dtype) if layer.bias is not None else None
    out = nn_func.linear(first, w_l, bias) + nn_func.linear(second, w_r)
    if mask is not None:
        out = out * mask
    return out


def expand_beat_mask(beat_mask: torch.Tensor, factor: int) -> torch.Tensor:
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


def build_sdpa_mask(valid_mask: torch.Tensor) -> torch.Tensor:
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
        self._has_drop = bool(self.drop_prob > 0.0)
        # Non-persistent tensor buffer prevents torch.compile from guarding and
        # recompiling separate graphs for each per-layer stochastic depth rate.
        self.register_buffer(
            "_keep_prob",
            torch.tensor(1.0 - self.drop_prob, dtype=torch.float32),
            persistent=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply stochastic depth scaling during training.

        Args:
            x: Residual branch activation tensor ``(B, ...)``.

        Returns:
            Scaled residual tensor of the same shape as ``x``.
        """
        if not self.training or not self._has_drop:
            return x
        keep_prob = cast(torch.Tensor, self._keep_prob).to(
            device=x.device, dtype=torch.float32
        )
        shape = (int(x.shape[0]),) + (1,) * (x.ndim - 1)
        random_tensor = (
            torch.rand(shape, dtype=torch.float32, device=x.device) < keep_prob
        ).to(x.dtype) / keep_prob.to(x.dtype)
        return x * random_tensor


class ScalarCondEncoder(nn.Module):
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
                    init_linear_or_conv(layer)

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


class ZeroInitFiLM(nn.Module):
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


class MaskedDilatedConvBlock(nn.Module):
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
            init_linear_or_conv(layer)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Apply masked dilated residual convolution to ``(B, L, C)``.

        Args:
            x: Input sequence ``(B, L, C)``.
            mask: Float mask ``(B, L, 1)`` (1 on real frames, 0 on padded).

        Returns:
            Updated tensor ``(B, L, C)`` zeroed on padded positions.
        """
        m = mask.to(x.dtype)
        h = depthwise_conv_last_channel(self.dw, self.norm(x) * m) * m
        pw1_w = self.pw1.weight.squeeze(-1).to(dtype=h.dtype)
        pw2_w = self.pw2.weight.squeeze(-1).to(dtype=h.dtype)
        h = nn_func.linear(nn_func.gelu(nn_func.linear(h, pw1_w)), pw2_w)
        return (x + self.drop(h)) * m


class MaskedConvHead(nn.Module):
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
        init_linear_or_conv(self.dw)
        init_linear_or_conv(self.pw)

    def forward(self, inputs: torch.Tensor, beat_mask: torch.Tensor) -> torch.Tensor:
        """Add a masked local depthwise/pointwise conv residual.

        Args:
            inputs: Beat features ``(B, T, d_model)``.
            beat_mask: Boolean valid-beat mask ``(B, T)``.

        Returns:
            Masked beat features ``(B, T, d_model)``.
        """
        m = beat_mask.to(dtype=inputs.dtype).unsqueeze(-1)
        hidden = depthwise_conv_last_channel(self.dw, self.norm(inputs) * m) * m
        pw_w = self.pw.weight.squeeze(-1).to(dtype=hidden.dtype)
        hidden = nn_func.linear(nn_func.gelu(hidden), pw_w)
        return (inputs + self.drop(hidden)) * m


__all__ = [
    "init_linear_or_conv",
    "ARCH_ITGPT_V2",
    "ARCH_SUBBEAT_UNET_BIGRU",
    "ARCH_CONFORMER",
    "ARCH_BIGLA_CONFORMER",
    "ARCH_DELTANET_CONFORMER",
    "ARCH_UNET_BIGLA",
    "ARCH_UNET_DELTANET",
    "ARCH_STAGE1_AXIAL_2D",
    "ARCH_STAGE1_SELECTIVE_SSM",
    "SUPPORTED_ARCHES",
    "fp32_linear",
    "any_nonzero",
    "dilated_conv1d_last_channel",
    "depthwise_conv1d",
    "depthwise_conv_last_channel",
    "pool_subbeat_conv1d",
    "unpool_subbeat_conv_transpose1d",
    "fused_cat_linear",
    "expand_beat_mask",
    "build_sdpa_mask",
    "DropPath",
    "ScalarCondEncoder",
    "ZeroInitFiLM",
    "MaskedDilatedConvBlock",
    "MaskedConvHead",
]
