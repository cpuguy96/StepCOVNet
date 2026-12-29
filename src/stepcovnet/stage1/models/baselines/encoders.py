"""Beat frontend encoders, condition projections, and heads for ITGPT placement."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.nn import norms as nn_norms
from stepcovnet.stage1 import constants
from stepcovnet.stage1.models.baselines import transformer


def _fp32_linear(x: torch.Tensor, layer: nn.Linear) -> torch.Tensor:
    """Apply ``layer`` strictly in float32 even inside an autocast context."""
    dev_type = (
        x.device.type if x.device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        return nn_func.linear(
            x.float(),
            layer.weight.float(),
            layer.bias.float() if layer.bias is not None else None,
        )


class ItgptBeatCNNEncoder(nn.Module):
    """ITGPT ``BeatCNNEncoder`` on ``(32, 80, 3)`` log-mel beats.

    Accepts channels-last ``(BT, 32, 80, 3)`` to match
    :class:`stepcovnet.slot48.datasets.DdclChart` directly, permutes internally
    for PyTorch ``Conv2d``, and permutes back before flattening in channels-last
    order for ``proj0``.

    Args:
        d_model: Projected output width.
        hidden: Base convolution channels.
    """

    def __init__(self, d_model: int, hidden: int = constants.CNN_HIDDEN) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.conv0 = nn.Conv2d(constants.N_CHANNELS, self.hidden, kernel_size=(7, 3))
        self.conv1 = nn.Conv2d(
            self.hidden,
            self.hidden,
            kernel_size=(3, 3),
            stride=(1, 3),
            padding=(1, 0),
        )
        self.conv2 = nn.Conv2d(self.hidden, self.hidden * 2, kernel_size=(3, 3))
        self.conv3 = nn.Conv2d(
            self.hidden * 2,
            self.hidden * 2,
            kernel_size=(3, 3),
            stride=(1, 3),
            padding=(1, 0),
        )
        self.proj0 = nn.Linear(self.hidden * 16, self.hidden * 16)
        self.proj1 = nn.Linear(self.hidden * 16, d_model)
        for layer in (
            self.conv0,
            self.conv1,
            self.conv2,
            self.conv3,
            self.proj0,
            self.proj1,
        ):
            transformer._init_linear_or_conv(layer)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode each beat spectrogram.

        Args:
            inputs: ``(batch * beats, 32, 80, 3)``.

        Returns:
            ``(batch * beats, 24, d_model)``.
        """
        hidden = inputs.permute(0, 3, 1, 2).contiguous()
        hidden = nn_func.gelu(self.conv0(hidden))
        hidden = nn_func.gelu(self.conv1(hidden))
        hidden = nn_func.gelu(self.conv2(hidden))
        hidden = nn_func.gelu(self.conv3(hidden))
        # Permute (BT, 2H, 24, 8) -> (BT, 24, 8, 2H) for channels-last flatten.
        hidden = hidden.permute(0, 2, 3, 1).contiguous()
        hidden = hidden.reshape(-1, constants.CNN_FRAMES_OUT, self.hidden * 16)
        return self.proj1(nn_func.gelu(self.proj0(hidden)))


class ItgptBeatMertEncoder(nn.Module):
    """Beat-aligned MERT encoder producing ``(batch * beats, 24, d_model)``.

    Args:
        feature_dim: Per-frame MERT width (e.g. 1024).
        d_model: Projected width.
        dropout_rate: Dropout after the first linear projection.
        n_mert_layers: Stacked MERT layer count (``1`` disables layer mixing).
        mert_time_mask_max_frames: SpecAugment maximum contiguous MERT frames
            zeroed per beat during training (``0`` disables time masking).
        mert_channel_dropout: Channel-wise dropout probability across the MERT
            feature axis per beat during training (``0.0`` disables).
        mert_time_mask_preserve_downbeat: If True, sample time-mask starts in
            ``[1, n_frames)`` so frame ``0`` (beat downbeat) is never zeroed.
        secondary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a second SSL backbone (e.g. MuQ fused
            early with MERT; ``0`` disables Dual-SSL fusion for bit-exact
            single-SSL compatibility).
        tertiary_feature_dim: Optional trailing slice width within
            ``feature_dim`` belonging to a third SSL backbone (e.g. OMAR-RQ
            fused early with MERT and MuQ; ``0`` disables Tri-SSL fusion).
        use_frame_ssl_attention: If True and ``n_mert_layers > 1``, compute
            per-frame layer attention over 4D ``(N, F, L, D)`` SSL features via
            ``softmax(layer_logits + layer_gate(layer_norm(mean_L)))`` with a
            zero-initialized ``layer_gate`` (exact step-0 parity with static
            ``layer_logits``).
    """

    def __init__(
        self,
        feature_dim: int,
        d_model: int,
        dropout_rate: float = constants.DROPOUT_RATE,
        n_mert_layers: int = 1,
        mert_time_mask_max_frames: int = 0,
        mert_channel_dropout: float = 0.0,
        mert_time_mask_preserve_downbeat: bool = False,
        secondary_feature_dim: int = 0,
        tertiary_feature_dim: int = 0,
        use_frame_ssl_attention: bool = False,
        fp32_autocast_heads: bool = False,
    ) -> None:
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.d_model = int(d_model)
        self.dropout_rate = float(dropout_rate)
        self.n_mert_layers = int(n_mert_layers)
        self.mert_time_mask_max_frames = int(mert_time_mask_max_frames)
        self.mert_channel_dropout = float(mert_channel_dropout)
        if not 0.0 <= self.mert_channel_dropout < 1.0:
            raise ValueError(
                "mert_channel_dropout must be in [0, 1), got "
                f"{self.mert_channel_dropout}"
            )
        self.mert_time_mask_preserve_downbeat = bool(mert_time_mask_preserve_downbeat)
        self.secondary_feature_dim = int(secondary_feature_dim)
        self.tertiary_feature_dim = int(tertiary_feature_dim)
        if self.secondary_feature_dim < 0:
            raise ValueError(
                f"secondary_feature_dim must be >= 0, got {self.secondary_feature_dim}"
            )
        if self.tertiary_feature_dim < 0:
            raise ValueError(
                f"tertiary_feature_dim must be >= 0, got {self.tertiary_feature_dim}"
            )
        if self.tertiary_feature_dim > 0 and self.secondary_feature_dim <= 0:
            raise ValueError(
                "tertiary_feature_dim > 0 requires secondary_feature_dim > 0"
            )
        if self.secondary_feature_dim + self.tertiary_feature_dim >= self.feature_dim:
            raise ValueError(
                f"secondary_feature_dim + tertiary_feature_dim "
                f"({self.secondary_feature_dim + self.tertiary_feature_dim}) must be < "
                f"feature_dim ({self.feature_dim})"
            )
        self.primary_feature_dim = (
            self.feature_dim - self.secondary_feature_dim - self.tertiary_feature_dim
        )
        self.use_frame_ssl_attention = bool(use_frame_ssl_attention)
        self.fp32_autocast_heads = bool(fp32_autocast_heads)
        if self.n_mert_layers > 1:
            self.layer_logits: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.n_mert_layers, dtype=torch.float32)
            )
        else:
            self.register_parameter("layer_logits", None)
        self.norm = transformer.ItgptRmsNorm(self.primary_feature_dim)
        self.proj0 = nn.Linear(self.primary_feature_dim, self.d_model)
        self.sec_norm: transformer.ItgptRmsNorm | None = None
        self.sec_proj0: nn.Linear | None = None
        self.fusion_gate: nn.Linear | None = None
        self.tert_norm: transformer.ItgptRmsNorm | None = None
        self.tert_proj0: nn.Linear | None = None
        self.tri_fusion_gate: nn.Linear | None = None
        if self.secondary_feature_dim > 0:
            self.sec_norm = transformer.ItgptRmsNorm(self.secondary_feature_dim)
            self.sec_proj0 = nn.Linear(self.secondary_feature_dim, self.d_model)
            transformer._init_linear_or_conv(self.sec_proj0)
            if self.tertiary_feature_dim > 0:
                self.tert_norm = transformer.ItgptRmsNorm(self.tertiary_feature_dim)
                self.tert_proj0 = nn.Linear(self.tertiary_feature_dim, self.d_model)
                self.tri_fusion_gate = nn.Linear(self.feature_dim, 3 * self.d_model)
                transformer._init_linear_or_conv(self.tert_proj0)
                transformer._init_linear_or_conv(self.tri_fusion_gate)
                assert self.tri_fusion_gate.bias is not None
                nn.init.zeros_(self.tri_fusion_gate.bias)
            else:
                self.fusion_gate = nn.Linear(self.feature_dim, self.d_model)
                transformer._init_linear_or_conv(self.fusion_gate)
                assert self.fusion_gate.bias is not None
                nn.init.zeros_(self.fusion_gate.bias)
        self.drop = nn.Dropout(self.dropout_rate)
        self.conv = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1)
        self.proj1 = nn.Linear(self.d_model, self.d_model)
        for layer in (self.proj0, self.conv, self.proj1):
            transformer._init_linear_or_conv(layer)
        self.layer_norm: nn.LayerNorm | None = None
        self.layer_gate: nn.Linear | None = None
        if self.use_frame_ssl_attention and self.n_mert_layers > 1:
            self.layer_norm = nn.LayerNorm(
                self.primary_feature_dim, elementwise_affine=False
            )
            self.layer_gate = nn.Linear(self.primary_feature_dim, self.n_mert_layers)
            nn.init.zeros_(self.layer_gate.weight)
            assert self.layer_gate.bias is not None
            nn.init.zeros_(self.layer_gate.bias)

    def _sample_time_mask(self, hidden: torch.Tensor) -> torch.Tensor | None:
        """Sample contiguous beat-frame SpecAugment keep mask ``(N, L, 1)``."""
        if not self.training or self.mert_time_mask_max_frames <= 0:
            return None
        n_items = hidden.shape[0]
        n_frames = hidden.shape[1]
        start_low = 1 if self.mert_time_mask_preserve_downbeat and n_frames > 1 else 0
        max_w = min(self.mert_time_mask_max_frames, n_frames - start_low)
        widths = torch.randint(0, max_w + 1, (n_items, 1), device=hidden.device)
        starts = torch.randint(start_low, n_frames, (n_items, 1), device=hidden.device)
        pos = torch.arange(n_frames, device=hidden.device).unsqueeze(0)
        time_keep = (pos < starts) | (pos >= (starts + widths))
        return time_keep.unsqueeze(-1).to(hidden.dtype)

    def _reduce_ssl_layers(self, hidden_4d: torch.Tensor) -> torch.Tensor:
        """Reduce ``(N, F, L, D)`` SSL layers via frame attention or static weights."""
        assert self.layer_logits is not None
        if self.layer_gate is not None and self.layer_norm is not None:
            prim_mean = hidden_4d[..., : self.primary_feature_dim].mean(dim=-2).float()
            normed = self.layer_norm(prim_mean)
            if self.fp32_autocast_heads:
                gate_logits = _fp32_linear(normed, self.layer_gate)
            else:
                gate_logits = nn_func.linear(
                    normed,
                    self.layer_gate.weight.float(),
                    self.layer_gate.bias.float()
                    if self.layer_gate.bias is not None
                    else None,
                )
            attn = torch.softmax(
                self.layer_logits.float().view(1, 1, self.n_mert_layers) + gate_logits,
                dim=-1,
            )
            return torch.sum(
                hidden_4d * attn.to(hidden_4d.dtype).unsqueeze(-1),
                dim=-2,
            )
        weights = torch.softmax(self.layer_logits.float(), dim=0).to(hidden_4d.dtype)
        return torch.sum(
            hidden_4d * weights.view(1, 1, self.n_mert_layers, 1),
            dim=-2,
        )

    def _ssl_norm_drop_linear(
        self,
        x: torch.Tensor,
        norm: transformer.ItgptRmsNorm,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        time_keep: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply zero-grounded unit RMSNorm, SSL dropout, and linear with folded scale.

        Folding ``norm.scale * (1 / keep_prob)`` into the small ``(M, D)`` linear
        weight eliminates per-element scale/div ops on ``(N, F, D)`` SSL tensors,
        shrinks ``dL/dscale`` reduction by ``~N*F/M``, and moves ``time_keep`` onto
        the linear output (preserving bias semantics) so Inductor does not fuse
        ``arange``/``bitwise_or`` into the large RMSNorm reduction kernel.

        Args:
            x: Raw SSL stream tensor of shape ``(..., D)``.
            norm: Per-stream ``ItgptRmsNorm`` providing ``scale`` and ``epsilon``.
            weight: Linear projection weight of shape ``(M, D)``.
            bias: Optional linear bias of shape ``(M,)``.
            time_keep: Optional SpecAugment frame mask of shape ``(N, F, 1)``.

        Returns:
            Projected tensor of shape ``(..., M)`` in the linear output dtype.
        """
        x_hat = nn_norms.unit_rms_norm(x, norm.epsilon)
        inv_keep = 1.0
        if self.training and self.mert_channel_dropout > 0.0:
            keep_prob = 1.0 - self.mert_channel_dropout
            chan_keep = (
                torch.rand(
                    (x.shape[0], 1, x.shape[2]),
                    device=x.device,
                    dtype=torch.float32,
                )
                < keep_prob
            ).to(x_hat.dtype)
            x_hat = x_hat * chan_keep
            inv_keep = 1.0 / keep_prob
        # Fold norm.scale * inv_keep in fp32 and keep w_eff in weight.dtype so
        # autocast chooses bf16/fp16 for the matmul and dL/dscale always reduces
        # in fp32 (preventing fp16 GradScaler overflow and bf16 double-rounding).
        scale_eff = norm.scale.float() * inv_keep
        w_eff = (weight.float() * scale_eff).to(weight.dtype)
        if time_keep is not None:
            out = nn_func.linear(x_hat, w_eff, None)
            out = out * time_keep.to(dtype=out.dtype)
            return out if bias is None else out + bias.to(dtype=out.dtype)
        return nn_func.linear(x_hat, w_eff, bias)

    def _fuse_dual_ssl(self, x_prim: torch.Tensor, x_sec: torch.Tensor) -> torch.Tensor:
        """Normalize, optionally mask, and gated-fuse primary and secondary SSL."""
        assert self.sec_norm is not None
        assert self.sec_proj0 is not None
        assert self.fusion_gate is not None
        time_keep = self._sample_time_mask(x_prim) if self.training else None
        # Fuse proj0 + gate slice per stream to eliminate the full-size
        # torch.cat([x_prim, x_sec]) allocation (~805 MiB at B=4, T=1024, 48f fp16)
        # and halve HBM reads of both SSL tensors while preserving state_dict keys.
        d_p = self.primary_feature_dim
        w_p = torch.cat([self.proj0.weight, self.fusion_gate.weight[:, :d_p]], dim=0)
        b_p = (
            torch.cat([self.proj0.bias, self.fusion_gate.bias], dim=0)
            if self.proj0.bias is not None and self.fusion_gate.bias is not None
            else None
        )
        w_s = torch.cat(
            [self.sec_proj0.weight, self.fusion_gate.weight[:, d_p:]], dim=0
        )
        b_s = (
            torch.cat(
                [self.sec_proj0.bias, torch.zeros_like(self.fusion_gate.bias)], dim=0
            )
            if self.sec_proj0.bias is not None and self.fusion_gate.bias is not None
            else None
        )
        p_proj, g_p = self._ssl_norm_drop_linear(
            x_prim, self.norm, w_p, b_p, time_keep
        ).split([self.d_model, self.d_model], dim=-1)
        s_proj, g_s = self._ssl_norm_drop_linear(
            x_sec, self.sec_norm, w_s, b_s, time_keep
        ).split([self.d_model, self.d_model], dim=-1)
        gate = torch.sigmoid(g_p + g_s)
        fused = 2.0 * ((1.0 - gate) * p_proj + gate * s_proj)
        return self.drop(nn_func.gelu(fused))

    def _fuse_tri_ssl(
        self, x_prim: torch.Tensor, x_sec: torch.Tensor, x_tert: torch.Tensor
    ) -> torch.Tensor:
        """Normalize, optionally mask, and 3-way softmax-fuse Tri-SSL streams."""
        assert self.sec_norm is not None
        assert self.sec_proj0 is not None
        assert self.tert_norm is not None
        assert self.tert_proj0 is not None
        assert self.tri_fusion_gate is not None
        time_keep = self._sample_time_mask(x_prim) if self.training else None
        # Fuse proj0 + gate slice per stream to eliminate the full-size
        # torch.cat([x_prim, x_sec, x_tert]) allocation (~1.2 GiB fp16 on Tri-SSL).
        d_p = self.primary_feature_dim
        d_s = self.secondary_feature_dim
        d_g = 3 * self.d_model
        gate_w = self.tri_fusion_gate.weight
        gate_b = self.tri_fusion_gate.bias
        w_p = torch.cat([self.proj0.weight, gate_w[:, :d_p]], dim=0)
        w_s = torch.cat([self.sec_proj0.weight, gate_w[:, d_p : d_p + d_s]], dim=0)
        w_t = torch.cat([self.tert_proj0.weight, gate_w[:, d_p + d_s :]], dim=0)
        b_p = (
            torch.cat([self.proj0.bias, gate_b], dim=0)
            if self.proj0.bias is not None and gate_b is not None
            else None
        )
        b_s = (
            torch.cat([self.sec_proj0.bias, torch.zeros_like(gate_b)], dim=0)
            if self.sec_proj0.bias is not None and gate_b is not None
            else None
        )
        b_t = (
            torch.cat([self.tert_proj0.bias, torch.zeros_like(gate_b)], dim=0)
            if self.tert_proj0.bias is not None and gate_b is not None
            else None
        )
        p_proj, g_p = self._ssl_norm_drop_linear(
            x_prim, self.norm, w_p, b_p, time_keep
        ).split([self.d_model, d_g], dim=-1)
        s_proj, g_s = self._ssl_norm_drop_linear(
            x_sec, self.sec_norm, w_s, b_s, time_keep
        ).split([self.d_model, d_g], dim=-1)
        t_proj, g_t = self._ssl_norm_drop_linear(
            x_tert, self.tert_norm, w_t, b_t, time_keep
        ).split([self.d_model, d_g], dim=-1)
        gate_logits = g_p + g_s + g_t
        gates = torch.softmax(
            gate_logits.view(*x_prim.shape[:-1], 3, self.d_model), dim=-2
        )
        fused = 3.0 * (
            gates[..., 0, :] * p_proj
            + gates[..., 1, :] * s_proj
            + gates[..., 2, :] * t_proj
        )
        return self.drop(nn_func.gelu(fused))

    def _forward_chunk(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode one slice of beat rows through SSL fusion and beat conv."""
        hidden = inputs
        if (
            self.n_mert_layers > 1
            and self.layer_logits is not None
            and self.secondary_feature_dim > 0
            and self.sec_norm is not None
            and self.sec_proj0 is not None
            and hidden.ndim == 3
            and hidden.shape[-1]
            == self.n_mert_layers * self.primary_feature_dim
            + self.secondary_feature_dim
            + self.tertiary_feature_dim
        ):
            if (
                self.tertiary_feature_dim > 0
                and self.tert_norm is not None
                and self.tert_proj0 is not None
                and self.tri_fusion_gate is not None
            ):
                x_prim_flat, x_sec, x_tert = torch.split(
                    hidden,
                    [
                        self.n_mert_layers * self.primary_feature_dim,
                        self.secondary_feature_dim,
                        self.tertiary_feature_dim,
                    ],
                    dim=-1,
                )
                x_prim = self._reduce_ssl_layers(
                    x_prim_flat.reshape(
                        hidden.shape[0],
                        hidden.shape[1],
                        self.n_mert_layers,
                        self.primary_feature_dim,
                    )
                )
                hidden = self._fuse_tri_ssl(x_prim, x_sec, x_tert)
            else:
                x_prim_flat, x_sec = torch.split(
                    hidden,
                    [
                        self.n_mert_layers * self.primary_feature_dim,
                        self.secondary_feature_dim,
                    ],
                    dim=-1,
                )
                x_prim = self._reduce_ssl_layers(
                    x_prim_flat.reshape(
                        hidden.shape[0],
                        hidden.shape[1],
                        self.n_mert_layers,
                        self.primary_feature_dim,
                    )
                )
                hidden = self._fuse_dual_ssl(x_prim, x_sec)
        else:
            if (
                self.n_mert_layers > 1
                and self.layer_logits is not None
                and hidden.ndim == 4
            ):
                hidden = self._reduce_ssl_layers(hidden)
            if (
                self.tertiary_feature_dim > 0
                and self.sec_norm is not None
                and self.sec_proj0 is not None
                and self.tert_norm is not None
                and self.tert_proj0 is not None
                and self.tri_fusion_gate is not None
            ):
                x_prim, x_sec, x_tert = torch.split(
                    hidden,
                    [
                        self.primary_feature_dim,
                        self.secondary_feature_dim,
                        self.tertiary_feature_dim,
                    ],
                    dim=-1,
                )
                hidden = self._fuse_tri_ssl(x_prim, x_sec, x_tert)
            elif (
                self.secondary_feature_dim > 0
                and self.sec_norm is not None
                and self.sec_proj0 is not None
                and self.fusion_gate is not None
            ):
                x_prim, x_sec = torch.split(
                    hidden,
                    [self.primary_feature_dim, self.secondary_feature_dim],
                    dim=-1,
                )
                hidden = self._fuse_dual_ssl(x_prim, x_sec)
            else:
                time_keep = self._sample_time_mask(hidden) if self.training else None
                hidden = self._ssl_norm_drop_linear(
                    hidden,
                    self.norm,
                    self.proj0.weight,
                    self.proj0.bias,
                    time_keep,
                )
                hidden = self.drop(nn_func.gelu(hidden))
        hidden = nn_func.gelu(self.conv(hidden.transpose(1, 2))).transpose(1, 2)
        return self.proj1(hidden)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Encode each beat's MERT or Dual-SSL frame sequence.

        Args:
            inputs: ``(N, F, feature_dim)`` when ``n_mert_layers == 1``,
                ``(N, F, n_mert_layers, feature_dim)`` when ``n_mert_layers > 1``,
                or packed 3D ``(N, F, n_mert_layers * primary_feature_dim +
                secondary_feature_dim)`` for 4D primary + 3D secondary Dual-SSL.

        Returns:
            ``(N, F, d_model)``.
        """
        n_rows = int(inputs.shape[0])
        # Beats are independent here (conv/norm operate only over F and C), so
        # inference on long songs chunks along N to avoid huge peak intermediates.
        if (
            not self.training
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
            and not runtime.is_tpu_device(inputs.device)
            and inputs.device.type == "cuda"
            and n_rows > 256
        ):
            chunk_rows = 256
            return torch.cat(
                [
                    self._forward_chunk(inputs[start : start + chunk_rows])
                    for start in range(0, n_rows, chunk_rows)
                ],
                dim=0,
            )
        return self._forward_chunk(inputs)


class ItgptConvHead(nn.Module):
    """ITGPT ``ConvHead`` residual depthwise/pointwise conv over beats.

    Args:
        d_model: Channel width.
        dropout: Dropout after the pointwise conv.
    """

    def __init__(self, d_model: int, dropout: float) -> None:
        super().__init__()
        self.norm = transformer.ItgptRmsNorm(d_model)
        self.dw = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=3,
            padding=1,
            groups=d_model,
        )
        self.pw = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.drop = nn.Dropout(dropout)
        transformer._init_linear_or_conv(self.dw)
        transformer._init_linear_or_conv(self.pw)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Add a local depthwise/pointwise conv residual.

        Args:
            inputs: ``(batch, beats, d_model)``.

        Returns:
            Same shape as ``inputs``.
        """
        hidden = self.norm(inputs).transpose(1, 2)
        hidden = self.pw(nn_func.gelu(self.dw(hidden))).transpose(1, 2)
        return inputs + self.drop(hidden)


class ItgptConditionProj(nn.Module):
    """Min-max normalize a scalar and map to a condition token.

    Args:
        d_model: Token width.
        min_val: Lower clip bound.
        max_val: Upper clip bound.
    """

    def __init__(self, d_model: int, min_val: float, max_val: float) -> None:
        super().__init__()
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        self.dense0 = nn.Linear(1, d_model // 2)
        self.dense1 = nn.Linear(d_model // 2, d_model)
        transformer._init_linear_or_conv(self.dense0)
        transformer._init_linear_or_conv(self.dense1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Project ``(batch, 1)`` to ``(batch, 1, d_model)``.

        Args:
            inputs: Scalar condition per chart.

        Returns:
            Token sequence of length 1.
        """
        scaled = torch.clamp(
            (inputs - self.min_val) / (self.max_val - self.min_val),
            0.0,
            1.0,
        )
        return self.dense1(nn_func.gelu(self.dense0(scaled))).unsqueeze(1)


class ItgptBeatAuxHead(nn.Module):
    """Auxiliary per-beat activity/density head with zero-init slot modulation.

    Predicts per-beat activity logits and ``log1p(step_count)`` from
    post-``conv_head`` beat representations while adding a zero-initialized
    residual logit modulation into the 48 slot logits so step-0 output matches
    the baseline exactly.

    Args:
        d_model: Incoming beat feature width.
        n_slots: Number of intra-beat slots (default 48).
        hidden_dim: Optional hidden width (defaults to ``max(32, d_model // 2)``).

    Raises:
        ValueError: If dimensions are non-positive.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = constants.N_SLOTS,
        *,
        hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_slots < 1:
            raise ValueError(f"n_slots must be positive, got {n_slots}")
        resolved_hidden = (
            max(32, int(d_model) // 2) if hidden_dim is None else int(hidden_dim)
        )
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be positive, got {resolved_hidden}")
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.hidden_dim = resolved_hidden
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.hidden = nn.Linear(self.d_model, self.hidden_dim)
        self.aux_proj = nn.Linear(self.hidden_dim, 2)
        self.gate_proj = nn.Linear(self.hidden_dim, self.n_slots)
        transformer._init_linear_or_conv(self.hidden)
        transformer._init_linear_or_conv(self.aux_proj)
        nn.init.zeros_(self.gate_proj.weight)
        nn.init.zeros_(self.gate_proj.bias)

    def forward(
        self, global_h: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute beat auxiliary predictions and zero-init slot residual.

        Args:
            global_h: Post-``conv_head`` beat features ``(B, T, d_model)``.

        Returns:
            Tuple ``(beat_active_logit, beat_count_pred, slot_delta)`` in
            float32 with shapes ``(B, T)``, ``(B, T)``, and ``(B, T, n_slots)``.
        """
        feat = nn_func.gelu(self.hidden(self.norm(global_h)))
        aux = _fp32_linear(feat, self.aux_proj)
        slot_delta = _fp32_linear(feat, self.gate_proj)
        return aux[..., 0], aux[..., 1], slot_delta


class ItgptHoldEventHead(nn.Module):
    """Auxiliary 48-slot hold-start and hold-end head with zero-init residual.

    Predicts per-slot ``hold_start`` (``2``) and ``hold_end`` (``3``) logits
    from post-``conv_head`` beat representations while adding a
    zero-initialized residual logit modulation into the main 48-slot logits so
    step-0 output matches checkpoints without this head exactly.

    Args:
        d_model: Incoming beat feature width.
        n_slots: Number of intra-beat slots (default 48).
        hidden_dim: Optional hidden width (defaults to ``max(32, d_model // 2)``).

    Raises:
        ValueError: If dimensions are non-positive.
    """

    def __init__(
        self,
        d_model: int,
        n_slots: int = constants.N_SLOTS,
        *,
        hidden_dim: int | None = None,
        temporal_conv: bool = False,
        prior_bias: float = -4.5,
        active_hold_head: bool = False,
        active_prior_bias: float = -2.0,
        jump_head: bool = False,
        jump_prior_bias: float = -4.5,
    ) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be positive, got {d_model}")
        if n_slots < 1:
            raise ValueError(f"n_slots must be positive, got {n_slots}")
        resolved_hidden = (
            max(32, int(d_model) // 2) if hidden_dim is None else int(hidden_dim)
        )
        if resolved_hidden < 1:
            raise ValueError(f"hidden_dim must be positive, got {resolved_hidden}")
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.hidden_dim = resolved_hidden
        self.temporal_conv_enabled = bool(temporal_conv)
        self.active_hold_head_enabled = bool(active_hold_head)
        self.jump_head_enabled = bool(jump_head)
        self.norm = transformer.ItgptRmsNorm(self.d_model)
        self.proj = nn.Linear(self.d_model, self.hidden_dim)
        self.temporal_conv: nn.Conv1d | None = (
            nn.Conv1d(
                self.hidden_dim,
                self.hidden_dim,
                kernel_size=7,
                padding=3,
                groups=self.hidden_dim,
            )
            if self.temporal_conv_enabled
            else None
        )
        self.temporal_norm: transformer.ItgptRmsNorm | None = (
            transformer.ItgptRmsNorm(self.hidden_dim)
            if self.temporal_conv_enabled
            else None
        )
        self.hold_start_head = nn.Linear(self.hidden_dim, self.n_slots)
        self.hold_end_head = nn.Linear(self.hidden_dim, self.n_slots)
        self.slot_mod = nn.Linear(self.hidden_dim, self.n_slots)
        self.active_hold_head: nn.Linear | None = None
        self.active_suppress_gate: nn.Linear | None = None
        self.release_boost_gate: nn.Linear | None = None
        self.jump_head: nn.Linear | None = None
        if self.active_hold_head_enabled:
            self.active_hold_head = nn.Linear(self.hidden_dim, self.n_slots)
            self.active_suppress_gate = nn.Linear(self.hidden_dim, self.n_slots)
            self.release_boost_gate = nn.Linear(self.hidden_dim, self.n_slots)
        if self.jump_head_enabled:
            self.jump_head = nn.Linear(self.hidden_dim, self.n_slots)
        transformer._init_linear_or_conv(self.proj)
        if self.temporal_conv is not None:
            transformer._init_linear_or_conv(self.temporal_conv)
        transformer._init_linear_or_conv(self.hold_start_head)
        transformer._init_linear_or_conv(self.hold_end_head)
        assert self.hold_start_head.bias is not None
        nn.init.constant_(self.hold_start_head.bias, float(prior_bias))
        assert self.hold_end_head.bias is not None
        nn.init.constant_(self.hold_end_head.bias, float(prior_bias))
        nn.init.zeros_(self.slot_mod.weight)
        nn.init.zeros_(self.slot_mod.bias)
        if (
            self.active_hold_head is not None
            and self.active_suppress_gate is not None
            and self.release_boost_gate is not None
        ):
            transformer._init_linear_or_conv(self.active_hold_head)
            assert self.active_hold_head.bias is not None
            nn.init.constant_(self.active_hold_head.bias, float(active_prior_bias))
            nn.init.zeros_(self.active_suppress_gate.weight)
            nn.init.zeros_(self.active_suppress_gate.bias)
            nn.init.zeros_(self.release_boost_gate.weight)
            nn.init.zeros_(self.release_boost_gate.bias)
        if self.jump_head is not None:
            transformer._init_linear_or_conv(self.jump_head)
            assert self.jump_head.bias is not None
            nn.init.constant_(self.jump_head.bias, float(jump_prior_bias))
        self._compiled_forward_full: Any = None
        self._compiled_forward_all: Any = None

    def _forward_all_impl(
        self,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        feat = nn_func.gelu(self.proj(self.norm(global_h)))
        m_beat: torch.Tensor | None = None
        if beat_mask is not None:
            m_beat = beat_mask.to(dtype=feat.dtype).unsqueeze(-1)
            feat = feat * m_beat
        if self.temporal_conv is not None and self.temporal_norm is not None:
            conv_in = feat
            k = int(self.temporal_conv.kernel_size[0])
            pad = int(self.temporal_conv.padding[0])
            seq_len = int(conv_in.shape[1])
            xp = nn_func.pad(conv_in, (0, 0, pad, pad))
            w = self.temporal_conv.weight.squeeze(1).to(dtype=conv_in.dtype)
            conv_out = xp[:, :seq_len] * w[:, 0]
            for idx in range(1, k):
                conv_out = conv_out + xp[:, idx : idx + seq_len] * w[:, idx]
            if self.temporal_conv.bias is not None:
                conv_out = conv_out + self.temporal_conv.bias.to(dtype=conv_in.dtype)
            if m_beat is not None:
                conv_out = conv_out * m_beat
            feat = feat + nn_func.gelu(self.temporal_norm(conv_out))
            if m_beat is not None:
                feat = feat * m_beat
        dev_type = (
            feat.device.type
            if feat.device.type in ("cuda", "cpu", "tpu", "xla")
            else "cpu"
        )
        with torch.amp.autocast(device_type=dev_type, enabled=False):
            feat_fp32 = feat.float()
            m_beat_f = (
                beat_mask.to(dtype=torch.float32).unsqueeze(-1)
                if beat_mask is not None
                else None
            )
            hs_logits = nn_func.linear(
                feat_fp32,
                self.hold_start_head.weight.float(),
                self.hold_start_head.bias.float()
                if self.hold_start_head.bias is not None
                else None,
            )
            he_logits = nn_func.linear(
                feat_fp32,
                self.hold_end_head.weight.float(),
                self.hold_end_head.bias.float()
                if self.hold_end_head.bias is not None
                else None,
            )
            slot_delta = nn_func.linear(
                feat_fp32,
                self.slot_mod.weight.float(),
                self.slot_mod.bias.float() if self.slot_mod.bias is not None else None,
            )
            active_logits: torch.Tensor | None = None
            if (
                self.active_hold_head is not None
                and self.active_suppress_gate is not None
                and self.release_boost_gate is not None
            ):
                active_logits = nn_func.linear(
                    feat_fp32,
                    self.active_hold_head.weight.float(),
                    self.active_hold_head.bias.float()
                    if self.active_hold_head.bias is not None
                    else None,
                )
                p_active = torch.sigmoid(active_logits)
                if m_beat_f is not None:
                    p_active = p_active * m_beat_f
                p_he = torch.sigmoid(he_logits)
                batch_size, n_beats, n_slots = p_active.shape
                flat_active = p_active.reshape(batch_size, n_beats * n_slots)
                flat_prev = nn_func.pad(flat_active[:, :-1], (1, 0), value=0.0)
                release_edge = nn_func.relu(flat_prev - flat_active).reshape(
                    batch_size, n_beats, n_slots
                )
                suppress_gate = nn_func.linear(
                    feat_fp32,
                    self.active_suppress_gate.weight.float(),
                    self.active_suppress_gate.bias.float()
                    if self.active_suppress_gate.bias is not None
                    else None,
                )
                release_gate = nn_func.linear(
                    feat_fp32,
                    self.release_boost_gate.weight.float(),
                    self.release_boost_gate.bias.float()
                    if self.release_boost_gate.bias is not None
                    else None,
                )
                slot_delta = (
                    slot_delta
                    - suppress_gate * p_active * (1.0 - p_he)
                    + release_gate * (p_he + release_edge)
                )
            if m_beat_f is not None:
                slot_delta = slot_delta * m_beat_f
            jump_logits: torch.Tensor | None = None
            if self.jump_head is not None:
                jump_logits = nn_func.linear(
                    feat_fp32,
                    self.jump_head.weight.float(),
                    self.jump_head.bias.float()
                    if self.jump_head.bias is not None
                    else None,
                )
        return hs_logits, he_logits, active_logits, jump_logits, slot_delta

    def _forward_full_impl(
        self,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        hs_logits, he_logits, active_logits, _jump_logits, slot_delta = (
            self._forward_all_impl(global_h, beat_mask=beat_mask)
        )
        return hs_logits, he_logits, active_logits, slot_delta

    def forward_all(
        self,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        """Compute hold-start, hold-end, optional active-hold/jump logits, and slot residual."""
        if self._compiled_forward_all is not None and not torch.compiler.is_compiling():
            runtime.mark_dynamic_dims(global_h, (0, 1))
            if beat_mask is not None:
                runtime.mark_dynamic_dims(beat_mask, (0, 1))
                return self._compiled_forward_all(global_h, beat_mask=beat_mask)
            return self._compiled_forward_all(global_h)
        return self._forward_all_impl(global_h, beat_mask=beat_mask)

    def forward_full(
        self,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor]:
        """Compute hold-start, hold-end, optional active-hold logits, and slot residual.

        When ``active_hold_head`` is enabled, predicts per-slot sustain-body
        occupancy ``active_hold_logits`` and injects two zero-initialized
        structured residuals into ``slot_delta``:
        - Interior suppression proportional to ``p_active * (1 - p_he)``.
        - Release-edge boost proportional to ``p_he + relu(p_active_prev - p_active)``
          across continuous beat boundaries.

        Args:
            global_h: Post-``conv_head`` beat features ``(B, T, d_model)``.
            beat_mask: Optional boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(hold_start_logits, hold_end_logits, active_hold_logits, slot_delta)``
            in float32 with shape ``(B, T, n_slots)`` (``active_hold_logits`` is
            ``None`` when ``active_hold_head`` is False).
        """
        if (
            self._compiled_forward_full is not None
            and not torch.compiler.is_compiling()
        ):
            runtime.mark_dynamic_dims(global_h, (0, 1))
            if beat_mask is not None:
                runtime.mark_dynamic_dims(beat_mask, (0, 1))
                return self._compiled_forward_full(global_h, beat_mask=beat_mask)
            return self._compiled_forward_full(global_h)
        return self._forward_full_impl(global_h, beat_mask=beat_mask)

    def forward(
        self,
        global_h: torch.Tensor,
        beat_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute hold-start/hold-end slot logits and zero-init residual.

        Args:
            global_h: Post-``conv_head`` beat features ``(B, T, d_model)``.
            beat_mask: Optional boolean valid-beat mask ``(B, T)``.

        Returns:
            Tuple ``(hold_start_logits, hold_end_logits, slot_delta)`` in
            float32 with shape ``(B, T, n_slots)``.
        """
        hs_logits, he_logits, _active_logits, slot_delta = self.forward_full(
            global_h, beat_mask=beat_mask
        )
        return hs_logits, he_logits, slot_delta


def forward_with_hold_probs(
    model: Any, inputs: dict[str, torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Run ``model.forward_with_aux`` and decode any/hold-start/hold-end probs."""
    logits, aux = model.forward_with_aux(inputs)
    probs = torch.sigmoid(logits)
    if aux is None or "hold_start_logits" not in aux:
        return probs, None, None
    return (
        probs,
        torch.sigmoid(aux["hold_start_logits"]),
        torch.sigmoid(aux["hold_end_logits"]),
    )
