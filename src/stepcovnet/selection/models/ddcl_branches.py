"""DDCL per-step audio/future-rhythm branches and bidirectional audio-rhythm encoder."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.ddcl import models as ddcl_models
from stepcovnet.itgpt import transformer as itgpt_tx
from stepcovnet.selection import constants
from stepcovnet.selection.models.common import (
    _init_module,
    _match_audio_dtype,
    _run_lstm,
)
from stepcovnet.selection.models.itgpt_blocks import (
    _BucketedAuxEncoder,
    _FiLMTransformerBlock,
)


class _DdclStepMelBranch(nn.Module):
    """Two-layer ConvLSTM2d + frequency MaxPool branch for DDCL step selection.

    Args:
        filters: Two-element tuple of ConvLSTM output channels (paper: ``8, 16``).
    """

    def __init__(self, filters: tuple[int, int] = (8, 16)) -> None:
        super().__init__()
        f0, f1 = int(filters[0]), int(filters[1])
        self.convlstm0 = ddcl_models.ConvLSTM2d(
            constants.MEL_N_CHANNELS, f0, (3, 3), go_backwards=False
        )
        self.pool0 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        self.convlstm1 = ddcl_models.ConvLSTM2d(f0, f1, (3, 3), go_backwards=False)
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))

    def forward(self, audio_seq: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, K, win, 80, 3)`` into flattened last-step features.

        Args:
            audio_seq: Sequence of ``K`` step log-mel windows ``(B, K, W, 80, 3)``.

        Returns:
            Flattened final-timestep feature vector ``(B, D_branch)``.
        """
        b, k = int(audio_seq.shape[0]), int(audio_seq.shape[1])
        x = audio_seq.permute(0, 1, 4, 2, 3).contiguous()  # (B, K, 3, W, 80)
        x = self.convlstm0(x)
        c0, h0, w0 = int(x.shape[2]), int(x.shape[3]), int(x.shape[4])
        x = self.pool0(x.reshape(b * k, c0, h0, w0))
        x = x.reshape(b, k, c0, int(x.shape[2]), int(x.shape[3]))
        x = self.convlstm1(x)
        # Only need final timestep (target step t) after second ConvLSTM.
        last = self.pool1(x[:, -1])
        return last.reshape(b, -1)


class _DdclStepCnnEncoder(nn.Module):
    """Center-step Conv2D audio encoder recreating DDCL's ``DDC + CNN`` ablation.

    Args:
        out_channels: Channel sizes ``(c0, c1)`` for the two Conv2D layers.
    """

    def __init__(self, out_channels: tuple[int, int] = (16, 32)) -> None:
        super().__init__()
        c0, c1 = int(out_channels[0]), int(out_channels[1])
        self.conv0 = nn.Conv2d(constants.MEL_N_CHANNELS, c0, kernel_size=(3, 3))
        self.pool0 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        self.conv1 = nn.Conv2d(c0, c1, kernel_size=(3, 3))
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        _init_module(self.conv0)
        _init_module(self.conv1)

    def forward(self, center_window: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, win, 80, 3)`` into flattened feature vector ``(B, D)``.

        Args:
            center_window: Center-step mel window ``(B, win, 80, 3)``.

        Returns:
            Flattened CNN feature tensor ``(B, D)``.
        """
        x = center_window.permute(0, 3, 1, 2).contiguous()
        x = self.pool0(nn_func.leaky_relu(self.conv0(x), negative_slope=0.3))
        x = self.pool1(nn_func.leaky_relu(self.conv1(x), negative_slope=0.3))
        return x.reshape(int(x.shape[0]), -1)


class _DdclStepMertBranch(nn.Module):
    """Branched LSTM encoder over ``K`` step-aligned MERT windows ``(B, K, W, D)``.

    Splits each step's window into pre-onset and post-onset halves to preserve
    attack-vs-sustain cues critical for hold notes before running a 2-layer LSTM.

    Args:
        feature_dim: Per-frame MERT embedding dimension.
        hidden_dim: Hidden size of the branch LSTM.
        dropout: Dropout rate on projected MERT features and LSTM outputs.
    """

    def __init__(
        self,
        feature_dim: int,
        hidden_dim: int = 256,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.norm = itgpt_tx.ItgptRmsNorm(feature_dim)
        self.proj = nn.Linear(feature_dim * 2, hidden_dim)
        self.in_drop = nn.Dropout(float(dropout))
        self.lstm = nn.LSTM(
            hidden_dim,
            hidden_dim,
            num_layers=2,
            batch_first=True,
            dropout=float(dropout),
        )
        self.out_drop = nn.Dropout(float(dropout))
        _init_module(self.proj)

    def forward(self, audio_seq: torch.Tensor) -> torch.Tensor:
        """Pool pre/post halves of each step's MERT window and run a 2-layer LSTM.

        Supports both raw ``(B, K, W, D)`` step windows and pre-pooled
        ``(B, K, 2, D)`` ``[pre_mean, post_mean]`` tensors.

        Args:
            audio_seq: Step-aligned MERT windows ``(B, K, W, D)`` or pre-pooled
                ``(B, K, 2, D)``.

        Returns:
            Final LSTM hidden state ``(B, hidden_dim)``.
        """
        if audio_seq.size(2) == 2:
            pre_mean = audio_seq[:, :, 0, :]
            post_mean = audio_seq[:, :, 1, :]
        else:
            mid = audio_seq.size(2) // 2
            pre_mean = audio_seq[:, :, : mid + 1, :].mean(dim=2)
            post_mean = audio_seq[:, :, mid:, :].mean(dim=2)
        pooled = torch.cat([self.norm(pre_mean), self.norm(post_mean)], dim=-1)
        x = self.in_drop(nn_func.gelu(self.proj(pooled)))
        out, _ = _run_lstm(self.lstm, x)
        return self.out_drop(out[:, -1, :])


class _DdclFutureRhythmBranch(nn.Module):
    """LSTM encoder over ``K`` future placement rhythm steps ``[t+K-1 .. t]``.

    Args:
        in_dim: Number of rhythm scalar features per future step (``3``).
        hidden_dim: Hidden width of the future-rhythm branch.
        dropout: Dropout rate on projected features and LSTM output.
    """

    def __init__(
        self,
        in_dim: int = constants.DDCL_FUTURE_RHYTHM_DIM,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.proj = nn.Linear(int(in_dim), int(hidden_dim))
        self.in_drop = nn.Dropout(float(dropout))
        self.lstm = nn.LSTM(
            int(hidden_dim),
            int(hidden_dim),
            num_layers=1,
            batch_first=True,
        )
        self.out_drop = nn.Dropout(float(dropout))
        _init_module(self.proj)

    def forward(self, future_rhythm: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, K, 3)`` future rhythm scalars into ``(B, hidden_dim)``.

        Args:
            future_rhythm: Future rhythm sequence ``(B, K, 3)`` ending at step ``t``.

        Returns:
            Final LSTM hidden state ``(B, hidden_dim)``.
        """
        x = self.in_drop(nn_func.gelu(self.proj(future_rhythm.float())))
        out, _ = _run_lstm(self.lstm, x)
        return self.out_drop(out[:, -1, :])


class BidirectionalAudioRhythmEncoder(nn.Module):
    """Two-layer bidirectional Transformer over non-autoregressive audio/rhythm aux.

    Strictly processes ``audio_aux_indices`` (excluding arrow, hold-state,
    panel-recency, foot-stance, and motif label inputs) plus optional
    step-audio features so future audio/rhythm context is fused causally into
    decoder steps with zero label leakage.

    Args:
        audio_aux_dim: Width of ``aux[..., audio_aux_indices]``.
        d_model: Hidden width of the bidirectional Transformer layers.
        n_heads: Attention head count (auto-adjusted to divide ``d_model``).
        n_layers: Number of bidirectional Transformer blocks (default ``2``).
        dropout: Dropout probability.
        context_len: Reference maximum distance for T5 relative bias.
        extra_feat_dim: Optional per-step audio feature width fused at input.
    """

    def __init__(
        self,
        *,
        audio_aux_dim: int,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.1,
        context_len: int = 500,
        extra_feat_dim: int = 0,
    ) -> None:
        super().__init__()
        self.audio_aux_dim = max(1, int(audio_aux_dim))
        self.d_model = max(16, int(d_model))
        heads = max(1, min(int(n_heads), self.d_model))
        while self.d_model % heads != 0:
            heads -= 1
        self.n_heads = heads
        self.n_layers = max(1, int(n_layers))

        self.aux_enc = _BucketedAuxEncoder(
            self.audio_aux_dim, self.d_model, float(dropout)
        )
        self.extra_proj: nn.Linear | None = (
            nn.Linear(int(extra_feat_dim), self.d_model)
            if int(extra_feat_dim) > 0
            else None
        )
        if self.extra_proj is not None:
            _init_module(self.extra_proj)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_drop = nn.Dropout(float(dropout))
        self.blocks = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_model,
                    self.n_heads,
                    float(dropout),
                    is_causal=False,
                    use_film=True,
                    max_len=max(2048, int(context_len)),
                )
                for _ in range(self.n_layers)
            ]
        )
        self.out_norm = nn.LayerNorm(self.d_model)

    def forward(
        self,
        audio_aux: torch.Tensor,
        *,
        extra_audio_feat: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive step audio/rhythm features ``(B, L, D)``.

        Args:
            audio_aux: Sliced non-autoregressive aux tensor ``(B, L, A_aud)``.
            extra_audio_feat: Optional step-audio representation ``(B, L, D_ext)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded audio-rhythm context ``(B, L, d_model)``.
        """
        cond = self.aux_enc(audio_aux)
        h = cond
        if self.extra_proj is not None and extra_audio_feat is not None:
            h = h + self.extra_proj(extra_audio_feat.to(h.dtype))
        h = self.in_drop(self.in_norm(h))
        for block in self.blocks:
            h = block(h, cond, valid_mask=valid_mask)
        return self.out_norm(h)


def _precompute_ddcl_audio_features(
    module: Any,
    *,
    past_audio_seq: torch.Tensor | None = None,
    future_audio_seq: torch.Tensor | None = None,
    future_rhythm_seq: torch.Tensor | None = None,
    step_dtype: torch.dtype = torch.float32,
    chunk_size: int = 256,
) -> dict[str, torch.Tensor]:
    """Precompute chunked CNN/Mel/MERT/future-rhythm DDCL branch features."""
    out: dict[str, torch.Tensor] = {}
    cs = max(1, int(chunk_size))
    if module.cnn_encoder is not None:
        if past_audio_seq is None:
            raise ValueError("past_audio_seq is required when cnn_encoder is active")
        b, max_n = int(past_audio_seq.shape[0]), int(past_audio_seq.shape[1])
        chunks: list[torch.Tensor] = []
        for s0 in range(0, max_n, cs):
            s1 = min(max_n, s0 + cs)
            center = past_audio_seq[:, s0:s1, -1].flatten(0, 1)
            chunks.append(
                module.cnn_encoder(_match_audio_dtype(center, step_dtype)).view(
                    b, s1 - s0, -1
                )
            )
        out["cnn_feat"] = (
            torch.cat(chunks, dim=1)
            if chunks
            else past_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    elif module.past_branch is not None and module.future_branch is not None:
        if past_audio_seq is None or future_audio_seq is None:
            raise ValueError(
                "past_audio_seq and future_audio_seq are required for audio branches"
            )
        b, max_n = int(past_audio_seq.shape[0]), int(past_audio_seq.shape[1])
        p_chunks: list[torch.Tensor] = []
        f_chunks: list[torch.Tensor] = []
        for s0 in range(0, max_n, cs):
            s1 = min(max_n, s0 + cs)
            ln = s1 - s0
            p_chunks.append(
                module.past_branch(
                    _match_audio_dtype(
                        past_audio_seq[:, s0:s1].flatten(0, 1), step_dtype
                    )
                ).view(b, ln, -1)
            )
            f_chunks.append(
                module.future_branch(
                    _match_audio_dtype(
                        future_audio_seq[:, s0:s1].flatten(0, 1), step_dtype
                    )
                ).view(b, ln, -1)
            )
        out["past_feat"] = (
            torch.cat(p_chunks, dim=1)
            if p_chunks
            else past_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
        out["future_feat"] = (
            torch.cat(f_chunks, dim=1)
            if f_chunks
            else future_audio_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    if module.future_rhythm_branch is not None:
        if future_rhythm_seq is None:
            raise ValueError(
                "future_rhythm_seq is required when use_future_rhythm=True"
            )
        b, max_n = int(future_rhythm_seq.shape[0]), int(future_rhythm_seq.shape[1])
        r_chunks = [
            module.future_rhythm_branch(
                future_rhythm_seq[:, s0 : min(max_n, s0 + cs)].flatten(0, 1)
            ).view(b, min(max_n, s0 + cs) - s0, -1)
            for s0 in range(0, max_n, cs)
        ]
        out["rhythm_feat"] = (
            torch.cat(r_chunks, dim=1)
            if r_chunks
            else future_rhythm_seq.new_empty((b, 0, 0), dtype=step_dtype)
        )
    return out
