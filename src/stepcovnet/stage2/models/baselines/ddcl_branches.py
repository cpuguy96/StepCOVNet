"""DDCL per-step audio/future-rhythm branches and bidirectional audio-rhythm encoder."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.core import convlstm
from stepcovnet.stage1.models.baselines import transformer as itgpt_tx
from stepcovnet.stage2 import constants
from stepcovnet.stage2.models import common
from stepcovnet.stage2.models.baselines import itgpt_blocks


class _DdclStepMelBranch(nn.Module):
    """Two-layer ConvLSTM2d + frequency MaxPool branch for DDCL step selection.

    Args:
        filters: Two-element tuple of ConvLSTM output channels (paper: ``8, 16``).
    """

    def __init__(self, filters: tuple[int, int] = (8, 16)) -> None:
        super().__init__()
        f0, f1 = int(filters[0]), int(filters[1])
        self.convlstm0 = convlstm.ConvLSTM2d(
            constants.MEL_N_CHANNELS, f0, (3, 3), go_backwards=False
        )
        self.pool0 = nn.MaxPool2d(kernel_size=(1, 3), stride=(1, 3))
        self.convlstm1 = convlstm.ConvLSTM2d(f0, f1, (3, 3), go_backwards=False)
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
        common._init_module(self.conv0)
        common._init_module(self.conv1)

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
        common._init_module(self.proj)

    def project_step_audio(self, step_audio: torch.Tensor) -> torch.Tensor:
        """Pool pre/post halves and project per-step MERT windows ``(..., W, D)``.

        Args:
            step_audio: Raw ``(..., W, D)`` step windows or pre-pooled
                ``(..., 2, D)`` ``[pre_mean, post_mean]`` tensors.

        Returns:
            Projected per-step embeddings ``(..., hidden_dim)``.
        """
        if step_audio.size(-2) == 2:
            pre_mean = step_audio[..., 0, :]
            post_mean = step_audio[..., 1, :]
        else:
            mid = step_audio.size(-2) // 2
            pre_mean = step_audio[..., : mid + 1, :].mean(dim=-2)
            post_mean = step_audio[..., mid:, :].mean(dim=-2)
        pooled = torch.cat([self.norm(pre_mean), self.norm(post_mean)], dim=-1)
        return nn_func.gelu(self.proj(pooled))

    def forward_projected(self, projected_seq: torch.Tensor) -> torch.Tensor:
        """Run the 2-layer LSTM over pre-projected step windows ``(N, K, H)``.

        Args:
            projected_seq: Pre-projected step sequence ``(N, K, hidden_dim)``.

        Returns:
            Final LSTM hidden state ``(N, hidden_dim)``.
        """
        x = self.in_drop(projected_seq)
        out, _ = common._run_lstm(self.lstm, x)
        return self.out_drop(out[:, -1, :])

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
        return self.forward_projected(self.project_step_audio(audio_seq))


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
        common._init_module(self.proj)

    def forward(self, future_rhythm: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, K, 3)`` future rhythm scalars into ``(B, hidden_dim)``.

        Args:
            future_rhythm: Future rhythm sequence ``(B, K, 3)`` ending at step ``t``.

        Returns:
            Final LSTM hidden state ``(B, hidden_dim)``.
        """
        x = self.in_drop(nn_func.gelu(self.proj(future_rhythm.float())))
        out, _ = common._run_lstm(self.lstm, x)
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

        self.aux_enc = itgpt_blocks._BucketedAuxEncoder(
            self.audio_aux_dim, self.d_model, float(dropout)
        )
        self.extra_proj: nn.Linear | None = (
            nn.Linear(int(extra_feat_dim), self.d_model)
            if int(extra_feat_dim) > 0
            else None
        )
        if self.extra_proj is not None:
            common._init_module(self.extra_proj)
        self.in_norm = nn.LayerNorm(self.d_model)
        self.in_drop = nn.Dropout(float(dropout))
        self.blocks = nn.ModuleList(
            [
                itgpt_blocks._FiLMTransformerBlock(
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


def precompute_ddcl_padded_mert_features(
    module: Any,
    *,
    aud_padded: torch.Tensor,
    k_steps: int,
    max_n: int,
    valid_mask_2d: torch.Tensor | None = None,
    step_dtype: torch.dtype = torch.float32,
    chunk_steps: int = 128,
) -> dict[str, torch.Tensor]:
    """Project step-MERT audio once per step before unfolding ``k_steps`` LSTM windows.

    Avoids materializing ``2 * K`` overlapping raw ``(B, cs, K, W, D)`` tensors in
    VRAM while preserving exact outputs on both valid and zero-padded positions.
    """
    b_cnt = int(aud_padded.shape[0])
    total_len = int(aud_padded.shape[1])
    tail_shape = tuple(int(d) for d in aud_padded.shape[2:])
    k_pad = max(0, int(k_steps) - 1)
    cs = max(1, int(chunk_steps))
    proj_cs = max(16, min(256, 4096 // max(1, b_cnt)))

    def _run_branch(branch: _DdclStepMertBranch, *, is_future: bool) -> torch.Tensor:
        if max_n <= 0:
            return aud_padded.new_empty((b_cnt, 0, 0), dtype=step_dtype)
        proj_chunks = [
            branch.project_step_audio(
                common._match_audio_dtype(
                    aud_padded[:, t0 : min(total_len, t0 + proj_cs)], step_dtype
                )
            )
            for t0 in range(0, total_len, proj_cs)
        ]
        proj_all = torch.cat(proj_chunks, dim=1)
        del proj_chunks

        zero_feat: torch.Tensor | None = None
        if valid_mask_2d is not None:
            zero_step = aud_padded.new_zeros((1, 1, *tail_shape))
            zero_proj = branch.project_step_audio(
                common._match_audio_dtype(zero_step, step_dtype)
            )
            zero_feat = branch.forward_projected(
                zero_proj.expand(1, int(k_steps), -1)
            ).view(1, 1, -1)

        out_chunks: list[torch.Tensor] = []
        for c0 in range(0, max_n, cs):
            c1 = min(max_n, c0 + cs)
            ln = c1 - c0
            if is_future:
                x_win = (
                    proj_all[:, c0 + k_pad : c1 + 2 * k_pad]
                    .unfold(1, int(k_steps), 1)
                    .movedim(-1, 2)
                    .flip(2)
                    .contiguous()
                )
            else:
                x_win = (
                    proj_all[:, c0 : c1 + k_pad]
                    .unfold(1, int(k_steps), 1)
                    .movedim(-1, 2)
                    .contiguous()
                )
            feat = branch.forward_projected(x_win.flatten(0, 1)).view(b_cnt, ln, -1)
            del x_win
            if valid_mask_2d is not None and zero_feat is not None:
                feat = torch.where(
                    valid_mask_2d[:, c0:c1].unsqueeze(-1),
                    feat,
                    zero_feat.to(dtype=feat.dtype),
                )
            out_chunks.append(feat)
        del proj_all
        return torch.cat(out_chunks, dim=1)

    return {
        "past_feat": _run_branch(module.past_branch, is_future=False),
        "future_feat": _run_branch(module.future_branch, is_future=True),
    }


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
                module.cnn_encoder(common._match_audio_dtype(center, step_dtype)).view(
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
                    common._match_audio_dtype(
                        past_audio_seq[:, s0:s1].flatten(0, 1), step_dtype
                    )
                ).view(b, ln, -1)
            )
            f_chunks.append(
                module.future_branch(
                    common._match_audio_dtype(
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


def resolve_ddcl_target_steps(
    model: Any,
    *,
    past_audio: torch.Tensor | None,
    future_rhythm: torch.Tensor | None,
    motif_cand_feats: torch.Tensor | None,
    target_steps: int | None,
    precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
) -> int:
    """Resolve trailing supervised step count ``K`` from explicit or tensor inputs."""
    if target_steps is not None:
        k_tgt = int(target_steps)
        if k_tgt < 1:
            raise ValueError(f"target_steps must be >= 1, got {k_tgt}")
        return k_tgt
    if precomputed_audio_feats is not None:
        for feat_t in precomputed_audio_feats.values():
            if feat_t.ndim >= 3:
                return int(feat_t.shape[1])
    if past_audio is not None:
        single_ndim = 5 if model.audio_feature_type == constants.AUDIO_TYPE_MEL else 4
        if past_audio.ndim > single_ndim:
            return int(past_audio.shape[1])
    if future_rhythm is not None and future_rhythm.ndim >= 4:
        return int(future_rhythm.shape[1])
    if motif_cand_feats is not None and motif_cand_feats.ndim >= 4:
        return int(motif_cand_feats.shape[1])
    return 1


def forward_ddcl_single_target(
    model: Any,
    *,
    prev_tokens: torch.Tensor,
    aux: torch.Tensor,
    step_out: torch.Tensor,
    bi_ctx: torch.Tensor | None,
    valid_m: torch.Tensor | None,
    past_audio: torch.Tensor | None,
    future_audio: torch.Tensor | None,
    future_rhythm: torch.Tensor | None,
    precomputed_audio_feats: dict[str, torch.Tensor] | None,
    motif_cand_feats: torch.Tensor | None,
    motif_cand_targets: torch.Tensor | None,
    motif_cand_valid: torch.Tensor | None,
    return_future: bool,
) -> dict[str, Any]:
    """Assemble branch features and compute single-target DDCL output dict."""
    step_vec = model.step_drop(step_out[:, -1, :])

    parts = [step_vec]
    if model.cnn_encoder is not None:
        if (
            precomputed_audio_feats is not None
            and "cnn_feat" in precomputed_audio_feats
        ):
            parts.append(precomputed_audio_feats["cnn_feat"].to(step_vec.dtype))
        else:
            assert past_audio is not None
            parts.append(
                model.cnn_encoder(
                    common._match_audio_dtype(past_audio[:, -1], aux.dtype)
                )
            )
    elif model.past_branch is not None and model.future_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "past_feat" in precomputed_audio_feats
            and "future_feat" in precomputed_audio_feats
        ):
            parts.append(precomputed_audio_feats["past_feat"].to(step_vec.dtype))
            parts.append(precomputed_audio_feats["future_feat"].to(step_vec.dtype))
        else:
            assert past_audio is not None and future_audio is not None
            parts.append(
                model.past_branch(common._match_audio_dtype(past_audio, aux.dtype))
            )
            parts.append(
                model.future_branch(common._match_audio_dtype(future_audio, aux.dtype))
            )
    if model.future_rhythm_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "rhythm_feat" in precomputed_audio_feats
        ):
            parts.append(precomputed_audio_feats["rhythm_feat"].to(step_vec.dtype))
        else:
            assert future_rhythm is not None
            parts.append(model.future_rhythm_branch(future_rhythm))
    if model.target_aux_proj is not None and model.target_aux_drop is not None:
        parts.append(
            model.target_aux_drop(nn_func.gelu(model.target_aux_proj(aux[:, -1, :])))
        )
    if bi_ctx is not None and model.biaudio_drop is not None:
        parts.append(model.biaudio_drop(bi_ctx[:, -1, :].to(step_vec.dtype)))

    fused = torch.cat(parts, dim=-1)
    h = model.drop0(nn_func.leaky_relu(model.fc0(fused), negative_slope=0.3))
    h = model.drop1(nn_func.leaky_relu(model.fc1(h), negative_slope=0.3))
    future_logits = (
        [m_head(h).float() for m_head in model.mtp_heads]
        if (return_future and model.mtp_heads is not None)
        else []
    )
    copy_delta: torch.Tensor | None = None
    if model.motif_v3_head is not None and motif_cand_feats is not None:
        h_v3, copy_delta_v3 = model.motif_v3_head(
            h.unsqueeze(1),
            motif_cand_feats.unsqueeze(1),
            motif_cand_targets.unsqueeze(1) if motif_cand_targets is not None else None,
            motif_cand_valid.unsqueeze(1) if motif_cand_valid is not None else None,
        )
        h = h_v3[:, 0, :]
        copy_delta = copy_delta_v3[:, 0, :]
    if (
        model.causal_song_memory_head is not None
        and model.causal_song_memory_proj is not None
    ):
        if valid_m is None:
            valid_m = prev_tokens != constants.BLANK_TOKEN_ID
        past_mem_h = model.drop1(
            nn_func.leaky_relu(
                model.causal_song_memory_proj(model.step_drop(step_out[:, :-1, :])),
                negative_slope=0.3,
            )
        )
        h_seq = torch.cat([past_mem_h, h.unsqueeze(1)], dim=1)
        aud_for_mem = model._causal_memory_audio_rhythm(aux, bi_ctx)
        h_mem, mem_copy_delta, _ = model.causal_song_memory_head(
            h_seq,
            aud_for_mem,
            prev_tokens,
            valid_mask=valid_m,
            query_last_only=True,
        )
        h = h_mem[:, 0, :]
        mem_bias = mem_copy_delta[:, 0, :]
        copy_delta = mem_bias if copy_delta is None else (copy_delta + mem_bias)
    logits = model.head(h).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    res: dict[str, Any] = {"logits": logits}
    if return_future and model.mtp_heads is not None:
        res["future_logits"] = future_logits
    return res
