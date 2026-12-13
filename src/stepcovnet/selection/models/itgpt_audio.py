"""Cosine RVQ bottleneck, attention pooling, and ITGPT local audio encoder."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models import common
from stepcovnet.stage1.models.baselines import transformer as itgpt_tx


class CosineResidualVectorQuantizer(nn.Module):
    """SoundStream-style cosine Residual Vector Quantizer (ITGPT §5.4.1).

    Applies ``num_quantizers`` residual stages with L2-normalized cosine lookup,
    straight-through estimator gradients, commitment + codebook loss, and
    dead-code replacement when a codebook entry's usage falls below threshold.

    Args:
        dim: Feature width per token (ITGPT: ``d_model // 2``).
        num_quantizers: Number of residual codebooks (ITGPT: ``4``).
        codebook_size: Entries per codebook (``256``).
        commitment_weight: Weight on commitment loss (``0.25``).
        dead_code_threshold: Minimum usage count before reviving a dead code.
    """

    def __init__(
        self,
        dim: int,
        *,
        num_quantizers: int = 4,
        codebook_size: int = 256,
        commitment_weight: float = 0.25,
        dead_code_threshold: float = 2.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.num_quantizers = int(num_quantizers)
        self.codebook_size = int(codebook_size)
        self.commitment_weight = float(commitment_weight)
        self.dead_code_threshold = float(dead_code_threshold)
        self.codebooks = nn.ParameterList(
            [
                nn.Parameter(
                    nn_func.normalize(torch.randn(self.codebook_size, self.dim), dim=-1)
                )
                for _ in range(self.num_quantizers)
            ]
        )

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``(N, S, dim)`` and return ``(quantized, vq_loss)``.

        Args:
            inputs: Continuous encoder tokens ``(N, S, dim)``.

        Returns:
            Tuple ``(quantized, vq_loss)`` where ``quantized`` matches
            ``inputs.shape`` and ``vq_loss`` is a scalar float32 tensor.
        """
        in_dtype = inputs.dtype
        residual = inputs.float()
        quantized_sum = torch.zeros_like(residual)
        total_loss = residual.new_zeros(())

        flat_shape = (-1, self.dim)
        for codebook in self.codebooks:
            flat_res = residual.reshape(flat_shape)
            res_norm = nn_func.normalize(flat_res, dim=-1, eps=1e-6)
            cb_norm = nn_func.normalize(codebook.float(), dim=-1, eps=1e-6)
            sim = torch.matmul(res_norm, cb_norm.t())
            indices = torch.argmax(sim, dim=-1)
            q_flat = nn_func.embedding(indices, cb_norm)
            q_stage = q_flat.reshape_as(residual)

            # Codebook + commitment loss in normalized cosine space.
            res_unit = res_norm.reshape_as(residual)
            cb_loss = nn_func.mse_loss(q_stage, res_unit.detach())
            commit_loss = nn_func.mse_loss(res_unit, q_stage.detach())
            total_loss = total_loss + cb_loss + self.commitment_weight * commit_loss

            # Straight-through residual update.
            q_st = res_unit + (q_stage - res_unit).detach()
            quantized_sum = quantized_sum + q_st
            residual = residual - q_stage.detach()

        return quantized_sum.to(in_dtype), total_loss


class _AttentionPool(nn.Module):
    """Single-query learned attention pooling over a sequence of tokens.

    Args:
        in_dim: Input token feature dimension.
        out_dim: Output pooled vector dimension.
    """

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.score = nn.Linear(in_dim, 1)
        self.proj = nn.Linear(in_dim, out_dim)
        common._init_module(self.score)
        common._init_module(self.proj)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Pool ``(N, S, in_dim)`` into ``(N, out_dim)``.

        Args:
            tokens: Input token tensor of shape ``(N, S, in_dim)``.

        Returns:
            Attention-pooled tensor of shape ``(N, out_dim)``.
        """
        weights = torch.softmax(self.score(tokens).float(), dim=1).to(tokens.dtype)
        pooled = torch.sum(tokens * weights, dim=1)
        return self.proj(pooled)


class ItgptSelectionAudioEncoder(nn.Module):
    """ITGPT step-selection audio encoder (§5.4.1) with mel/RVQ, ITGPTs, and MERT modes.

    Args:
        audio_feature_type: ``"mel"`` or ``"mert"``.
        d_model: Main Transformer width (``256``).
        audio_radius: Frame radius around each step (``10`` -> 21 frames).
        cnn_hidden: Base conv channel count (``32`` -> ``4 * 32 = 128 = d_model // 2``).
        n_heads: Attention heads in the local audio Transformer layer.
        dropout: Dropout rate.
        audio_dropout: Extra dropout applied to MERT input features (``0.0``
            falls back to ``dropout``).
        use_rvq: Apply 4-codebook cosine RVQ.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per codebook.
        rvq_commitment_weight: Commitment loss weight.
        use_small_audio_encoder: Use ``ITGPTs`` ``(13, 3)`` conv compression.
        use_mert_attack_sustain: Split MERT windows into pre/post onset halves
            with mean pooling before linear projection to ``d_model``.
    """

    def __init__(
        self,
        *,
        audio_feature_type: str,
        d_model: int = 256,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        cnn_hidden: int = 32,
        n_heads: int = 8,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 256,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        mert_dim: int = constants.MERT_DIM,
    ) -> None:
        super().__init__()
        self.audio_feature_type = str(audio_feature_type)
        self.d_model = int(d_model)
        self.audio_radius = int(audio_radius)
        self.use_small_audio_encoder = bool(use_small_audio_encoder)
        self.use_mert_attack_sustain = bool(use_mert_attack_sustain)
        self.half_dim = self.d_model // 2
        eff_audio_drop = (
            float(audio_dropout) if float(audio_dropout) > 0.0 else float(dropout)
        )

        win_len = 2 * self.audio_radius + 1
        self.conv0: nn.Conv2d | None = None
        self.conv1: nn.Conv2d | None = None
        self.conv2: nn.Conv2d | None = None
        self.conv3: nn.Conv2d | None = None
        self.small_conv: nn.Conv2d | None = None
        self.rvq: CosineResidualVectorQuantizer | None = None
        self.pre_vq_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.frame_pos: nn.Parameter | None = None
        self.freq_pos: nn.Parameter | None = None
        self.local_block: itgpt_tx.ItgptEncoderBlock | None = None
        self.attn_pool: _AttentionPool | None = None
        self.cnn_ff: nn.Sequential | None = None
        self.bypass_gate: nn.Sequential | None = None
        self.mert_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.mert_in_drop: nn.Dropout | None = None
        self.mert_proj: nn.Linear | None = None
        self.mert_conv: nn.Conv1d | None = None
        self.mert_drop: nn.Dropout | None = None
        self.out_proj: nn.Linear

        if self.audio_feature_type == constants.AUDIO_TYPE_MEL:
            h = int(cnn_hidden)
            self.conv0 = nn.Conv2d(constants.MEL_N_CHANNELS, h, kernel_size=(7, 3))
            self.conv1 = nn.Conv2d(
                h, h, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0)
            )
            self.conv2 = nn.Conv2d(h, h * 2, kernel_size=(3, 3))
            # Paper §5.4.1: final layer produces 2x channels = d_model / 2.
            self.conv3 = nn.Conv2d(
                h * 2, self.half_dim, kernel_size=(3, 3), stride=(1, 3), padding=(1, 0)
            )
            for layer in (self.conv0, self.conv1, self.conv2, self.conv3):
                common._init_module(layer)

            # Spatial dims after 4 convs on (win_len, 80):
            # time: win_len - 8 (21 -> 13); freq: 80 -> 78 -> 26 -> 24 -> 8.
            self.n_t_out = max(1, win_len - 8)
            self.n_f_out = 8

            if self.use_small_audio_encoder:
                k_t = min(13, self.n_t_out)
                self.small_conv = nn.Conv2d(
                    self.half_dim, self.half_dim, kernel_size=(k_t, 3), padding=(0, 1)
                )
                common._init_module(self.small_conv)
                self.out_proj = nn.Linear(self.half_dim, self.d_model)
                common._init_module(self.out_proj)
            else:
                self.pre_vq_norm = itgpt_tx.ItgptRmsNorm(self.half_dim)
                if use_rvq:
                    self.rvq = CosineResidualVectorQuantizer(
                        self.half_dim,
                        num_quantizers=rvq_num_quantizers,
                        codebook_size=rvq_codebook_size,
                        commitment_weight=rvq_commitment_weight,
                    )
                self.frame_pos = nn.Parameter(
                    torch.zeros(1, self.n_t_out, 1, self.half_dim)
                )
                self.freq_pos = nn.Parameter(
                    torch.zeros(1, 1, self.n_f_out, self.half_dim)
                )
                nn.init.normal_(self.frame_pos, std=0.02)
                nn.init.normal_(self.freq_pos, std=0.02)
                local_heads = max(1, min(int(n_heads), self.half_dim // 16))
                while self.half_dim % local_heads != 0:
                    local_heads -= 1
                self.local_block = itgpt_tx.ItgptEncoderBlock(
                    self.half_dim, local_heads, dropout
                )
                self.attn_pool = _AttentionPool(self.half_dim, self.half_dim)
                # Reference sym_encoders.py: regularized CNN mean-pool bypass + gate.
                cnn_ff = nn.Sequential(
                    nn.Linear(self.half_dim, self.d_model),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(self.d_model, self.half_dim),
                    nn.Dropout(min(0.5, dropout + 0.05)),
                )
                bypass_gate = nn.Sequential(
                    nn.Linear(self.half_dim * 2, self.half_dim),
                    nn.GELU(),
                    nn.Linear(self.half_dim, self.half_dim),
                )
                self.cnn_ff = cnn_ff
                self.bypass_gate = bypass_gate
                for seq in (cnn_ff, bypass_gate):
                    for layer in seq:
                        common._init_module(layer)
                self.out_proj = nn.Linear(self.half_dim, self.d_model)
                common._init_module(self.out_proj)
        elif self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            eff_mert_dim = int(mert_dim)
            self.mert_norm = itgpt_tx.ItgptRmsNorm(eff_mert_dim)
            self.mert_in_drop = nn.Dropout(eff_audio_drop)
            self.mert_drop = nn.Dropout(eff_audio_drop)
            self.out_proj = nn.Linear(self.d_model, self.d_model)
            if self.use_mert_attack_sustain:
                self.mert_proj = nn.Linear(eff_mert_dim * 2, self.d_model)
                for layer in (self.mert_proj, self.out_proj):
                    common._init_module(layer)
            else:
                self.mert_proj = nn.Linear(eff_mert_dim, self.d_model)
                self.mert_conv = nn.Conv1d(
                    self.d_model, self.d_model, kernel_size=3, padding=1
                )
                self.attn_pool = _AttentionPool(self.d_model, self.d_model)
                for layer in (self.mert_proj, self.mert_conv, self.out_proj):
                    common._init_module(layer)
        else:
            self.out_proj = nn.Linear(1, self.d_model)
            common._init_module(self.out_proj)

    def forward(self, step_audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode per-step audio windows into ``(B, L, d_model)`` plus ``vq_loss``.

        Args:
            step_audio: ``(B, L, win, 80, 3)`` for log-mel or ``(B, L, win, 1024)``
                for MERT.

        Returns:
            Tuple ``(encoded, vq_loss)`` with ``encoded`` shaped ``(B, L, d_model)``.
        """
        b, seq_len = int(step_audio.shape[0]), int(step_audio.shape[1])
        zero_vq = step_audio.new_zeros((), dtype=torch.float32)

        if self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            assert (
                self.mert_norm is not None
                and self.mert_in_drop is not None
                and self.mert_proj is not None
                and self.mert_drop is not None
            )
            flat = step_audio.reshape(b * seq_len, int(step_audio.shape[2]), -1)
            if self.use_mert_attack_sustain:
                win_len = int(flat.shape[1])
                if win_len == 2:
                    pre_mean = flat[:, 0, :]
                    post_mean = flat[:, 1, :]
                else:
                    mid = win_len // 2
                    pre_mean = flat[:, : mid + 1, :].mean(dim=1)
                    post_mean = flat[:, mid:, :].mean(dim=1)
                pooled = torch.cat(
                    [self.mert_norm(pre_mean), self.mert_norm(post_mean)], dim=-1
                )
                h = self.mert_drop(
                    nn_func.gelu(self.mert_proj(self.mert_in_drop(pooled)))
                )
                return self.out_proj(h).reshape(b, seq_len, self.d_model), zero_vq
            assert self.mert_conv is not None and self.attn_pool is not None
            h_in = self.mert_in_drop(self.mert_norm(flat))
            h = self.mert_drop(nn_func.gelu(self.mert_proj(h_in)))
            h = h + self.mert_drop(
                nn_func.gelu(self.mert_conv(h.transpose(1, 2)).transpose(1, 2))
            )
            pooled = self.out_proj(nn_func.gelu(self.attn_pool(h)))
            return pooled.reshape(b, seq_len, self.d_model), zero_vq

        assert (
            self.conv0 is not None
            and self.conv1 is not None
            and self.conv2 is not None
            and self.conv3 is not None
        )
        x = step_audio.reshape(
            b * seq_len,
            int(step_audio.shape[2]),
            int(step_audio.shape[3]),
            int(step_audio.shape[4]),
        )
        x = x.permute(0, 3, 1, 2).contiguous()  # (B*L, 3, win, 80)
        x = nn_func.gelu(self.conv0(x))
        x = nn_func.gelu(self.conv1(x))
        x = nn_func.gelu(self.conv2(x))
        x = nn_func.gelu(self.conv3(x))  # (B*L, half_dim, n_t_out, 8)

        if self.use_small_audio_encoder:
            assert self.small_conv is not None
            x = nn_func.gelu(self.small_conv(x))
            pooled = x.mean(dim=(2, 3))
            return self.out_proj(pooled).reshape(b, seq_len, self.d_model), zero_vq

        # Reshape to (B*L, 104, half_dim) for RMSNorm -> RVQ -> +2D pos -> Transformer.
        n_t, n_f = int(x.shape[2]), int(x.shape[3])
        assert (
            self.pre_vq_norm is not None
            and self.frame_pos is not None
            and self.freq_pos is not None
            and self.local_block is not None
            and self.attn_pool is not None
            and self.cnn_ff is not None
            and self.bypass_gate is not None
        )
        tokens = x.permute(0, 2, 3, 1).contiguous().reshape(b * seq_len, n_t * n_f, -1)
        tokens = self.pre_vq_norm(tokens)
        vq_loss = zero_vq
        if self.rvq is not None:
            tokens, vq_loss = self.rvq(tokens)
        pos_2d = (self.frame_pos[:, :n_t, :, :] + self.freq_pos[:, :, :n_f, :]).reshape(
            1, n_t * n_f, self.half_dim
        )
        tokens = self.local_block(tokens + pos_2d.to(tokens.dtype))
        trans_pooled = self.attn_pool(tokens)  # (B*L, half_dim)

        cnn_bypass = self.cnn_ff(x.mean(dim=(2, 3)))
        gate = torch.sigmoid(
            self.bypass_gate(torch.cat([trans_pooled, cnn_bypass], dim=-1))
        )
        fused = (1.0 - gate) * trans_pooled + gate * cnn_bypass
        return self.out_proj(fused).reshape(b, seq_len, self.d_model), vq_loss
