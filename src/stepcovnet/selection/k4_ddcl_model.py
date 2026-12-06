"""7th selection model family: Klein-4 Regular-Representation DDCL (``k4_ddcl``).

Provides :class:`K4StreamDdclSelectionModel`, keeping Klein-4 invariant audio
branches (``past_branch``, ``future_branch``, ``cnn_encoder``,
``future_rhythm_branch``, ``biaudio_encoder``) at 1x compute while running a
shared-weight ``step_lstm`` across the four Klein-4 step orientations
``(B, L, 4, D_lstm_g)`` (where ``D_lstm_g = lstm_units // 4``), followed by
:class:`K4EquivariantLinear` MLP fusion and :class:`K4EquivariantHead` outputs.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, gla_model, k4_itgpt_model, models


def _apply_rope_at_pos(
    x: torch.Tensor, inv_freq: torch.Tensor, pos_idx: int | torch.Tensor
) -> torch.Tensor:
    """Apply rotary position embeddings for scalar ``pos_idx`` in float32."""
    rot_pairs = int(inv_freq.numel())
    if rot_pairs == 0:
        return x
    rot_dim = rot_pairs * 2
    angles = (
        pos_idx.to(device=inv_freq.device, dtype=inv_freq.dtype) * inv_freq
        if isinstance(pos_idx, torch.Tensor)
        else float(pos_idx) * inv_freq
    )
    cos = angles.cos().view(1, 1, 1, rot_pairs)
    sin = angles.sin().view(1, 1, 1, rot_pairs)
    x_rot = x[..., :rot_dim].float().unflatten(-1, (rot_pairs, 2))
    x1, x2 = x_rot.unbind(dim=-1)
    out_rot = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(
        -2
    )
    out_rot = out_rot.to(x.dtype)
    if rot_dim < int(x.shape[-1]):
        return torch.cat((out_rot, x[..., rot_dim:]), dim=-1)
    return out_rot


class _K4DdclCausalAttnBlock(nn.Module):
    """Pre-norm causal RoPE MHA + zero-gated K4 cross-stream mix + GELU FFN."""

    inv_freq: torch.Tensor

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        *,
        dropout: float = 0.0,
        rope_theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by n_heads={self.n_heads}"
            )
        self.head_dim = self.d_model // self.n_heads
        self.dropout = float(dropout)
        rot_pairs = self.head_dim // 2
        if rot_pairs > 0:
            inv_freq = 1.0 / (
                float(rope_theta)
                ** (torch.arange(0, rot_pairs, dtype=torch.float32) / float(rot_pairs))
            )
        else:
            inv_freq = torch.empty((0,), dtype=torch.float32)
        self.register_buffer("inv_freq", inv_freq, persistent=False)

        self.norm1 = k4_itgpt_model._Bf16SafeLayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.out_proj = nn.Linear(self.d_model, self.d_model, bias=False)
        self.attn_drop = nn.Dropout(self.dropout)
        models._init_module(self.qkv)
        models._init_module(self.out_proj)

        self.norm_cross = k4_itgpt_model._Bf16SafeLayerNorm(self.d_model)
        self.cross_proj = nn.Linear(self.d_model, self.d_model)
        self.cross_drop = nn.Dropout(self.dropout)
        models._init_module(self.cross_proj)
        self.cross_gate = nn.Parameter(
            torch.zeros((self.d_model,), dtype=torch.float32)
        )

        self.norm2 = k4_itgpt_model._Bf16SafeLayerNorm(self.d_model)
        self.ffn_in = nn.Linear(self.d_model, 4 * self.d_model)
        self.ffn_drop1 = nn.Dropout(self.dropout)
        self.ffn_out = nn.Linear(4 * self.d_model, self.d_model)
        self.ffn_drop2 = nn.Dropout(self.dropout)
        models._init_module(self.ffn_in)
        models._init_module(self.ffn_out)

    def _attend_and_mix(
        self,
        x: torch.Tensor,
        *,
        batch_size: int,
        return_kv: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b_flat, seq_len, _ = x.shape
        if seq_len == 0:
            return x, None
        h = self.norm1(x)
        q, k, v = (
            self.qkv(h)
            .view(b_flat, seq_len, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = k4_itgpt_model._apply_rope(q, self.inv_freq)
        k = k4_itgpt_model._apply_rope(k, self.inv_freq)
        attn_out = nn_func.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        merged = (
            attn_out.transpose(1, 2).contiguous().view(b_flat, seq_len, self.d_model)
        )
        x = x + self.attn_drop(self.out_proj(merged))

        s = x.view(batch_size, 4, seq_len, self.d_model)
        mean_other = (s.sum(dim=1, keepdim=True) - s) / 3.0
        cross_in = self.norm_cross(mean_other.reshape(b_flat, seq_len, self.d_model))
        x = x + self.cross_drop(self.cross_gate.to(x.dtype) * self.cross_proj(cross_in))

        h_ff = self.norm2(x)
        ff = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(h_ff))))
        )
        out_x = x + ff
        return (out_x, (k, v)) if return_kv else (out_x, None)

    def forward(self, x: torch.Tensor, *, batch_size: int) -> torch.Tensor:
        """Transform ``(B*4, L, D_g)`` causally and Klein-4 equivariantly."""
        out_x, _ = self._attend_and_mix(x, batch_size=batch_size, return_kv=False)
        return out_x

    def prefill_kv(
        self, x: torch.Tensor, *, batch_size: int
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Run parallel prefix transform returning ``(out_x, (k, v))`` for KV cache."""
        return self._attend_and_mix(x, batch_size=batch_size, return_kv=True)

    def init_static_kv(
        self,
        batch_size_flat: int,
        max_cache_len: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Allocate fixed-size circular KV buffers for static/CUDAGraph decoding."""
        cap = max(1, int(max_cache_len))
        return {
            "k": torch.zeros(
                (batch_size_flat, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "v": torch.zeros(
                (batch_size_flat, self.n_heads, cap, self.head_dim),
                device=device,
                dtype=dtype,
            ),
            "step_of_slot": torch.full(
                (cap,),
                -1,
                device=device,
                dtype=torch.long,
            ),
        }

    def forward_step(
        self,
        x_step: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor]
        | dict[str, torch.Tensor]
        | None = None,
        *,
        batch_size: int,
        pos_idx: int | torch.Tensor,
        max_cache_len: int | None = None,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor]
    ]:
        """Run single incremental step over ``(B*4, 1, D_g)`` with KV-cache."""
        b_flat = int(x_step.shape[0])
        h = self.norm1(x_step)
        q, k_new, v_new = (
            self.qkv(h)
            .view(b_flat, 1, 3, self.n_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = _apply_rope_at_pos(q, self.inv_freq, pos_idx)
        k_new = _apply_rope_at_pos(k_new, self.inv_freq, pos_idx)
        if isinstance(kv_cache, dict):
            k_buf = kv_cache["k"]
            v_buf = kv_cache["v"]
            step_of_slot = kv_cache["step_of_slot"]
            cap = int(k_buf.shape[-2])
            pos_t = (
                pos_idx.to(device=k_buf.device, dtype=torch.long)
                if isinstance(pos_idx, torch.Tensor)
                else torch.tensor(int(pos_idx), device=k_buf.device, dtype=torch.long)
            )
            slot = (pos_t % cap).view(1)
            k_buf.index_copy_(2, slot, k_new.to(k_buf.dtype))
            v_buf.index_copy_(2, slot, v_new.to(v_buf.dtype))
            step_of_slot.index_copy_(0, slot, pos_t.view(1))
            valid = (
                (step_of_slot >= 0)
                & (step_of_slot <= pos_t)
                & (step_of_slot > (pos_t - cap))
            )
            attn_out = models._tpu_or_sdpa_attention(
                q,
                k_buf.to(q.dtype),
                v_buf.to(q.dtype),
                attn_mask=valid.view(1, 1, 1, cap),
                dropout_p=0.0,
                training=False,
            )
            next_kv: tuple[torch.Tensor, torch.Tensor] | dict[str, torch.Tensor] = (
                kv_cache
            )
        else:
            if kv_cache is not None:
                k = torch.cat([kv_cache[0], k_new], dim=2)
                v = torch.cat([kv_cache[1], v_new], dim=2)
            else:
                k, v = k_new, v_new
            if max_cache_len is not None and int(k.shape[2]) > int(max_cache_len):
                keep_n = int(max_cache_len)
                k = k[:, :, -keep_n:, :]
                v = v[:, :, -keep_n:, :]
            attn_out = models._tpu_or_sdpa_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, training=False
            )
            next_kv = (k, v)
        merged = attn_out.transpose(1, 2).contiguous().view(b_flat, 1, self.d_model)
        x = x_step + self.attn_drop(self.out_proj(merged))

        s = x.view(batch_size, 4, 1, self.d_model)
        mean_other = (s.sum(dim=1, keepdim=True) - s) / 3.0
        cross_in = self.norm_cross(mean_other.reshape(b_flat, 1, self.d_model))
        x = x + self.cross_drop(self.cross_gate.to(x.dtype) * self.cross_proj(cross_in))

        h_ff = self.norm2(x)
        ff = self.ffn_drop2(
            self.ffn_out(self.ffn_drop1(nn_func.gelu(self.ffn_in(h_ff))))
        )
        return x + ff, next_kv


class K4StreamDdclSelectionModel(nn.Module):
    """Exact Klein-4 regular-representation 4-stream DDCL step selection model."""

    bag_table: torch.Tensor
    audio_aux_idx: torch.Tensor
    k4_cls_table: torch.Tensor
    k4_tok_table: torch.Tensor
    aux_k4_perm: torch.Tensor
    cand_k4_perm: torch.Tensor
    cand_target_k4_perm: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        audio_radius: int = constants.DDCL_AUDIO_RADIUS,
        lstm_units: int = 1024,
        lstm_layers: int = 2,
        lstm_dropout: float = 0.2,
        convlstm_filters: tuple[int, int] = (8, 16),
        fc_dims: tuple[int, int] = (512, 256),
        fc_dropout: float = 0.5,
        use_bag_of_arrows: bool = True,
        use_cnn_audio: bool = False,
        use_future_rhythm: bool = False,
        use_target_aux_skip: bool = False,
        target_aux_skip_dim: int = 64,
        mert_dim: int = constants.MERT_DIM,
        mert_hidden_dim: int = 256,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        audio_aux_indices: tuple[int, ...] | None = None,
        hold_state_slice: tuple[int, int] | None = None,
        panel_recency_slice: tuple[int, int] | None = None,
        motif_slice: tuple[int, int] | None = None,
        foot_stance_slice: tuple[int, int] | None = None,
        mtp_horizons: int = 0,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        ddcl_attn_layers: int = 0,
        ddcl_attn_heads: int = 8,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.audio_radius = int(audio_radius)
        self.lstm_units = int(lstm_units)
        if self.lstm_units < 16 or self.lstm_units % 4 != 0:
            raise ValueError(
                f"lstm_units must be >= 16 and divisible by 4 for k4_ddcl, got {lstm_units}"
            )
        self.lstm_stream_dim = self.lstm_units // 4

        fc0_i, fc1_i = int(fc_dims[0]), int(fc_dims[1])
        if fc0_i < 16 or fc0_i % 4 != 0 or fc1_i < 16 or fc1_i % 4 != 0:
            raise ValueError(
                f"fc_dims entries must be >= 16 and divisible by 4 for k4_ddcl, got {fc_dims}"
            )
        self.fc0_stream_dim = fc0_i // 4
        self.fc1_stream_dim = fc1_i // 4

        self.use_bag_of_arrows = bool(use_bag_of_arrows)
        self.use_cnn_audio = bool(use_cnn_audio)
        self.use_future_rhythm = bool(use_future_rhythm)
        self.use_target_aux_skip = bool(use_target_aux_skip)
        self.target_aux_skip_dim = int(target_aux_skip_dim)
        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.use_k4_equivariant_head = True

        resolved_audio_aux = (
            tuple(int(i) for i in audio_aux_indices)
            if audio_aux_indices is not None
            else tuple(range(self.aux_dim))
        )
        self._slice_audio_aux = resolved_audio_aux != tuple(range(self.aux_dim))
        self.register_buffer(
            "audio_aux_idx",
            torch.tensor(resolved_audio_aux, dtype=torch.long),
            persistent=False,
        )

        self.register_buffer(
            "k4_cls_table",
            torch.tensor(
                [list(constants.MIRROR_TABLES[m]) for m in constants.MIRROR_MODES],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "k4_tok_table",
            torch.tensor(
                [
                    [
                        *constants.MIRROR_TABLES[m],
                        constants.START_TOKEN_ID,
                        constants.BLANK_TOKEN_ID,
                    ]
                    for m in constants.MIRROR_MODES
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )
        self.register_buffer(
            "aux_k4_perm",
            gla_model.build_aux_k4_perm_table(
                self.aux_dim,
                hold_state_slice=hold_state_slice,
                panel_recency_slice=panel_recency_slice,
                motif_slice=motif_slice,
                foot_stance_slice=foot_stance_slice,
            ),
            persistent=False,
        )
        self.register_buffer(
            "cand_k4_perm",
            gla_model.build_cand_k4_perm_table(int(motif_v3_cand_dim)),
            persistent=False,
        )
        self.register_buffer(
            "cand_target_k4_perm",
            torch.tensor(
                [[k ^ m for k in range(4)] for m in constants.MIRROR_MODES],
                dtype=torch.long,
            ),
            persistent=False,
        )

        if self.use_bag_of_arrows:
            self.register_buffer(
                "bag_table",
                torch.from_numpy(constants.BAG_OF_ARROWS_TABLE.copy()),
                persistent=False,
            )
            self.token_emb: nn.Embedding | None = None
            tok_dim = constants.BAG_OF_ARROWS_DIM
        else:
            self.register_buffer("bag_table", torch.empty(0), persistent=False)
            self.token_emb = nn.Embedding(constants.VOCAB_SIZE, self.lstm_stream_dim)
            tok_dim = self.lstm_stream_dim

        self.step_lstm = nn.LSTM(
            input_size=tok_dim + self.aux_dim,
            hidden_size=self.lstm_stream_dim,
            num_layers=int(lstm_layers),
            batch_first=True,
            dropout=float(lstm_dropout) if int(lstm_layers) > 1 else 0.0,
        )
        self.ddcl_attn_layers = max(0, int(ddcl_attn_layers))
        self.ddcl_attn_heads = max(1, int(ddcl_attn_heads))
        if (
            self.ddcl_attn_layers > 0
            and self.lstm_stream_dim % self.ddcl_attn_heads != 0
        ):
            raise ValueError(
                f"lstm_stream_dim ({self.lstm_stream_dim}) must be divisible by "
                f"ddcl_attn_heads ({self.ddcl_attn_heads})"
            )
        self.step_attn_blocks = nn.ModuleList(
            [
                _K4DdclCausalAttnBlock(
                    self.lstm_stream_dim,
                    self.ddcl_attn_heads,
                    dropout=float(lstm_dropout),
                )
                for _ in range(self.ddcl_attn_layers)
            ]
        )
        self.step_drop = nn.Dropout(float(lstm_dropout))

        win_len = 2 * self.audio_radius + 1
        self.past_branch: nn.Module | None = None
        self.future_branch: nn.Module | None = None
        self.cnn_encoder: nn.Module | None = None
        if self.audio_feature_type == constants.AUDIO_TYPE_MEL:
            h_after = win_len - 4
            w_after = ((constants.MEL_N_MELS - 2) // 3 - 2) // 3
            if self.use_cnn_audio:
                self.cnn_encoder = models._DdclStepCnnEncoder((16, 32))
                audio_flat_dim = 32 * h_after * w_after
            else:
                self.past_branch = models._DdclStepMelBranch(convlstm_filters)
                self.future_branch = models._DdclStepMelBranch(convlstm_filters)
                audio_flat_dim = 2 * int(convlstm_filters[1]) * h_after * w_after
        elif self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            eff_mert_dim = int(mert_dim)
            eff_mert_hidden = int(mert_hidden_dim)
            self.past_branch = models._DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            self.future_branch = models._DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            audio_flat_dim = 2 * eff_mert_hidden
        else:
            audio_flat_dim = 0

        self.future_rhythm_branch: models._DdclFutureRhythmBranch | None = None
        future_rhythm_dim = 0
        if self.use_future_rhythm:
            self.future_rhythm_branch = models._DdclFutureRhythmBranch(
                constants.DDCL_FUTURE_RHYTHM_DIM,
                hidden_dim=64,
                dropout=float(lstm_dropout),
            )
            future_rhythm_dim = 64

        self.target_aux_proj: nn.Linear | None = None
        self.target_aux_drop: nn.Dropout | None = None
        target_aux_dim = 0
        if self.use_target_aux_skip:
            target_aux_dim = self.target_aux_skip_dim
            self.target_aux_proj = nn.Linear(self.aux_dim, target_aux_dim)
            self.target_aux_drop = nn.Dropout(float(lstm_dropout))
            models._init_module(self.target_aux_proj)

        self.biaudio_encoder: models.BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_drop: nn.Dropout | None = None
        biaudio_dim = 0
        if self.use_biaudio_encoder:
            biaudio_dim = 64
            self.biaudio_encoder = models.BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=biaudio_dim,
                n_heads=4,
                n_layers=int(biaudio_layers),
                dropout=float(lstm_dropout),
            )
            self.biaudio_drop = nn.Dropout(float(lstm_dropout))

        inv_dim = audio_flat_dim + future_rhythm_dim + biaudio_dim
        self.inv_fc0_proj: nn.Linear | None = (
            nn.Linear(inv_dim, self.fc0_stream_dim, bias=False) if inv_dim > 0 else None
        )
        if self.inv_fc0_proj is not None:
            models._init_module(self.inv_fc0_proj)

        self.fc0 = gla_model.K4EquivariantLinear(
            self.lstm_stream_dim + target_aux_dim,
            self.fc0_stream_dim,
            bias=True,
        )
        self.drop0 = nn.Dropout(float(fc_dropout))
        self.fc1 = gla_model.K4EquivariantLinear(
            self.fc0_stream_dim,
            self.fc1_stream_dim,
            bias=True,
        )
        self.drop1 = nn.Dropout(float(fc_dropout))

        self.motif_v3_head: models.MotifV3CandidateHead | None = (
            models.MotifV3CandidateHead(
                hidden_dim=self.fc1_stream_dim,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                dropout=min(0.2, float(fc_dropout)),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.head = gla_model.K4EquivariantHead(self.fc1_stream_dim)
        self.mtp_horizons = max(0, int(mtp_horizons))
        self.mtp_heads: nn.ModuleList | None = None
        if self.mtp_horizons > 0:
            self.mtp_heads = nn.ModuleList(
                [
                    gla_model.K4EquivariantHead(self.fc1_stream_dim)
                    for _ in range(self.mtp_horizons)
                ]
            )

        self.use_causal_song_memory = bool(use_causal_song_memory)
        self.causal_song_memory_proj: gla_model.K4EquivariantLinear | None = None
        self.causal_song_memory_head: models.FullSongCausalMemoryHead | None = None
        if self.use_causal_song_memory:
            self.causal_song_memory_proj = gla_model.K4EquivariantLinear(
                self.lstm_stream_dim,
                self.fc1_stream_dim,
                bias=True,
            )
            mem_heads = gla_model._resolve_divisor_heads(4, self.fc1_stream_dim)
            self.causal_song_memory_head = models.FullSongCausalMemoryHead(
                hidden_dim=self.fc1_stream_dim,
                audio_rhythm_dim=len(resolved_audio_aux) + biaudio_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=mem_heads,
                dropout=min(0.2, float(fc_dropout)),
            )

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode 1x non-autoregressive audio-rhythm aux context ``(B, L, 64)``."""
        assert self.biaudio_encoder is not None
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return self.biaudio_encoder(aux_for_audio, valid_mask=valid_mask)

    def precompute_freerun_audio_features(
        self,
        *,
        past_audio_seq: torch.Tensor | None = None,
        future_audio_seq: torch.Tensor | None = None,
        future_rhythm_seq: torch.Tensor | None = None,
        step_dtype: torch.dtype = torch.float32,
        chunk_size: int = 256,
    ) -> dict[str, torch.Tensor]:
        """Precompute 1x full-song K4-DDCL audio/rhythm branch embeddings in chunks."""
        return models._precompute_ddcl_audio_features(
            self,
            past_audio_seq=past_audio_seq,
            future_audio_seq=future_audio_seq,
            future_rhythm_seq=future_rhythm_seq,
            step_dtype=step_dtype,
            chunk_size=chunk_size,
        )

    def _resolve_target_steps(
        self,
        *,
        past_audio: torch.Tensor | None,
        future_rhythm: torch.Tensor | None,
        motif_cand_feats: torch.Tensor | None,
        target_steps: int | None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
    ) -> int:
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
            single_ndim = (
                5 if self.audio_feature_type == constants.AUDIO_TYPE_MEL else 4
            )
            if past_audio.ndim > single_ndim:
                return int(past_audio.shape[1])
        if future_rhythm is not None and future_rhythm.ndim >= 4:
            return int(future_rhythm.shape[1])
        if motif_cand_feats is not None and motif_cand_feats.ndim >= 4:
            return int(motif_cand_feats.shape[1])
        return 1

    def _causal_memory_audio_rhythm(
        self, aux: torch.Tensor, bi_ctx: torch.Tensor | None
    ) -> torch.Tensor:
        aux_for_mem = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return (
            torch.cat([aux_for_mem, bi_ctx.to(aux_for_mem.dtype)], dim=-1)
            if bi_ctx is not None
            else aux_for_mem
        )

    def _compute_invariant_branch_features(
        self,
        *,
        aux: torch.Tensor,
        bi_ctx: torch.Tensor | None,
        step_dtype: torch.dtype,
        k_tgt: int,
        past_audio: torch.Tensor | None,
        future_audio: torch.Tensor | None,
        future_rhythm: torch.Tensor | None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor | None:
        if self.inv_fc0_proj is None:
            return None
        cnn_feat: torch.Tensor | None = None
        past_feat: torch.Tensor | None = None
        future_feat: torch.Tensor | None = None
        if self.cnn_encoder is not None:
            if (
                precomputed_audio_feats is not None
                and "cnn_feat" in precomputed_audio_feats
            ):
                cf = precomputed_audio_feats["cnn_feat"]
                cnn_feat = (cf.flatten(0, 1) if k_tgt > 1 else cf).to(step_dtype)
            else:
                assert past_audio is not None
                center = (
                    past_audio[:, :, -1].flatten(0, 1)
                    if k_tgt > 1
                    else past_audio[:, -1]
                )
                cnn_feat = self.cnn_encoder(
                    models._match_audio_dtype(center, aux.dtype)
                )
        elif self.past_branch is not None and self.future_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "past_feat" in precomputed_audio_feats
                and "future_feat" in precomputed_audio_feats
            ):
                pf = precomputed_audio_feats["past_feat"]
                ff = precomputed_audio_feats["future_feat"]
                past_feat = (pf.flatten(0, 1) if k_tgt > 1 else pf).to(step_dtype)
                future_feat = (ff.flatten(0, 1) if k_tgt > 1 else ff).to(step_dtype)
            else:
                assert past_audio is not None and future_audio is not None
                pa_in = past_audio.flatten(0, 1) if k_tgt > 1 else past_audio
                fa_in = future_audio.flatten(0, 1) if k_tgt > 1 else future_audio
                past_feat = self.past_branch(
                    models._match_audio_dtype(pa_in, aux.dtype)
                )
                future_feat = self.future_branch(
                    models._match_audio_dtype(fa_in, aux.dtype)
                )

        rhythm_feat: torch.Tensor | None = None
        if self.future_rhythm_branch is not None:
            if (
                precomputed_audio_feats is not None
                and "rhythm_feat" in precomputed_audio_feats
            ):
                rf = precomputed_audio_feats["rhythm_feat"]
                rhythm_feat = (rf.flatten(0, 1) if k_tgt > 1 else rf).to(step_dtype)
            else:
                assert future_rhythm is not None
                fr_in = future_rhythm.flatten(0, 1) if k_tgt > 1 else future_rhythm
                rhythm_feat = self.future_rhythm_branch(fr_in)

        bi_feat: torch.Tensor | None = None
        if bi_ctx is not None and self.biaudio_drop is not None:
            bi_slice = bi_ctx[:, -k_tgt:, :]
            bi_flat = (
                bi_slice.reshape(-1, bi_slice.shape[-1])
                if k_tgt > 1
                else bi_slice[:, 0, :]
            )
            bi_feat = self.biaudio_drop(bi_flat.to(step_dtype))

        inv_fused = torch.cat(
            [
                feat
                for feat in (
                    cnn_feat,
                    past_feat,
                    future_feat,
                    rhythm_feat,
                    bi_feat,
                )
                if feat is not None
            ],
            dim=-1,
        )
        return self.inv_fc0_proj(inv_fused.to(step_dtype)).unsqueeze(1)

    def _apply_motif_v3_k4(
        self,
        h_k: torch.Tensor,
        *,
        b: int,
        k_tgt: int,
        motif_cand_feats: torch.Tensor | None,
        motif_cand_targets: torch.Tensor | None,
        motif_cand_valid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run K4-equivariant Motif v3 candidate attention & copy bias."""
        if self.motif_v3_head is None or motif_cand_feats is None:
            return h_k, None
        cf_k = (
            motif_cand_feats.unsqueeze(1)
            if motif_cand_feats.ndim == 3
            else motif_cand_feats
        )
        ct_k = (
            (
                motif_cand_targets.unsqueeze(1)
                if motif_cand_targets.ndim == 3
                else motif_cand_targets
            )
            if motif_cand_targets is not None
            else None
        )
        cv_k = (
            (
                motif_cand_valid.unsqueeze(1)
                if motif_cand_valid.ndim == 2
                else motif_cand_valid
            )
            if motif_cand_valid is not None
            else None
        )
        k_cap = int(cf_k.shape[2])
        cand_dim = int(cf_k.shape[-1])
        cand_perm = self.cand_k4_perm[:, :cand_dim]
        cf_streams = (
            cf_k[..., cand_perm]
            .permute(0, 3, 1, 2, 4)
            .reshape(b * 4, k_tgt, k_cap, cand_dim)
        )
        ct_streams = (
            ct_k[..., self.cand_target_k4_perm]
            .permute(0, 3, 1, 2, 4)
            .reshape(b * 4, k_tgt, k_cap, 4)
            if ct_k is not None
            else None
        )
        cv_streams = (
            cv_k.unsqueeze(1).expand(b, 4, k_tgt, k_cap).reshape(b * 4, k_tgt, k_cap)
            if cv_k is not None
            else None
        )
        h_mv3_in = h_k.permute(0, 2, 1, 3).reshape(b * 4, k_tgt, self.fc1_stream_dim)
        h_v3, raw_cd = self.motif_v3_head(h_mv3_in, cf_streams, ct_streams, cv_streams)
        h_out = h_v3.view(b, 4, k_tgt, self.fc1_stream_dim).permute(0, 2, 1, 3)
        copy_delta: torch.Tensor | None = None
        if self.use_motif_v3_pointer_copy and ct_k is not None and k_cap > 0:
            cd_4 = raw_cd.view(b, 4, k_tgt, constants.N_ARROW_CLASSES)
            gather_idx = self.k4_cls_table.view(
                1, 4, 1, constants.N_ARROW_CLASSES
            ).expand(b, 4, k_tgt, constants.N_ARROW_CLASSES)
            copy_delta = torch.gather(cd_4, dim=-1, index=gather_idx).mean(dim=1)
        return h_out, copy_delta

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        past_audio: torch.Tensor | None = None,
        future_audio: torch.Tensor | None = None,
        future_rhythm: torch.Tensor | None = None,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        return_future: bool = False,
        target_steps: int | None = None,
    ) -> dict[str, Any]:
        """Predict 256-class logits for single-step or trailing-``K`` K4-DDCL."""
        k_tgt = self._resolve_target_steps(
            past_audio=past_audio,
            future_rhythm=future_rhythm,
            motif_cand_feats=motif_cand_feats,
            target_steps=target_steps,
            precomputed_audio_feats=precomputed_audio_feats,
        )
        b, ctx_len = int(prev_tokens.shape[0]), int(prev_tokens.shape[1])
        if k_tgt > ctx_len:
            raise ValueError(
                f"target_steps ({k_tgt}) cannot exceed context length {ctx_len}"
            )

        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, L, 4)
        aux_streams = aux[:, :, self.aux_k4_perm]  # (B, L, 4, aux_dim)

        if self.use_bag_of_arrows:
            tok_feat = nn_func.embedding(toks_streams, self.bag_table).to(aux.dtype)
        else:
            assert self.token_emb is not None
            tok_feat = self.token_emb(toks_streams).to(aux.dtype)
        step_in = (
            torch.cat([tok_feat, aux_streams], dim=-1)
            .permute(0, 2, 1, 3)
            .reshape(b * 4, ctx_len, -1)
        )
        # Keep LSTM weight matmuls contiguous across the 4 independent K4 streams.
        step_out_flat, _ = models._run_lstm(self.step_lstm, step_in)
        for attn_blk in self.step_attn_blocks:
            step_out_flat = attn_blk(step_out_flat, batch_size=b)
        step_out = step_out_flat.view(b, 4, ctx_len, self.lstm_stream_dim).permute(
            0, 2, 1, 3
        )

        bi_ctx: torch.Tensor | None = None
        valid_m: torch.Tensor | None = None
        if self.biaudio_encoder is not None and self.biaudio_drop is not None:
            valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            bi_ctx = (
                biaudio_ctx[:, :ctx_len, :]
                if biaudio_ctx is not None
                else self.encode_biaudio_context(aux, valid_mask=valid_m)
            )

        bk = b * k_tgt
        step_vec = self.step_drop(step_out[:, -k_tgt:, :, :]).reshape(
            bk, 4, self.lstm_stream_dim
        )
        target_aux_feat: torch.Tensor | None = None
        if self.target_aux_proj is not None and self.target_aux_drop is not None:
            target_aux_in = aux_streams[:, -k_tgt:, :, :].reshape(bk, 4, self.aux_dim)
            target_aux_feat = self.target_aux_drop(
                nn_func.gelu(self.target_aux_proj(target_aux_in))
            )
        stream_in = (
            torch.cat([step_vec, target_aux_feat], dim=-1)
            if target_aux_feat is not None
            else step_vec
        )
        h0 = self.fc0(stream_in)
        inv_proj = self._compute_invariant_branch_features(
            aux=aux,
            bi_ctx=bi_ctx,
            step_dtype=step_vec.dtype,
            k_tgt=k_tgt,
            past_audio=past_audio,
            future_audio=future_audio,
            future_rhythm=future_rhythm,
            precomputed_audio_feats=precomputed_audio_feats,
        )
        if inv_proj is not None:
            h0 = h0 + inv_proj
        h_flat = self.drop0(nn_func.leaky_relu(h0, negative_slope=0.3))
        h_flat = self.drop1(nn_func.leaky_relu(self.fc1(h_flat), negative_slope=0.3))
        h_k = h_flat.view(b, k_tgt, 4, self.fc1_stream_dim)

        future_logits = (
            [m_head(h_k).float() for m_head in self.mtp_heads]
            if (return_future and self.mtp_heads is not None)
            else []
        )

        h_k, copy_delta = self._apply_motif_v3_k4(
            h_k,
            b=b,
            k_tgt=k_tgt,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )

        if (
            self.causal_song_memory_head is not None
            and self.causal_song_memory_proj is not None
        ):
            if valid_m is None:
                valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            past_mem_h = self.drop1(
                nn_func.leaky_relu(
                    self.causal_song_memory_proj(
                        self.step_drop(step_out[:, :-1, :, :])
                    ),
                    negative_slope=0.3,
                )
            )
            h_seq_inv = torch.cat([past_mem_h, h_k[:, -1:, :, :]], dim=1).mean(dim=-2)
            query_h_inv = h_k.mean(dim=-2)
            aud_for_mem = self._causal_memory_audio_rhythm(aux, bi_ctx)
            h_mem, mem_copy_delta, _ = self.causal_song_memory_head(
                h_seq_inv,
                aud_for_mem,
                prev_tokens,
                valid_mask=valid_m,
                query_last_n=k_tgt,
                query_h=query_h_inv,
            )
            h_k = h_k + (h_mem - query_h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.head(h_k).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        if k_tgt == 1:
            res: dict[str, Any] = {"logits": logits[:, 0, :]}
            if return_future and self.mtp_heads is not None:
                res["future_logits"] = [fl[:, 0, :] for fl in future_logits]
            return res
        res = {"logits": logits}
        if return_future and self.mtp_heads is not None:
            res["future_logits"] = future_logits
        return res

    @property
    def supports_freerun_cache(self) -> bool:
        """Return True; BLANK-prefix prefill aligns incremental decoding with training.

        When ``ddcl_attn_layers > 0``, :meth:`init_freerun_cache` defaults
        ``prefill_blank_prefix=True`` to seed the LSTM and causal attention KV
        caches with ``max_cache_len - 1`` ``BLANK_TOKEN_ID`` tokens so early
        decoding steps match the left-padded context distribution used during
        training without collapsing into jack loops.
        """
        return True

    def init_freerun_cache(
        self,
        batch_size: int,
        *,
        precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        prefill_blank_prefix: bool = True,
    ) -> dict[str, Any]:
        """Initialize incremental LSTM, K4 attention KV, audio, and memory state."""
        eff_dev = device if device is not None else self.bag_table.device
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                biaudio_ctx.dtype if biaudio_ctx is not None else self.fc0.weight.dtype
            )
        )
        b = max(1, int(batch_size))
        lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        attn_kv_caches: list[Any] = [None] * len(self.step_attn_blocks)
        pos_offset = 0
        prefix_len = (
            int(max_cache_len) - 1
            if (
                prefill_blank_prefix
                and self.step_attn_blocks
                and max_cache_len is not None
                and int(max_cache_len) > 1
            )
            else 0
        )
        prefill_h1: torch.Tensor | None = None
        prefill_c1: torch.Tensor | None = None
        prefill_kv1: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(
            self.step_attn_blocks
        )
        if prefix_len > 0:
            blank_toks = torch.full(
                (1, prefix_len),
                constants.BLANK_TOKEN_ID,
                dtype=torch.long,
                device=eff_dev,
            )
            toks_streams = self.k4_tok_table[:, blank_toks].permute(1, 2, 0)
            if self.use_bag_of_arrows:
                tok_feat = nn_func.embedding(toks_streams, self.bag_table).to(eff_dtype)
            else:
                assert self.token_emb is not None
                tok_feat = self.token_emb(toks_streams).to(eff_dtype)
            zero_aux = torch.zeros(
                (1, prefix_len, 4, self.aux_dim), dtype=eff_dtype, device=eff_dev
            )
            step_in_1 = (
                torch.cat([tok_feat, zero_aux], dim=-1)
                .permute(0, 2, 1, 3)
                .reshape(4, prefix_len, -1)
            )
            step_out_1, (h1, c1) = models._run_lstm(self.step_lstm, step_in_1)
            prefill_h1 = h1.detach()
            prefill_c1 = c1.detach()
            if not static_cache:
                lstm_hidden = (
                    h1.repeat(1, b, 1).contiguous(),
                    c1.repeat(1, b, 1).contiguous(),
                )
            for idx, attn_blk in enumerate(self.step_attn_blocks):
                step_out_1, kv_1 = cast(_K4DdclCausalAttnBlock, attn_blk).prefill_kv(
                    step_out_1, batch_size=1
                )
                prefill_kv1[idx] = kv_1
                if not static_cache and kv_1 is not None:
                    attn_kv_caches[idx] = (
                        kv_1[0].repeat(b, 1, 1, 1).contiguous(),
                        kv_1[1].repeat(b, 1, 1, 1).contiguous(),
                    )
            pos_offset = prefix_len

        mem_state: Any = None
        prefill_snapshot: dict[str, Any] | None = None
        if static_cache:
            h_buf = torch.zeros(
                (int(self.step_lstm.num_layers), b * 4, int(self.lstm_stream_dim)),
                device=eff_dev,
                dtype=eff_dtype,
            )
            c_buf = torch.zeros_like(h_buf)
            if prefill_h1 is not None and prefill_c1 is not None:
                h_buf.copy_(prefill_h1.repeat(1, b, 1).to(eff_dtype))
                c_buf.copy_(prefill_c1.repeat(1, b, 1).to(eff_dtype))
            lstm_hidden = (h_buf, c_buf)
            if self.step_attn_blocks:
                cap = (
                    int(max_cache_len)
                    if (max_cache_len is not None and int(max_cache_len) > 0)
                    else max(int(max_steps or 0) + prefix_len, 1)
                )
                for idx, attn_blk in enumerate(self.step_attn_blocks):
                    kv_buf = cast(_K4DdclCausalAttnBlock, attn_blk).init_static_kv(
                        b * 4, cap, device=eff_dev, dtype=eff_dtype
                    )
                    kv_1 = prefill_kv1[idx]
                    if kv_1 is not None and prefix_len > 0:
                        kv_buf["k"][:, :, :prefix_len, :].copy_(
                            kv_1[0].repeat(b, 1, 1, 1).to(eff_dtype)
                        )
                        kv_buf["v"][:, :, :prefix_len, :].copy_(
                            kv_1[1].repeat(b, 1, 1, 1).to(eff_dtype)
                        )
                        kv_buf["step_of_slot"][:prefix_len] = torch.arange(
                            prefix_len, device=eff_dev, dtype=torch.long
                        )
                    attn_kv_caches[idx] = kv_buf
            if prefix_len > 0:
                prefill_snapshot = {
                    "lstm": (prefill_h1, prefill_c1),
                    "attn_kv": prefill_kv1,
                    "prefix_len": prefix_len,
                }
            if self.causal_song_memory_head is not None and max_steps is not None:
                mem_state = self.causal_song_memory_head.init_static_state(
                    b, int(max_steps), device=eff_dev, dtype=eff_dtype
                )
        return {
            "lstm_hidden": lstm_hidden,
            "attn_kv_caches": attn_kv_caches,
            "mem_state": mem_state,
            "precomputed_audio_feats": precomputed_audio_feats,
            "biaudio_ctx": biaudio_ctx,
            "max_cache_len": max_cache_len,
            "pos_offset": pos_offset,
            "static_cache": bool(static_cache),
            "prefill_snapshot": prefill_snapshot,
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached 4-stream K4-DDCL state to active batch ``:active_b``."""
        n = int(active_b)
        n4 = n * 4
        lstm_h = cache["lstm_hidden"]
        paf = cache["precomputed_audio_feats"]
        bi = cache["biaudio_ctx"]
        sliced_attn: list[Any] = []
        for kv in cache["attn_kv_caches"]:
            if kv is None:
                sliced_attn.append(None)
            elif isinstance(kv, dict):
                sliced_attn.append(
                    {
                        "k": kv["k"][:n4],
                        "v": kv["v"][:n4],
                        "step_of_slot": kv["step_of_slot"],
                    }
                )
            else:
                sliced_attn.append((kv[0][:n4], kv[1][:n4]))
        return {
            "lstm_hidden": (
                (lstm_h[0][:, :n4, :].contiguous(), lstm_h[1][:, :n4, :].contiguous())
                if lstm_h is not None
                else None
            ),
            "attn_kv_caches": sliced_attn,
            "mem_state": models._slice_mem_state(cache.get("mem_state"), n),
            "precomputed_audio_feats": (
                {k: v[:n] for k, v in paf.items()} if paf is not None else None
            ),
            "biaudio_ctx": bi[:n] if bi is not None else None,
            "max_cache_len": cache["max_cache_len"],
            "pos_offset": int(cache.get("pos_offset", 0)),
            "static_cache": bool(cache.get("static_cache", False)),
            "prefill_snapshot": cache.get("prefill_snapshot"),
        }

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one incremental K4-DDCL step returning ``({"logits": (B, 256)}, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        b = int(tok_in.shape[0])

        toks = tok_in.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, 1, 4)
        aux_streams = aux_in[:, :, self.aux_k4_perm]  # (B, 1, 4, aux_dim)
        if self.use_bag_of_arrows:
            tok_feat = nn_func.embedding(toks_streams, self.bag_table).to(aux_in.dtype)
        else:
            assert self.token_emb is not None
            tok_feat = self.token_emb(toks_streams).to(aux_in.dtype)
        step_in = (
            torch.cat([tok_feat, aux_streams], dim=-1)
            .permute(0, 2, 1, 3)
            .reshape(b * 4, 1, -1)
        )
        step_out_flat, next_lstm_hidden = models._run_lstm(
            self.step_lstm, step_in, cache["lstm_hidden"]
        )
        if cache.get("static_cache", False) and cache["lstm_hidden"] is not None:
            h_buf, c_buf = cache["lstm_hidden"]
            h_buf.copy_(next_lstm_hidden[0].to(h_buf.dtype))
            c_buf.copy_(next_lstm_hidden[1].to(c_buf.dtype))
            next_lstm_hidden = (h_buf, c_buf)

        attn_kv = list(cache["attn_kv_caches"])
        max_cl = cache["max_cache_len"]
        pos_offset = int(cache.get("pos_offset", 0))
        eff_attn_pos: int | torch.Tensor = (
            step_idx + pos_offset
            if isinstance(step_idx, torch.Tensor)
            else int(step_idx) + pos_offset
        )
        for idx, attn_blk in enumerate(self.step_attn_blocks):
            step_out_flat, attn_kv[idx] = cast(Any, attn_blk).forward_step(
                step_out_flat,
                attn_kv[idx],
                batch_size=b,
                pos_idx=eff_attn_pos,
                max_cache_len=max_cl,
            )
        step_out = step_out_flat.view(b, 4, 1, self.lstm_stream_dim).permute(0, 2, 1, 3)
        step_vec = self.step_drop(step_out[:, 0, :, :])

        target_aux_feat: torch.Tensor | None = None
        if self.target_aux_proj is not None and self.target_aux_drop is not None:
            target_aux_feat = self.target_aux_drop(
                nn_func.gelu(self.target_aux_proj(aux_streams[:, 0, :, :]))
            )
        stream_in = (
            torch.cat([step_vec, target_aux_feat], dim=-1)
            if target_aux_feat is not None
            else step_vec
        )
        h0 = self.fc0(stream_in)

        paf = cache["precomputed_audio_feats"]
        step_audio_feats = (
            {k: models._select_step_slice(v, step_idx)[:, 0] for k, v in paf.items()}
            if paf is not None
            else None
        )
        bi_ctx = cache["biaudio_ctx"]
        bi_step = (
            models._select_step_slice(bi_ctx, step_idx) if bi_ctx is not None else None
        )
        inv_proj = self._compute_invariant_branch_features(
            aux=aux_in,
            bi_ctx=bi_step,
            step_dtype=step_vec.dtype,
            k_tgt=1,
            past_audio=None,
            future_audio=None,
            future_rhythm=None,
            precomputed_audio_feats=step_audio_feats,
        )
        if inv_proj is not None:
            h0 = h0 + inv_proj
        h_flat = self.drop0(nn_func.leaky_relu(h0, negative_slope=0.3))
        h_flat = self.drop1(nn_func.leaky_relu(self.fc1(h_flat), negative_slope=0.3))
        h_k = h_flat.view(b, 1, 4, self.fc1_stream_dim)

        h_k, copy_delta = self._apply_motif_v3_k4(
            h_k,
            b=b,
            k_tgt=1,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )

        next_mem_state = cache["mem_state"]
        if (
            self.causal_song_memory_head is not None
            and self.causal_song_memory_proj is not None
        ):
            cur_mem_h = self.drop1(
                nn_func.leaky_relu(
                    self.causal_song_memory_proj(self.step_drop(step_out)),
                    negative_slope=0.3,
                )
            ).mean(dim=-2)
            query_h_inv = h_k.mean(dim=-2)
            aud_for_mem = self._causal_memory_audio_rhythm(aux_in, bi_step)
            h_mem, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                cur_mem_h,
                aud_for_mem,
                toks,
                memory_state=next_mem_state,
                query_h=query_h_inv,
                step_idx=step_idx,
            )
            h_k = h_k + (h_mem - query_h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.head(h_k).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "lstm_hidden": next_lstm_hidden,
            "attn_kv_caches": attn_kv,
            "mem_state": next_mem_state,
        }
        return {"logits": logits[:, 0, :]}, next_cache
