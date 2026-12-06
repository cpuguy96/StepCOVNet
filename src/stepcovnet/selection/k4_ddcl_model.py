"""Klein-4 Regular-Representation DDCL selection model family (``k4_ddcl``).

Provides :class:`K4StreamDdclSelectionModel`, keeping Klein-4 invariant audio
encoders computed ``1x`` while expanding causal token history and FC layers into
four exact equivariant symmetry streams ``(B, L, 4, D_g)`` paired with
:class:`K4EquivariantLinear` cross-stream coupling and
:class:`K4EquivariantHead` output heads.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import (
    constants,
    gla_model,
    k4_ddcl_blocks,
    k4_ddcl_freerun,
    models,
)

# Public re-exports from sibling modules.
K4DdclCausalAttnBlock = k4_ddcl_blocks.K4DdclCausalAttnBlock
apply_k4_ddcl_causal_song_memory = k4_ddcl_blocks.apply_k4_ddcl_causal_song_memory
apply_k4_ddcl_motif_v3 = k4_ddcl_blocks.apply_k4_ddcl_motif_v3
apply_rope_at_pos = k4_ddcl_blocks.apply_rope_at_pos
build_k4_ddcl_audio_branches = k4_ddcl_blocks.build_k4_ddcl_audio_branches
causal_memory_audio_rhythm = k4_ddcl_blocks.causal_memory_audio_rhythm
compute_k4_ddcl_invariant_features = k4_ddcl_blocks.compute_k4_ddcl_invariant_features

forward_k4_ddcl_step = k4_ddcl_freerun.forward_k4_ddcl_step
init_k4_ddcl_freerun_cache = k4_ddcl_freerun.init_k4_ddcl_freerun_cache
register_k4_ddcl_perm_buffers = k4_ddcl_freerun.register_k4_ddcl_perm_buffers
resolve_k4_ddcl_target_steps = k4_ddcl_freerun.resolve_k4_ddcl_target_steps
slice_k4_ddcl_freerun_cache = k4_ddcl_freerun.slice_k4_ddcl_freerun_cache

# Non-__all__ compatibility aliases for pre-split private names.
_apply_rope_at_pos = apply_rope_at_pos
_K4DdclCausalAttnBlock = K4DdclCausalAttnBlock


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

        register_k4_ddcl_perm_buffers(
            self,
            aux_dim=self.aux_dim,
            hold_state_slice=hold_state_slice,
            panel_recency_slice=panel_recency_slice,
            motif_slice=motif_slice,
            foot_stance_slice=foot_stance_slice,
            motif_v3_cand_dim=int(motif_v3_cand_dim),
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
                K4DdclCausalAttnBlock(
                    self.lstm_stream_dim,
                    self.ddcl_attn_heads,
                    dropout=float(lstm_dropout),
                )
                for _ in range(self.ddcl_attn_layers)
            ]
        )
        self.step_drop = nn.Dropout(float(lstm_dropout))

        (
            self.past_branch,
            self.future_branch,
            self.cnn_encoder,
            self.future_rhythm_branch,
            audio_flat_dim,
            future_rhythm_dim,
        ) = build_k4_ddcl_audio_branches(
            self.audio_feature_type,
            audio_radius=self.audio_radius,
            use_cnn_audio=self.use_cnn_audio,
            convlstm_filters=convlstm_filters,
            mert_dim=mert_dim,
            mert_hidden_dim=mert_hidden_dim,
            lstm_dropout=lstm_dropout,
            use_future_rhythm=self.use_future_rhythm,
        )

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
        return resolve_k4_ddcl_target_steps(
            self,
            past_audio=past_audio,
            future_rhythm=future_rhythm,
            motif_cand_feats=motif_cand_feats,
            target_steps=target_steps,
            precomputed_audio_feats=precomputed_audio_feats,
        )

    def _causal_memory_audio_rhythm(
        self, aux: torch.Tensor, bi_ctx: torch.Tensor | None
    ) -> torch.Tensor:
        return causal_memory_audio_rhythm(self, aux, bi_ctx)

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
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)
        aux_streams = aux[:, :, self.aux_k4_perm]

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
        inv_proj = compute_k4_ddcl_invariant_features(
            self,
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

        h_k, copy_delta = apply_k4_ddcl_motif_v3(
            self,
            h_k,
            b=b,
            k_tgt=k_tgt,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )

        h_k, copy_delta = apply_k4_ddcl_causal_song_memory(
            self,
            h_k,
            copy_delta,
            step_out=step_out,
            aux=aux,
            bi_ctx=bi_ctx,
            prev_tokens=prev_tokens,
            valid_m=valid_m,
            k_tgt=k_tgt,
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
        """Return True; BLANK-prefix prefill aligns incremental decoding with training."""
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
        return init_k4_ddcl_freerun_cache(
            self,
            batch_size,
            precomputed_audio_feats=precomputed_audio_feats,
            biaudio_ctx=biaudio_ctx,
            max_cache_len=max_cache_len,
            max_steps=max_steps,
            static_cache=static_cache,
            device=device,
            dtype=dtype,
            prefill_blank_prefix=prefill_blank_prefix,
        )

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached 4-stream K4-DDCL state to active batch ``:active_b``."""
        return slice_k4_ddcl_freerun_cache(cache, active_b)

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
        return forward_k4_ddcl_step(
            self,
            prev_token,
            aux_step,
            cache,
            step_idx=step_idx,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )


__all__ = [
    "K4DdclCausalAttnBlock",
    "K4StreamDdclSelectionModel",
    "apply_k4_ddcl_causal_song_memory",
    "apply_k4_ddcl_motif_v3",
    "apply_rope_at_pos",
    "build_k4_ddcl_audio_branches",
    "causal_memory_audio_rhythm",
    "compute_k4_ddcl_invariant_features",
    "forward_k4_ddcl_step",
    "init_k4_ddcl_freerun_cache",
    "register_k4_ddcl_perm_buffers",
    "resolve_k4_ddcl_target_steps",
    "slice_k4_ddcl_freerun_cache",
]
