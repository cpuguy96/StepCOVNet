"""DDCL ConvLSTM + bidirectional future-audio step selection model."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models import ddcl_freerun
from stepcovnet.selection.models.causal_memory import FullSongCausalMemoryHead
from stepcovnet.selection.models.common import (
    _init_module,
    _make_arrow_head,
    _run_lstm,
)
from stepcovnet.selection.models.ddcl_branches import (
    BidirectionalAudioRhythmEncoder,
    _DdclFutureRhythmBranch,
    _DdclStepCnnEncoder,
    _DdclStepMelBranch,
    _DdclStepMertBranch,
    _precompute_ddcl_audio_features,
    forward_ddcl_single_target,
    resolve_ddcl_target_steps,
)
from stepcovnet.selection.models.motif_v3_head import MotifV3CandidateHead

forward_ddcl_multi_target = ddcl_freerun.forward_ddcl_multi_target
forward_ddcl_step = ddcl_freerun.forward_ddcl_step
init_ddcl_freerun_cache = ddcl_freerun.init_ddcl_freerun_cache
slice_ddcl_freerun_cache = ddcl_freerun.slice_ddcl_freerun_cache


class DdclSelectionModel(nn.Module):
    """Paper-faithful DDCL step selector (`omalley2025ddcl` §5.3).

    Combines a 2-layer 256-unit LSTM over 64 previous steps with two branched
    ConvLSTM2d (8, 16) encoders over 8 past and 8 future step audio windows,
    followed by ``FC(512) -> LeakyReLU(0.3) -> Drop(0.5) -> FC(256) -> 256``.
    Also supports ``use_cnn_audio=True`` (``DDC + CNN``) and ``audio_type="mert"``.

    Attributes:
        bag_table: Registered buffer holding the ``(258, 17)`` bag-of-arrows table.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices.

    Args:
        aux_dim: Per-step scalar aux dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        audio_radius: Step audio frame radius (``7`` -> 15 frames).
        lstm_units: History LSTM width (paper: ``256``).
        lstm_layers: History LSTM depth (paper: ``2``).
        lstm_dropout: Dropout after history LSTM (paper: ``0.2``).
        convlstm_filters: ConvLSTM channel sizes (paper: ``(8, 16)``).
        fc_dims: Fusion MLP hidden sizes (paper: ``(512, 256)``).
        fc_dropout: Fusion MLP dropout (paper: ``0.5``).
        use_bag_of_arrows: Use 17-dim bag-of-arrows token encoding.
        use_cnn_audio: Use center-step CNN instead of branched ConvLSTM.
        use_future_rhythm: Fuse a dedicated future-rhythm branch over ``K``
            future placement steps.
        use_target_aux_skip: Project target-step ``aux[:, -1, :]`` directly
            into the fusion MLP so motif, accent, and hold-state cues bypass
            the LSTM bottleneck.
        target_aux_skip_dim: Hidden width of the target-aux skip projection
            (default ``64``).
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused at target step into the fusion MLP.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        audio_aux_indices: Non-autoregressive aux column indices.
        mtp_horizons: Optional number of auxiliary multi-token prediction heads
            ``t+1 .. t+K`` (``0`` disables).
        use_k4_equivariant_head: Replace dense ``Linear(fc1, 256)`` heads with
            orbit-shared :class:`K4EquivariantHead` (default ``False``).
        use_causal_song_memory: Enable causal window memory attention + K4
            pointer-copy logit bias over steps ``0 .. ctx - 2`` (default
            ``False``).
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead` (default ``64``).
    """

    bag_table: torch.Tensor
    audio_aux_idx: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        audio_radius: int = constants.DDCL_AUDIO_RADIUS,
        lstm_units: int = 256,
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
        mtp_horizons: int = 0,
        use_k4_equivariant_head: bool = False,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.audio_radius = int(audio_radius)
        self.lstm_units = int(lstm_units)
        self.use_bag_of_arrows = bool(use_bag_of_arrows)
        self.use_cnn_audio = bool(use_cnn_audio)
        self.use_future_rhythm = bool(use_future_rhythm)
        self.use_target_aux_skip = bool(use_target_aux_skip)
        self.target_aux_skip_dim = int(target_aux_skip_dim)
        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.use_biaudio_encoder = bool(use_biaudio_encoder)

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
            self.token_emb = nn.Embedding(constants.VOCAB_SIZE, self.lstm_units)
            tok_dim = self.lstm_units

        self.step_lstm = nn.LSTM(
            input_size=tok_dim + self.aux_dim,
            hidden_size=self.lstm_units,
            num_layers=int(lstm_layers),
            batch_first=True,
            dropout=float(lstm_dropout) if int(lstm_layers) > 1 else 0.0,
        )
        self.step_drop = nn.Dropout(float(lstm_dropout))

        win_len = 2 * self.audio_radius + 1
        self.past_branch: nn.Module | None = None
        self.future_branch: nn.Module | None = None
        self.cnn_encoder: nn.Module | None = None

        if self.audio_feature_type == constants.AUDIO_TYPE_MEL:
            h_after = win_len - 4  # two valid (3,3) convs reduce height by 4
            w_after = ((constants.MEL_N_MELS - 2) // 3 - 2) // 3  # 80->78->26->24->8
            if self.use_cnn_audio:
                self.cnn_encoder = _DdclStepCnnEncoder((16, 32))
                audio_flat_dim = 32 * h_after * w_after
            else:
                self.past_branch = _DdclStepMelBranch(convlstm_filters)
                self.future_branch = _DdclStepMelBranch(convlstm_filters)
                audio_flat_dim = 2 * int(convlstm_filters[1]) * h_after * w_after
        elif self.audio_feature_type == constants.AUDIO_TYPE_MERT:
            eff_mert_dim = int(mert_dim)
            eff_mert_hidden = int(mert_hidden_dim)
            self.past_branch = _DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            self.future_branch = _DdclStepMertBranch(
                eff_mert_dim, hidden_dim=eff_mert_hidden, dropout=float(lstm_dropout)
            )
            audio_flat_dim = 2 * eff_mert_hidden
        else:
            audio_flat_dim = 0

        self.future_rhythm_branch: _DdclFutureRhythmBranch | None = None
        future_rhythm_dim = 0
        if self.use_future_rhythm:
            self.future_rhythm_branch = _DdclFutureRhythmBranch(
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
            _init_module(self.target_aux_proj)

        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_drop: nn.Dropout | None = None
        biaudio_dim = 0
        if self.use_biaudio_encoder:
            biaudio_dim = 64
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=biaudio_dim,
                n_heads=4,
                n_layers=int(biaudio_layers),
                dropout=float(lstm_dropout),
            )
            self.biaudio_drop = nn.Dropout(float(lstm_dropout))

        fc0, fc1 = int(fc_dims[0]), int(fc_dims[1])
        self.fc0 = nn.Linear(
            self.lstm_units
            + audio_flat_dim
            + future_rhythm_dim
            + target_aux_dim
            + biaudio_dim,
            fc0,
        )
        self.drop0 = nn.Dropout(float(fc_dropout))
        self.fc1 = nn.Linear(fc0, fc1)
        self.drop1 = nn.Dropout(float(fc_dropout))
        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=fc1,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                dropout=min(0.2, float(fc_dropout)),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        if not self.use_k4_equivariant_head:
            self.head: nn.Module = nn.Linear(fc1, constants.N_ARROW_CLASSES)
            for layer in (self.fc0, self.fc1, self.head):
                _init_module(layer)
        else:
            for layer in (self.fc0, self.fc1):
                _init_module(layer)
            self.head = _make_arrow_head(fc1, use_k4=True)
        self.mtp_horizons = max(0, int(mtp_horizons))
        self.mtp_heads: nn.ModuleList | None = None
        if self.mtp_horizons > 0:
            self.mtp_heads = nn.ModuleList(
                [
                    _make_arrow_head(fc1, use_k4=self.use_k4_equivariant_head)
                    for _ in range(self.mtp_horizons)
                ]
            )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        self.causal_song_memory_proj: nn.Linear | None = None
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = None
        if self.use_causal_song_memory:
            self.causal_song_memory_proj = nn.Linear(self.lstm_units, fc1)
            _init_module(self.causal_song_memory_proj)
            self.causal_song_memory_head = FullSongCausalMemoryHead(
                hidden_dim=fc1,
                audio_rhythm_dim=len(resolved_audio_aux) + biaudio_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=4,
                dropout=min(0.2, float(fc_dropout)),
            )

    def _embed_tokens(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        if self.use_bag_of_arrows:
            return nn_func.embedding(toks, self.bag_table)
        assert self.token_emb is not None
        return self.token_emb(toks)

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio-rhythm aux context ``(B, L, 64)``.

        Strictly slices ``audio_aux_idx`` (never arrow, hold, panel-recency,
        foot-stance, or motif label inputs).

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded context tensor ``(B, L, 64)``.
        """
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
        """Precompute full-song DDCL audio/rhythm branch embeddings in chunks."""
        return _precompute_ddcl_audio_features(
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
        return resolve_ddcl_target_steps(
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
        aux_for_mem = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return (
            torch.cat([aux_for_mem, bi_ctx.to(aux_for_mem.dtype)], dim=-1)
            if bi_ctx is not None
            else aux_for_mem
        )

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
        """Predict 256-class logits for single-step or trailing-``K`` DDCL batches.

        Args:
            prev_tokens: Step history tokens ``(B, ctx)``.
            aux: History rhythm features ``(B, ctx, aux_dim)``.
            past_audio: Optional ``(B, s, win, ...)`` (or ``(B, K, s, win, ...)``
                for ``K > 1``) ending at target step(s).
            future_audio: Optional ``(B, s, win, ...)`` (or ``(B, K, s, win, ...)``)
                reversed ending at target step(s).
            future_rhythm: Optional ``(B, s, 3)`` (or ``(B, K, s, 3)``) future
                rhythm scalars when ``use_future_rhythm=True``.
            precomputed_audio_feats: Optional dict of precomputed branch outputs
                (``(B, D)`` for ``K == 1`` or ``(B, K, D)`` for ``K > 1``).
            biaudio_ctx: Optional pre-encoded bidirectional audio-rhythm context
                ``(B, ctx, 64)``.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, K_m, 55)``
                (or ``(B, K, K_m, 55)``).
            motif_cand_targets: Optional Motif v3 K4 target tensor
                ``(B, K_m, 4)`` (or ``(B, K, K_m, 4)``).
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, K_m)``
                (or ``(B, K, K_m)``).
            return_future: Include ``future_logits`` list when ``mtp_horizons > 0``.
            target_steps: Optional explicit trailing target count ``K``.

        Returns:
            Dict containing ``logits`` of shape ``(B, 256)`` when ``K == 1`` or
            ``(B, K, 256)`` when ``K > 1``.
        """
        k_tgt = self._resolve_target_steps(
            past_audio=past_audio,
            future_rhythm=future_rhythm,
            motif_cand_feats=motif_cand_feats,
            target_steps=target_steps,
            precomputed_audio_feats=precomputed_audio_feats,
        )
        if k_tgt > int(prev_tokens.shape[1]):
            raise ValueError(
                f"target_steps ({k_tgt}) cannot exceed context length {prev_tokens.shape[1]}"
            )

        tok_feat = self._embed_tokens(prev_tokens).to(aux.dtype)
        step_in = torch.cat([tok_feat, aux], dim=-1)
        step_out, _ = _run_lstm(self.step_lstm, step_in)

        bi_ctx: torch.Tensor | None = None
        valid_m: torch.Tensor | None = None
        if self.biaudio_encoder is not None and self.biaudio_drop is not None:
            valid_m = prev_tokens != constants.BLANK_TOKEN_ID
            bi_ctx = (
                biaudio_ctx[:, : int(prev_tokens.shape[1]), :]
                if biaudio_ctx is not None
                else self.encode_biaudio_context(aux, valid_mask=valid_m)
            )

        if k_tgt > 1:
            return forward_ddcl_multi_target(
                self,
                prev_tokens=prev_tokens,
                aux=aux,
                step_out=step_out,
                bi_ctx=bi_ctx,
                valid_m=valid_m,
                k_tgt=k_tgt,
                past_audio=past_audio,
                future_audio=future_audio,
                future_rhythm=future_rhythm,
                precomputed_audio_feats=precomputed_audio_feats,
                motif_cand_feats=motif_cand_feats,
                motif_cand_targets=motif_cand_targets,
                motif_cand_valid=motif_cand_valid,
                return_future=return_future,
            )

        return forward_ddcl_single_target(
            self,
            prev_tokens=prev_tokens,
            aux=aux,
            step_out=step_out,
            bi_ctx=bi_ctx,
            valid_m=valid_m,
            past_audio=past_audio,
            future_audio=future_audio,
            future_rhythm=future_rhythm,
            precomputed_audio_feats=precomputed_audio_feats,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
            return_future=return_future,
        )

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
    ) -> dict[str, Any]:
        """Initialize incremental LSTM + causal memory cache for DDCL free-run."""
        return init_ddcl_freerun_cache(
            self,
            batch_size,
            precomputed_audio_feats=precomputed_audio_feats,
            biaudio_ctx=biaudio_ctx,
            max_cache_len=max_cache_len,
            max_steps=max_steps,
            static_cache=static_cache,
            device=device,
            dtype=dtype,
        )

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached DDCL freerun state to active batch ``:active_b``."""
        return slice_ddcl_freerun_cache(cache, active_b)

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
        """Run one incremental DDCL step returning ``({"logits": (B, 256)}, cache)``."""
        return forward_ddcl_step(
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
    "DdclSelectionModel",
    "forward_ddcl_multi_target",
    "forward_ddcl_single_target",
    "forward_ddcl_step",
    "init_ddcl_freerun_cache",
    "resolve_ddcl_target_steps",
    "slice_ddcl_freerun_cache",
]
