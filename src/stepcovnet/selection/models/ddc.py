"""DDC autoregressive LSTM step selection model."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.itgpt import transformer as itgpt_tx
from stepcovnet.selection import constants
from stepcovnet.selection.models.causal_memory import FullSongCausalMemoryHead
from stepcovnet.selection.models.common import (
    _init_module,
    _make_arrow_head,
    _match_audio_dtype,
    _run_lstm,
    _select_step_slice,
    _slice_mem_state,
)
from stepcovnet.selection.models.ddcl_branches import BidirectionalAudioRhythmEncoder
from stepcovnet.selection.models.motif_v3_head import MotifV3CandidateHead


class DdcSelectionModel(nn.Module):
    """Paper-faithful DDC conditional LSTM step selector (`donahue2017ddc` §4.4).

    Uses a 17-dim bag-of-arrows representation (or learned embedding) for the
    previous step concatenated with real-valued rhythm side features
    ``[delta_beat_prev, delta_beat_next, beat_phase]``, passed through a
    2-layer 128-unit LSTM with 50% dropout and a 256-class softmax head.

    Attributes:
        bag_table: Registered buffer holding the ``(258, 17)`` bag-of-arrows table.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices.
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux indices
            used when ``use_biaudio_encoder=True``.

    Args:
        aux_dim: Number of per-step scalar auxiliary features.
        lstm_units: Hidden units per LSTM layer (paper: ``128``).
        lstm_layers: Number of stacked LSTM layers (paper: ``2``).
        dropout_rate: Input-to-output dropout after LSTM layers (paper: ``0.5``).
        use_bag_of_arrows: When True, use fixed 17-dim DDC bag-of-arrows lookup.
        use_aux_head_skip: When True, add a per-step causal residual MLP
            projecting ``aux`` directly into ``lstm_units`` before ``head``.
        aux_head_skip_dim: Hidden width of the optional ``aux_head_skip`` MLP.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused causally before ``head``.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        biaudio_dim: Optional hidden width for the bidirectional audio-rhythm
            encoder (``0`` preserves legacy ``max(32, lstm_units)``).
        audio_aux_indices: Non-autoregressive aux column indices.
        use_ddc_step_mert: Project pre-pooled ``(2, D)`` pre/post onset MERT
            step features into the LSTM input and optional BiAudio encoder.
        mert_dim: Input per-frame MERT embedding dimension.
        ddc_step_mert_dim: Hidden projection width for step MERT features.
        ddc_step_mert_bottleneck_dim: Optional compact bottleneck width
            (``> 0``) for ``use_ddc_step_mert`` using ``Linear + LayerNorm +
            GELU + Dropout`` directly into LSTM/BiAudio (``0`` = legacy).
        ddc_step_mert_dropout: Dropout rate on projected step MERT features.
        use_causal_song_memory: Enable full-song causal memory attention +
            Klein-4 equivariant pointer-copy logit bias.
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead`.
        mtp_horizons: Optional number of auxiliary multi-token prediction heads
            ``t+1 .. t+K`` (``0`` disables).
        use_k4_equivariant_head: Replace dense ``Linear(lstm_units, 256)`` heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
    """

    bag_table: torch.Tensor
    audio_aux_idx: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        lstm_units: int = 128,
        lstm_layers: int = 2,
        dropout_rate: float = 0.5,
        use_bag_of_arrows: bool = True,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        biaudio_dim: int = 0,
        audio_aux_indices: tuple[int, ...] | None = None,
        use_ddc_step_mert: bool = False,
        mert_dim: int = constants.MERT_DIM,
        ddc_step_mert_dim: int = 128,
        ddc_step_mert_bottleneck_dim: int = 0,
        ddc_step_mert_dropout: float = 0.3,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        mtp_horizons: int = 0,
        use_k4_equivariant_head: bool = False,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.lstm_units = int(lstm_units)
        self.lstm_layers = int(lstm_layers)
        self.dropout_rate = float(dropout_rate)
        self.use_bag_of_arrows = bool(use_bag_of_arrows)
        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip_dim = int(aux_head_skip_dim)
        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.use_ddc_step_mert = bool(use_ddc_step_mert)
        self.mert_dim = max(1, int(mert_dim))
        self.ddc_step_mert_dim = max(1, int(ddc_step_mert_dim))
        self.ddc_step_mert_bottleneck_dim = max(0, int(ddc_step_mert_bottleneck_dim))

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

        self.step_mert_norm: itgpt_tx.ItgptRmsNorm | None = None
        self.step_mert_proj: nn.Module | None = None
        self.step_mert_drop: nn.Dropout | None = None
        step_mert_in = 0
        if self.use_ddc_step_mert:
            self.step_mert_norm = itgpt_tx.ItgptRmsNorm(self.mert_dim)
            if self.ddc_step_mert_bottleneck_dim > 0:
                b_dim = self.ddc_step_mert_bottleneck_dim
                proj_seq = nn.Sequential(
                    nn.Linear(self.mert_dim * 2, b_dim),
                    nn.LayerNorm(b_dim),
                    nn.GELU(),
                    nn.Dropout(float(ddc_step_mert_dropout)),
                )
                proj_seq.apply(_init_module)
                self.step_mert_proj = proj_seq
                step_mert_in = b_dim
            else:
                self.step_mert_proj = nn.Linear(
                    self.mert_dim * 2, self.ddc_step_mert_dim
                )
                self.step_mert_drop = nn.Dropout(float(ddc_step_mert_dropout))
                _init_module(self.step_mert_proj)
                step_mert_in = self.ddc_step_mert_dim

        self.lstm = nn.LSTM(
            input_size=tok_dim + self.aux_dim + step_mert_in,
            hidden_size=self.lstm_units,
            num_layers=self.lstm_layers,
            batch_first=True,
            dropout=self.dropout_rate if self.lstm_layers > 1 else 0.0,
        )
        self.out_drop = nn.Dropout(self.dropout_rate)
        self.aux_head_skip: nn.Sequential | None
        if self.use_aux_head_skip:
            skip_w = max(1, int(self.aux_head_skip_dim))
            self.aux_head_skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(self.dropout_rate),
                nn.Linear(skip_w, self.lstm_units),
                nn.LayerNorm(self.lstm_units),
            )
            self.aux_head_skip.apply(_init_module)
        else:
            self.aux_head_skip = None

        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        d_bi = 0
        if self.use_biaudio_encoder:
            d_bi = (
                int(biaudio_dim) if int(biaudio_dim) > 0 else max(32, self.lstm_units)
            )
            bi_heads = 4
            while d_bi % bi_heads != 0:
                bi_heads -= 1
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux) + step_mert_in,
                d_model=d_bi,
                n_heads=bi_heads,
                n_layers=int(biaudio_layers),
                dropout=min(0.2, self.dropout_rate),
            )
            self.biaudio_proj = nn.Linear(d_bi, self.lstm_units)
            self.biaudio_gate = nn.Parameter(torch.full((self.lstm_units,), 0.1))
            self.biaudio_drop = nn.Dropout(self.dropout_rate)
            _init_module(self.biaudio_proj)

        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=self.lstm_units,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                dropout=min(0.2, self.dropout_rate),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = (
            FullSongCausalMemoryHead(
                hidden_dim=self.lstm_units,
                audio_rhythm_dim=len(resolved_audio_aux) + step_mert_in + d_bi,
                mem_dim=int(causal_song_memory_dim),
                n_heads=4,
                dropout=min(0.2, self.dropout_rate),
            )
            if self.use_causal_song_memory
            else None
        )
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self.head: nn.Module = _make_arrow_head(
            self.lstm_units, use_k4=self.use_k4_equivariant_head
        )
        self.mtp_horizons = max(0, int(mtp_horizons))
        self.mtp_heads: nn.ModuleList | None = None
        if self.mtp_horizons > 0:
            self.mtp_heads = nn.ModuleList(
                [
                    _make_arrow_head(
                        self.lstm_units, use_k4=self.use_k4_equivariant_head
                    )
                    for _ in range(self.mtp_horizons)
                ]
            )

    def _embed_tokens(self, prev_tokens: torch.Tensor) -> torch.Tensor:
        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        if self.use_bag_of_arrows:
            return nn_func.embedding(toks, self.bag_table)
        assert self.token_emb is not None
        return self.token_emb(toks)

    def _encode_step_mert(
        self, step_audio: torch.Tensor | None, target_dtype: torch.dtype
    ) -> torch.Tensor:
        if step_audio is None:
            raise ValueError("step_audio is required when use_ddc_step_mert=True")
        assert self.step_mert_norm is not None and self.step_mert_proj is not None
        aud = _match_audio_dtype(step_audio, target_dtype)
        win_len = int(aud.shape[2])
        if win_len == 2:
            pre_mean = aud[:, :, 0, :]
            post_mean = aud[:, :, 1, :]
        else:
            mid = win_len // 2
            pre_mean = aud[:, :, : mid + 1, :].mean(dim=2)
            post_mean = aud[:, :, mid:, :].mean(dim=2)
        pooled = torch.cat(
            [self.step_mert_norm(pre_mean), self.step_mert_norm(post_mean)],
            dim=-1,
        )
        if self.ddc_step_mert_bottleneck_dim > 0:
            return self.step_mert_proj(pooled).to(target_dtype)
        assert self.step_mert_drop is not None
        return self.step_mert_drop(nn_func.gelu(self.step_mert_proj(pooled))).to(
            target_dtype
        )

    def encode_step_mert(
        self, step_audio: torch.Tensor, target_dtype: torch.dtype
    ) -> torch.Tensor:
        """Encode per-step pre-pooled/window MERT features to ``target_dtype``."""
        return self._encode_step_mert(step_audio, target_dtype)

    def _build_biaudio_input(
        self, aux: torch.Tensor, step_mert_emb: torch.Tensor | None
    ) -> torch.Tensor:
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        if step_mert_emb is not None:
            return torch.cat([aux_for_audio, step_mert_emb], dim=-1)
        return aux_for_audio

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        step_mert_emb: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio-rhythm aux context ``(B, L, D)``.

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            step_audio: Optional pre-pooled ``(B, L, 2, D)`` or raw
                ``(B, L, W, D)`` step MERT features when ``use_ddc_step_mert=True``.
            step_mert_emb: Optional pre-encoded step MERT embeddings
                ``(B, L, D_mert_hidden)`` to skip duplicate projections.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Encoded context tensor ``(B, L, d_bi)``.
        """
        assert self.biaudio_encoder is not None
        eff_step_mert = (
            step_mert_emb
            if step_mert_emb is not None
            else (
                self._encode_step_mert(step_audio, aux.dtype)
                if self.use_ddc_step_mert
                else None
            )
        )
        return self.biaudio_encoder(
            self._build_biaudio_input(aux, eff_step_mert),
            valid_mask=valid_mask,
        )

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        step_mert_emb: torch.Tensor | None = None,
        hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
        valid_mask: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        memory_state: tuple[torch.Tensor, ...] | None = None,
        return_future: bool = False,
    ) -> dict[str, Any]:
        """Run causal LSTM forward pass returning ``logits`` ``(B, L, 256)``.

        Args:
            prev_tokens: Previous arrow token IDs ``(B, L)``.
            aux: Per-step rhythm/side features ``(B, L, aux_dim)``.
            step_audio: Optional pre-pooled ``(B, L, 2, D)`` or raw
                ``(B, L, W, D)`` step MERT features when ``use_ddc_step_mert=True``.
            step_mert_emb: Optional pre-encoded step MERT embeddings
                ``(B, L, D_mert_hidden)`` to skip redundant projection.
            hidden: Optional ``(h, c)`` LSTM state for incremental decoding.
            valid_mask: Optional boolean validity mask ``(B, L)``.
            biaudio_ctx: Optional pre-encoded bidirectional audio/rhythm context.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, L, K, 55)``.
            motif_cand_targets: Optional Motif v3 K4 target tensor ``(B, L, K, 4)``.
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, L, K)``.
            memory_state: Optional cached KV tuple from the previous incremental
                step when ``use_causal_song_memory=True``.

        Returns:
            Dict with ``logits`` ``(B, L, 256)``, ``hidden`` tuple, and
            optional ``memory_state``.
        """
        seq_len = int(prev_tokens.shape[1])
        tok_feat = self._embed_tokens(prev_tokens).to(aux.dtype)
        eff_step_mert = (
            step_mert_emb.to(aux.dtype)
            if step_mert_emb is not None
            else (
                self._encode_step_mert(step_audio, aux.dtype)
                if self.use_ddc_step_mert
                else None
            )
        )
        x = (
            torch.cat([tok_feat, aux, eff_step_mert], dim=-1)
            if eff_step_mert is not None
            else torch.cat([tok_feat, aux], dim=-1)
        )
        out, next_hidden = _run_lstm(self.lstm, x, hidden)
        h = self.out_drop(out)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux.to(h.dtype))
        b_ctx_mem: torch.Tensor | None = None
        if (
            self.biaudio_encoder is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            b_ctx = (
                biaudio_ctx
                if biaudio_ctx is not None
                else self.biaudio_encoder(
                    self._build_biaudio_input(aux, eff_step_mert),
                    valid_mask=valid_mask,
                )
            )
            b_ctx_mem = b_ctx
            h = h + self.biaudio_drop(
                self.biaudio_gate.to(h.dtype)
                * self.biaudio_proj(b_ctx[:, :seq_len, :].to(h.dtype))
            )
        future_logits = (
            [m_head(h).float() for m_head in self.mtp_heads]
            if (return_future and self.mtp_heads is not None)
            else []
        )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h, copy_delta = self.motif_v3_head(
                h, motif_cand_feats, motif_cand_targets, motif_cand_valid
            )
        next_mem_state: tuple[torch.Tensor, ...] | None = None
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_biaudio_input(aux, eff_step_mert)
            if b_ctx_mem is not None:
                aud_for_mem = torch.cat(
                    [aud_for_mem, b_ctx_mem[:, :seq_len, :].to(aud_for_mem.dtype)],
                    dim=-1,
                )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h,
                aud_for_mem,
                prev_tokens,
                valid_mask=valid_mask,
                memory_state=memory_state,
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )
        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        res: dict[str, Any] = {"logits": logits, "hidden": next_hidden}
        if next_mem_state is not None:
            res["memory_state"] = next_mem_state
        if return_future and self.mtp_heads is not None:
            res["future_logits"] = future_logits
        return res

    def init_freerun_cache(
        self,
        batch_size: int,
        *,
        step_mert_emb: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Initialize incremental LSTM, audio, and optional static memory state."""
        eff_dev = (
            device
            if device is not None
            else (
                step_mert_emb.device
                if step_mert_emb is not None
                else (
                    biaudio_ctx.device
                    if biaudio_ctx is not None
                    else self.head.weight.device
                    if hasattr(self.head, "weight")
                    else next(self.parameters()).device
                )
            )
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                step_mert_emb.dtype
                if step_mert_emb is not None
                else (
                    biaudio_ctx.dtype
                    if biaudio_ctx is not None
                    else next(self.parameters()).dtype
                )
            )
        )
        b = max(1, int(batch_size))
        lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
        mem_state: Any = None
        if static_cache:
            lstm_dev = cast(torch.device, eff_dev)
            n_layers = cast(int, self.lstm_layers)
            n_units = int(self.lstm_units)
            lstm_hidden = (
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
                torch.zeros(
                    (n_layers, b, n_units),
                    device=lstm_dev,
                    dtype=eff_dtype,
                ),
            )
            if self.causal_song_memory_head is not None and max_steps is not None:
                mem_state = self.causal_song_memory_head.init_static_state(
                    b, int(max_steps), device=lstm_dev, dtype=eff_dtype
                )
        return {
            "lstm_hidden": lstm_hidden,
            "mem_state": mem_state,
            "step_mert_emb": step_mert_emb,
            "biaudio_ctx": biaudio_ctx,
            "static_cache": bool(static_cache),
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached DDC LSTM, audio, and memory state to ``:active_b``."""
        n = int(active_b)
        lstm_h = cache["lstm_hidden"]
        sme = cache.get("step_mert_emb")
        bi = cache.get("biaudio_ctx")
        return {
            "lstm_hidden": (
                (lstm_h[0][:, :n, :].contiguous(), lstm_h[1][:, :n, :].contiguous())
                if lstm_h is not None
                else None
            ),
            "mem_state": _slice_mem_state(cache.get("mem_state"), n),
            "step_mert_emb": sme[:n] if sme is not None else None,
            "biaudio_ctx": bi[:n] if bi is not None else None,
            "static_cache": bool(cache.get("static_cache", False)),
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
        """Run one incremental DDC step returning ``({"logits": (B, 256)}, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        sme = cache.get("step_mert_emb")
        sme_step = (
            _select_step_slice(sme, step_idx, keep_time_dim=True).to(aux_in.dtype)
            if sme is not None
            else None
        )
        tok_feat = self._embed_tokens(tok_in).to(aux_in.dtype)
        x = (
            torch.cat([tok_feat, aux_in, sme_step], dim=-1)
            if sme_step is not None
            else torch.cat([tok_feat, aux_in], dim=-1)
        )
        cur_hidden = cache["lstm_hidden"]
        out, next_hidden = _run_lstm(self.lstm, x, cur_hidden)
        if cache.get("static_cache", False) and cur_hidden is not None:
            cur_hidden[0].copy_(next_hidden[0])
            cur_hidden[1].copy_(next_hidden[1])
            next_hidden = cur_hidden
        h = self.out_drop(out)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_in.to(h.dtype))
        bi_ctx = cache.get("biaudio_ctx")
        bi_step = (
            _select_step_slice(bi_ctx, step_idx, keep_time_dim=True)
            if bi_ctx is not None
            else None
        )
        if (
            bi_step is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            h = h + self.biaudio_drop(
                self.biaudio_gate.to(h.dtype) * self.biaudio_proj(bi_step.to(h.dtype))
            )
        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                (
                    motif_cand_targets.unsqueeze(1)
                    if motif_cand_targets.ndim == 3
                    else motif_cand_targets
                )
                if motif_cand_targets is not None
                else None
            )
            cv = (
                (
                    motif_cand_valid.unsqueeze(1)
                    if motif_cand_valid.ndim == 2
                    else motif_cand_valid
                )
                if motif_cand_valid is not None
                else None
            )
            h, copy_delta = self.motif_v3_head(h, cf, ct, cv)
        next_mem_state = cache.get("mem_state")
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_biaudio_input(aux_in, sme_step)
            if bi_step is not None:
                aud_for_mem = torch.cat(
                    [aud_for_mem, bi_step.to(aud_for_mem.dtype)], dim=-1
                )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h,
                aud_for_mem,
                tok_in,
                memory_state=next_mem_state,
                step_idx=step_idx,
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )
        logits = self.head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "lstm_hidden": next_hidden,
            "mem_state": next_mem_state,
        }
        return {"logits": logits[:, 0, :]}, next_cache
