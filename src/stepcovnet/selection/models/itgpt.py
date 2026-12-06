"""ITGPT hierarchical Transformer + cross-attention step selection model."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models.causal_memory import FullSongCausalMemoryHead
from stepcovnet.selection.models.common import (
    _init_module,
    _make_arrow_head,
    _select_step_slice,
    _slice_mem_state,
)
from stepcovnet.selection.models.ddcl_branches import BidirectionalAudioRhythmEncoder
from stepcovnet.selection.models.itgpt_attention import _CrossAttentionBlock
from stepcovnet.selection.models.itgpt_audio import ItgptSelectionAudioEncoder
from stepcovnet.selection.models.itgpt_blocks import (
    _BucketedAuxEncoder,
    _FiLMTransformerBlock,
)
from stepcovnet.selection.models.motif_v3_head import MotifV3CandidateHead
from stepcovnet.selection.models.seq_base import _BaseSeqSelectionModel


class ItgptSelectionModel(_BaseSeqSelectionModel):
    """Paper-faithful ITGPT step selection Transformer (`omalley2026itgpt` §5.4).

    Faithfully mirrors ``ITGPTSymModel`` in ``miguelomalley/ITGPT/sym.py``:
      1. Step audio encoder (4-layer Conv2D + RMSNorm + 4-codebook cosine RVQ
         + 2D pos emb + local Transformer + attention pooling + CNN bypass
         gate; or ``ITGPTs`` conv downsampler; or MERT encoder).
      2. Discrete musical-rhythm ``_BucketedAuxEncoder`` for ``[Δprev, Δnext]``.
      3. Audio context path: 2 FiLM + T5 relative-bias self-attention blocks
         conditioned strictly on non-autoregressive aux columns.
      4. Causal step decoder: ``d_pre = d_model // 2`` token embedding +
         6 FiLM + T5-bias causal self-attention blocks -> ``proj_up`` to
         ``d_model`` -> optional StepCOVNet step-aligned audio residual ->
         2 interleaved (cross-attention + causal self-attention) blocks ->
         6 T5-bias causal self-attention blocks -> ProphetNet 4-horizon heads.

    Attributes:
        audio_aux_idx: Non-persistent buffer of non-autoregressive aux column
            indices passed to ``audio_aux_enc`` so bidirectional audio layers
            never observe causal hold states.
        bag_table: Non-persistent buffer holding the ``(258, 17)`` 4-panel
            bag-of-arrows lookup table.

    Args:
        aux_dim: Per-step rhythm/side scalar feature dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        context_len: Maximum step sequence window length (paper: ``500``).
        audio_radius: Audio frame radius around each step (paper: ``10``).
        d_model: Main Transformer width (``256`` or ``512``).
        n_heads: Attention head count (paper: ``8``).
        n_audio_layers: Audio self-attention layer count (paper: ``2``).
        n_pre_cross_layers: Causal layers before cross-attention (paper: ``6``).
        n_cross_layers: Interleaved cross-attention layer count (paper: ``2``).
        n_post_cross_layers: Causal layers after cross-attention (paper: ``6``).
        cnn_hidden: Base CNN channel width (``32``).
        dropout: Transformer dropout rate (``0.1``).
        audio_dropout: Extra dropout for audio encoder and aligned fusion
            (``0.0`` falls back to ``dropout``).
        use_rvq: Enable 4-codebook cosine RVQ in log-mel encoder.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per codebook (reference: ``512``).
        rvq_commitment_weight: Commitment loss weight.
        use_small_audio_encoder: Use ``ITGPTs`` small audio encoder.
        use_mert_attack_sustain: Use pre/post onset attack-sustain mean pool
            for MERT windows.
        use_abs_pos: Add learned ``step_pos`` and ``audio_pos`` embeddings.
        use_aligned_audio_fusion: Inject step-aligned ``audio_ctx[t]`` directly
            into ``h[t]`` via a learnable gate and enable T5 relative bias in
            cross-attention blocks.
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection
            onto step token embeddings and project ``step_aux`` into post-cross
            FiLM layers.
        use_aux_head_skip: Project causal ``step_aux`` through a direct
            residual MLP onto ``final_norm(h)`` before classification heads.
        aux_head_skip_dim: Hidden width of the ``aux_head_skip`` MLP.
        audio_aux_indices: Optional subset of ``aux`` column indices safe for
            the bidirectional audio encoder (excludes causal hold states).
        prophetnet_horizons: Multi-step training heads (paper: ``4``).
        mert_dim: Feature width for MERT audio embeddings.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside :class:`MotifV3CandidateHead`.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over
            ``audio_aux_indices`` fused causally into decoder steps.
        biaudio_layers: Layer count for the bidirectional audio-rhythm encoder.
        use_causal_song_memory: Enable full-song causal memory attention +
            Klein-4 equivariant pointer-copy logit bias.
        causal_song_memory_dim: Hidden width inside
            :class:`FullSongCausalMemoryHead`.
        use_k4_equivariant_head: Replace dense ``Linear(d_model, 256)`` heads
            with orbit-shared :class:`K4EquivariantHead` (default ``False``).
    """

    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor

    def __init__(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str = constants.AUDIO_TYPE_MEL,
        context_len: int = constants.ITGPT_CONTEXT_LEN,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        d_model: int = 256,
        n_heads: int = 8,
        n_audio_layers: int = 2,
        n_pre_cross_layers: int = 6,
        n_cross_layers: int = 2,
        n_post_cross_layers: int = 6,
        cnn_hidden: int = 32,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 512,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        use_abs_pos: bool = True,
        use_aligned_audio_fusion: bool = False,
        use_factored_step_input: bool = False,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        audio_aux_indices: tuple[int, ...] | None = None,
        prophetnet_horizons: int = constants.ITGPT_PROPHETNET_HORIZONS,
        mert_dim: int = constants.MERT_DIM,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        use_k4_equivariant_head: bool = False,
    ) -> None:
        super().__init__()
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.context_len = int(context_len)
        self.d_model = int(d_model)
        self.d_pre = max(32, self.d_model // 2)
        self.pre_heads = max(1, int(n_heads) // 2)
        while self.d_pre % self.pre_heads != 0:
            self.pre_heads -= 1
        self.prophetnet_horizons = int(prophetnet_horizons)
        self.use_abs_pos = bool(use_abs_pos)
        self.use_aligned_audio_fusion = bool(use_aligned_audio_fusion)
        self.use_factored_step_input = bool(use_factored_step_input)
        eff_audio_drop = (
            float(audio_dropout) if float(audio_dropout) > 0.0 else float(dropout)
        )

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
            "bag_table",
            torch.from_numpy(constants.BAG_OF_ARROWS_TABLE.copy()),
            persistent=False,
        )

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.d_pre)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.d_pre)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            _init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.d_pre))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = nn.LayerNorm(self.d_pre)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = _BucketedAuxEncoder(self.aux_dim, self.d_pre, dropout)
        self.post_aux_proj: nn.Linear | None = (
            nn.Linear(self.d_pre, self.d_model)
            if self.use_factored_step_input
            else None
        )
        if self.post_aux_proj is not None:
            _init_module(self.post_aux_proj)
        self.audio_aux_enc = _BucketedAuxEncoder(
            len(resolved_audio_aux), self.d_model, dropout
        )

        self.has_audio = self.audio_feature_type != constants.AUDIO_TYPE_NONE
        self.aligned_audio_norm: nn.LayerNorm | None = None
        self.aligned_audio_proj: nn.Linear | None = None
        self.aligned_audio_gate: nn.Parameter | None = None
        self.aligned_audio_drop: nn.Dropout | None = None
        if self.has_audio:
            self.audio_encoder: ItgptSelectionAudioEncoder | None = (
                ItgptSelectionAudioEncoder(
                    audio_feature_type=self.audio_feature_type,
                    d_model=self.d_model,
                    audio_radius=audio_radius,
                    cnn_hidden=cnn_hidden,
                    n_heads=n_heads,
                    dropout=dropout,
                    audio_dropout=eff_audio_drop,
                    use_rvq=use_rvq,
                    rvq_num_quantizers=rvq_num_quantizers,
                    rvq_codebook_size=rvq_codebook_size,
                    rvq_commitment_weight=rvq_commitment_weight,
                    use_small_audio_encoder=use_small_audio_encoder,
                    use_mert_attack_sustain=use_mert_attack_sustain,
                    mert_dim=mert_dim,
                )
            )
            self.audio_pos: nn.Parameter | None = (
                nn.Parameter(torch.zeros(1, self.context_len, self.d_model))
                if self.use_abs_pos
                else None
            )
            if self.audio_pos is not None:
                nn.init.normal_(self.audio_pos, std=0.02)
            self.audio_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.kv_ln: nn.LayerNorm | None = nn.LayerNorm(self.d_model)
            self.kv_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.audio_layers = nn.ModuleList(
                [
                    _FiLMTransformerBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        is_causal=False,
                        use_film=True,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_audio_layers))
                ]
            )
            if self.use_aligned_audio_fusion:
                self.aligned_audio_norm = nn.LayerNorm(self.d_model)
                self.aligned_audio_proj = nn.Linear(self.d_model, self.d_model)
                self.aligned_audio_gate = nn.Parameter(torch.full((self.d_model,), 0.1))
                self.aligned_audio_drop = nn.Dropout(eff_audio_drop)
                _init_module(self.aligned_audio_proj)
            self.cross_layers = nn.ModuleList(
                [
                    _CrossAttentionBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        use_rel_pos_bias=self.use_aligned_audio_fusion,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_cross_layers))
                ]
            )
            self.cross_interleaved_self = nn.ModuleList(
                [
                    _FiLMTransformerBlock(
                        self.d_model,
                        n_heads,
                        dropout,
                        is_causal=True,
                        use_film=self.use_factored_step_input,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_cross_layers))
                ]
            )
        else:
            self.audio_encoder = None
            self.audio_pos = None
            self.audio_drop = None
            self.kv_ln = None
            self.kv_drop = None
            self.audio_layers = nn.ModuleList()
            self.cross_layers = nn.ModuleList()
            self.cross_interleaved_self = nn.ModuleList()

        self.pre_cross_layers = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_pre,
                    self.pre_heads,
                    dropout,
                    is_causal=True,
                    use_film=True,
                    max_len=max(2048, self.context_len),
                )
                for _ in range(int(n_pre_cross_layers))
            ]
        )
        self.proj_up = nn.Linear(self.d_pre, self.d_model)
        _init_module(self.proj_up)
        self.post_cross_layers = nn.ModuleList(
            [
                _FiLMTransformerBlock(
                    self.d_model,
                    n_heads,
                    dropout,
                    is_causal=True,
                    use_film=self.use_factored_step_input,
                    max_len=max(2048, self.context_len),
                )
                for _ in range(int(n_post_cross_layers))
            ]
        )
        self.final_norm = nn.LayerNorm(self.d_model)
        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip: nn.Sequential | None = None
        if self.use_aux_head_skip:
            skip_w = int(aux_head_skip_dim)
            skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(skip_w, self.d_model),
                nn.LayerNorm(self.d_model),
            )
            for layer in skip:
                _init_module(layer)
            self.aux_head_skip = skip
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self.heads = nn.ModuleList(
            [
                _make_arrow_head(self.d_model, use_k4=self.use_k4_equivariant_head)
                for _ in range(self.prophetnet_horizons)
            ]
        )

        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.biaudio_encoder: BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        if self.use_biaudio_encoder:
            self.biaudio_encoder = BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=self.d_model,
                n_heads=n_heads,
                n_layers=int(biaudio_layers),
                dropout=dropout,
                context_len=self.context_len,
                extra_feat_dim=self.d_model if self.has_audio else 0,
            )
            self.biaudio_proj = nn.Linear(self.d_model, self.d_model)
            self.biaudio_gate = nn.Parameter(torch.full((self.d_model,), 0.1))
            self.biaudio_drop = nn.Dropout(eff_audio_drop)
            _init_module(self.biaudio_proj)

        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.motif_v3_head: MotifV3CandidateHead | None = (
            MotifV3CandidateHead(
                hidden_dim=self.d_model,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                n_heads=n_heads,
                dropout=dropout,
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )
        self.use_causal_song_memory = bool(use_causal_song_memory)
        mem_aud_dim = (
            len(resolved_audio_aux)
            + (self.d_model if self.has_audio else 0)
            + (self.d_model if self.use_biaudio_encoder else 0)
        )
        self.causal_song_memory_head: FullSongCausalMemoryHead | None = (
            FullSongCausalMemoryHead(
                hidden_dim=self.d_model,
                audio_rhythm_dim=mem_aud_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=n_heads,
                dropout=dropout,
            )
            if self.use_causal_song_memory
            else None
        )

    def _run_seq_layers(
        self,
        h: torch.Tensor,
        *,
        seq_len: int,
        step_aux_emb: torch.Tensor,
        aux: torch.Tensor,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        audio_valid_mask: torch.Tensor | None,
        rdrop_dedup_audio: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run ITGPT pre-cross, cross-attention, post-cross, and BiAudio blocks."""
        for block in self.pre_cross_layers:
            h = block(h, step_aux_emb, valid_mask=valid_mask)

        h = self.proj_up(h)
        post_aux_emb: torch.Tensor | None = (
            self.post_aux_proj(step_aux_emb) if self.post_aux_proj is not None else None
        )

        if self.has_audio and audio_ctx is not None:
            aligned_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
            if aligned_delta is not None:
                h = h + aligned_delta
            mem_mask: torch.Tensor | None = None
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)
            for cross, self_blk in zip(
                self.cross_layers, self.cross_interleaved_self, strict=True
            ):
                h = cross(h, audio_ctx, memory_mask=mem_mask)
                h = self_blk(h, post_aux_emb, valid_mask=valid_mask)

        for block in self.post_cross_layers:
            h = block(h, post_aux_emb, valid_mask=valid_mask)

        bi_delta, b_ctx_mem = self._compute_biaudio_fusion(
            aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            seq_len=seq_len,
            target_dtype=h.dtype,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )
        if bi_delta is not None:
            h = h + bi_delta
        return h, b_ctx_mem

    def init_freerun_cache(
        self,
        batch_size: int,
        *,
        audio_ctx: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Initialize incremental KV-cache and precomputed audio state."""
        eff_dev = (
            device
            if device is not None
            else (
                audio_ctx.device
                if audio_ctx is not None
                else (
                    biaudio_ctx.device
                    if biaudio_ctx is not None
                    else self.proj_up.weight.device
                )
            )
        )
        eff_dtype = (
            dtype
            if dtype is not None
            else (
                audio_ctx.dtype
                if audio_ctx is not None
                else (
                    biaudio_ctx.dtype
                    if biaudio_ctx is not None
                    else self.proj_up.weight.dtype
                )
            )
        )
        aligned_audio_delta: torch.Tensor | None = None
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        cross_rel_tables: list[torch.Tensor | None] = []
        cross_k_arange: torch.Tensor | None = None
        cross_max_q: int | None = None
        mem_mask: torch.Tensor | None = None
        audio_ctx_mem: torch.Tensor | None = None
        if self.has_audio and audio_ctx is not None:
            actx = audio_ctx.to(eff_dtype)
            if (
                self.aligned_audio_norm is not None
                and self.aligned_audio_proj is not None
                and self.aligned_audio_gate is not None
                and self.aligned_audio_drop is not None
            ):
                aligned_audio_delta = self.aligned_audio_drop(
                    self.aligned_audio_gate.to(eff_dtype)
                    * self.aligned_audio_proj(self.aligned_audio_norm(actx))
                )
            if self.cross_layers:
                cross_kv = [
                    cast(Any, cross).precompute_kv(actx) for cross in self.cross_layers
                ]
                kv_len = int(actx.shape[1])
                cross_max_q = max(
                    kv_len, int(max_steps) if max_steps is not None else kv_len
                )
                cross_k_arange = torch.arange(kv_len, device=eff_dev, dtype=torch.long)
                cross_rel_tables = [
                    cast(Any, cross).precompute_rel_bias_table(
                        cross_max_q, kv_len, device=eff_dev, dtype=eff_dtype
                    )
                    for cross in self.cross_layers
                ]
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            if self.causal_song_memory_head is not None:
                audio_ctx_mem = actx

        biaudio_delta: torch.Tensor | None = None
        b_ctx_mem: torch.Tensor | None = None
        if (
            biaudio_ctx is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            b_ctx_mem = biaudio_ctx.to(eff_dtype)
            biaudio_delta = self.biaudio_drop(
                self.biaudio_gate.to(eff_dtype) * self.biaudio_proj(b_ctx_mem)
            )

        b = max(1, int(batch_size))
        cap = (
            max(1, int(max_cache_len))
            if (max_cache_len is not None and int(max_cache_len) > 0)
            else max(1, int(max_steps) if max_steps is not None else 512)
        )
        if static_cache:
            pre_cross_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.pre_cross_layers
            ]
            cross_self_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.cross_interleaved_self
            ]
            post_cross_kv: list[Any] = [
                cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
                for blk in self.post_cross_layers
            ]
            m_cap = int(max_steps) if max_steps is not None else cap
            mem_state = (
                self.causal_song_memory_head.init_static_state(
                    b, m_cap, device=eff_dev, dtype=eff_dtype
                )
                if self.causal_song_memory_head is not None
                else None
            )
        else:
            pre_cross_kv = [None] * len(self.pre_cross_layers)
            cross_self_kv = [None] * len(self.cross_interleaved_self)
            post_cross_kv = [None] * len(self.post_cross_layers)
            mem_state = None

        return {
            "pre_cross_kv": pre_cross_kv,
            "cross_self_kv": cross_self_kv,
            "post_cross_kv": post_cross_kv,
            "cross_kv": cross_kv,
            "cross_rel_tables": cross_rel_tables,
            "cross_k_arange": cross_k_arange,
            "cross_max_q": cross_max_q,
            "mem_mask": mem_mask,
            "aligned_audio_delta": aligned_audio_delta,
            "audio_ctx_mem": audio_ctx_mem,
            "biaudio_delta": biaudio_delta,
            "b_ctx_mem": b_ctx_mem,
            "mem_state": mem_state,
            "max_cache_len": max_cache_len,
            "static_cache": bool(static_cache),
        }

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached ITGPT KV/memory/audio tensors to active batch ``:active_b``."""
        n = int(active_b)

        def _slice_kv(kv: Any) -> Any:
            if kv is None:
                return None
            if isinstance(kv, dict):
                return {
                    **kv,
                    "k_buf": kv["k_buf"][:n],
                    "v_buf": kv["v_buf"][:n],
                }
            return (kv[0][:n], kv[1][:n])

        return {
            "pre_cross_kv": [_slice_kv(kv) for kv in cache["pre_cross_kv"]],
            "cross_self_kv": [_slice_kv(kv) for kv in cache["cross_self_kv"]],
            "post_cross_kv": [_slice_kv(kv) for kv in cache["post_cross_kv"]],
            "cross_kv": (
                [(k[:n], v[:n]) for k, v in cache["cross_kv"]]
                if cache["cross_kv"] is not None
                else None
            ),
            "cross_rel_tables": cache.get("cross_rel_tables", []),
            "cross_k_arange": cache.get("cross_k_arange"),
            "cross_max_q": cache.get("cross_max_q"),
            "mem_mask": (
                cache["mem_mask"][:n] if cache["mem_mask"] is not None else None
            ),
            "aligned_audio_delta": (
                cache["aligned_audio_delta"][:n]
                if cache["aligned_audio_delta"] is not None
                else None
            ),
            "audio_ctx_mem": (
                cache["audio_ctx_mem"][:n]
                if cache["audio_ctx_mem"] is not None
                else None
            ),
            "biaudio_delta": (
                cache["biaudio_delta"][:n]
                if cache["biaudio_delta"] is not None
                else None
            ),
            "b_ctx_mem": (
                cache["b_ctx_mem"][:n] if cache["b_ctx_mem"] is not None else None
            ),
            "mem_state": _slice_mem_state(cache.get("mem_state"), n),
            "max_cache_len": cache["max_cache_len"],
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
        """Run single-step incremental decoding returning ``(out_dict, cache)``."""
        tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
        aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
        toks = tok_in.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        step_aux_emb = self.step_aux_enc(aux_in)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            max_p = int(self.step_pos.shape[1]) - 1
            if isinstance(step_idx, torch.Tensor):
                pos_t = step_idx.clamp(0, max_p)
                h = h + _select_step_slice(self.step_pos, pos_t).to(tok_emb.dtype)
            else:
                pos_i = min(int(step_idx), max_p)
                h = h + self.step_pos[:, pos_i : pos_i + 1, :].to(tok_emb.dtype)
        h = self.tok_drop(self.tok_ln(h))

        max_cl = cache["max_cache_len"]
        pre_kv = list(cache["pre_cross_kv"])
        for i, block in enumerate(self.pre_cross_layers):
            h, pre_kv[i] = cast(Any, block).forward_step(
                h, step_aux_emb, pre_kv[i], pos_idx=step_idx, max_cache_len=max_cl
            )
        h = self.proj_up(h)
        post_aux_emb = (
            self.post_aux_proj(step_aux_emb) if self.post_aux_proj is not None else None
        )

        aligned_delta = cache["aligned_audio_delta"]
        if aligned_delta is not None:
            if isinstance(step_idx, torch.Tensor):
                h = h + _select_step_slice(aligned_delta, step_idx).to(h.dtype)
            elif int(step_idx) < int(aligned_delta.shape[1]):
                h = h + aligned_delta[:, int(step_idx) : int(step_idx) + 1, :].to(
                    h.dtype
                )

        cross_self_kv = list(cache["cross_self_kv"])
        cross_kv = cache["cross_kv"]
        if self.has_audio and cross_kv is not None:
            mem_mask = cache["mem_mask"]
            rel_tables = cache.get("cross_rel_tables") or [None] * len(
                self.cross_layers
            )
            k_arange = cache.get("cross_k_arange")
            max_q = cache.get("cross_max_q")
            for i, (cross, self_blk, c_kv, r_tbl) in enumerate(
                zip(
                    self.cross_layers,
                    self.cross_interleaved_self,
                    cross_kv,
                    rel_tables,
                    strict=True,
                )
            ):
                h = cast(Any, cross).forward_step(
                    h,
                    c_kv,
                    pos_idx=step_idx,
                    memory_mask=mem_mask,
                    rel_bias_table=r_tbl,
                    k_arange=k_arange,
                    max_q_len=max_q,
                )
                h, cross_self_kv[i] = cast(Any, self_blk).forward_step(
                    h,
                    post_aux_emb,
                    cross_self_kv[i],
                    pos_idx=step_idx,
                    max_cache_len=max_cl,
                )

        post_kv = list(cache["post_cross_kv"])
        for i, block in enumerate(self.post_cross_layers):
            h, post_kv[i] = cast(Any, block).forward_step(
                h, post_aux_emb, post_kv[i], pos_idx=step_idx, max_cache_len=max_cl
            )

        biaudio_delta = cache["biaudio_delta"]
        if biaudio_delta is not None:
            if isinstance(step_idx, torch.Tensor):
                h = h + _select_step_slice(biaudio_delta, step_idx).to(h.dtype)
            elif int(step_idx) < int(biaudio_delta.shape[1]):
                h = h + biaudio_delta[:, int(step_idx) : int(step_idx) + 1, :].to(
                    h.dtype
                )

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_in.to(h.dtype))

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

        next_mem_state = cache["mem_state"]
        if self.causal_song_memory_head is not None:
            aux_for_mem = (
                aux_in.index_select(-1, self.audio_aux_idx)
                if self._slice_audio_aux
                else aux_in
            )
            mem_parts = [aux_for_mem]
            aud_mem = cache["audio_ctx_mem"]
            if self.has_audio and aud_mem is not None:
                mem_parts.append(
                    _select_step_slice(aud_mem, step_idx).to(aux_for_mem.dtype)
                )
            b_ctx_mem = cache["b_ctx_mem"]
            if b_ctx_mem is not None:
                mem_parts.append(
                    _select_step_slice(b_ctx_mem, step_idx).to(aux_for_mem.dtype)
                )
            aud_for_mem = (
                torch.cat(mem_parts, dim=-1) if len(mem_parts) > 1 else mem_parts[0]
            )
            h, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h, aud_for_mem, toks, memory_state=next_mem_state, step_idx=step_idx
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        next_cache = {
            **cache,
            "pre_cross_kv": pre_kv,
            "cross_self_kv": cross_self_kv,
            "post_cross_kv": post_kv,
            "mem_state": next_mem_state,
        }
        return {"logits": logits}, next_cache
