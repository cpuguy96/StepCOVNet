"""6th selection model family: Klein-4 Regular-Representation ITGPT (``k4_itgpt``).

Provides :class:`K4StreamItgptSelectionModel`, pairing PR #19's exact Klein-4
regular-representation 4-stream primitives (``(B, L, 4, D_g)`` with
:class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead` output heads)
with RoPE causal multi-head self-attention, shared-audio cross-attention
(projected ``1x`` into ``D_g`` and broadcast across streams), BF16-safe float32
LayerNorm, ``BiAudio``, ``MotifV3``, and ``FullSongCausalMemory``.
"""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.core import hold_duration
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2.models.families import gla as gla_model
from stepcovnet.stage2.models.families import (
    k4_itgpt_blocks,
    k4_itgpt_freerun,
    k4_itgpt_rope,
)

# Public re-exports from sibling primitives.
Bf16SafeLayerNorm = k4_itgpt_rope.Bf16SafeLayerNorm
K4RoPECausalSelfAttention = k4_itgpt_rope.K4RoPECausalSelfAttention
apply_rope = k4_itgpt_rope.apply_rope
apply_rope_at_pos = k4_itgpt_rope.apply_rope_at_pos
build_rope_cos_sin = k4_itgpt_rope.build_rope_cos_sin

K4ItgptCrossBlock = k4_itgpt_blocks.K4ItgptCrossBlock
K4ItgptSelfBlock = k4_itgpt_blocks.K4ItgptSelfBlock

forward_k4_itgpt_step = k4_itgpt_freerun.forward_k4_itgpt_step
init_k4_itgpt_freerun_cache = k4_itgpt_freerun.init_k4_itgpt_freerun_cache
slice_k4_itgpt_freerun_cache = k4_itgpt_freerun.slice_k4_itgpt_freerun_cache

# Non-__all__ compatibility aliases for pre-split private imports.
_Bf16SafeLayerNorm = Bf16SafeLayerNorm
_K4RoPECausalSelfAttention = K4RoPECausalSelfAttention
_apply_rope = apply_rope
_apply_rope_at_pos = apply_rope_at_pos
_build_rope_cos_sin = build_rope_cos_sin
_K4ItgptCrossBlock = K4ItgptCrossBlock
_K4ItgptSelfBlock = K4ItgptSelfBlock


class K4StreamItgptSelectionModel(gla_model._BaseGlaSelectionModel):
    """Exact Klein-4 regular-representation 4-stream RoPE + CrossAttn ITGPT family.

    Processes all four Klein-4 symmetry orientations ``(identity, L<->R, D<->U,
    180-deg)`` simultaneously as tensor shape ``(B, L, 4, D_g)`` (where
    ``D_g = d_model // 4``), keeping audio/BiAudio encoders at compact
    ``d_audio = min(256, d_model)`` capacity and projecting encoded audio ``1x``
    to ``D_g`` before broadcasting into interleaved cross-attention blocks.
    """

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
        context_len: int = constants.ITGPT_CONTEXT_LEN,
        audio_radius: int = constants.ITGPT_AUDIO_RADIUS,
        d_model: int = 384,
        n_heads: int = 8,
        stream_heads: int = 4,
        n_audio_layers: int = 1,
        n_pre_cross_layers: int = 4,
        n_cross_layers: int = 2,
        n_post_cross_layers: int = 2,
        ff_mult: int = 4,
        cnn_hidden: int = 32,
        dropout: float = 0.1,
        audio_dropout: float = 0.0,
        use_rvq: bool = True,
        rvq_num_quantizers: int = 4,
        rvq_codebook_size: int = 512,
        rvq_commitment_weight: float = 0.25,
        use_small_audio_encoder: bool = False,
        use_mert_attack_sustain: bool = False,
        use_abs_pos: bool = False,
        use_aligned_audio_fusion: bool = True,
        use_factored_step_input: bool = True,
        use_aux_head_skip: bool = False,
        aux_head_skip_dim: int = 128,
        audio_aux_indices: tuple[int, ...] | None = None,
        hold_state_slice: tuple[int, int] | None = None,
        panel_recency_slice: tuple[int, int] | None = None,
        motif_slice: tuple[int, int] | None = None,
        foot_stance_slice: tuple[int, int] | None = None,
        prophetnet_horizons: int = 1,
        mert_dim: int = constants.MERT_DIM,
        use_motif_v3_attention: bool = False,
        use_motif_v3_pointer_copy: bool = False,
        motif_v3_dim: int = 64,
        motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
        use_biaudio_encoder: bool = False,
        biaudio_layers: int = 2,
        use_causal_song_memory: bool = False,
        causal_song_memory_dim: int = 64,
        use_hold_duration_head: bool = False,
        use_roll_head: bool = False,
    ) -> None:
        super().__init__()
        d_model_i = int(d_model)
        if d_model_i < 16 or d_model_i % 4 != 0:
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for k4_itgpt, got {d_model}"
            )
        self.stream_dim = d_model_i // 4
        self.stream_heads = gla_model._resolve_divisor_heads(
            stream_heads, self.stream_dim
        )
        self.d_audio = 256 if d_model_i >= 256 else d_model_i
        self.audio_heads = gla_model._resolve_divisor_heads(n_heads, self.d_audio)
        self.prophetnet_horizons = max(1, int(prophetnet_horizons))
        self.use_factored_step_input = bool(use_factored_step_input)
        self.use_k4_equivariant_head = True
        self.use_hold_duration_head = bool(use_hold_duration_head)
        self.use_roll_head = bool(use_roll_head)

        self._init_shared_audio_and_heads(
            aux_dim=aux_dim,
            audio_feature_type=audio_feature_type,
            context_len=context_len,
            audio_radius=audio_radius,
            d_model=d_model_i,
            n_heads=n_heads,
            n_audio_layers=n_audio_layers,
            cnn_hidden=cnn_hidden,
            dropout=dropout,
            audio_dropout=audio_dropout,
            use_rvq=use_rvq,
            rvq_num_quantizers=rvq_num_quantizers,
            rvq_codebook_size=rvq_codebook_size,
            rvq_commitment_weight=rvq_commitment_weight,
            use_small_audio_encoder=use_small_audio_encoder,
            use_mert_attack_sustain=use_mert_attack_sustain,
            use_abs_pos=use_abs_pos,
            use_aligned_audio_fusion=use_aligned_audio_fusion,
            use_aux_head_skip=use_aux_head_skip,
            aux_head_skip_dim=aux_head_skip_dim,
            audio_aux_indices=audio_aux_indices,
            mert_dim=mert_dim,
            use_motif_v3_attention=use_motif_v3_attention,
            use_motif_v3_pointer_copy=use_motif_v3_pointer_copy,
            motif_v3_dim=motif_v3_dim,
            motif_v3_cand_dim=motif_v3_cand_dim,
            use_biaudio_encoder=use_biaudio_encoder,
            biaudio_layers=biaudio_layers,
            use_causal_song_memory=use_causal_song_memory,
            causal_song_memory_dim=causal_song_memory_dim,
            audio_dim=self.d_audio,
            fusion_dim=self.stream_dim,
            audio_heads=self.audio_heads,
            head_dim_heads=self.stream_heads,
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

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.stream_dim)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.stream_dim)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            models._init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.stream_dim))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = Bf16SafeLayerNorm(self.stream_dim)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.stream_dim, float(dropout)
        )

        self.pre_cross_layers = nn.ModuleList(
            [
                K4ItgptSelfBlock(
                    self.stream_dim,
                    self.stream_heads,
                    dropout=float(dropout),
                    use_film=True,
                    ff_mult=int(ff_mult),
                )
                for _ in range(max(0, int(n_pre_cross_layers)))
            ]
        )

        if self.has_audio:
            self.cross_audio_proj: nn.Linear | None = nn.Linear(
                self.d_audio, self.stream_dim
            )
            models._init_module(self.cross_audio_proj)
            n_cross = max(0, int(n_cross_layers))
            max_rel = max(2048, self.context_len)
            self.cross_layers = nn.ModuleList(
                [
                    K4ItgptCrossBlock(
                        self.stream_dim,
                        self.stream_heads,
                        dropout=float(dropout),
                        use_rel_pos_bias=self.use_aligned_audio_fusion,
                        max_len=max_rel,
                        ff_mult=int(ff_mult),
                    )
                    for _ in range(n_cross)
                ]
            )
            self.cross_interleaved_self = nn.ModuleList(
                [
                    K4ItgptSelfBlock(
                        self.stream_dim,
                        self.stream_heads,
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                        ff_mult=int(ff_mult),
                    )
                    for _ in range(n_cross)
                ]
            )
        else:
            self.cross_audio_proj = None
            self.cross_layers = nn.ModuleList()
            self.cross_interleaved_self = nn.ModuleList()

        self.post_cross_layers = nn.ModuleList(
            [
                K4ItgptSelfBlock(
                    self.stream_dim,
                    self.stream_heads,
                    dropout=float(dropout),
                    use_film=self.use_factored_step_input,
                    ff_mult=int(ff_mult),
                )
                for _ in range(max(0, int(n_post_cross_layers)))
            ]
        )
        self.final_norm = Bf16SafeLayerNorm(self.stream_dim)
        self.heads = nn.ModuleList(
            [
                gla_model.K4EquivariantHead(self.stream_dim)
                for _ in range(self.prophetnet_horizons)
            ]
        )
        self.hold_dur_head: nn.Module | None = (
            nn.Sequential(
                nn.Linear(self.stream_dim, self.stream_dim),
                nn.GELU(),
                nn.Linear(self.stream_dim, hold_duration.HOLD_DUR_NUM_BUCKETS),
            )
            if self.use_hold_duration_head
            else None
        )
        self.roll_head: nn.Module | None = (
            gla_model.K4EquivariantPanelRollHead(self.stream_dim)
            if self.use_roll_head
            else None
        )

    def forward(
        self,
        prev_tokens: torch.Tensor,
        aux: torch.Tensor,
        *,
        step_aux: torch.Tensor | None = None,
        step_audio: torch.Tensor | None = None,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        return_future: bool = True,
        tok_drop_p: float = 0.0,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
        rdrop_dedup_audio: bool = False,
    ) -> dict[str, Any]:
        """Run exact K4-equivariant 4-stream RoPE + CrossAttn ITGPT decoder."""
        b, seq_len = int(prev_tokens.shape[0]), int(prev_tokens.shape[1])
        audio_ctx, vq_loss = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=b,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_tok = aux if step_aux is None else step_aux
        toks, aux_tok = self._apply_tok_drop(toks, aux_tok, tok_drop_p)

        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]

        step_aux_emb = self.step_aux_enc(aux_streams)
        tok_emb = self.step_emb(toks_streams)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks_streams, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            h = h + self._slice_pos(self.step_pos, seq_len).unsqueeze(2).to(
                tok_emb.dtype
            )
        h = self.tok_drop(self.tok_ln(h))

        ref_self_block = (
            self.pre_cross_layers[0]
            if len(self.pre_cross_layers) > 0
            else (
                self.cross_interleaved_self[0]
                if len(self.cross_interleaved_self) > 0
                else (
                    self.post_cross_layers[0]
                    if len(self.post_cross_layers) > 0
                    else None
                )
            )
        )
        dev_type = h.device.type
        rope_dtype = (
            torch.get_autocast_dtype(dev_type)
            if dev_type in ("cuda", "cpu", "xla")
            and torch.is_autocast_enabled(dev_type)
            else h.dtype
        )
        rope_cos_sin = (
            build_rope_cos_sin(
                seq_len,
                cast(K4ItgptSelfBlock, ref_self_block).attn.inv_freq,
                h.device,
                dtype=rope_dtype,
            )
            if ref_self_block is not None
            else None
        )
        shared_self_mask: torch.Tensor | None = None
        shared_self_mask_is_invalid = False
        if seq_len > 0 and ref_self_block is not None:
            on_tpu = runtime.is_tpu_device(h.device)
            if valid_mask is not None:
                pos = torch.arange(seq_len, device=h.device)
                keep = (pos[:, None] >= pos[None, :]).view(1, 1, seq_len, seq_len)
                vm = valid_mask.to(torch.bool)
                diag = torch.eye(seq_len, device=h.device, dtype=torch.bool).view(
                    1, 1, seq_len, seq_len
                )
                base_mask = (keep & vm.view(b, 1, 1, seq_len)) | (
                    diag & (~vm.view(b, 1, seq_len, 1))
                )
                if on_tpu:
                    shared_self_mask = ~base_mask
                    shared_self_mask_is_invalid = True
                else:
                    shared_self_mask = base_mask
            elif on_tpu:
                pos = torch.arange(seq_len, device=h.device)
                shared_self_mask = (pos[:, None] < pos[None, :]).view(
                    1, 1, seq_len, seq_len
                )
                shared_self_mask_is_invalid = True

        pre_cond = step_aux_emb
        for block in self.pre_cross_layers:
            h = block(
                h,
                pre_cond,
                valid_mask=valid_mask,
                rope_cos_sin=rope_cos_sin,
                self_attn_mask=shared_self_mask,
                self_attn_mask_is_invalid=shared_self_mask_is_invalid,
            )

        post_cond = pre_cond if self.use_factored_step_input else None
        if self.has_audio and audio_ctx is not None:
            audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
            if audio_delta is not None:
                h = h + audio_delta.unsqueeze(-2)
            if self.cross_audio_proj is not None and len(self.cross_layers) > 0:
                if rdrop_dedup_audio and b > 1 and b % 2 == 0:
                    half = b // 2
                    audio_kv = self.cross_audio_proj(audio_ctx[:half].to(h.dtype))
                else:
                    audio_kv = self.cross_audio_proj(audio_ctx.to(h.dtype))
                mem_mask: torch.Tensor | None = None
                if audio_valid_mask is not None:
                    mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
                elif valid_mask is not None:
                    mem_mask = valid_mask[:, None, None, :].to(torch.bool)

                kv_len = int(audio_kv.shape[1])
                first_cross = cast(K4ItgptCrossBlock, self.cross_layers[0])
                shared_rel_buckets: torch.Tensor | None = None
                if first_cross.rel_pos_bias is not None and seq_len > 0 and kv_len > 0:
                    q_pos = torch.arange(seq_len, device=h.device)
                    k_pos = torch.arange(kv_len, device=h.device)
                    shared_rel_buckets = models._t5_relative_position_bucket(
                        k_pos[None, :] - q_pos[:, None],
                        num_buckets=first_cross.num_buckets,
                        max_distance=first_cross.max_distance,
                    )

                for cross, self_blk in zip(
                    self.cross_layers, self.cross_interleaved_self, strict=True
                ):
                    h = cross(
                        h,
                        audio_kv,
                        memory_mask=mem_mask,
                        rdrop_dedup_audio=rdrop_dedup_audio,
                        rel_buckets=shared_rel_buckets,
                    )
                    h = self_blk(
                        h,
                        post_cond,
                        valid_mask=valid_mask,
                        rope_cos_sin=rope_cos_sin,
                        self_attn_mask=shared_self_mask,
                        self_attn_mask_is_invalid=shared_self_mask_is_invalid,
                    )

        for block in self.post_cross_layers:
            h = block(
                h,
                post_cond,
                valid_mask=valid_mask,
                rope_cos_sin=rope_cos_sin,
                self_attn_mask=shared_self_mask,
                self_attn_mask_is_invalid=shared_self_mask_is_invalid,
            )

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
            h = h + bi_delta.unsqueeze(-2)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_streams.to(h.dtype))

        future_logits = (
            [head(h).float() for head in self.heads[1:]]
            if return_future and len(self.heads) > 1
            else []
        )

        logits = k4_itgpt_blocks.apply_k4_sequence_tail(
            self,
            h,
            toks=toks,
            aux=aux,
            audio_ctx=audio_ctx,
            b_ctx_mem=b_ctx_mem,
            valid_mask=valid_mask,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )
        out: dict[str, Any] = {
            "logits": logits,
            "future_logits": future_logits,
            "vq_loss": vq_loss,
        }
        if self.hold_dur_head is not None:
            out["hold_dur_logits"] = self.hold_dur_head(h.mean(dim=-2).float())
        if self.roll_head is not None:
            out["roll_logits"] = self.roll_head(h)
        return out

    def init_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None = None,
        audio_ctx: torch.Tensor | None = None,
        biaudio_ctx: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        audio_valid_mask: torch.Tensor | None = None,
        max_cache_len: int | None = None,
        max_steps: int | None = None,
        static_cache: bool = False,
        dtype: torch.dtype | None = None,
    ) -> dict[str, Any]:
        """Precompute encoders, cross-attention KVs, and empty RoPE KV caches."""
        return init_k4_itgpt_freerun_cache(
            self,
            aux,
            step_audio=step_audio,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            audio_valid_mask=audio_valid_mask,
            max_cache_len=max_cache_len,
            max_steps=max_steps,
            static_cache=static_cache,
            dtype=dtype,
        )

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice K4 RoPE KV caches, cross-attention KVs, and audio caches."""
        return slice_k4_itgpt_freerun_cache(self, cache, active_b)

    def forward_step(
        self,
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        step_aux: torch.Tensor | None = None,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run one exact K4 RoPE + CrossAttn incremental decoding step."""
        return forward_k4_itgpt_step(
            self,
            prev_token,
            aux_step,
            cache,
            step_idx=step_idx,
            step_aux=step_aux,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )


__all__ = [
    "Bf16SafeLayerNorm",
    "K4ItgptCrossBlock",
    "K4ItgptSelfBlock",
    "K4RoPECausalSelfAttention",
    "K4StreamItgptSelectionModel",
    "apply_rope",
    "apply_rope_at_pos",
    "build_rope_cos_sin",
    "forward_k4_itgpt_step",
    "init_k4_itgpt_freerun_cache",
    "slice_k4_itgpt_freerun_cache",
]
