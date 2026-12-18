"""2:1 GLA + sliding-window local causal attention hybrid selection model."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.baselines import transformer as itgpt_tx
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2.models.families.gla import base, blocks, layers


class GlaHybridSelectionModel(base._BaseGlaSelectionModel):
    """2:1 Chunked-GLA + Sliding-Window Causal Hybrid step selection model.

    Matches :class:`stepcovnet.stage2.models.ItgptSelectionModel`'s forward
    and encoder contract so it plugs cleanly into training, K4-RDrop, TPU/CUDA
    eval, and ensembling while introducing a genuinely non-Transformer,
    non-LSTM exponential-decay associative memory inductive bias.

    Args:
        aux_dim: Per-step rhythm/side scalar feature dimension.
        audio_feature_type: ``"mel"``, ``"mert"``, or ``"none"``.
        context_len: Maximum step sequence window length.
        audio_radius: Audio frame radius around each step.
        d_model: Main decoder hidden width.
        n_heads: Attention head count.
        n_layers: Total causal hybrid decoder blocks (2:1 GLA to LocalAttn).
        n_audio_layers: Bidirectional audio self-attention layer count.
        window_size: Causal sliding-window size for local attention layers.
        gla_chunk_size: Chunk size for :class:`ChunkedGatedLinearAttention`.
        cnn_hidden: Base CNN width for mel/ITGPTs audio encoder.
        dropout: Decoder and residual dropout probability.
        audio_dropout: Extra dropout for audio encoder paths (``0.0`` inherits
            ``dropout``).
        use_rvq: Enable 4-codebook cosine RVQ in log-mel audio encoder.
        rvq_num_quantizers: Residual codebook count.
        rvq_codebook_size: Entries per RVQ codebook.
        rvq_commitment_weight: RVQ commitment loss weight.
        use_small_audio_encoder: Use ITGPTs small audio encoder.
        use_mert_attack_sustain: Use pre/post attack-sustain mean pool for MERT.
        use_abs_pos: Add learned positional embeddings.
        use_aligned_audio_fusion: Gate step-aligned audio context into decoder.
        use_factored_step_input: Add 17-dim 4-panel bag-of-arrows projection and
            aux FiLM conditioning.
        use_aux_head_skip: Project causal ``step_aux`` residual before output head.
        aux_head_skip_dim: Hidden width for ``aux_head_skip``.
        audio_aux_indices: Non-autoregressive aux indices safe for bidirectional
            audio context layers (excludes causal hold states).
        prophetnet_horizons: Multi-horizon training head count.
        mert_dim: Feature width for MERT embeddings.
        use_motif_v3_attention: Enable Motif v3 multi-candidate cross-attention.
        use_motif_v3_pointer_copy: Enable Motif v3 causal K4 pointer-copy gate.
        motif_v3_dim: Hidden width inside Motif v3 candidate head.
        motif_v3_cand_dim: Per-candidate input feature width for Motif v3.
        use_biaudio_encoder: Enable bidirectional Transformer over non-causal
            audio/rhythm features fused into decoder steps.
        biaudio_layers: Layer count for bidirectional audio-rhythm encoder.
        use_causal_song_memory: Enable full-song causal memory attention + K4
            pointer-copy logit bias.
        causal_song_memory_dim: Hidden width for full-song causal memory head.
        use_k4_equivariant_head: Use :class:`K4EquivariantHead` (orbit-shared
            100-orbit output projection) instead of dense ``Linear(d, 256)``.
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
        n_layers: int = 9,
        n_audio_layers: int = 2,
        window_size: int = 32,
        gla_chunk_size: int = 16,
        local_every: int = 3,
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
        use_aligned_audio_fusion: bool = True,
        use_factored_step_input: bool = True,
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
        self.n_layers = max(1, int(n_layers))
        self.local_every = max(1, int(local_every))
        self.prophetnet_horizons = max(1, int(prophetnet_horizons))
        self.use_factored_step_input = bool(use_factored_step_input)
        self.use_k4_equivariant_head = bool(use_k4_equivariant_head)
        self._init_shared_audio_and_heads(
            aux_dim=aux_dim,
            audio_feature_type=audio_feature_type,
            context_len=context_len,
            audio_radius=audio_radius,
            d_model=d_model,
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
            audio_dim=int(d_model),
            fusion_dim=int(d_model),
            audio_heads=int(n_heads),
            head_dim_heads=int(n_heads),
        )

        self.step_emb = nn.Embedding(constants.VOCAB_SIZE, self.d_model)
        self.bag_proj: nn.Linear | None = (
            nn.Linear(constants.BAG_OF_ARROWS_DIM, self.d_model)
            if self.use_factored_step_input
            else None
        )
        if self.bag_proj is not None:
            models._init_module(self.bag_proj)
        self.step_pos: nn.Parameter | None = (
            nn.Parameter(torch.zeros(1, self.context_len, self.d_model))
            if self.use_abs_pos
            else None
        )
        if self.step_pos is not None:
            nn.init.normal_(self.step_pos, std=0.02)
        self.tok_ln = itgpt_tx.ItgptRmsNorm(self.d_model)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.d_model, float(dropout)
        )

        # 2:1 GLA : LocalCausalAttention causal sequence blocks.
        self.layers = nn.ModuleList(
            [
                (
                    blocks.LocalCausalAttentionBlock(
                        self.d_model,
                        self.n_heads,
                        window_size=window_size,
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                    )
                    if (li % self.local_every == self.local_every - 1)
                    else blocks._CausalHybridBlock(
                        self.d_model,
                        layers.ChunkedGatedLinearAttention(
                            self.d_model,
                            self.n_heads,
                            chunk_size=gla_chunk_size,
                            dropout=float(dropout),
                        ),
                        dropout=float(dropout),
                        use_film=self.use_factored_step_input,
                    )
                )
                for li in range(self.n_layers)
            ]
        )

        self.final_norm = itgpt_tx.ItgptRmsNorm(self.d_model)

        if self.use_k4_equivariant_head:
            stream_dim = max(8, self.d_model // 4)
            in_proj_dim = None if (4 * stream_dim == self.d_model) else self.d_model
            self.heads = nn.ModuleList(
                [
                    layers.K4EquivariantHead(stream_dim, in_dim=in_proj_dim)
                    for _ in range(self.prophetnet_horizons)
                ]
            )
        else:
            self.heads = nn.ModuleList(
                [
                    nn.Linear(self.d_model, constants.N_ARROW_CLASSES)
                    for _ in range(self.prophetnet_horizons)
                ]
            )
            for head in self.heads:
                models._init_module(head)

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
        """Run GLA+LocalAttn causal layers and BiAudio fusion over ``h``."""
        _ = audio_valid_mask
        audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
        if audio_delta is not None:
            h = h + audio_delta

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        shared_inter_tril: torch.Tensor | None = None
        if seq_len > 0:
            gla_chunks = [
                block.mixer.chunk_size
                for block in self.layers
                if isinstance(block.mixer, layers.ChunkedGatedLinearAttention)
            ]
            if gla_chunks:
                c = gla_chunks[0]
                n_chunks = (seq_len + c - 1) // c
                shared_inter_tril = torch.tril(
                    torch.ones((n_chunks, n_chunks), device=h.device, dtype=torch.bool),
                    diagonal=-1,
                )
        for block in self.layers:
            if (
                shared_inter_tril is not None
                and isinstance(block.mixer, layers.ChunkedGatedLinearAttention)
                and block.mixer.chunk_size == gla_chunks[0]
            ):
                h = block(
                    h, aux_cond, valid_mask=valid_mask, inter_tril=shared_inter_tril
                )
            else:
                h = block(h, aux_cond, valid_mask=valid_mask)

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
        """Precompute non-autoregressive encoders and allocate empty recurrent states."""
        _ = audio_valid_mask, max_cache_len
        b = int(aux.shape[0])
        target_dtype = dtype or self.step_emb.weight.dtype
        cache = self._init_base_freerun_cache(
            aux,
            step_audio=step_audio,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            step_pos=self.step_pos,
            target_dtype=target_dtype,
            max_steps=max_steps,
            static_cache=static_cache,
        )
        if static_cache:
            layer_states: list[Any] = []
            for blk in self.layers:
                mixer = cast(Any, blk).mixer
                if isinstance(mixer, layers.ChunkedGatedLinearAttention):
                    layer_states.append(mixer.init_static_state(b, device=aux.device))
                else:
                    layer_states.append(
                        mixer.init_static_kv(b, device=aux.device, dtype=target_dtype)
                    )
            cache["layer_states"] = layer_states
        else:
            cache["layer_states"] = [None] * len(self.layers)
        cache["static_cache"] = bool(static_cache)
        return cache

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice cached decoder and precomputed audio tensors to ``active_b``."""
        sliced = self._slice_base_freerun_cache(cache, active_b)
        sliced["layer_states"] = [
            self._slice_state_entry(s, active_b) for s in cache["layer_states"]
        ]
        return sliced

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
        """Run one exact ``O(1)``/sliding-window incremental decoding step."""
        toks, aux_s, aux_tok = self._normalize_step_inputs(
            prev_token, aux_step, step_aux
        )
        step_aux_emb = self.step_aux_enc(aux_tok)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        pos_step = self._step_pos_at(cache.get("step_pos"), step_idx, tok_emb.dtype)
        if pos_step is not None:
            h = h + pos_step
        h = self.tok_drop(self.tok_ln(h))

        aligned_audio_delta = cache.get("aligned_audio_delta")
        if aligned_audio_delta is not None:
            h = h + models._select_step_slice(aligned_audio_delta, step_idx).to(h.dtype)

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        next_layer_states: list[Any] = []
        for block, state in zip(self.layers, cache["layer_states"], strict=True):
            h, next_state = cast(Any, block).forward_step(
                h, aux_cond, state, pos_idx=step_idx
            )
            next_layer_states.append(next_state)

        biaudio_delta = cache.get("biaudio_delta")
        if biaudio_delta is not None:
            h = h + models._select_step_slice(biaudio_delta, step_idx).to(h.dtype)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_tok.to(h.dtype))

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            cf = (
                motif_cand_feats.unsqueeze(1)
                if motif_cand_feats.ndim == 3
                else motif_cand_feats
            )
            ct = (
                motif_cand_targets.unsqueeze(1)
                if (motif_cand_targets is not None and motif_cand_targets.ndim == 3)
                else motif_cand_targets
            )
            cv = (
                motif_cand_valid.unsqueeze(1)
                if (motif_cand_valid is not None and motif_cand_valid.ndim == 2)
                else motif_cand_valid
            )
            h, copy_delta = self.motif_v3_head(h, cf, ct, cv)

        next_mem_state = cache.get("memory_state")
        if self.causal_song_memory_head is not None:
            audio_ctx = cache.get("audio_ctx")
            b_ctx_mem = cache.get("b_ctx_mem")
            aud_ctx_step = (
                models._select_step_slice(audio_ctx, step_idx)
                if audio_ctx is not None
                else None
            )
            b_ctx_step = (
                models._select_step_slice(b_ctx_mem, step_idx)
                if b_ctx_mem is not None
                else None
            )
            aud_for_mem = self._build_mem_audio(
                aux_s, audio_ctx=aud_ctx_step, b_ctx_mem=b_ctx_step, seq_len=1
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
            "layer_states": next_layer_states,
            "memory_state": next_mem_state,
        }
        return {"logits": logits}, next_cache
