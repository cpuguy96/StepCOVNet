"""Exact Klein-4 4-stream regular-representation GLA selection model."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1.models.baselines import transformer as itgpt_tx
from stepcovnet.stage2 import constants, models
from stepcovnet.stage2.models.families import deltanet
from stepcovnet.stage2.models.families.gla import base, blocks, layers


class K4StreamGlaSelectionModel(base._BaseGlaSelectionModel):
    """Exact Klein-4 regular-representation 4-stream GLA + LocalAttn hybrid.

    Processes all four Klein-4 symmetry orientations ``(identity, L<->R, D<->U,
    180-deg)`` simultaneously as tensor shape ``(B, L, 4, D_g)`` (where
    ``D_g = d_model // 4``), keeping audio/BiAudio encoders at compact
    ``d_audio = min(256, d_model)`` capacity while mixing cross-stream features
    via :class:`K4EquivariantLinear` FFNs and :class:`K4EquivariantHead`.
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
        d_model: int = 320,
        n_heads: int = 8,
        stream_heads: int = 4,
        n_layers: int = 9,
        n_audio_layers: int = 2,
        window_size: int = 32,
        gla_chunk_size: int = 16,
        local_every: int = 3,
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
        use_abs_pos: bool = True,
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
        k4_gla_cross_every: int = 0,
        use_deltanet: bool = False,
        use_roll_head: bool = False,
    ) -> None:
        super().__init__()
        d_model_i = int(d_model)
        if d_model_i < 16 or d_model_i % 4 != 0:
            raise ValueError(
                f"d_model must be >= 16 and divisible by 4 for k4_gla/k4_deltanet, got {d_model}"
            )
        self.stream_dim = d_model_i // 4
        self.stream_heads = blocks._resolve_divisor_heads(stream_heads, self.stream_dim)
        self.d_audio = 256 if d_model_i >= 256 else d_model_i
        self.audio_heads = blocks._resolve_divisor_heads(n_heads, self.d_audio)
        self.n_layers = max(1, int(n_layers))
        self.local_every = max(1, int(local_every))
        self.k4_gla_cross_every = max(0, int(k4_gla_cross_every))
        self.use_deltanet = bool(use_deltanet)
        self.prophetnet_horizons = max(1, int(prophetnet_horizons))
        self.use_factored_step_input = bool(use_factored_step_input)
        self.use_k4_equivariant_head = True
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
            blocks.build_aux_k4_perm_table(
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
            blocks.build_cand_k4_perm_table(int(motif_v3_cand_dim)),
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
        self.tok_ln = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.tok_drop = nn.Dropout(float(dropout))
        self.step_aux_enc = models._BucketedAuxEncoder(
            self.aux_dim, self.stream_dim, float(dropout)
        )

        self.layers = nn.ModuleList(
            [
                blocks._K4HybridBlock(
                    self.stream_dim,
                    (
                        blocks._LocalCausalAttention(
                            self.stream_dim,
                            self.stream_heads,
                            window_size=window_size,
                            dropout=float(dropout),
                        )
                        if (li % self.local_every == self.local_every - 1)
                        else (
                            deltanet.ChunkedGatedDeltaNet(
                                self.stream_dim,
                                self.stream_heads,
                                chunk_size=gla_chunk_size,
                                dropout=float(dropout),
                            )
                            if self.use_deltanet
                            else layers.ChunkedGatedLinearAttention(
                                self.stream_dim,
                                self.stream_heads,
                                chunk_size=gla_chunk_size,
                                dropout=float(dropout),
                            )
                        )
                    ),
                    dropout=float(dropout),
                    use_film=self.use_factored_step_input,
                    ff_mult=int(ff_mult),
                )
                for li in range(self.n_layers)
            ]
        )
        self.cross_audio_proj: nn.Linear | None = None
        self.cross_layers = nn.ModuleList()
        self._layer_to_cross_idx: dict[int, int] = {}
        if self.has_audio and self.k4_gla_cross_every > 0:
            cross_indices = [
                li
                for li in range(self.n_layers)
                if (li + 1) % self.k4_gla_cross_every == 0
            ]
            if cross_indices:
                from stepcovnet.stage2.models.families import k4_itgpt_model  # noqa: PLC0415

                self.cross_audio_proj = nn.Linear(self.d_audio, self.stream_dim)
                models._init_module(self.cross_audio_proj)
                max_rel = max(2048, self.context_len)
                self.cross_layers = nn.ModuleList(
                    [
                        k4_itgpt_model.K4ItgptCrossBlock(
                            self.stream_dim,
                            self.stream_heads,
                            dropout=float(dropout),
                            use_rel_pos_bias=self.use_aligned_audio_fusion,
                            max_len=max_rel,
                            ff_mult=int(ff_mult),
                        )
                        for _ in cross_indices
                    ]
                )
                self._layer_to_cross_idx = {
                    li: idx for idx, li in enumerate(cross_indices)
                }
        self.final_norm = itgpt_tx.ItgptRmsNorm(self.stream_dim)
        self.heads = nn.ModuleList(
            [
                layers.K4EquivariantHead(self.stream_dim)
                for _ in range(self.prophetnet_horizons)
            ]
        )
        self.roll_head: nn.Module | None = (
            layers.K4EquivariantPanelRollHead(self.stream_dim)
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
        """Run exact K4-equivariant 4-stream GLA+LocalAttn decoder over ``(B, L)``."""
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

        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, L, 4)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]  # (B, L, 4, aux_dim)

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

        audio_delta = self._project_aligned_audio(audio_ctx, seq_len, h.dtype)
        if audio_delta is not None:
            h = h + audio_delta.unsqueeze(-2)

        audio_kv: torch.Tensor | None = None
        mem_mask: torch.Tensor | None = None
        shared_rel_buckets: torch.Tensor | None = None
        if (
            self.cross_audio_proj is not None
            and audio_ctx is not None
            and len(self.cross_layers) > 0
        ):
            if rdrop_dedup_audio and b > 1 and b % 2 == 0:
                half = b // 2
                audio_kv_t = self.cross_audio_proj(audio_ctx[:half].to(h.dtype))
            else:
                audio_kv_t = self.cross_audio_proj(audio_ctx.to(h.dtype))
            audio_kv = audio_kv_t
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)

            kv_len = int(audio_kv_t.shape[1])
            first_cross = self.cross_layers[0]
            if (
                getattr(first_cross, "rel_pos_bias", None) is not None
                and seq_len > 0
                and kv_len > 0
            ):
                q_pos = torch.arange(seq_len, device=h.device)
                k_pos = torch.arange(kv_len, device=h.device)
                shared_rel_buckets = models._t5_relative_position_bucket(
                    k_pos[None, :] - q_pos[:, None],
                    num_buckets=int(first_cross.num_buckets),  # type: ignore[arg-type]
                    max_distance=int(first_cross.max_distance),  # type: ignore[arg-type]
                )

        shared_inter_tril: torch.Tensor | None = None
        gla_chunk_ref: int | None = None
        if seq_len > 0:
            for block in self.layers:
                if isinstance(block.mixer, layers.ChunkedGatedLinearAttention):
                    gla_chunk_ref = block.mixer.chunk_size
                    n_chunks = (seq_len + gla_chunk_ref - 1) // gla_chunk_ref
                    shared_inter_tril = torch.tril(
                        torch.ones(
                            (n_chunks, n_chunks), device=h.device, dtype=torch.bool
                        ),
                        diagonal=-1,
                    )
                    break

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        for li, block in enumerate(self.layers):
            if (
                shared_inter_tril is not None
                and isinstance(block.mixer, layers.ChunkedGatedLinearAttention)
                and block.mixer.chunk_size == gla_chunk_ref
            ):
                h = block(
                    h, aux_cond, valid_mask=valid_mask, inter_tril=shared_inter_tril
                )
            else:
                h = block(h, aux_cond, valid_mask=valid_mask)
            cross_idx = self._layer_to_cross_idx.get(li)
            if cross_idx is not None and audio_kv is not None:
                h = self.cross_layers[cross_idx](
                    h,
                    audio_kv,
                    memory_mask=mem_mask,
                    rdrop_dedup_audio=rdrop_dedup_audio,
                    rel_buckets=shared_rel_buckets,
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

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            k_cap = int(motif_cand_feats.shape[2])
            cand_dim = int(motif_cand_feats.shape[-1])
            cand_perm = self.cand_k4_perm[:, :cand_dim]
            cf_streams = (
                motif_cand_feats[..., cand_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, seq_len, k_cap, cand_dim)
            )
            ct_streams = (
                motif_cand_targets[..., self.cand_target_k4_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, seq_len, k_cap, 4)
                if motif_cand_targets is not None
                else None
            )
            cv_streams = (
                motif_cand_valid.unsqueeze(1)
                .expand(b, 4, seq_len, k_cap)
                .reshape(b * 4, seq_len, k_cap)
                if motif_cand_valid is not None
                else None
            )
            h_flat = h.permute(0, 2, 1, 3).reshape(b * 4, seq_len, self.stream_dim)
            h_v3, folded_cd = self.motif_v3_head(
                h_flat,
                cf_streams,
                ct_streams,
                cv_streams,
                k4_fold_table=self.k4_cls_table,
            )
            h = h_v3.view(b, 4, seq_len, self.stream_dim).permute(0, 2, 1, 3)
            if (
                self.use_motif_v3_pointer_copy
                and motif_cand_targets is not None
                and k_cap > 0
            ):
                copy_delta = folded_cd

        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_mem_audio(
                aux, audio_ctx=audio_ctx, b_ctx_mem=b_ctx_mem, seq_len=seq_len
            )
            h_inv = h.mean(dim=-2)
            h_mem, mem_copy_delta, _ = self.causal_song_memory_head(
                h_inv, aud_for_mem, toks, valid_mask=valid_mask
            )
            h = h + (h_mem - h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        out: dict[str, Any] = {
            "logits": logits,
            "future_logits": future_logits,
            "vq_loss": vq_loss,
        }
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
        """Precompute encoders, cross-attention KVs, and zeroed K4 recurrent state."""
        _ = max_cache_len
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
        cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
        cross_rel_tables: list[tuple[torch.Tensor, torch.Tensor, int] | None] = []
        mem_mask_streams: torch.Tensor | None = None
        mem_bias_streams: torch.Tensor | None = None
        resolved_audio_ctx = cache["audio_ctx"]
        if (
            self.cross_audio_proj is not None
            and resolved_audio_ctx is not None
            and len(self.cross_layers) > 0
        ):
            audio_kv = self.cross_audio_proj(resolved_audio_ctx.to(target_dtype))
            mem_mask: torch.Tensor | None = None
            if audio_valid_mask is not None:
                mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
            elif valid_mask is not None:
                mem_mask = valid_mask[:, None, None, :].to(torch.bool)
            mem_mask_streams = mem_mask
            if mem_mask is not None:
                mem_bias_streams = torch.zeros(
                    mem_mask.shape, device=mem_mask.device, dtype=target_dtype
                ).masked_fill(~mem_mask, -1e4)
            cross_kv = [
                cast(Any, cross).precompute_kv(audio_kv) for cross in self.cross_layers
            ]
            kv_len = int(resolved_audio_ctx.shape[1])
            q_max = max(int(max_steps or 0), int(aux.shape[1]), kv_len, 1)
            cross_rel_tables = [
                cast(Any, cross).precompute_rel_bias_table(
                    q_max,
                    kv_len,
                    device=audio_kv.device,
                    dtype=target_dtype,
                )
                for cross in self.cross_layers
            ]
        b = int(aux.shape[0])
        if static_cache:
            layer_states: list[Any] = []
            for blk in self.layers:
                mixer = cast(Any, blk).mixer
                if isinstance(
                    mixer,
                    (
                        layers.ChunkedGatedLinearAttention,
                        deltanet.ChunkedGatedDeltaNet,
                    ),
                ):
                    layer_states.append(
                        mixer.init_static_state(b * 4, device=aux.device)
                    )
                else:
                    layer_states.append(
                        mixer.init_static_kv(
                            b * 4, device=aux.device, dtype=target_dtype
                        )
                    )
            cache["layer_states"] = layer_states
        else:
            cache["layer_states"] = [None] * len(self.layers)
        cache["cross_kv"] = cross_kv
        cache["cross_rel_tables"] = cross_rel_tables
        cache["cross_kv_shared"] = True
        cache["mem_mask_streams"] = mem_mask_streams
        cache["mem_bias_streams"] = mem_bias_streams
        cache["static_cache"] = bool(static_cache)
        return cache

    def slice_freerun_cache(
        self, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        """Slice K4 decoder, cross-attention KVs, and audio caches to ``active_b``."""
        active_streams = int(active_b) * 4
        cross_rows = (
            int(active_b) if cache.get("cross_kv_shared", False) else active_streams
        )
        sliced = self._slice_base_freerun_cache(cache, active_b)
        sliced["layer_states"] = [
            self._slice_state_entry(s, active_streams) for s in cache["layer_states"]
        ]
        sliced["cross_kv"] = [
            (k[:cross_rows], v[:cross_rows]) for k, v in cache["cross_kv"]
        ]
        sliced["cross_rel_tables"] = cache.get("cross_rel_tables", [])
        sliced["cross_kv_shared"] = cache.get("cross_kv_shared", False)
        sliced["mem_mask_streams"] = self._slice_state_entry(
            cache.get("mem_mask_streams"), cross_rows
        )
        sliced["mem_bias_streams"] = self._slice_state_entry(
            cache.get("mem_bias_streams"), cross_rows
        )
        sliced["static_cache"] = cache.get("static_cache", False)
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
        """Run one exact K4-equivariant incremental decoding step."""
        toks, aux_s, aux_tok = self._normalize_step_inputs(
            prev_token, aux_step, step_aux
        )
        toks_streams = self.k4_tok_table[:, toks].permute(1, 2, 0)  # (B, 1, 4)
        aux_streams = aux_tok[:, :, self.aux_k4_perm]  # (B, 1, 4, aux_dim)

        step_aux_emb = self.step_aux_enc(aux_streams)
        tok_emb = self.step_emb(toks_streams)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks_streams, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        pos_step = self._step_pos_at(cache.get("step_pos"), step_idx, tok_emb.dtype)
        if pos_step is not None:
            h = h + pos_step.unsqueeze(2)
        h = self.tok_drop(self.tok_ln(h))

        aligned_audio_delta = cache.get("aligned_audio_delta")
        if aligned_audio_delta is not None:
            delta_t = models._select_step_slice(aligned_audio_delta, step_idx)
            h = h + delta_t.to(h.dtype).unsqueeze(-2)

        aux_cond = step_aux_emb.to(h.dtype) if self.use_factored_step_input else None
        cross_kv = cache["cross_kv"]
        cross_rel_tables = cache.get("cross_rel_tables") or [None] * len(
            self.cross_layers
        )
        mem_mask_streams = cache.get("mem_mask_streams")
        mem_bias_streams = cache.get("mem_bias_streams")
        next_layer_states: list[Any] = []
        for li, (block, state) in enumerate(
            zip(self.layers, cache["layer_states"], strict=True)
        ):
            h, next_state = cast(Any, block).forward_step(
                h, aux_cond, state, pos_idx=step_idx
            )
            next_layer_states.append(next_state)
            cross_idx = self._layer_to_cross_idx.get(li)
            if cross_idx is not None and cross_idx < len(cross_kv):
                h = cast(Any, self.cross_layers[cross_idx]).forward_step(
                    h,
                    cross_kv[cross_idx],
                    pos_idx=step_idx,
                    memory_mask=mem_mask_streams,
                    mem_bias_mask=mem_bias_streams,
                    rel_bias_table=cross_rel_tables[cross_idx],
                )

        biaudio_delta = cache.get("biaudio_delta")
        if biaudio_delta is not None:
            bi_delta_t = models._select_step_slice(biaudio_delta, step_idx)
            h = h + bi_delta_t.to(h.dtype).unsqueeze(-2)

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_streams.to(h.dtype))

        logits, next_mem_state, h = self._apply_k4_heads_step_with_hidden(
            h,
            toks,
            aux_s,
            cache,
            step_idx=step_idx,
            stream_dim=self.stream_dim,
            cand_k4_perm=self.cand_k4_perm,
            cand_target_k4_perm=self.cand_target_k4_perm,
            k4_cls_table=self.k4_cls_table,
            head=self.heads[0],
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )
        next_cache = {
            **cache,
            "layer_states": next_layer_states,
            "memory_state": next_mem_state,
        }
        out_step: dict[str, Any] = {"logits": logits}
        if self.roll_head is not None:
            out_step["roll_logits"] = self.roll_head(h)
        return out_step, next_cache
