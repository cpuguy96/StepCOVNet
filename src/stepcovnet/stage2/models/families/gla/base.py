"""Shared base initialization and audio/aux encoders for GLA selection models."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from stepcovnet.nn import transformer as itgpt_tx
from stepcovnet.stage2 import constants, models


class _BaseGlaSelectionModel(models._BaseSeqSelectionModel):
    """Shared non-autoregressive audio, BiAudio, Motif v3, and memory plumbing."""

    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor

    def _init_shared_audio_and_heads(
        self,
        *,
        aux_dim: int,
        audio_feature_type: str,
        context_len: int,
        audio_radius: int,
        d_model: int,
        n_heads: int,
        n_audio_layers: int,
        cnn_hidden: int,
        dropout: float,
        audio_dropout: float,
        use_rvq: bool,
        rvq_num_quantizers: int,
        rvq_codebook_size: int,
        rvq_commitment_weight: float,
        use_small_audio_encoder: bool,
        use_mert_attack_sustain: bool,
        use_abs_pos: bool,
        use_aligned_audio_fusion: bool,
        use_aux_head_skip: bool,
        aux_head_skip_dim: int,
        audio_aux_indices: tuple[int, ...] | None,
        mert_dim: int,
        use_motif_v3_attention: bool,
        use_motif_v3_pointer_copy: bool,
        motif_v3_dim: int,
        motif_v3_cand_dim: int,
        use_biaudio_encoder: bool,
        biaudio_layers: int,
        use_causal_song_memory: bool,
        causal_song_memory_dim: int,
        audio_dim: int,
        fusion_dim: int,
        audio_heads: int,
        head_dim_heads: int,
    ) -> None:
        self.aux_dim = int(aux_dim)
        self.audio_feature_type = str(audio_feature_type)
        self.context_len = int(context_len)
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.use_abs_pos = bool(use_abs_pos)
        self.use_aligned_audio_fusion = bool(use_aligned_audio_fusion)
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

        self.audio_aux_enc = models._BucketedAuxEncoder(
            len(resolved_audio_aux), audio_dim, float(dropout)
        )

        self.has_audio = self.audio_feature_type != constants.AUDIO_TYPE_NONE
        self.aligned_audio_norm: nn.Module | None = None
        self.aligned_audio_proj: nn.Linear | None = None
        self.aligned_audio_gate: nn.Parameter | None = None
        self.aligned_audio_drop: nn.Dropout | None = None
        if self.has_audio:
            self.audio_encoder: models.ItgptSelectionAudioEncoder | None = (
                models.ItgptSelectionAudioEncoder(
                    audio_feature_type=self.audio_feature_type,
                    d_model=audio_dim,
                    audio_radius=audio_radius,
                    cnn_hidden=cnn_hidden,
                    n_heads=audio_heads,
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
                nn.Parameter(torch.zeros(1, self.context_len, audio_dim))
                if self.use_abs_pos
                else None
            )
            if self.audio_pos is not None:
                nn.init.normal_(self.audio_pos, std=0.02)
            self.audio_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.kv_ln: nn.Module | None = nn.LayerNorm(audio_dim)
            self.kv_drop: nn.Dropout | None = nn.Dropout(eff_audio_drop)
            self.audio_layers = nn.ModuleList(
                [
                    models._FiLMTransformerBlock(
                        audio_dim,
                        audio_heads,
                        float(dropout),
                        is_causal=False,
                        use_film=True,
                        max_len=max(2048, self.context_len),
                    )
                    for _ in range(int(n_audio_layers))
                ]
            )
            if self.use_aligned_audio_fusion:
                self.aligned_audio_norm = itgpt_tx.ItgptRmsNorm(audio_dim)
                self.aligned_audio_proj = nn.Linear(audio_dim, fusion_dim)
                self.aligned_audio_gate = nn.Parameter(torch.full((fusion_dim,), 0.2))
                self.aligned_audio_drop = nn.Dropout(eff_audio_drop)
                models._init_module(self.aligned_audio_proj)
        else:
            self.audio_encoder = None
            self.audio_pos = None
            self.audio_drop = None
            self.kv_ln = None
            self.kv_drop = None
            self.audio_layers = nn.ModuleList()

        self.use_aux_head_skip = bool(use_aux_head_skip)
        self.aux_head_skip: nn.Sequential | None = None
        if self.use_aux_head_skip:
            skip_w = int(aux_head_skip_dim)
            skip = nn.Sequential(
                nn.Linear(self.aux_dim, skip_w),
                nn.GELU(),
                nn.Dropout(float(dropout)),
                nn.Linear(skip_w, fusion_dim),
                nn.LayerNorm(fusion_dim),
            )
            for layer in skip:
                models._init_module(layer)
            self.aux_head_skip = skip

        self.use_biaudio_encoder = bool(use_biaudio_encoder)
        self.biaudio_encoder: models.BidirectionalAudioRhythmEncoder | None = None
        self.biaudio_proj: nn.Linear | None = None
        self.biaudio_gate: nn.Parameter | None = None
        self.biaudio_drop: nn.Dropout | None = None
        if self.use_biaudio_encoder:
            self.biaudio_encoder = models.BidirectionalAudioRhythmEncoder(
                audio_aux_dim=len(resolved_audio_aux),
                d_model=audio_dim,
                n_heads=audio_heads,
                n_layers=int(biaudio_layers),
                dropout=float(dropout),
                context_len=self.context_len,
                extra_feat_dim=audio_dim if self.has_audio else 0,
            )
            self.biaudio_proj = nn.Linear(audio_dim, fusion_dim)
            self.biaudio_gate = nn.Parameter(torch.full((fusion_dim,), 0.1))
            self.biaudio_drop = nn.Dropout(eff_audio_drop)
            models._init_module(self.biaudio_proj)

        self.use_motif_v3_attention = bool(use_motif_v3_attention)
        self.use_motif_v3_pointer_copy = bool(use_motif_v3_pointer_copy)
        self.motif_v3_head: models.MotifV3CandidateHead | None = (
            models.MotifV3CandidateHead(
                hidden_dim=fusion_dim,
                cand_dim=int(motif_v3_cand_dim),
                v3_dim=int(motif_v3_dim),
                n_heads=head_dim_heads,
                dropout=float(dropout),
                use_attention=self.use_motif_v3_attention,
                use_pointer_copy=self.use_motif_v3_pointer_copy,
            )
            if (self.use_motif_v3_attention or self.use_motif_v3_pointer_copy)
            else None
        )

        self.use_causal_song_memory = bool(use_causal_song_memory)
        mem_aud_dim = (
            len(resolved_audio_aux)
            + (audio_dim if self.has_audio else 0)
            + (audio_dim if self.use_biaudio_encoder else 0)
        )
        self.causal_song_memory_head: models.FullSongCausalMemoryHead | None = (
            models.FullSongCausalMemoryHead(
                hidden_dim=fusion_dim,
                audio_rhythm_dim=mem_aud_dim,
                mem_dim=int(causal_song_memory_dim),
                n_heads=head_dim_heads,
                dropout=float(dropout),
            )
            if self.use_causal_song_memory
            else None
        )

    _inter_tril_cache: dict[tuple[int, torch.device], torch.Tensor]

    def _get_inter_tril(self, n_chunks: int, device: torch.device) -> torch.Tensor:
        """Return cached strict lower-triangular ``(n_chunks, n_chunks)`` bool mask."""
        key = (int(n_chunks), device)
        cache = getattr(self, "_inter_tril_cache", None)
        if cache is None:
            cache = {}
            self._inter_tril_cache = cache
        cached = cache.get(key)
        if cached is None:
            cached = torch.tril(
                torch.ones(
                    (int(n_chunks), int(n_chunks)), device=device, dtype=torch.bool
                ),
                diagonal=-1,
            )
            if len(cache) >= 8:
                cache.clear()
            cache[key] = cached
        return cached

    @staticmethod
    def _slice_state_entry(entry: Any, active_b: int) -> Any:
        if entry is None:
            return None
        if isinstance(entry, dict):
            if "k" in entry and "v" in entry:
                return {
                    "k": entry["k"][:active_b],
                    "v": entry["v"][:active_b],
                    "step_of_slot": entry["step_of_slot"],
                }
            if "state" in entry:
                return {"state": entry["state"][:active_b]}
            return {
                k: v[:active_b] if isinstance(v, torch.Tensor) else v
                for k, v in entry.items()
            }
        if isinstance(entry, tuple):
            return tuple(t[:active_b] for t in entry)
        return entry[:active_b]

    @staticmethod
    def _normalize_step_inputs(
        prev_token: torch.Tensor,
        aux_step: torch.Tensor,
        step_aux: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        toks = prev_token if prev_token.ndim >= 2 else prev_token.unsqueeze(1)
        toks = toks.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_s = aux_step if aux_step.ndim >= 3 else aux_step.unsqueeze(1)
        if step_aux is None:
            aux_tok = aux_s
        else:
            aux_tok = step_aux if step_aux.ndim >= 3 else step_aux.unsqueeze(1)
        return toks, aux_s, aux_tok

    @staticmethod
    def _step_pos_at(
        step_pos_table: torch.Tensor | None,
        step_idx: int | torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if step_pos_table is None:
            return None
        max_p = int(step_pos_table.shape[1]) - 1
        if isinstance(step_idx, torch.Tensor):
            idx_t = (
                step_idx.to(device=step_pos_table.device, dtype=torch.long)
                .clamp(0, max_p)
                .view(1)
            )
            return step_pos_table.index_select(1, idx_t).to(dtype)
        idx = min(int(step_idx), max_p)
        return step_pos_table[:, idx : idx + 1, :].to(dtype)

    def _init_base_freerun_cache(
        self,
        aux: torch.Tensor,
        *,
        step_audio: torch.Tensor | None,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        step_pos: nn.Parameter | None,
        target_dtype: torch.dtype,
        max_steps: int | None = None,
        static_cache: bool = False,
    ) -> dict[str, Any]:
        b, seq_len = int(aux.shape[0]), int(aux.shape[1])
        resolved_audio_ctx, _ = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=b,
            rdrop_dedup_audio=False,
        )
        aligned_audio_delta = self._project_aligned_audio(
            resolved_audio_ctx, seq_len, target_dtype
        )
        biaudio_delta, b_ctx_mem = self._compute_biaudio_fusion(
            aux,
            audio_ctx=resolved_audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            seq_len=seq_len,
            target_dtype=target_dtype,
            rdrop_dedup_audio=False,
        )
        step_pos_table = (
            self._slice_pos(step_pos, seq_len) if step_pos is not None else None
        )
        mem_state: Any = None
        if static_cache and self.causal_song_memory_head is not None:
            cap = max(int(max_steps or 0), seq_len, 1)
            mem_state = self.causal_song_memory_head.init_static_state(
                b, cap, device=aux.device, dtype=target_dtype
            )
        return {
            "audio_ctx": resolved_audio_ctx,
            "aligned_audio_delta": aligned_audio_delta,
            "biaudio_delta": biaudio_delta,
            "b_ctx_mem": b_ctx_mem,
            "step_pos": step_pos_table,
            "memory_state": mem_state,
        }

    @classmethod
    def _slice_base_freerun_cache(
        cls, cache: dict[str, Any], active_b: int
    ) -> dict[str, Any]:
        return {
            "audio_ctx": cls._slice_state_entry(cache.get("audio_ctx"), active_b),
            "aligned_audio_delta": cls._slice_state_entry(
                cache.get("aligned_audio_delta"), active_b
            ),
            "biaudio_delta": cls._slice_state_entry(
                cache.get("biaudio_delta"), active_b
            ),
            "b_ctx_mem": cls._slice_state_entry(cache.get("b_ctx_mem"), active_b),
            "step_pos": cache.get("step_pos"),
            "memory_state": models._slice_mem_state(
                cache.get("memory_state"), active_b
            ),
        }

    def _apply_k4_heads_step_with_hidden(
        self,
        h: torch.Tensor,
        toks: torch.Tensor,
        aux_s: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        stream_dim: int,
        cand_k4_perm: torch.Tensor,
        cand_target_k4_perm: torch.Tensor,
        k4_cls_table: torch.Tensor,
        head: nn.Module,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any, torch.Tensor]:
        b = int(h.shape[0])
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
            k_cap = int(cf.shape[2])
            cand_dim = int(cf.shape[-1])
            cand_perm = cand_k4_perm[:, :cand_dim]
            cf_streams = (
                cf[..., cand_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, 1, k_cap, cand_dim)
            )
            ct_streams = (
                ct[..., cand_target_k4_perm]
                .permute(0, 3, 1, 2, 4)
                .reshape(b * 4, 1, k_cap, 4)
                if ct is not None
                else None
            )
            cv_streams = (
                cv.unsqueeze(1).expand(b, 4, 1, k_cap).reshape(b * 4, 1, k_cap)
                if cv is not None
                else None
            )
            h_flat = h.permute(0, 2, 1, 3).reshape(b * 4, 1, stream_dim)
            h_v3, raw_cd = self.motif_v3_head(
                h_flat, cf_streams, ct_streams, cv_streams
            )
            h = h_v3.view(b, 4, 1, stream_dim).permute(0, 2, 1, 3)
            if self.use_motif_v3_pointer_copy and ct is not None and k_cap > 0:
                cd_4 = raw_cd.view(b, 4, 1, constants.N_ARROW_CLASSES)
                gather_idx = k4_cls_table.view(
                    1, 4, 1, constants.N_ARROW_CLASSES
                ).expand(b, 4, 1, constants.N_ARROW_CLASSES)
                copy_delta = torch.gather(cd_4, dim=-1, index=gather_idx).mean(dim=1)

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
            h_inv = h.mean(dim=-2)
            h_mem, mem_copy_delta, next_mem_state = self.causal_song_memory_head(
                h_inv,
                aud_for_mem,
                toks,
                memory_state=next_mem_state,
                step_idx=step_idx,
            )
            h = h + (h_mem - h_inv).unsqueeze(-2)
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = head(h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        return logits, next_mem_state, h

    def _apply_k4_heads_step(
        self,
        h: torch.Tensor,
        toks: torch.Tensor,
        aux_s: torch.Tensor,
        cache: dict[str, Any],
        *,
        step_idx: int | torch.Tensor,
        stream_dim: int,
        cand_k4_perm: torch.Tensor,
        cand_target_k4_perm: torch.Tensor,
        k4_cls_table: torch.Tensor,
        head: nn.Module,
        motif_cand_feats: torch.Tensor | None = None,
        motif_cand_targets: torch.Tensor | None = None,
        motif_cand_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, Any]:
        logits, next_mem_state, _ = self._apply_k4_heads_step_with_hidden(
            h,
            toks,
            aux_s,
            cache,
            step_idx=step_idx,
            stream_dim=stream_dim,
            cand_k4_perm=cand_k4_perm,
            cand_target_k4_perm=cand_target_k4_perm,
            k4_cls_table=k4_cls_table,
            head=head,
            motif_cand_feats=motif_cand_feats,
            motif_cand_targets=motif_cand_targets,
            motif_cand_valid=motif_cand_valid,
        )
        return logits, next_mem_state
