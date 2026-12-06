"""Shared base class for autoregressive sequence selection models."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models.common import _match_audio_dtype


class _BaseSeqSelectionModel(nn.Module):
    """Shared audio encoding and causal sequence forward base for ITGPT and GLA models."""

    has_audio: bool
    _slice_audio_aux: bool
    audio_aux_idx: torch.Tensor
    bag_table: torch.Tensor
    step_aux_enc: nn.Module
    step_emb: nn.Embedding
    bag_proj: nn.Module | None
    step_pos: nn.Parameter | None
    tok_ln: nn.Module
    tok_drop: nn.Module
    final_norm: nn.Module
    aux_head_skip: nn.Module | None
    heads: nn.ModuleList
    motif_v3_head: nn.Module | None
    causal_song_memory_head: nn.Module | None
    audio_encoder: nn.Module | None
    audio_drop: nn.Module | None
    kv_ln: nn.Module | None
    kv_drop: nn.Module | None
    audio_aux_enc: nn.Module
    audio_pos: nn.Parameter | None
    audio_layers: nn.ModuleList
    biaudio_encoder: nn.Module | None
    biaudio_proj: nn.Module | None
    biaudio_gate: nn.Parameter | None
    biaudio_drop: nn.Module | None
    aligned_audio_norm: nn.Module | None
    aligned_audio_proj: nn.Module | None
    aligned_audio_gate: nn.Parameter | None
    aligned_audio_drop: nn.Module | None

    def _slice_pos(self, pos: torch.Tensor, length: int) -> torch.Tensor:
        if length <= int(pos.shape[1]):
            return pos[:, :length, :]
        # Interpolate learned positional table if inference exceeds context_len.
        interp = nn_func.interpolate(
            pos.transpose(1, 2),
            size=length,
            mode="linear",
            align_corners=False,
        )
        return interp.transpose(1, 2)

    def _slice_audio_pos(
        self,
        pos: torch.Tensor,
        seq_len: int,
        valid_mask: torch.Tensor | None,
        *,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Interpolate ``audio_pos`` per valid chart length for padded long batches."""
        if seq_len <= int(pos.shape[1]) or valid_mask is None:
            return self._slice_pos(pos, seq_len).to(dtype)
        lengths = valid_mask.to(torch.long).sum(dim=1).tolist()
        if all(int(n_b) == seq_len for n_b in lengths):
            return self._slice_pos(pos, seq_len).to(dtype)
        out = torch.zeros(
            (len(lengths), seq_len, int(pos.shape[2])),
            dtype=dtype,
            device=pos.device,
        )
        for b, n_b in enumerate(lengths):
            n_val = int(n_b)
            if n_val > 0:
                out[b, :n_val] = self._slice_pos(pos, n_val)[0].to(dtype)
        return out

    def _apply_tok_drop(
        self,
        toks: torch.Tensor,
        aux_tok: torch.Tensor,
        tok_drop_p: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(toks.shape[1])
        if self.training and tok_drop_p > 0.0 and seq_len > 1:
            # Aligned token + aux dropout (preserve position 0).
            drop_mask = torch.rand(toks.shape, device=toks.device) < float(tok_drop_p)
            drop_mask[:, 0] = False
            drop_mask = drop_mask & (toks != constants.START_TOKEN_ID)
            toks = toks.masked_fill(drop_mask, constants.START_TOKEN_ID)
            aux_tok = aux_tok.masked_fill(drop_mask.unsqueeze(-1), 0.0)
        return toks, aux_tok

    def _project_aligned_audio(
        self,
        audio_ctx: torch.Tensor | None,
        seq_len: int,
        target_dtype: torch.dtype,
    ) -> torch.Tensor | None:
        if not (
            self.has_audio
            and audio_ctx is not None
            and self.aligned_audio_norm is not None
            and self.aligned_audio_proj is not None
            and self.aligned_audio_gate is not None
            and self.aligned_audio_drop is not None
        ):
            return None
        aligned_ctx = audio_ctx[:, :seq_len, :].to(target_dtype)
        return self.aligned_audio_drop(
            self.aligned_audio_gate.to(target_dtype)
            * self.aligned_audio_proj(self.aligned_audio_norm(aligned_ctx))
        )

    def _resolve_audio_context(
        self,
        step_audio: torch.Tensor | None,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        batch_size: int,
        rdrop_dedup_audio: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        vq_loss = aux.new_zeros((), dtype=torch.float32)
        if not (self.has_audio and audio_ctx is None):
            return audio_ctx, vq_loss
        assert step_audio is not None
        if rdrop_dedup_audio and batch_size > 1 and batch_size % 2 == 0:
            b_half = batch_size // 2
            aud_in = (
                step_audio[:b_half]
                if int(step_audio.shape[0]) == batch_size
                else step_audio
            )
            vm_half = valid_mask[:b_half] if valid_mask is not None else None
            ctx_half, vq_loss = self.encode_audio_context(
                aud_in, aux[:b_half], valid_mask=vm_half
            )
            return torch.cat([ctx_half, ctx_half], dim=0), vq_loss
        return self.encode_audio_context(step_audio, aux, valid_mask=valid_mask)

    def _compute_biaudio_fusion(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        biaudio_ctx: torch.Tensor | None,
        valid_mask: torch.Tensor | None,
        seq_len: int,
        target_dtype: torch.dtype,
        rdrop_dedup_audio: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not (
            self.biaudio_encoder is not None
            and self.biaudio_proj is not None
            and self.biaudio_gate is not None
            and self.biaudio_drop is not None
        ):
            return None, None
        batch_size = int(aux.shape[0])
        if biaudio_ctx is not None:
            b_ctx = biaudio_ctx
        elif rdrop_dedup_audio and batch_size > 1 and batch_size % 2 == 0:
            b_half = batch_size // 2
            a_half = audio_ctx[:b_half] if audio_ctx is not None else None
            vm_half = valid_mask[:b_half] if valid_mask is not None else None
            bi_half = self.encode_biaudio_context(
                aux[:b_half], audio_ctx=a_half, valid_mask=vm_half
            )
            b_ctx = torch.cat([bi_half, bi_half], dim=0)
        else:
            b_ctx = self.encode_biaudio_context(
                aux, audio_ctx=audio_ctx, valid_mask=valid_mask
            )
        aligned_bi = b_ctx[:, :seq_len, :].to(target_dtype)
        delta = self.biaudio_drop(
            self.biaudio_gate.to(target_dtype) * self.biaudio_proj(aligned_bi)
        )
        return delta, b_ctx

    def _build_mem_audio(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None,
        b_ctx_mem: torch.Tensor | None,
        seq_len: int,
    ) -> torch.Tensor:
        aux_for_mem = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        mem_parts = [aux_for_mem]
        if self.has_audio and audio_ctx is not None:
            mem_parts.append(audio_ctx[:, :seq_len, :].to(aux_for_mem.dtype))
        if b_ctx_mem is not None:
            mem_parts.append(b_ctx_mem[:, :seq_len, :].to(aux_for_mem.dtype))
        return torch.cat(mem_parts, dim=-1) if len(mem_parts) > 1 else mem_parts[0]

    def encode_audio_context(
        self,
        step_audio: torch.Tensor,
        aux: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Encode full-window audio once for training or fast AR generation.

        Automatically strips causal hold-state columns from ``aux`` before
        conditioning the bidirectional audio layers.

        Args:
            step_audio: Per-step audio tensor ``(B, L, win, ...)``.
            aux: Per-step rhythm/side aux ``(B, L, aux_dim)``.
            valid_mask: Optional boolean mask ``(B, L)`` where ``True`` marks
                valid (non-padded) steps.

        Returns:
            Tuple ``(audio_ctx, vq_loss)`` with ``audio_ctx`` shaped
            ``(B, L, d_model)``.
        """
        assert (
            self.audio_encoder is not None
            and self.audio_drop is not None
            and self.kv_ln is not None
            and self.kv_drop is not None
        )
        seq_len = int(step_audio.shape[1])
        audio_feat, vq_loss = self.audio_encoder(
            _match_audio_dtype(step_audio, aux.dtype)
        )
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        audio_aux = self.audio_aux_enc(aux_for_audio)
        h = audio_feat
        if self.audio_pos is not None:
            h = h + self._slice_audio_pos(
                self.audio_pos, seq_len, valid_mask, dtype=audio_feat.dtype
            )
        h = self.kv_drop(self.kv_ln(self.audio_drop(h)))

        for block in self.audio_layers:
            h = block(h, audio_aux, valid_mask=valid_mask)
        return h, vq_loss

    def encode_biaudio_context(
        self,
        aux: torch.Tensor,
        *,
        audio_ctx: torch.Tensor | None = None,
        step_audio: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode non-autoregressive audio+rhythm step context ``(B, L, d_model)``.

        Strictly slices ``audio_aux_idx`` (never arrow/hold/foot/motif labels).

        Args:
            aux: Per-step auxiliary tensor ``(B, L, aux_dim)``.
            audio_ctx: Optional pre-encoded step audio context ``(B, L, d_model)``.
            step_audio: Optional per-step audio windows ``(B, L, win, ...)``.
            valid_mask: Optional boolean validity mask ``(B, L)``.

        Returns:
            Bidirectional audio-rhythm context ``(B, L, d_model)``.
        """
        assert self.biaudio_encoder is not None
        if self.has_audio and audio_ctx is None and step_audio is not None:
            audio_ctx, _ = self.encode_audio_context(
                step_audio, aux, valid_mask=valid_mask
            )
        aux_for_audio = (
            aux.index_select(-1, self.audio_aux_idx) if self._slice_audio_aux else aux
        )
        return self.biaudio_encoder(
            aux_for_audio, extra_audio_feat=audio_ctx, valid_mask=valid_mask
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
        """Run architecture-specific sequence stack and return ``(hidden, b_ctx_mem)``."""
        raise NotImplementedError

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
        """Run causal step decoder over ``(B, L)`` step sequence.

        Args:
            prev_tokens: Shifted previous arrow token IDs ``(B, L)``.
            aux: Per-step rhythm/side features ``(B, L, aux_dim)``.
            step_aux: Optional step-stream aux override (e.g. aligned token/aux
                dropout computed outside ``torch.compile``). Defaults to ``aux``.
            step_audio: Optional per-step audio windows ``(B, L, win, ...)``.
            audio_ctx: Optional pre-encoded audio context ``(B, L, d_model)``
                (used for fast autoregressive decoding without re-running CNN).
            biaudio_ctx: Optional pre-encoded bidirectional audio-rhythm context
                ``(B, L, d_model)``.
            valid_mask: Optional boolean mask ``(B, L)`` marking valid steps.
            audio_valid_mask: Optional boolean mask ``(B, T_aud)`` marking valid
                memory positions in pre-encoded ``audio_ctx`` when its length
                differs from ``valid_mask`` (defaults to ``valid_mask``).
            return_future: When True and ``prophetnet_horizons > 1``, include
                ``future_logits`` list for ProphetNet multi-horizon loss.
            tok_drop_p: Optional training-time aligned token & aux dropout rate.
            motif_cand_feats: Optional Motif v3 candidate tensor ``(B, L, K, 55)``.
            motif_cand_targets: Optional Motif v3 K4 target tensor ``(B, L, K, 4)``.
            motif_cand_valid: Optional Motif v3 candidate mask ``(B, L, K)``.
            rdrop_dedup_audio: Deduplicate mirrored R-Drop audio/BiAudio passes
                along the batch dimension when True.

        Returns:
            Dict with ``logits`` ``(B, L, 256)``, ``future_logits`` list, and
            scalar ``vq_loss``.
        """
        batch_size, seq_len = int(prev_tokens.shape[0]), int(prev_tokens.shape[1])
        audio_ctx, vq_loss = self._resolve_audio_context(
            step_audio,
            aux,
            audio_ctx=audio_ctx,
            valid_mask=valid_mask,
            batch_size=batch_size,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        toks = prev_tokens.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
        aux_tok = aux if step_aux is None else step_aux
        toks, aux_tok = self._apply_tok_drop(toks, aux_tok, tok_drop_p)

        step_aux_emb = self.step_aux_enc(aux_tok)
        tok_emb = self.step_emb(toks)
        if self.bag_proj is not None:
            bag_feat = nn_func.embedding(toks, self.bag_table).to(tok_emb.dtype)
            tok_emb = tok_emb + self.bag_proj(bag_feat)
        h = tok_emb
        if self.step_pos is not None:
            h = h + self._slice_pos(self.step_pos, seq_len).to(tok_emb.dtype)
        h = self.tok_drop(self.tok_ln(h))

        h, b_ctx_mem = self._run_seq_layers(
            h,
            seq_len=seq_len,
            step_aux_emb=step_aux_emb,
            aux=aux,
            audio_ctx=audio_ctx,
            biaudio_ctx=biaudio_ctx,
            valid_mask=valid_mask,
            audio_valid_mask=audio_valid_mask,
            rdrop_dedup_audio=rdrop_dedup_audio,
        )

        h = self.final_norm(h)
        if self.aux_head_skip is not None:
            h = h + self.aux_head_skip(aux_tok.to(h.dtype))

        future_logits = (
            [head(h).float() for head in self.heads[1:]]
            if return_future and len(self.heads) > 1
            else []
        )

        copy_delta: torch.Tensor | None = None
        if self.motif_v3_head is not None and motif_cand_feats is not None:
            h, copy_delta = self.motif_v3_head(
                h, motif_cand_feats, motif_cand_targets, motif_cand_valid
            )
        if self.causal_song_memory_head is not None:
            aud_for_mem = self._build_mem_audio(
                aux, audio_ctx=audio_ctx, b_ctx_mem=b_ctx_mem, seq_len=seq_len
            )
            h, mem_copy_delta, _ = self.causal_song_memory_head(
                h, aud_for_mem, toks, valid_mask=valid_mask
            )
            copy_delta = (
                mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
            )

        logits = self.heads[0](h).float()
        if copy_delta is not None:
            logits = logits + copy_delta
        return {
            "logits": logits,
            "future_logits": future_logits,
            "vq_loss": vq_loss,
        }
