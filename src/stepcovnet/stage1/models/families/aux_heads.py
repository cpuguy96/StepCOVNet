"""Auxiliary heads and conditioning injection helpers for Stage-1 placement models."""

from __future__ import annotations

from typing import Any

import torch

from stepcovnet.core import hold_duration
from stepcovnet.stage1 import audio_context, constants
from stepcovnet.stage1.models.families import common

__all__ = [
    "add_beat_audio_context",
    "add_slot48_transient_logits",
    "add_song_progress",
    "apply_aux_heads",
]


def add_slot48_transient_logits(
    self: Any,
    logits: torch.Tensor,
    h_sub24: torch.Tensor,
    transient_feat48: torch.Tensor | None,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Inject native 48-slot transient FiLM/residual delta into final slot logits."""
    if self.transient_stem is not None:
        if transient_feat48 is not None:
            logits = logits + self.transient_stem.slot48_logit_delta(
                h_sub24, transient_feat48, beat_mask
            )
        else:
            logits = logits + self.transient_stem.slot48_zero_grad_tie()
    return logits


def add_beat_audio_context(
    self: Any,
    global_h: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    beat_ctx: torch.Tensor | tuple[torch.Tensor, torch.Tensor] | None,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Fuse beat-level audio context and optional multi-lag novelty."""
    m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
    precomputed_novelty: torch.Tensor | None = None
    beat_ctx_t: torch.Tensor | None
    if isinstance(beat_ctx, tuple):
        beat_ctx_t, precomputed_novelty = beat_ctx
    else:
        beat_ctx_t = beat_ctx
    if self.beat_ctx_proj is not None and beat_ctx_t is not None:
        global_h = (
            global_h + self.beat_ctx_proj(beat_ctx_t.to(global_h.dtype))
        ) * m_beat
    if self.use_acoustic_novelty and self.novelty_proj is not None:
        if precomputed_novelty is not None:
            novelty = precomputed_novelty
        elif self._compiled_extract_acoustic_novelty is not None:
            common.mark_dynamic_dims(inputs["audio"], (0, 1))
            common.mark_dynamic_dims(beat_mask, (0, 1))
            novelty = self._compiled_extract_acoustic_novelty(
                inputs["audio"], beat_mask
            )
        else:
            novelty = audio_context.extract_acoustic_novelty(inputs["audio"], beat_mask)
        global_h = (global_h + self.novelty_proj(novelty.to(global_h.dtype))) * m_beat
    return global_h


def add_song_progress(
    self: Any,
    global_h: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Add mask-safe song progress projection when enabled.

    Supports train-only stochastic neutralization (``song_progress_dropout_prob``)
    and optional deterministic eval neutralization (``eval_neutral_song_progress``)
    without modifying shipped checkpoint schemas. Defaults remain bit-exact.
    """
    if self.song_progress_proj is None:
        return global_h
    del inputs
    eval_neutral = bool(getattr(self, "eval_neutral_song_progress", False))
    drop_prob = float(getattr(self, "song_progress_dropout_prob", 0.0) or 0.0)
    if not self.training and eval_neutral:
        progress = audio_context.neutral_song_progress(beat_mask)
    else:
        # Always compute mask-safe progress from beat_mask so padded beats never shift real progress.
        progress = audio_context.masked_song_progress(beat_mask)
        if self.training and drop_prob > 0.0:
            progress = audio_context.apply_song_progress_dropout(
                progress,
                beat_mask,
                prob=drop_prob,
                training=True,
            )
    m = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
    return (global_h + self.song_progress_proj(progress.to(global_h.dtype))) * m


def _resolve_valid_masks(
    logits_fp32: torch.Tensor,
    *,
    audio: torch.Tensor | None,
    beat_mask: torch.Tensor | None,
    audio_nonzero: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve boolean ``(beat_mask, audio_nonzero)`` masks without syncing."""
    beat_mask_eff = (
        beat_mask.to(dtype=torch.bool)
        if beat_mask is not None
        else torch.ones(
            logits_fp32.shape[:2],
            dtype=torch.bool,
            device=logits_fp32.device,
        )
    )
    audio_nz = (
        audio_nonzero.to(dtype=torch.bool)
        if audio_nonzero is not None
        else (
            common.any_nonzero(audio, start_dim=2)
            if audio is not None
            else beat_mask_eff
        )
    )
    return beat_mask_eff, audio_nz


def apply_aux_heads(
    self: Any,
    logits: torch.Tensor,
    global_h: torch.Tensor,
    *,
    audio: torch.Tensor | None = None,
    beat_mask: torch.Tensor | None = None,
    audio_nonzero: torch.Tensor | None = None,
    parent_probs: torch.Tensor | None = None,
    parent_density: torch.Tensor | None = None,
    child_density: torch.Tensor | None = None,
    bpm: torch.Tensor | None = None,
    has_parent: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Apply optional aux heads and whole-song style refinement."""
    aux: dict[str, torch.Tensor] | None = None
    dev_type = (
        global_h.device.type
        if global_h.device.type in ("cuda", "cpu", "tpu", "xla")
        else "cpu"
    )
    with torch.amp.autocast(device_type=dev_type, enabled=False):
        logits_fp32 = logits.float()
        h_fp32 = global_h.float()
        common.mark_dynamic_dims(logits_fp32, (0, 1))
        common.mark_dynamic_dims(h_fp32, (0, 1))
        if beat_mask is not None:
            common.mark_dynamic_dims(beat_mask, (0, 1))
        if self.beat_aux is not None:
            beat_active_logit, beat_count_pred, slot_delta = self.beat_aux(h_fp32)
            logits_fp32 = logits_fp32 + slot_delta
            aux = {
                "beat_active_logit": beat_active_logit,
                "beat_count_pred": beat_count_pred,
            }
        if self.hold_event is not None:
            hs_logits, he_logits, active_logits, jump_logits, hold_slot_delta = (
                self.hold_event.forward_all(h_fp32, beat_mask=beat_mask)
            )
            logits_fp32 = logits_fp32 + hold_slot_delta
            if aux is None:
                aux = {}
            aux["hold_start_logits"] = hs_logits
            aux["hold_end_logits"] = he_logits
            if active_logits is not None:
                aux["active_hold_logits"] = active_logits
            if jump_logits is not None:
                aux["jump_logits"] = jump_logits
        if self.vocab_head is not None:
            if aux is None:
                aux = {}
            aux["beat_vocab_logits"] = self.vocab_head(h_fp32)
        if self.card_head is not None:
            if aux is None:
                aux = {}
            aux["beat_card_logits"] = self.card_head(h_fp32)
        if self.trans_head is not None:
            if aux is None:
                aux = {}
            batch_size = int(h_fp32.shape[0])
            n_beats = int(h_fp32.shape[1])
            if n_beats <= 1:
                trans_logits = torch.zeros(
                    (batch_size, n_beats),
                    dtype=torch.float32,
                    device=h_fp32.device,
                )
            else:
                h_curr = h_fp32[:, 1:, :]
                h_prev = h_fp32[:, :-1, :]
                pair_feat = torch.cat([h_curr, h_prev, h_curr * h_prev], dim=-1)
                pair_logits = self.trans_head(pair_feat).squeeze(-1)
                zero_t0 = torch.zeros(
                    (batch_size, 1), dtype=torch.float32, device=h_fp32.device
                )
                trans_logits = torch.cat([zero_t0, pair_logits], dim=1)
            if audio_nonzero is not None:
                trans_logits = trans_logits * audio_nonzero.to(dtype=torch.float32)
            elif audio is not None:
                audio_nz = common.any_nonzero(audio, start_dim=2).to(
                    dtype=torch.float32
                )
                trans_logits = trans_logits * audio_nz
            if beat_mask is not None:
                trans_logits = trans_logits * beat_mask.to(dtype=torch.float32)
            aux["beat_transition_logits"] = trans_logits
        if self.global_style_refiner is not None:
            beat_mask_eff, audio_nz = _resolve_valid_masks(
                logits_fp32,
                audio=audio,
                beat_mask=beat_mask,
                audio_nonzero=audio_nonzero,
            )
            logits_fp32, draft_slot_logits = self.global_style_refiner(
                h_fp32,
                logits_fp32,
                beat_mask_eff,
                audio_nz,
            )
            if aux is None:
                aux = {}
            aux["draft_slot_logits"] = draft_slot_logits
        cascade_mod = getattr(self, "cascade_head", None)
        if (
            cascade_mod is not None
            and parent_probs is not None
            and child_density is not None
            and bpm is not None
        ):
            beat_mask_c, audio_nz_c = _resolve_valid_masks(
                logits_fp32,
                audio=audio,
                beat_mask=beat_mask,
                audio_nonzero=audio_nonzero,
            )
            logits_fp32, keep_delta, add_delta = cascade_mod(
                logits_fp32,
                h_fp32,
                parent_probs=parent_probs,
                child_density=child_density,
                parent_density=parent_density,
                bpm=bpm,
                beat_mask=beat_mask_c,
                audio_nonzero=audio_nz_c,
                has_parent=has_parent,
            )
            if aux is None:
                aux = {}
            aux["cascade_keep_delta"] = keep_delta
            aux["cascade_add_delta"] = add_delta
        if self.offset_head is not None:
            if aux is None:
                aux = {}
            aux["subslot_offset"] = 0.5 * torch.tanh(self.offset_head(h_fp32))
        if self.hold_dur_head is not None:
            if aux is None:
                aux = {}
            bsz, n_beats, _ = h_fp32.shape
            aux["hold_dur_logits"] = self.hold_dur_head(h_fp32).view(
                bsz,
                n_beats,
                constants.N_SLOTS,
                hold_duration.HOLD_DUR_NUM_BUCKETS,
            )
    return logits_fp32, aux
