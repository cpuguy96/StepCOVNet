"""Two-pass self-conditioning helpers for Stage-1 placement models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage1 import audio_context, constants
from stepcovnet.stage1.models.families import common

PHRASE_BLOCK_LENGTHS: tuple[int, int, int] = (4, 8, 16)
PHRASE_REPEAT_SIM_THRESHOLD: float = 0.85
# Strictly above max 48-slot Bernoulli entropy (48 * ln(2) ~= 33.27) so block 0
# stays anchored and repeated later blocks always outrank non-repeating blocks.
NON_ANCHOR_BLOCK_OFFSET: float = 40.0
PHRASE_REPEAT_MASK_BONUS: float = 40.0
PHRASE_NORM_EPS: float = 1e-8

__all__ = [
    "NON_ANCHOR_BLOCK_OFFSET",
    "PHRASE_BLOCK_LENGTHS",
    "PHRASE_NORM_EPS",
    "PHRASE_REPEAT_MASK_BONUS",
    "PHRASE_REPEAT_SIM_THRESHOLD",
    "apply_draft_conditioning",
    "build_self_cond_draft_probs",
    "init_self_conditioning",
    "run_with_self_conditioning",
]


def _validate_unit_prob(name: str, value: float) -> float:
    """Validate that ``value`` is finite and within ``[0.0, 1.0]``."""
    prob = float(value)
    # IEEE-754 chained comparison rejects NaN, ±inf, <0, and >1 without math.isfinite
    # so torch.compile(fullgraph=True, dynamic=True) traces with zero graph breaks.
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be finite in [0.0, 1.0], got {value}")
    return prob


def _compute_repeat_sim_for_lag(
    feat_unit: torch.Tensor,
    valid_bool: torch.Tensor,
    lag: int,
) -> torch.Tensor:
    """Return per-beat cosine similarity against ``t - lag`` (zeros for ``t < lag``)."""
    seq_len = int(feat_unit.shape[1])
    out = torch.zeros(
        (int(feat_unit.shape[0]), seq_len),
        dtype=torch.float32,
        device=feat_unit.device,
    )
    if seq_len > lag:
        sim = (feat_unit[:, lag:, :] * feat_unit[:, :-lag, :]).sum(dim=-1)
        valid_pair = valid_bool[:, lag:] & valid_bool[:, :-lag]
        out[:, lag:] = torch.where(valid_pair, sim, torch.zeros_like(sim))
    return out


def _compute_audio_unit_vectors(
    audio: torch.Tensor | None,
    active_bool: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Pool beat audio to L2-normalized float32 vectors ``(B, T, D)``."""
    if audio is None:
        return None, active_bool
    beat_feat = (
        audio.float().mean(dim=tuple(range(2, audio.ndim - 1)))
        if audio.ndim >= 4
        else audio.float()
    )
    if beat_feat.ndim == 2:
        beat_feat = beat_feat.unsqueeze(-1)
    safe_feat = torch.where(
        active_bool.unsqueeze(-1), beat_feat, torch.zeros_like(beat_feat)
    )
    norms = safe_feat.norm(dim=-1, keepdim=True)
    valid_vec = active_bool & (norms.squeeze(-1) > PHRASE_NORM_EPS)
    unit = safe_feat / norms.clamp(min=PHRASE_NORM_EPS)
    return unit, valid_vec


def _build_phrase_block_scores(
    beat_entropy: torch.Tensor,
    active_bool: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    sim_threshold: float,
) -> torch.Tensor:
    """Score contiguous 4/8/16-beat phrase blocks so later repeats mask atomically."""
    batch_size, seq_len = active_bool.shape
    if seq_len == 0:
        return torch.zeros_like(beat_entropy)
    dev = active_bool.device
    active_f = active_bool.to(dtype=torch.float32)
    t_idx = torch.arange(seq_len, device=dev).unsqueeze(0)
    first_active = active_bool.to(dtype=torch.int64).argmax(dim=-1, keepdim=True)
    choice = torch.randint(0, len(PHRASE_BLOCK_LENGTHS), (batch_size, 1), device=dev)
    len_0, len_1, len_2 = PHRASE_BLOCK_LENGTHS
    block_len = torch.where(
        choice == 0,
        torch.full_like(choice, len_0),
        torch.where(
            choice == 1,
            torch.full_like(choice, len_1),
            torch.full_like(choice, len_2),
        ),
    )
    block_id = (t_idx - first_active).clamp(min=0) // block_len
    feat_unit, valid_vec = _compute_audio_unit_vectors(audio, active_bool)
    beat_score = beat_entropy
    if feat_unit is not None:
        sim_0 = _compute_repeat_sim_for_lag(feat_unit, valid_vec, len_0)
        sim_1 = _compute_repeat_sim_for_lag(feat_unit, valid_vec, len_1)
        sim_2 = _compute_repeat_sim_for_lag(feat_unit, valid_vec, len_2)
        sim_lag = torch.where(
            block_len == len_0,
            sim_0,
            torch.where(block_len == len_1, sim_1, sim_2),
        )
        is_later_repeat = (block_id > 0) & (sim_lag >= sim_threshold)
        beat_score = beat_score + torch.where(
            is_later_repeat,
            torch.full_like(beat_score, PHRASE_REPEAT_MASK_BONUS),
            torch.zeros_like(beat_score),
        )
    blk_cnt = torch.zeros(
        (batch_size, seq_len), dtype=torch.float32, device=dev
    ).scatter_add_(1, block_id, active_f)
    blk_sum = torch.zeros(
        (batch_size, seq_len), dtype=torch.float32, device=dev
    ).scatter_add_(1, block_id, beat_score * active_f)
    blk_mean = (blk_sum / blk_cnt.clamp(min=1.0)).gather(1, block_id)
    # Demote block 0 strictly below any non-anchor block (offset > 48*ln(2) ~= 33.27)
    # so the earliest phrase stays anchored even when its entropy exceeds later blocks.
    anchor_offset = torch.where(
        block_id > 0,
        torch.full_like(blk_mean, NON_ANCHOR_BLOCK_OFFSET),
        torch.zeros_like(blk_mean),
    )
    return torch.where(
        active_bool,
        blk_mean + anchor_offset,
        torch.zeros_like(blk_mean),
    )


def _compute_phrase_lock_mask(
    active_bool: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    sim_threshold: float,
) -> torch.Tensor | None:
    """Return boolean mask of later beats matching an earlier 4/8/16-beat repeat."""
    feat_unit, valid_vec = _compute_audio_unit_vectors(audio, active_bool)
    if feat_unit is None:
        return None
    has_earlier = torch.zeros_like(active_bool)
    for lag in PHRASE_BLOCK_LENGTHS:
        sim = _compute_repeat_sim_for_lag(feat_unit, valid_vec, lag)
        has_earlier = has_earlier | (sim >= sim_threshold)
    return active_bool & has_earlier


def build_self_cond_draft_probs(
    logits: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    *,
    dropout_p: float = 0.0,
    mask_top_ratio: float = 0.0,
    audio_nonzero: torch.Tensor | None = None,
    phrase_block_prob: float = 0.0,
    hard_anchor_prob: float = 0.0,
    phrase_lock: bool = False,
    phrase_sim_threshold: float = PHRASE_REPEAT_SIM_THRESHOLD,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute audio-gated Pass-1 draft probabilities and MaskGIT mask.

    When ``mask_top_ratio > 0.0``, ranks active (``beat_mask & audio_nonzero``)
    beats by summed 48-slot Bernoulli entropy without ``.item()`` calls and
    zeros the top ``ceil(mask_top_ratio * n_active)`` uncertain beats,
    leaving only confident anchor beats unmasked.

    When ``phrase_block_prob > 0.0`` (compile-safe, zero ``.item()``), each
    sample switches with that probability to contiguous ``4/8/16``-beat
    phrase-block masking that keeps earlier anchor blocks unmasked so Pass-2
    learns to copy committed rhythmic motifs across repeats.

    When ``hard_anchor_prob > 0.0``, each sample Bernoulli-samples binary
    ``{0, 1}`` anchor drafts from Pass-1 probabilities so Pass-2 follows
    committed motifs instead of hedging toward soft marginals.

    When ``phrase_lock`` is True and ``audio`` is present, masks later beats
    that acoustically repeat an earlier ``4/8/16``-beat anchor (keeping the
    anchor unmasked for inference-time phrase locking).

    Args:
        logits: Pass-1 48-slot logits ``(B, T, 48)``.
        inputs: Model input dict containing ``audio`` and optional ``beat_mask``.
        dropout_p: Optional dropout probability applied during Pass-2 train.
        mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy valid
            beats to mask out (``0.0`` disables MaskGIT anchor masking).
        audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero mask.
        phrase_block_prob: Probability in ``[0, 1]`` of replacing per-beat
            entropy masking with contiguous ``4/8/16``-beat phrase-block masking.
        hard_anchor_prob: Probability in ``[0, 1]`` of Bernoulli-hardening
            unmasked Pass-1 anchor probs to ``{0, 1}``.
        phrase_lock: If True, mask later repeating beats matching an earlier
            ``4/8/16``-beat anchor at ``phrase_sim_threshold``.
        phrase_sim_threshold: Cosine similarity gate in ``[0, 1]`` for
            repeating-phrase detection.

    Returns:
        Tuple ``(draft_probs, remasked_uncertain_mask)`` where
        ``draft_probs`` is ``(B, T, 48)`` zeroed on padded/zero-audio/masked
        beats and ``remasked_uncertain_mask`` is boolean ``(B, T)`` when
        masking is active else ``None``.

    Raises:
        ValueError: If ``mask_top_ratio`` is outside ``[0, 1)`` or probability
            parameters are non-finite / outside ``[0, 1]``.
    """
    ratio = float(mask_top_ratio)
    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_top_ratio must be in [0, 1), got {mask_top_ratio}"
        )
    blk_prob = _validate_unit_prob("self_cond_phrase_block_prob", phrase_block_prob)
    hard_prob = _validate_unit_prob("self_cond_hard_anchor_prob", hard_anchor_prob)
    sim_thr = _validate_unit_prob("phrase_sim_threshold", phrase_sim_threshold)
    audio = inputs.get("audio")
    if audio_nonzero is None:
        audio_req = inputs["audio"]
        beat_mask, _ = audio_context.resolve_beat_mask_with_hint(inputs, audio_req)
        audio_nonzero = common.any_nonzero(audio_req, start_dim=2)
    else:
        raw_bm = inputs.get("beat_mask")
        beat_mask = (
            raw_bm.to(dtype=torch.bool)
            if raw_bm is not None
            else torch.ones_like(audio_nonzero, dtype=torch.bool)
        )
    active_bool = beat_mask.to(dtype=torch.bool) & audio_nonzero
    p_raw = torch.sigmoid(logits.float()).detach()
    remasked_uncertain: torch.Tensor | None = None
    if ratio > 0.0:
        p_clip = p_raw.clamp(1e-6, 1.0 - 1e-6)
        beat_entropy = -(
            p_clip * torch.log(p_clip) + (1.0 - p_clip) * torch.log(1.0 - p_clip)
        ).sum(dim=-1)
        entropy_score = torch.where(
            active_bool,
            beat_entropy + 1.0,
            torch.zeros_like(beat_entropy),
        )
        if blk_prob > 0.0:
            block_score = _build_phrase_block_scores(
                beat_entropy,
                active_bool,
                audio,
                sim_threshold=sim_thr,
            )
            use_block = (
                torch.rand((int(logits.shape[0]), 1), device=logits.device) < blk_prob
            )
            score = torch.where(use_block, block_score, entropy_score)
        else:
            score = entropy_score
        order = torch.argsort(score, dim=-1, descending=True, stable=True)
        rank = torch.argsort(order, dim=-1)
        n_active = active_bool.sum(dim=-1, keepdim=True).to(dtype=torch.float32)
        k_mask = torch.ceil(ratio * n_active).to(dtype=rank.dtype)
        remasked_uncertain = active_bool & (rank < k_mask)
        keep_mask = active_bool & ~remasked_uncertain
    else:
        keep_mask = active_bool
    if phrase_lock:
        lock_mask = _compute_phrase_lock_mask(active_bool, audio, sim_threshold=sim_thr)
        if lock_mask is not None:
            remasked_uncertain = (
                lock_mask
                if remasked_uncertain is None
                else (remasked_uncertain | lock_mask)
            )
            keep_mask = active_bool & ~remasked_uncertain
    if hard_prob > 0.0:
        use_hard = (
            torch.rand((int(logits.shape[0]), 1, 1), device=logits.device) < hard_prob
        )
        p_hard = (torch.rand_like(p_raw) < p_raw).to(dtype=p_raw.dtype)
        p_anchor = torch.where(use_hard, p_hard, p_raw)
    else:
        p_anchor = p_raw
    p_draft = (p_anchor * keep_mask.to(dtype=torch.float32).unsqueeze(-1)).to(
        dtype=logits.dtype
    )
    if dropout_p > 0.0:
        p_draft = nn_func.dropout(p_draft, p=dropout_p, training=True)
    return p_draft, remasked_uncertain


def init_self_conditioning(
    self: Any,
    *,
    beat_width: int,
    self_cond_prob: float = 0.0,
    self_cond_dropout: float = 0.40,
    self_cond_mask_top_ratio: float = 0.0,
) -> None:
    """Initialize zero-init 2-pass draft projection only when enabled.

    Args:
        beat_width: Beat-resolution hidden width injected before the
            beat backbone.
        self_cond_prob: Probability of 2-pass refinement during training.
            When ``0.0``, no extra parameters are registered.
        self_cond_dropout: Dropout rate on Pass-1 probabilities during
            training.
        self_cond_mask_top_ratio: Fraction in ``[0, 1)`` of highest-entropy
            valid beats zeroed out in Pass-2 ``draft_probs`` (MaskGIT).

    Raises:
        ValueError: If ``self_cond_prob`` is outside ``[0, 1]`` or
            ``self_cond_dropout`` / ``self_cond_mask_top_ratio`` is outside
            ``[0, 1)``.
    """
    prob = float(self_cond_prob)
    drop = float(self_cond_dropout)
    ratio = float(self_cond_mask_top_ratio)
    if not 0.0 <= prob <= 1.0:
        raise ValueError(f"self_cond_prob must be in [0, 1], got {self_cond_prob}")
    if not 0.0 <= drop < 1.0:
        raise ValueError(
            f"self_cond_dropout must be in [0, 1), got {self_cond_dropout}"
        )
    if not 0.0 <= ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_top_ratio must be in [0, 1), got {self_cond_mask_top_ratio}"
        )
    self.self_cond_prob = prob
    self.self_cond_dropout = drop
    self.self_cond_mask_top_ratio = ratio
    if prob > 0.0:
        # 48 slot probs + [sum(p_draft), max(p_draft)] beat summary = 50 dims.
        self.draft_proj = nn.Linear(constants.N_SLOTS + 2, beat_width, bias=False)
        nn.init.zeros_(self.draft_proj.weight)
    else:
        self.draft_proj = None


def apply_draft_conditioning(
    self: Any,
    global_h: torch.Tensor,
    draft_probs: torch.Tensor | None,
    beat_mask: torch.Tensor,
    audio: torch.Tensor | None,
    *,
    audio_nonzero: torch.Tensor | None = None,
) -> torch.Tensor:
    """Add audio-gated projected draft slot probabilities + beat summary.

    Args:
        global_h: Beat hidden states ``(B, T, beat_width)``.
        draft_probs: Optional Pass-1 slot probabilities ``(B, T, 48)``.
        beat_mask: Boolean valid-beat mask ``(B, T)``.
        audio: Input audio tensor ``(B, T, ...)`` used to zero-gate
            ``draft_probs`` on exact-zero beats so post-training ``zeros``
            grounding remains exact.
        audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

    Returns:
        Conditioned hidden states masked on padded beats.
    """
    if self.draft_proj is None or draft_probs is None:
        return global_h
    if audio_nonzero is None:
        assert audio is not None
        audio_nonzero = common.any_nonzero(audio, start_dim=2)
    m_beat = beat_mask.to(dtype=global_h.dtype).unsqueeze(-1)
    active_mask = (
        (beat_mask.to(dtype=torch.bool) & audio_nonzero)
        .to(dtype=global_h.dtype)
        .unsqueeze(-1)
    )
    p_masked = draft_probs.to(dtype=global_h.dtype) * active_mask
    p_sum = p_masked.sum(dim=-1, keepdim=True)
    p_max = p_masked.amax(dim=-1, keepdim=True)
    draft_feat = torch.cat([p_masked, p_sum, p_max], dim=-1)
    return (global_h + self.draft_proj(draft_feat)) * m_beat


def run_with_self_conditioning(
    self: Any,
    inputs: dict[str, torch.Tensor],
    forward_once: Callable[
        [torch.Tensor | None], tuple[torch.Tensor, dict[str, torch.Tensor] | None]
    ],
    *,
    draft_probs: torch.Tensor | None = None,
    audio_nonzero: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Run 1-pass or deterministic eval 2-pass self-conditioned forward.

    During training, callers (such as ``trainers.train_placement``) pass
    ``draft_probs`` explicitly on Pass 2 outside ``torch.compile`` so
    Dynamo compiles single static graphs with zero RNG graph breaks. During
    eval (``not self.training``), ``draft_probs=None`` automatically executes
    deterministic Pass 1 -> Pass 2.

    Args:
        inputs: Model input dictionary containing ``audio`` and optional mask.
        forward_once: Single-pass callable taking optional ``draft_probs``.
        draft_probs: Optional explicit Pass-1 probability tensor ``(B, T, 48)``.
        audio_nonzero: Optional precomputed boolean ``(B, T)`` non-zero audio mask.

    Returns:
        Final ``(logits, aux)`` tuple from Pass 1 or Pass 2.
    """
    if self.self_cond_prob <= 0.0 or self.draft_proj is None:
        return forward_once(None)
    if draft_probs is not None:
        return forward_once(draft_probs)
    if self.training:
        return forward_once(None)
    with torch.no_grad():
        logits_1, _ = forward_once(None)
    p_draft, _ = self.build_self_cond_draft_probs(
        logits_1,
        inputs,
        dropout_p=0.0,
        mask_top_ratio=self.self_cond_mask_top_ratio,
        audio_nonzero=audio_nonzero,
    )
    return forward_once(p_draft)
