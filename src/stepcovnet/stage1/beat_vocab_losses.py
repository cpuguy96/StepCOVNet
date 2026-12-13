"""Beat-level onset vocabulary mining, transition weighting, and decode blending for ITGPT."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.stage1 import constants, loss_weights


def mine_beat_vocab_patterns(
    charts: Sequence[Any],
    vocab_size: int,
) -> torch.Tensor:
    """Mine the top-``K`` non-empty 48-slot beat patterns from training charts.

    Row ``0`` is always the canonical empty beat pattern ``0^48``; rows
    ``1..vocab_size`` hold the most frequent non-empty binary patterns in
    ``charts`` (zero-padded if fewer than ``vocab_size`` unique patterns exist).

    Args:
        charts: Training split chart objects exposing ``.slots`` ``(T, 48)``.
        vocab_size: Number ``K >= 1`` of canonical non-empty beat patterns.

    Returns:
        Float32 binary pattern table of shape ``(vocab_size + 1, 48)``.

    Raises:
        ValueError: If ``vocab_size < 1`` or ``charts`` is empty.
    """
    k_val = int(vocab_size)
    if k_val < 1:
        raise ValueError(f"vocab_size must be >= 1, got {vocab_size}")
    if not charts:
        raise ValueError("charts must be non-empty when mining beat vocabulary")
    slot_blocks = [
        (np.asarray(chart.slots, dtype=np.float32) >= 0.5).astype(np.uint64)
        for chart in charts
        if getattr(chart, "slots", None) is not None and len(chart.slots) > 0
    ]
    if not slot_blocks:
        return torch.zeros((k_val + 1, constants.N_SLOTS), dtype=torch.float32)
    bits = np.concatenate(slot_blocks, axis=0)
    shifts = np.arange(constants.N_SLOTS, dtype=np.uint64)
    codes = np.asarray(
        np.sum(bits << shifts[None, :], axis=1, dtype=np.uint64),
        dtype=np.uint64,
    )
    non_empty = codes[codes != np.uint64(0)]
    out_codes = np.zeros(k_val + 1, dtype=np.uint64)
    if non_empty.size > 0:
        uniq_codes, counts = np.unique(non_empty, return_counts=True)
        # Sort by descending frequency with deterministic ascending code tiebreak.
        order = np.lexsort((uniq_codes, -counts))
        top_n = min(k_val, int(uniq_codes.size))
        out_codes[1 : 1 + top_n] = uniq_codes[order[:top_n]]
    table = ((out_codes[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)
    return torch.from_numpy(table)


def compute_beat_vocab_targets(
    targets: torch.Tensor,
    vocab_patterns: torch.Tensor,
) -> torch.Tensor:
    """Map binary ``(B, T, 48)`` slot targets to vocab IDs ``0..K+1``.

    ID ``0`` is empty, ``1..K`` are canonical patterns in ``vocab_patterns``,
    and ``K + 1`` is the ``other`` fallback bucket. Computed with pure tensor
    ops (no CPU sync or ``.item()``) so XLA/TPU and ``torch.compile`` succeed.

    Args:
        targets: Target slot occupancy tensor ``(B, T, 48)``.
        vocab_patterns: Binary table ``(K + 1, 48)`` with row ``0`` empty.

    Returns:
        Int64 class index tensor ``(B, T)`` in ``[0, K + 1]``.
    """
    t_pm = 2.0 * (loss_weights.as_fp32(targets) >= 0.5).float() - 1.0
    v_pm = 2.0 * loss_weights.match_fp32_device(vocab_patterns, targets) - 1.0
    match_mask = torch.matmul(t_pm, v_pm.t()) > float(constants.N_SLOTS - 1)
    has_match = match_mask.any(dim=-1)
    first_idx = match_mask.to(dtype=torch.int64).argmax(dim=-1)
    other_idx = torch.full_like(first_idx, int(vocab_patterns.shape[0]))
    return torch.where(has_match, first_idx, other_idx)


def compute_beat_transition_weights(
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    vocab_patterns: torch.Tensor,
    upweight: float,
    *,
    y_vocab: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``(B, T)`` weights upweighting pattern-transition beats ``t >= 1``.

    Args:
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.
        vocab_patterns: Binary vocab patterns ``(K + 1, 48)``.
        upweight: Non-negative additive weight ``w`` yielding ``1 + w`` on
            valid transition beats ``v_t != v_{t-1}``.
        y_vocab: Optional precomputed vocab target IDs ``(B, T)``.

    Returns:
        Float32 weight tensor ``(B, T)`` with ``1.0`` at ``t=0`` and repeat
        beats, and ``1.0 + upweight`` on valid transition beats.
    """
    uw = float(upweight)
    batch_size, n_beats = beat_mask.shape
    if uw <= 0.0 or n_beats <= 1:
        return torch.ones(
            (batch_size, n_beats), dtype=torch.float32, device=targets.device
        )
    yv = (
        y_vocab
        if y_vocab is not None
        else compute_beat_vocab_targets(targets, vocab_patterns)
    )
    valid_bool = beat_mask.to(dtype=torch.bool)
    pair_valid = valid_bool[:, 1:] & valid_bool[:, :-1]
    is_transition = (yv[:, 1:] != yv[:, :-1]) & pair_valid
    w_tail = 1.0 + uw * is_transition.to(dtype=torch.float32)
    w_t0 = torch.ones((batch_size, 1), dtype=torch.float32, device=targets.device)
    return torch.cat([w_t0, w_tail], dim=1)


def compute_beat_transition_loss(
    trans_logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    vocab_patterns: torch.Tensor,
    *,
    normalize_by_valid_beats: bool = True,
) -> torch.Tensor:
    """Compute masked BCE loss on ``beat_transition_logits[:, 1:]`` vs ``y_same``.

    Args:
        trans_logits: Predicted ``same_pattern`` logits ``(B, T)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)``.
        vocab_patterns: Binary vocab patterns ``(K + 1, 48)``.
        normalize_by_valid_beats: Normalize by valid pair count when True.

    Returns:
        Scalar float32 transition BCE loss tensor.
    """
    logits_fp32 = loss_weights.as_fp32(trans_logits)
    if int(logits_fp32.shape[1]) <= 1:
        return torch.zeros((), dtype=torch.float32, device=logits_fp32.device)
    y_vocab = compute_beat_vocab_targets(targets, vocab_patterns)
    y_same = (y_vocab[:, 1:] == y_vocab[:, :-1]).to(dtype=torch.float32)
    mask_fp32 = loss_weights.as_fp32(beat_mask)
    mask_pair = mask_fp32[:, 1:] * mask_fp32[:, :-1]
    per_pair = loss_weights.bce_with_logits_elem(logits_fp32[:, 1:], y_same) * mask_pair
    if normalize_by_valid_beats:
        return per_pair.sum() / torch.clamp(mask_pair.sum(), min=1.0)
    return per_pair.mean()


def compute_beat_vocab_loss(
    vocab_logits: torch.Tensor,
    slot_logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    vocab_patterns: torch.Tensor,
    *,
    vocab_weight: float = 1.0,
    consistency_weight: float = 0.0,
    focal_gamma: float = 0.0,
    transition_upweight: float = 0.0,
    repeat_kl_weight: float = 0.0,
    trans_logits: torch.Tensor | None = None,
    normalize_by_valid_beats: bool = True,
) -> torch.Tensor:
    """Compute masked ``(K+2)`` beat-vocab CE, consistency, and transition KL.

    Args:
        vocab_logits: Beat-pattern logits ``(B, T, K + 2)``.
        slot_logits: Marginal 48-slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.
        vocab_patterns: Binary vocab patterns ``(K + 1, 48)`` (row 0 = empty).
        vocab_weight: Weight on the ``(K + 2)`` cross-entropy loss.
        consistency_weight: Weight on bidirectional slot-to-vocab marginal
            consistency over covered canonical beats (``y_vocab <= K``).
        focal_gamma: Optional focal exponent ``gamma >= 0`` on vocab CE.
        transition_upweight: Additive multiplier ``w >= 0`` on valid
            pattern-transition beats ``t >= 1``.
        repeat_kl_weight: Weight on adjacent-beat symmetric KL consistency gated
            by predicted ``sigmoid(trans_logits)`` or ground-truth ``y_same``.
        trans_logits: Optional ``beat_transition_logits`` ``(B, T)`` gating
            repeat KL when provided.
        normalize_by_valid_beats: Normalize masked losses by real beat count.

    Returns:
        Scalar float32 loss tensor.
    """
    vocab_z = loss_weights.as_fp32(vocab_logits)
    mask_fp32 = loss_weights.as_fp32(beat_mask)
    batch_size, n_beats, n_cls = vocab_z.shape
    k_canon = int(vocab_patterns.shape[0])
    y_vocab = compute_beat_vocab_targets(targets, vocab_patterns)

    total = torch.zeros((), dtype=torch.float32, device=vocab_z.device)
    vw = float(vocab_weight)
    fg = float(focal_gamma)
    tuw = float(transition_upweight)
    if vw > 0.0:
        ce_raw = nn_func.cross_entropy(
            vocab_z.reshape(-1, n_cls),
            y_vocab.reshape(-1),
            reduction="none",
        ).reshape(batch_size, n_beats)
        if fg > 0.0:
            p_target = torch.exp(-ce_raw).clamp(min=0.0, max=1.0)
            ce_raw = ce_raw * (1.0 - p_target) ** fg
        if tuw > 0.0 and n_beats > 1:
            trans_w = compute_beat_transition_weights(
                targets, beat_mask, vocab_patterns, tuw, y_vocab=y_vocab
            )
            ce_raw = ce_raw * trans_w
        per_beat_ce = ce_raw * mask_fp32
        ce_loss = (
            per_beat_ce.sum() / torch.clamp(mask_fp32.sum(), min=1.0)
            if normalize_by_valid_beats
            else per_beat_ce.mean()
        )
        total = total + vw * ce_loss

    cw = float(consistency_weight)
    rkl_w = float(repeat_kl_weight)
    p_v = torch.softmax(vocab_z, dim=-1) if (cw > 0.0 or rkl_w > 0.0) else None
    if cw > 0.0 and p_v is not None:
        v_fp32 = loss_weights.match_fp32_device(vocab_patterns, vocab_z)
        p_slot_v = (
            torch.matmul(p_v[..., :k_canon], v_fp32) / (1.0 - p_v[..., -1:] + 1e-6)
        ).clamp(1e-6, 1.0 - 1e-6)
        slot_z = loss_weights.as_fp32(slot_logits)
        p_48_det = torch.sigmoid(slot_z).detach()
        bce_v_to_s = -(
            p_48_det * torch.log(p_slot_v)
            + (1.0 - p_48_det) * torch.log(1.0 - p_slot_v)
        )
        bce_s_to_v = loss_weights.bce_with_logits_elem(slot_z, p_slot_v.detach())
        covered = mask_fp32 * (y_vocab < k_canon).float()
        per_beat_cons = 0.5 * (bce_v_to_s + bce_s_to_v).mean(dim=-1) * covered
        cons_loss = (
            per_beat_cons.sum() / torch.clamp(covered.sum(), min=1.0)
            if normalize_by_valid_beats
            else per_beat_cons.mean()
        )
        total = total + cw * cons_loss

    if rkl_w > 0.0 and n_beats > 1 and p_v is not None:
        p_clip = p_v.clamp(min=1e-6)
        log_p = torch.log(p_clip)
        p_curr, p_prev = p_clip[:, 1:], p_clip[:, :-1]
        log_curr, log_prev = log_p[:, 1:], log_p[:, :-1]
        sym_kl = 0.5 * (
            torch.sum(p_curr * (log_curr - log_prev), dim=-1)
            + torch.sum(p_prev * (log_prev - log_curr), dim=-1)
        )
        mask_pair = mask_fp32[:, 1:] * mask_fp32[:, :-1]
        gate = (
            torch.sigmoid(loss_weights.as_fp32(trans_logits)[:, 1:]).detach()
            if trans_logits is not None
            else (y_vocab[:, 1:] == y_vocab[:, :-1]).to(dtype=torch.float32)
        )
        per_pair_kl = sym_kl * mask_pair * gate
        kl_loss = (
            per_pair_kl.sum() / torch.clamp(mask_pair.sum(), min=1.0)
            if normalize_by_valid_beats
            else per_pair_kl.mean()
        )
        total = total + rkl_w * kl_loss
    return total


def compute_beat_cardinality_loss(
    card_logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    normalize_by_valid_beats: bool = True,
) -> torch.Tensor:
    """Compute masked 6-class beat cardinality (``0..5+``) cross-entropy loss.

    Args:
        card_logits: Cardinality logits ``(B, T, 6)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)``.
        normalize_by_valid_beats: Normalize by real beat count when True.

    Returns:
        Scalar float32 cross-entropy loss.
    """
    card_z = loss_weights.as_fp32(card_logits)
    mask_fp32 = loss_weights.as_fp32(beat_mask)
    batch_size, n_beats, n_cls = card_z.shape
    card_target = (
        (loss_weights.as_fp32(targets) >= 0.5).sum(dim=-1).long().clamp(max=n_cls - 1)
    )
    per_beat = (
        nn_func.cross_entropy(
            card_z.reshape(-1, n_cls),
            card_target.reshape(-1),
            reduction="none",
        ).reshape(batch_size, n_beats)
        * mask_fp32
    )
    if normalize_by_valid_beats:
        return per_beat.sum() / torch.clamp(mask_fp32.sum(), min=1.0)
    return per_beat.mean()


def apply_beat_vocab_decode_blend(
    slot_logits: torch.Tensor,
    vocab_logits: torch.Tensor,
    vocab_patterns: torch.Tensor,
    audio: torch.Tensor,
    *,
    blend_weight: float = 0.25,
    vocab_temp: float = 1.0,
) -> torch.Tensor:
    """Blend audio-gated log-odds induced by the beat-pattern vocab into slot logits.

    Strictly gates the vocab log-odds delta with ``audio_nonzero_mask`` (so
    exact-zero audio inputs receive zero logit delta and preserve
    ``zeros_n_pred == 0``) and scales by ``(1 - p_other)`` so rare uncovered
    non-canonical patterns keep the marginal slot logits untouched.

    Args:
        slot_logits: Marginal 48-slot logits ``(B, T, 48)``.
        vocab_logits: Beat-pattern logits ``(B, T, K + 2)``.
        vocab_patterns: Binary vocab patterns ``(K + 1, 48)``.
        audio: Input audio tensor ``(B, T, ...)``.
        blend_weight: Non-negative weight on vocab log-odds delta.
        vocab_temp: Positive softmax temperature applied to ``vocab_logits``.

    Returns:
        Blended float32 48-slot logits ``(B, T, 48)``.

    Raises:
        ValueError: If ``vocab_temp <= 0.0``.
    """
    bw = float(blend_weight)
    temp = float(vocab_temp)
    if temp <= 0.0:
        raise ValueError(f"vocab_temp must be > 0, got {vocab_temp}")
    slot_z = loss_weights.as_fp32(slot_logits)
    if bw <= 0.0:
        return slot_z
    vocab_z = loss_weights.as_fp32(vocab_logits) / temp
    k_canon = int(vocab_patterns.shape[0])
    p_v = torch.softmax(vocab_z, dim=-1)
    p_other = p_v[..., -1:]
    v_fp32 = vocab_patterns.to(device=vocab_z.device, dtype=torch.float32)
    p_slot_v = (
        torch.matmul(p_v[..., :k_canon], v_fp32) / (1.0 - p_other + 1e-6)
    ).clamp(1e-6, 1.0 - 1e-6)
    vocab_slot_logits = torch.log(p_slot_v / (1.0 - p_slot_v)).clamp(-10.0, 10.0)
    audio_nonzero = (
        (audio.abs().amax(dim=tuple(range(2, audio.ndim))) > 0)
        .to(dtype=torch.float32)
        .unsqueeze(-1)
    )
    delta = bw * audio_nonzero * (1.0 - p_other) * (vocab_slot_logits - slot_z)
    return slot_z + delta


__all__ = [
    "apply_beat_vocab_decode_blend",
    "compute_beat_cardinality_loss",
    "compute_beat_transition_loss",
    "compute_beat_transition_weights",
    "compute_beat_vocab_loss",
    "compute_beat_vocab_targets",
    "mine_beat_vocab_patterns",
]
