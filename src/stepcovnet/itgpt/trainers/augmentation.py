"""Silence-negative batch augmentation and self-conditioning draft helpers."""

from __future__ import annotations

import random
from collections.abc import Sequence

import torch

from stepcovnet.itgpt import arch_families


def build_self_cond_draft_probs(
    logits: torch.Tensor,
    inputs: dict[str, torch.Tensor],
    *,
    dropout_p: float,
    mask_top_ratio: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Delegate Pass-1 draft probability and MaskGIT masking to ``arch_families``."""
    return arch_families.BaseStage1PlacementModel.build_self_cond_draft_probs(
        logits,
        inputs,
        dropout_p=dropout_p,
        mask_top_ratio=mask_top_ratio,
    )


def apply_silence_negative_aug_impl(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply silence-negative augmentation and optionally mirror to ``teacher_probs``."""
    if prob <= 0.0:
        return inputs, slots, hold_slots, teacher_probs
    batch_size = int(mask.shape[0])
    if batch_size == 1:
        if rng.random() >= prob:
            return inputs, slots, hold_slots, teacher_probs
        selected_indices = [0]
    else:
        selected_indices = [b for b in range(batch_size) if rng.random() < prob]
        if not selected_indices:
            return inputs, slots, hold_slots, teacher_probs

    audio = inputs["audio"].clone()
    new_slots = slots.clone()
    new_hold = hold_slots.clone() if hold_slots is not None else None
    new_teacher = teacher_probs.clone() if teacher_probs is not None else None
    beat_act = inputs["beat_act"].clone() if "beat_act" in inputs else None
    transient = inputs["transient"].clone() if "transient" in inputs else None
    computed_counts = (
        [int(v) for v in mask.sum(dim=1).tolist()]
        if real_beat_counts is None
        else real_beat_counts
    )
    for b_idx in selected_indices:
        n_real = int(computed_counts[b_idx])
        if n_real < 4 or rng.random() < 0.5:
            audio[b_idx].zero_()
            new_slots[b_idx].zero_()
            if new_hold is not None:
                new_hold[b_idx].zero_()
            if new_teacher is not None:
                new_teacher[b_idx].zero_()
            if beat_act is not None:
                beat_act[b_idx].zero_()
            if transient is not None:
                transient[b_idx].zero_()
        else:
            max_span = min(32, max(4, n_real // 3))
            span_len = rng.randint(4, max_span)
            start = 0 if rng.random() < 0.5 else rng.randint(0, n_real - span_len)
            audio[b_idx, start : start + span_len].zero_()
            new_slots[b_idx, start : start + span_len].zero_()
            if new_hold is not None:
                new_hold[b_idx, start : start + span_len].zero_()
            if new_teacher is not None:
                new_teacher[b_idx, start : start + span_len].zero_()
            if beat_act is not None:
                beat_act[b_idx, start : start + span_len].zero_()
            if transient is not None:
                transient[b_idx, start : start + span_len].zero_()
    updated = {**inputs, "audio": audio}
    if beat_act is not None:
        updated["beat_act"] = beat_act
    if transient is not None:
        updated["transient"] = transient
    return updated, new_slots, new_hold, new_teacher


def apply_silence_negative_aug_with_holds(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    hold_slots: torch.Tensor | None,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
    *,
    real_beat_counts: Sequence[int] | None = None,
    teacher_probs: torch.Tensor | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor | None]:
    """Apply silence-negative augmentation and mirror zeroed beats to ``hold_slots``."""
    updated, new_slots, new_hold, _ = apply_silence_negative_aug_impl(
        inputs,
        slots,
        hold_slots,
        mask,
        rng,
        prob,
        real_beat_counts=real_beat_counts,
        teacher_probs=teacher_probs,
    )
    return updated, new_slots, new_hold


def apply_silence_negative_aug(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    rng: random.Random,
    prob: float,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Randomly zero audio and slot targets on a full chart or contiguous beat span.

    Preserves ``difficulty`` and ``bpm`` conditioning so the model learns that
    silent audio yields zero steps regardless of target density, without mutating
    cached input tensors in place.

    Args:
        inputs: Batch model input mapping containing ``"audio"`` tensor.
        slots: Ground-truth binary slot targets tensor.
        mask: Valid-beat mask tensor ``(B, T)``.
        rng: Random generator controlling silence sampling and span length.
        prob: Probability of applying silence-negative augmentation.

    Returns:
        Tuple of ``(inputs, slots)`` with cloned, zeroed audio and slot tensors
        when sampled, or the original inputs and slots unchanged otherwise.
    """
    updated, new_slots, _ = apply_silence_negative_aug_with_holds(
        inputs, slots, None, mask, rng, prob
    )
    return updated, new_slots


__all__ = [
    "apply_silence_negative_aug",
    "apply_silence_negative_aug_impl",
    "apply_silence_negative_aug_with_holds",
    "build_self_cond_draft_probs",
]
