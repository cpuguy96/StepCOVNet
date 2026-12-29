"""Intro-equivariance augmentations and audible-intro negative loss weights for Stage-1."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from stepcovnet.slot48 import spectral48
from stepcovnet.stage1 import audio_context
from stepcovnet.stage1.models.families import common

__all__ = [
    "DEFAULT_AUDIBLE_INTRO_MAX_BEATS",
    "DEFAULT_AUDIBLE_INTRO_REL_DB",
    "DEFAULT_INTRO_CROP_BAR_ALIGN",
    "DEFAULT_INTRO_CROP_MAX_BEATS",
    "DEFAULT_INTRO_CROP_MIN_REMAINING_BEATS",
    "apply_intro_crop_aug",
    "combine_beat_loss_weights",
    "compute_audible_intro_beat_weights",
]

DEFAULT_INTRO_CROP_MAX_BEATS: int = 32
DEFAULT_INTRO_CROP_BAR_ALIGN: int = 4
DEFAULT_INTRO_CROP_MIN_REMAINING_BEATS: int = 64
DEFAULT_AUDIBLE_INTRO_MAX_BEATS: int = 32
DEFAULT_AUDIBLE_INTRO_REL_DB: float = -18.0
_SPECTRAL48_RMS_CH: int = 28
_SPECTRAL48_44K_RMS_CH: int = 44
_SPECTRAL48_22K_DIMS: frozenset[int] = frozenset(
    {spectral48.SPECTRAL48_FEATURE_DIM, spectral48.SPECTRAL48_FEATURE_DIM + 24}
)
_SPECTRAL48_44K_DIMS: frozenset[int] = frozenset(
    {
        spectral48.SPECTRAL48_44K_FEATURE_DIM,
        spectral48.SPECTRAL48_44K_FEATURE_DIM + 36,
        spectral48.SPECTRAL48_44K_FEATURE_DIM + 36 + 4,
        spectral48.SPECTRAL48_44K_FEATURE_DIM + 36 + 4 + 4,
    }
)


def _left_crop_tensor(
    tensor: torch.Tensor,
    shifts: Sequence[int],
    *,
    fill_value: float | int = 0,
) -> torch.Tensor:
    """Shift each batch row left by ``shifts[b]`` beats with trailing ``fill_value``."""
    n_beats = int(tensor.shape[1])
    out = torch.full_like(tensor, fill_value)
    for b_idx, raw_s in enumerate(shifts):
        shift = int(raw_s)
        if shift <= 0:
            out[b_idx] = tensor[b_idx]
        elif shift < n_beats:
            rem = n_beats - shift
            out[b_idx, :rem] = tensor[b_idx, shift:]
    return out


def apply_intro_crop_aug(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    *,
    hold_slots: torch.Tensor | None = None,
    teacher_probs: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    subslot_offsets: torch.Tensor | None = None,
    hold_dur_targets: torch.Tensor | None = None,
    prob: float = 0.0,
    max_beats: int = DEFAULT_INTRO_CROP_MAX_BEATS,
    bar_align: int = DEFAULT_INTRO_CROP_BAR_ALIGN,
    min_remaining_beats: int = DEFAULT_INTRO_CROP_MIN_REMAINING_BEATS,
    difficulty_is_density: bool = False,
    training: bool = True,
    crop_shifts: Sequence[int] | None = None,
    generator: torch.Generator | None = None,
    valid_beat_counts: Sequence[int] | None = None,
) -> tuple[
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Randomly crop leading bars from training charts to remove left-edge bias.

    Slices off ``s = k * bar_align`` leading beats (``k >= 1``) with probability
    ``prob`` while preserving at least ``min_remaining_beats`` valid beats and
    exact bar-phase alignment (``% bar_align``). Updates ``inputs["song_progress"]``,
    optional ``inputs["beat_mask"]`` / ``inputs["mask"]``, and (when
    ``difficulty_is_density``) recomputes ``inputs["difficulty"]`` over the
    cropped valid beats.

    Args:
        inputs: Model input dict containing ``"audio"`` and optional sidecars.
        slots: Binary slot targets ``(B, T, 48)``.
        mask: Valid-beat mask ``(B, T)``.
        hold_slots: Optional hold target tensor ``(B, T, 48, 2|4)``.
        teacher_probs: Optional KD teacher probabilities ``(B, T, 48)``.
        teacher_mask: Optional KD teacher beat mask ``(B, T)``.
        subslot_offsets: Optional sub-slot micro-offset targets ``(B, T, 48)``.
        hold_dur_targets: Optional hold-duration class targets ``(B, T, 48)``.
        prob: Per-sample crop probability in ``[0.0, 1.0]`` (``0.0`` disables).
        max_beats: Maximum leading beats to crop (``< bar_align`` disables).
        bar_align: Positive bar multiple for crop shifts (default ``4``).
        min_remaining_beats: Minimum valid beats retained after cropping.
        difficulty_is_density: Recompute density conditioning after cropping.
        training: Only active when ``True``; returns inputs untouched in eval.
        crop_shifts: Optional explicit per-sample beat shifts for deterministic tests.
        generator: Optional CPU PyTorch RNG for deterministic sampling.

    Returns:
        Tuple ``(inputs, slots, mask, hold_slots, teacher_probs, teacher_mask,
        subslot_offsets, hold_dur_targets)``.

    Raises:
        ValueError: If ``prob``, ``bar_align``, ``min_remaining_beats``, or
            ``crop_shifts`` length are invalid.
    """
    prob_f = float(prob)
    if not math.isfinite(prob_f) or not (0.0 <= prob_f <= 1.0):
        raise ValueError(f"intro_crop_prob must be in [0.0, 1.0], got {prob!r}")
    align = int(bar_align)
    if align < 1:
        raise ValueError(f"bar_align must be >= 1, got {bar_align!r}")
    min_rem = int(min_remaining_beats)
    if min_rem < 1:
        raise ValueError(
            f"min_remaining_beats must be >= 1, got {min_remaining_beats!r}"
        )
    max_b = int(max_beats)
    if not training or (crop_shifts is None and (prob_f <= 0.0 or max_b < align)):
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    batch_size = int(mask.shape[0])
    n_beats = int(mask.shape[1])
    if batch_size == 0 or n_beats == 0:
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    valid_counts = (
        list(valid_beat_counts)
        if valid_beat_counts is not None and len(valid_beat_counts) == batch_size
        else (mask > 0.5).sum(dim=1).detach().cpu().tolist()
    )
    shifts: list[int] = []
    if crop_shifts is not None:
        if len(crop_shifts) != batch_size:
            raise ValueError(
                f"crop_shifts length ({len(crop_shifts)}) != batch_size ({batch_size})"
            )
        for b_idx, raw_s in enumerate(crop_shifts):
            max_allow = max(0, int(valid_counts[b_idx]) - min_rem)
            shifts.append(max(0, min(int(raw_s), max_allow)))
    else:
        rand_u = torch.rand((batch_size,), generator=generator).tolist()
        for b_idx, u_val in enumerate(rand_u):
            max_allow = min(max_b, int(valid_counts[b_idx]) - min_rem)
            max_bars = max_allow // align
            if max_bars < 1 or float(u_val) >= prob_f:
                shifts.append(0)
            else:
                k_bar = int(
                    torch.randint(1, max_bars + 1, (), generator=generator).item()
                )
                shifts.append(k_bar * align)

    if not any(s > 0 for s in shifts):
        return (
            inputs,
            slots,
            mask,
            hold_slots,
            teacher_probs,
            teacher_mask,
            subslot_offsets,
            hold_dur_targets,
        )

    new_inputs = dict(inputs)
    for key in ("audio", "transient", "beat_act", "struct_bar", "parent_probs"):
        if key in inputs:
            new_inputs[key] = _left_crop_tensor(inputs[key], shifts, fill_value=0)
    new_slots = _left_crop_tensor(slots, shifts, fill_value=0)
    new_mask = _left_crop_tensor(mask, shifts, fill_value=0)
    for mask_key in ("beat_mask", "mask"):
        if mask_key in inputs:
            new_inputs[mask_key] = _left_crop_tensor(
                inputs[mask_key], shifts, fill_value=0
            )
    if "song_progress" in inputs:
        sp_new = audio_context.masked_song_progress(new_mask > 0.5).to(
            dtype=inputs["song_progress"].dtype
        )
        new_inputs["song_progress"] = sp_new
    if difficulty_is_density and "difficulty" in inputs:
        valid_f = (new_mask > 0.5).float()
        denom = torch.clamp(valid_f.sum(dim=1), min=1.0)
        new_dens = (new_slots.float() * valid_f.unsqueeze(-1)).sum(dim=(1, 2)) / denom
        new_inputs["difficulty"] = new_dens.view_as(inputs["difficulty"]).to(
            dtype=inputs["difficulty"].dtype
        )
    if "parent_probs" in new_inputs and "parent_density" in inputs:
        valid_p = (new_mask > 0.5).float()
        denom_p = torch.clamp(valid_p.sum(dim=1), min=1.0)
        new_p_dens = (new_inputs["parent_probs"].float() * valid_p.unsqueeze(-1)).sum(
            dim=(1, 2)
        ) / denom_p
        new_inputs["parent_density"] = new_p_dens.view_as(inputs["parent_density"]).to(
            dtype=inputs["parent_density"].dtype
        )

    new_hold = (
        _left_crop_tensor(hold_slots, shifts, fill_value=0)
        if hold_slots is not None
        else None
    )
    new_tp = (
        _left_crop_tensor(teacher_probs, shifts, fill_value=0)
        if teacher_probs is not None
        else None
    )
    new_tm = (
        _left_crop_tensor(teacher_mask, shifts, fill_value=0)
        if teacher_mask is not None
        else None
    )
    new_off = (
        _left_crop_tensor(subslot_offsets, shifts, fill_value=0)
        if subslot_offsets is not None
        else None
    )
    new_hdur = (
        _left_crop_tensor(hold_dur_targets, shifts, fill_value=-100)
        if hold_dur_targets is not None
        else None
    )
    return (
        new_inputs,
        new_slots,
        new_mask,
        new_hold,
        new_tp,
        new_tm,
        new_off,
        new_hdur,
    )


def compute_audible_intro_beat_weights(
    inputs: dict[str, torch.Tensor],
    slots: torch.Tensor,
    mask: torch.Tensor,
    *,
    neg_weight: float = 1.0,
    max_beats: int = DEFAULT_AUDIBLE_INTRO_MAX_BEATS,
    rel_db: float = DEFAULT_AUDIBLE_INTRO_REL_DB,
) -> torch.Tensor | None:
    """Downweight negative BCE on audible beats strictly before the first GT note.

    Stops un-charted ITG 4-bar/8-bar arcade countdowns over loud music from
    teaching Stage-1 models to suppress audible intros, while preserving full
    ``1.0`` negative weight on truly silent lead-ins (``rms_log <= threshold``)
    and on every beat from ``first_gt_beat`` onward. Compile- and XLA/TPU-safe.

    Args:
        inputs: Model input dict containing ``"audio"`` and optional ``"transient"``.
        slots: Binary slot targets ``(B, T, 48)``.
        mask: Valid-beat mask ``(B, T)``.
        neg_weight: Beat loss weight in ``[0.0, 1.0]`` for audible un-stepped
            intro beats (``1.0`` disables and returns ``None``).
        max_beats: Maximum leading beat index eligible for intro downweighting.
        rel_db: Audibility threshold in dB relative to song median RMS
            (default ``-18.0`` dB, matching ``spectral48`` ``rms_log`` scale).

    Returns:
        Float32 per-beat loss weights ``(B, T)``, or ``None`` when disabled.

    Raises:
        ValueError: If ``neg_weight``, ``max_beats``, or ``rel_db`` are invalid.
    """
    w = float(neg_weight)
    if not math.isfinite(w) or not (0.0 <= w <= 1.0):
        raise ValueError(
            f"audible_intro_neg_weight must be in [0.0, 1.0], got {neg_weight!r}"
        )
    max_b = int(max_beats)
    if max_b < 0:
        raise ValueError(f"audible_intro_max_beats must be >= 0, got {max_beats!r}")
    db_f = float(rel_db)
    if not math.isfinite(db_f) or db_f > 0.0:
        raise ValueError(
            f"audible_intro_rel_db must be finite and <= 0.0, got {rel_db!r}"
        )
    if w >= 1.0 or max_b == 0:
        return None

    n_beats = int(mask.shape[1])
    valid_b = mask > 0.5
    has_note = (slots > 0.5).any(dim=-1) & valid_b
    seen_note = has_note.to(dtype=torch.int32).cumsum(dim=1) > 0
    beat_idx = torch.arange(n_beats, device=mask.device).unsqueeze(0)
    in_intro = (~seen_note) & valid_b & (beat_idx < max_b)

    transient = inputs.get("transient")
    if (
        transient is not None
        and transient.ndim == 4
        and int(transient.shape[-1]) in (_SPECTRAL48_22K_DIMS | _SPECTRAL48_44K_DIMS)
    ):
        rms_ch = (
            _SPECTRAL48_44K_RMS_CH
            if int(transient.shape[-1]) in _SPECTRAL48_44K_DIMS
            else _SPECTRAL48_RMS_CH
        )
        rms_thresh = math.log1p(10.0 ** (db_f / 20.0))
        beat_rms = transient[:, :n_beats, :, rms_ch].float().amax(dim=-1)
        audible = beat_rms > rms_thresh
    else:
        audio = inputs["audio"]
        audible = common.any_nonzero(audio[:, :n_beats], start_dim=2)

    downweight_mask = in_intro & audible
    ones = torch.ones_like(mask, dtype=torch.float32)
    return torch.where(downweight_mask, ones * w, ones)


def combine_beat_loss_weights(
    primary: torch.Tensor | None,
    secondary: torch.Tensor | None,
) -> torch.Tensor | None:
    """Combine two optional ``(B, T)`` beat loss weight tensors multiplicatively."""
    if primary is None:
        return secondary
    if secondary is None:
        return primary
    return primary.float() * secondary.float()
