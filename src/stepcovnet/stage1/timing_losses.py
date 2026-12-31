"""Timing-tolerant Gaussian-blurred soft-Dice, EMD, and peak-sharpness losses for ITGPT."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as nn_func

from stepcovnet.stage1 import loss_weights


def blur_1d_sigma1(flat: torch.Tensor) -> torch.Tensor:
    """Return 1D Gaussian-blurred ``(B, L)`` tensor using ``(0.2, 0.6, 0.2)``.

    Args:
        flat: Input float32 tensor of shape ``(B, L)``.
    """
    padded = nn_func.pad(flat, (1, 1), mode="constant", value=0.0)
    return 0.2 * padded[:, :-2] + 0.6 * padded[:, 1:-1] + 0.2 * padded[:, 2:]


def blur_1d_sigma2(flat: torch.Tensor) -> torch.Tensor:
    """Return 1D Gaussian-blurred ``(B, L)`` tensor with ``sigma=2`` kernel.

    Args:
        flat: Input float32 tensor of shape ``(B, L)``.
    """
    padded = nn_func.pad(flat, (2, 2), mode="constant", value=0.0)
    return (
        0.06 * padded[:, :-4]
        + 0.24 * padded[:, 1:-3]
        + 0.40 * padded[:, 2:-2]
        + 0.24 * padded[:, 3:-1]
        + 0.06 * padded[:, 4:]
    )


def soft_dice_1d(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return scalar Soft-Dice loss ``1 - (2*inter + eps) / (sum_p + sum_y + eps)``.

    Args:
        pred: Masked blurred prediction tensor ``(B, L)``.
        target: Masked blurred target tensor ``(B, L)``.
        eps: Numerical smoothing constant.
    """
    inter = torch.sum(pred * target)
    denom = torch.sum(pred) + torch.sum(target) + eps
    return 1.0 - (2.0 * inter + eps) / denom


def compute_timing_kernel_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    weights: Sequence[float] = (0.5, 0.5),
) -> torch.Tensor:
    """Compute multi-scale Gaussian-blurred Soft-Dice loss over flattened 48-slot streams.

    Flattens valid beats to ``(B, T * 48)`` zeroed outside ``beat_mask``,
    applies fixed ``sigma=1`` ``(0.2, 0.6, 0.2)`` and ``sigma=2``
    ``(0.06, 0.24, 0.40, 0.24, 0.06)`` kernels via ``pad`` plus shifted
    slicing to both ``sigmoid(logits)`` and ``targets``, and returns the
    weighted sum of Soft-Dice losses. Uses pure static-shape tensor ops (no
    ``.item()`` or FX ``get_attr`` mutations).

    Args:
        logits: Raw slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.
        weights: Two non-negative scale weights ``(w_sigma1, w_sigma2)``.

    Returns:
        Scalar float32 multi-scale kernel Soft-Dice loss tensor.

    Raises:
        ValueError: If ``weights`` does not contain 2 non-negative values.
    """
    if len(weights) != 2:
        raise ValueError(f"weights must have length 2, got {len(weights)}")
    w1, w2 = float(weights[0]), float(weights[1])
    if w1 < 0.0 or w2 < 0.0:
        raise ValueError(f"weights must be non-negative, got {weights}")

    logits_fp32 = loss_weights.as_fp32(logits)
    targets_fp32 = loss_weights.as_fp32(targets)
    mask_3d = loss_weights.as_fp32(beat_mask).unsqueeze(-1)
    batch_size = int(logits_fp32.shape[0])
    flat_mask = mask_3d.expand_as(logits_fp32).reshape(batch_size, -1)
    probs = torch.sigmoid(logits_fp32).reshape(batch_size, -1) * flat_mask
    y = targets_fp32.reshape(batch_size, -1) * flat_mask

    dice_s1 = soft_dice_1d(
        blur_1d_sigma1(probs) * flat_mask, blur_1d_sigma1(y) * flat_mask
    )
    dice_s2 = soft_dice_1d(
        blur_1d_sigma2(probs) * flat_mask, blur_1d_sigma2(y) * flat_mask
    )
    return w1 * dice_s1 + w2 * dice_s2


def compute_timing_emd_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked quarter-beat 12-slot 1D Earth Mover's Distance (W1) loss.

    Reshapes ``(B, T, 48)`` into 4 quarter-beat 12-slot windows
    ``(B, T, 4, 12)``, normalizes ``sigmoid(logits)`` and ``targets`` within
    each window via ``x / (x.sum(-1, keepdim=True) + 1e-4)``, computes
    cumulative distributions along slots, and averages ``|cdf_p - cdf_y|``
    over valid windows where ``(targets_12.sum(-1) > 0) & beat_mask.unsqueeze(-1)``.

    Args:
        logits: Raw slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.

    Returns:
        Scalar float32 quarter-beat timing EMD loss tensor.

    Raises:
        ValueError: If the slot axis is not divisible by ``4``.
    """
    logits_fp32 = loss_weights.as_fp32(logits)
    targets_fp32 = loss_weights.as_fp32(targets)
    mask_fp32 = loss_weights.as_fp32(beat_mask)
    batch_size, n_beats, n_slots = logits_fp32.shape
    if n_slots % 4 != 0:
        raise ValueError(f"n_slots must be divisible by 4, got {n_slots}")
    win_size = n_slots // 4
    probs_12 = torch.sigmoid(logits_fp32).reshape(batch_size, n_beats, 4, win_size)
    targets_12 = targets_fp32.reshape(batch_size, n_beats, 4, win_size)
    p_norm = probs_12 / (probs_12.sum(dim=-1, keepdim=True) + 1e-4)
    y_norm = targets_12 / (targets_12.sum(dim=-1, keepdim=True) + 1e-4)
    cdf_p = torch.cumsum(p_norm, dim=-1)
    cdf_y = torch.cumsum(y_norm, dim=-1)
    win_mask = ((targets_12.sum(dim=-1) > 0.0) & (mask_fp32.unsqueeze(-1) > 0.5)).to(
        dtype=torch.float32
    )
    per_win = torch.abs(cdf_p - cdf_y).mean(dim=-1)
    denom = torch.clamp(win_mask.sum(), min=1.0)
    return (per_win * win_mask).sum() / denom


def compute_timing_peak_sharpness_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    margin: float = 0.05,
) -> torch.Tensor:
    """Compute local peak-sharpness margin loss on strictly isolated positive slots.

    Flattens predictions and targets to ``(B, T * 48)`` zeroed outside
    ``beat_mask`` and penalizes ``relu(max(p_l, p_r) - p_c + margin)`` on
    strictly isolated positives where ``y_c >= 0.5 & y_l < 0.5 & y_r < 0.5``
    and ``beat_mask`` is valid, averaged with a ``1.0``-clamped safe divisor.

    Args:
        logits: Raw slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.
        margin: Minimum probability lead ``p_c - max(p_l, p_r)`` before zero
            hinge loss (default ``0.05``).

    Returns:
        Scalar float32 peak-sharpness loss tensor.

    Raises:
        ValueError: If ``margin`` is negative.
    """
    margin_f = float(margin)
    if margin_f < 0.0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    logits_fp32 = loss_weights.as_fp32(logits)
    targets_fp32 = loss_weights.as_fp32(targets)
    mask_3d = loss_weights.as_fp32(beat_mask).unsqueeze(-1)
    batch_size = int(logits_fp32.shape[0])
    flat_mask = mask_3d.expand_as(logits_fp32).reshape(batch_size, -1)
    p_flat = torch.sigmoid(logits_fp32).reshape(batch_size, -1) * flat_mask
    y_flat = targets_fp32.reshape(batch_size, -1) * flat_mask
    p_pad = nn_func.pad(p_flat, (1, 1), mode="constant", value=0.0)
    y_pad = nn_func.pad(y_flat, (1, 1), mode="constant", value=0.0)
    p_l, p_c, p_r = p_pad[:, :-2], p_pad[:, 1:-1], p_pad[:, 2:]
    y_l, y_c, y_r = y_pad[:, :-2], y_pad[:, 1:-1], y_pad[:, 2:]
    iso_mask = ((y_c >= 0.5) & (y_l < 0.5) & (y_r < 0.5) & (flat_mask > 0.5)).to(
        dtype=torch.float32
    )
    penalty = nn_func.relu(torch.maximum(p_l, p_r) - p_c + margin_f)
    denom = torch.clamp(iso_mask.sum(), min=1.0)
    return (penalty * iso_mask).sum() / denom


def compute_timing_local_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute local ``±4``-slot 9-way contrastive CE loss on isolated positives.

    Flattens logits, targets, and ``beat_mask`` to ``(B, T * 48)``, pads by
    ``(4, 4)``, and stacks 9 shifted slices covering ``[-4, +4]`` slots
    (``±1/12`` beat) without ``unfold`` or dynamic shapes. Masks strictly to
    isolated positives where ``sum(y_win) == 1`` and ``y_c > 0.5`` and
    ``beat_mask > 0.5``, masks out-of-bounds/padded window slots to ``-1e9``,
    and computes 9-way ``log_softmax`` cross-entropy targeting center index
    ``4``. Returns ``0.0`` safely when no isolated positives exist.

    Args:
        logits: Raw slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.

    Returns:
        Scalar float32 local timing contrastive CE loss tensor.
    """
    logits_fp32 = loss_weights.as_fp32(logits)
    targets_fp32 = loss_weights.as_fp32(targets)
    mask_3d = loss_weights.as_fp32(beat_mask).unsqueeze(-1)
    batch_size = int(logits_fp32.shape[0])
    flat_mask = (mask_3d.expand_as(logits_fp32).reshape(batch_size, -1) > 0.5).to(
        dtype=torch.float32
    )
    z_flat = logits_fp32.reshape(batch_size, -1)
    y_flat = ((targets_fp32.reshape(batch_size, -1) > 0.5) & (flat_mask > 0.5)).to(
        dtype=torch.float32
    )

    z_pad = nn_func.pad(z_flat, (4, 4), mode="constant", value=0.0)
    y_pad = nn_func.pad(y_flat, (4, 4), mode="constant", value=0.0)
    m_pad = nn_func.pad(flat_mask, (4, 4), mode="constant", value=0.0)

    z_slices: list[torch.Tensor] = []
    y_slices: list[torch.Tensor] = []
    m_slices: list[torch.Tensor] = []
    for k in range(9):
        end = -(8 - k) if k < 8 else None
        z_slices.append(z_pad[:, k:end])
        y_slices.append(y_pad[:, k:end])
        m_slices.append(m_pad[:, k:end])

    z_win = torch.stack(z_slices, dim=-1)
    y_win = torch.stack(y_slices, dim=-1)
    m_win = torch.stack(m_slices, dim=-1) > 0.5

    z_masked = torch.where(m_win, z_win, -1e9)
    log_probs = nn_func.log_softmax(z_masked, dim=-1)
    center_ce = -log_probs[..., 4]

    iso_mask = ((y_win.sum(dim=-1) < 1.5) & (y_flat > 0.5) & (flat_mask > 0.5)).to(
        dtype=torch.float32
    )
    denom = torch.clamp(iso_mask.sum(), min=1.0)
    return (center_ce * iso_mask).sum() / denom


def compute_samebeat_subdiv_kl_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked intra-beat 48-slot subdivision KL divergence on active beats.

    For each valid beat containing at least one ground-truth note, forms the
    normalized intra-beat target distribution ``q = y / clamp(sum(y), min=1)``
    over the 48 sub-beat slots and evaluates ``KL(q || softmax(logits))``.
    Directly penalizes probability mass placed on wrong ``sameBeat``
    subdivisions (e.g. ``16th_off`` vs ``24th`` vs ``swung16``) without
    cross-beat leakage. Uses pure static-shape tensor ops (no ``.item()``,
    zero graph breaks under ``torch.compile(fullgraph=True)`` and XLA/TPU).

    Args:
        logits: Raw slot logits ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with ``1`` on valid beats.

    Returns:
        Scalar float32 intra-beat subdivision KL loss (``0.0`` when no active
        beats exist).
    """
    logits_fp32 = loss_weights.as_fp32(logits)
    y_bin = (loss_weights.as_fp32(targets) > 0.5).to(dtype=torch.float32)
    mask_fp32 = loss_weights.as_fp32(beat_mask)
    y_sum = y_bin.sum(dim=-1, keepdim=True)
    active_beat = ((y_sum.squeeze(-1) > 0.5) & (mask_fp32 > 0.5)).to(
        dtype=torch.float32
    )
    q = y_bin / torch.clamp(y_sum, min=1.0)
    log_q = torch.where(
        y_bin > 0.5,
        torch.log(torch.clamp(q, min=1e-7)),
        torch.zeros_like(q),
    )
    log_p = nn_func.log_softmax(logits_fp32, dim=-1)
    kl_per_beat = torch.sum(q * (log_q - log_p), dim=-1)
    denom = torch.clamp(active_beat.sum(), min=1.0)
    return (kl_per_beat * active_beat).sum() / denom


__all__ = [
    "blur_1d_sigma1",
    "blur_1d_sigma2",
    "compute_samebeat_subdiv_kl_loss",
    "compute_timing_emd_loss",
    "compute_timing_kernel_dice_loss",
    "compute_timing_local_ce_loss",
    "compute_timing_peak_sharpness_loss",
    "soft_dice_1d",
]
