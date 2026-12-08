"""Shared float32 precision, subdivision weighting, and calibration/auxiliary losses for ITGPT."""

from __future__ import annotations

import torch
from torch.nn import functional as nn_func

from stepcovnet.itgpt import constants


def as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` unchanged when already float32, else cast to float32."""
    return tensor if tensor.dtype == torch.float32 else tensor.float()


def match_fp32_device(tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` as float32 on ``ref.device`` without redundant copies."""
    if tensor.device == ref.device and tensor.dtype == torch.float32:
        return tensor
    return tensor.to(device=ref.device, dtype=torch.float32)


def as_3d_slot_weights(weights: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Return slot weights broadcast-shaped ``(1, 1, n_slots)`` on ``ref.device``."""
    w = match_fp32_device(weights, ref)
    return w.view(1, 1, -1) if w.ndim == 1 else w


def bce_with_logits_elem(
    logits_fp32: torch.Tensor,
    targets_fp32: torch.Tensor,
    *,
    pos_weight: torch.Tensor | float | None = None,
    neg_weight: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Compute elementwise BCE-with-logits using elementary ``logsigmoid`` ops.

    Equivalent to ``nn_func.binary_cross_entropy_with_logits(..., reduction="none")``
    for ``targets_fp32 in [0, 1]`` without 1D ``pos_weight`` constant-sinking issues
    under ``torch.compile`` / ``torch_tpu``.
    """
    pos_term = targets_fp32 * nn_func.logsigmoid(logits_fp32)
    if pos_weight is not None:
        pos_term = pos_term * pos_weight
    neg_term = (1.0 - targets_fp32) * nn_func.logsigmoid(-logits_fp32)
    if neg_weight is not None:
        neg_term = neg_term * neg_weight
    return -(pos_term + neg_term)


def grid_importance_weights(
    n_slots: int = constants.N_SLOTS,
    *,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return the ITGPT 48-slot BCE weights.

    Args:
        n_slots: Slot count (paper: 48).
        device: Optional tensor device.

    Returns:
        Float32 tensor of shape ``(n_slots,)``.
    """
    weights = [constants.GRID_WEIGHT_MICRO] * n_slots
    for index in constants.INDICES_16TH:
        weights[index] = constants.GRID_WEIGHT_16TH
    for index in constants.INDICES_24TH:
        weights[index] = constants.GRID_WEIGHT_24TH
    for index in constants.INDICES_32ND:
        weights[index] = 1.0
    return torch.tensor(weights, dtype=torch.float32, device=device)


def subdivision_pos_weights(
    bce_pos_weight: float = 1.0,
    *,
    quarter_pos_weight: float = 1.0,
    off16_pos_weight: float = 1.0,
    triplet24_pos_weight: float = 1.0,
    subdiv_32nd_pos_weight: float = 1.0,
    n_slots: int = constants.N_SLOTS,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Build per-slot BCE ``pos_weight`` vector with subdivision multipliers.

    Args:
        bce_pos_weight: Base positive class weight applied to all slots.
        quarter_pos_weight: Multiplicative override for quarter slots ``[0]``.
        off16_pos_weight: Multiplicative override for 16th off-beat slots
            ``[12, 36]``.
        triplet24_pos_weight: Multiplicative override for 24th triplet slots
            ``[8, 16, 32, 40]``.
        subdiv_32nd_pos_weight: Multiplicative override for 32nd-note slots
            ``[6, 18, 30, 42]``.
        n_slots: Slot count (default 48).
        device: Optional target device.

    Returns:
        Float32 tensor of shape ``(n_slots,)``.
    """
    weights = torch.full(
        (n_slots,), float(bce_pos_weight), dtype=torch.float32, device=device
    )
    if n_slots > 0 and float(quarter_pos_weight) != 1.0:
        weights[0] = weights[0] * float(quarter_pos_weight)
    if float(off16_pos_weight) != 1.0:
        for idx in (12, 36):
            if idx < n_slots:
                weights[idx] = weights[idx] * float(off16_pos_weight)
    if float(triplet24_pos_weight) != 1.0:
        for idx in constants.INDICES_24TH:
            if idx < n_slots:
                weights[idx] = weights[idx] * float(triplet24_pos_weight)
    if float(subdiv_32nd_pos_weight) != 1.0:
        for idx in constants.INDICES_32ND:
            if idx < n_slots:
                weights[idx] = weights[idx] * float(subdiv_32nd_pos_weight)
    return weights


def smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    *,
    beta: float = 1.0,
) -> torch.Tensor:
    """Compute element-wise SmoothL1 using elementary ops (TPU/XLA-safe)."""
    beta_f = float(beta)
    if beta_f <= 0.0:
        raise ValueError(f"beta must be > 0, got {beta}")
    abs_diff = (pred - target).abs()
    return torch.where(
        abs_diff < beta_f,
        0.5 * abs_diff.square() / beta_f,
        abs_diff - 0.5 * beta_f,
    )


def compute_chart_density_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    beta: float = 0.05,
) -> torch.Tensor:
    """Compute masked chart-level expected density ``SmoothL1`` loss.

    Compares ``sum(p * mask) / T_valid`` vs ``sum(y * mask) / T_valid`` per
    chart to calibrate coarse chart-level step density.

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        beta: SmoothL1 transition threshold (default ``0.05``).

    Returns:
        Scalar float32 calibration loss.
    """
    mask_fp32 = as_fp32(beat_mask)
    m3 = mask_fp32.unsqueeze(-1)
    valid_beats = torch.clamp(mask_fp32.sum(dim=1), min=1.0)
    pred_density = (as_fp32(probs) * m3).sum(dim=(1, 2)) / valid_beats
    true_density = (as_fp32(targets) * m3).sum(dim=(1, 2)) / valid_beats
    return smooth_l1(pred_density, true_density, beta=float(beta)).mean()


def compute_beat_count_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    beta: float = 0.25,
) -> torch.Tensor:
    """Compute masked per-beat expected step count ``SmoothL1`` loss.

    Compares ``sum_slots(p)`` vs ``sum_slots(y)`` on each valid beat.

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        beta: SmoothL1 transition threshold (default ``0.25``).

    Returns:
        Scalar float32 per-beat calibration loss averaged over valid beats.
    """
    mask_fp32 = as_fp32(beat_mask)
    pred_count = as_fp32(probs).sum(dim=-1)
    true_count = as_fp32(targets).sum(dim=-1)
    per_beat = smooth_l1(pred_count, true_count, beta=float(beta)) * mask_fp32
    return per_beat.sum() / torch.clamp(mask_fp32.sum(), min=1.0)


def compute_soft_ece_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    bin_centers: torch.Tensor | None = None,
    sigma: float = 0.08,
    active_prob_threshold: float = 0.05,
    min_prob: float = 0.0,
    max_prob: float = 1.0,
) -> torch.Tensor:
    """Compute differentiable Gaussian-kernel Soft-ECE over active slots.

    Evaluates soft bin calibration over slots where ``(p >= 0.05) | (y >= 0.5)``
    within valid beats (optionally restricted to ``[min_prob, max_prob]``) using
    static tensor shapes (TPU/XLA safe) and detached bin-mass denominators so
    gradients only pull predicted probabilities toward empirical accuracy.

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        bin_centers: Optional 1D bin center tensor (defaults to 8 centers in
            ``[0.15, 0.85]``, or ``[min_prob, max_prob]`` when restricted).
        sigma: Gaussian kernel bandwidth (default ``0.08``).
        active_prob_threshold: Minimum predicted probability for inclusion when
            target is 0 (default ``0.05``).
        min_prob: Inclusive lower probability bound for Soft-ECE bins/samples
            (default ``0.0``).
        max_prob: Inclusive upper probability bound for Soft-ECE bins/samples
            (default ``1.0``).

    Returns:
        Scalar float32 Soft-ECE calibration loss.

    Raises:
        ValueError: If ``min_prob`` / ``max_prob`` are outside ``[0.0, 1.0]`` or
            ``min_prob >= max_prob``.
    """
    min_p = float(min_prob)
    max_p = float(max_prob)
    if not (0.0 <= min_p <= 1.0 and 0.0 <= max_p <= 1.0) or min_p >= max_p:
        raise ValueError(
            "min_prob and max_prob must satisfy 0 <= min_prob < max_prob <= 1, "
            f"got [{min_prob}, {max_prob}]"
        )
    p_fp32 = as_fp32(probs)
    y_fp32 = as_fp32(targets)
    m3 = as_fp32(beat_mask).unsqueeze(-1)
    p_det = p_fp32.detach()
    is_restricted = min_p > 0.0 or max_p < 1.0
    active_cond = (p_det >= float(active_prob_threshold)) | (y_fp32 >= 0.5)
    if is_restricted:
        active_cond = active_cond & (p_det >= min_p) & (p_det <= max_p)
    act_mask = (active_cond & (m3 > 0.5)).float()

    if bin_centers is None:
        c_low, c_high = (min_p, max_p) if is_restricted else (0.15, 0.85)
        centers = torch.linspace(
            c_low, c_high, 8, dtype=torch.float32, device=p_fp32.device
        ).view(1, -1)
    else:
        centers = match_fp32_device(bin_centers, p_fp32)
        if centers.ndim == 1:
            centers = centers.view(1, -1)

    p_flat = p_fp32.reshape(-1, 1)
    y_flat = y_fp32.reshape(-1, 1)
    m_flat = act_mask.reshape(-1, 1)
    inv_two_var = 1.0 / (2.0 * float(sigma) * float(sigma))
    logits_w = -((p_flat - centers) ** 2) * inv_two_var
    if is_restricted and bin_centers is not None:
        in_bin = (centers >= min_p - 1e-6) & (centers <= max_p + 1e-6)
        w = (
            torch.softmax(torch.where(in_bin, logits_w, -1e9), dim=-1)
            * in_bin.float()
            * m_flat
        )
    else:
        w = torch.softmax(logits_w, dim=-1) * m_flat
    w_sum = w.sum(dim=0)
    w_sum_det = torch.clamp(w_sum.detach(), min=1e-4)
    bin_weights = w_sum.detach() / torch.clamp(w_sum.detach().sum(), min=1.0)
    bin_prob = (w * p_flat).sum(dim=0) / w_sum_det
    bin_acc = (w * y_flat).sum(dim=0) / w_sum_det
    return torch.sum(bin_weights * torch.abs(bin_prob - bin_acc))


def compute_kd_bernoulli_loss(
    logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    temperature: float = 1.5,
    grid_weights: torch.Tensor | None = None,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked temperature-scaled Bernoulli KD KL divergence.

    Computes ``T^2 * KL_bernoulli(logits / T, teacher_probs_temp)`` where
    ``teacher_probs_temp = sigmoid(logit(clamp(p_t, 1e-5, 1-1e-5)) / T)``.

    Args:
        logits: Student raw slot logits ``(B, T, 48)``.
        teacher_probs: Cached teacher slot probabilities ``(B, T, 48)``.
        beat_mask: Valid-beat mask ``(B, T)`` with 1 on beats carrying teacher
            targets.
        temperature: Distillation temperature ``T > 0`` (default ``1.5``).
        grid_weights: Optional per-slot importance weights ``(48,)``.
        normalize_by_valid_beats: Average over ``beat_mask.sum()`` when True,
            else over all padded beats.

    Returns:
        Scalar float32 KD KL loss tensor.

    Raises:
        ValueError: If ``temperature`` is not positive.
    """
    tau = float(temperature)
    if tau <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    z_s = as_fp32(logits) / tau
    p_t = torch.clamp(as_fp32(teacher_probs), 1e-5, 1.0 - 1e-5)
    q = torch.sigmoid(torch.logit(p_t) / tau)
    log_q = torch.log(torch.clamp(q, 1e-7, 1.0))
    log_1mq = torch.log(torch.clamp(1.0 - q, 1e-7, 1.0))
    kl = q * (log_q - nn_func.logsigmoid(z_s)) + (1.0 - q) * (
        log_1mq - nn_func.logsigmoid(-z_s)
    )
    if grid_weights is not None:
        per_beat = torch.mean(kl * as_3d_slot_weights(grid_weights, z_s), dim=-1)
    else:
        per_beat = torch.mean(kl, dim=-1)
    mask_fp32 = as_fp32(beat_mask)
    masked = per_beat * mask_fp32 * (tau * tau)
    if normalize_by_valid_beats:
        denom = torch.clamp(mask_fp32.sum(), min=1.0)
        return masked.sum() / denom
    return masked.mean()


def compute_beat_aux_loss(
    beat_active_logit: torch.Tensor,
    beat_count_pred: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute masked auxiliary beat-activity BCE + log-count SmoothL1 loss.

    Args:
        beat_active_logit: Per-beat activity logits ``(B, T)``.
        beat_count_pred: Per-beat ``log1p(step_count)`` predictions ``(B, T)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.

    Returns:
        Scalar float32 auxiliary loss averaged over valid beats.
    """
    targets_fp32 = as_fp32(targets)
    mask_fp32 = as_fp32(beat_mask)
    denom = torch.clamp(mask_fp32.sum(), min=1.0)
    active_target = (targets_fp32.amax(dim=-1) >= 0.5).float()
    active_bce = bce_with_logits_elem(as_fp32(beat_active_logit), active_target)
    count_target = torch.log1p(targets_fp32.sum(dim=-1))
    count_l1 = smooth_l1(as_fp32(beat_count_pred), count_target)
    per_beat = 0.5 * (active_bce + count_l1)
    return (per_beat * mask_fp32).sum() / denom


def compute_subslot_offset_loss(
    pred_offset: torch.Tensor,
    target_offset: torch.Tensor,
    raw_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    beta: float = 0.1,
) -> torch.Tensor:
    """Compute XLA-static masked FP32 Smooth-L1 loss for sub-slot micro-offsets.

    Args:
        pred_offset: Predicted offsets ``(B, T, 48)`` in ``[-0.5, +0.5]`` slots.
        target_offset: Target slot residuals ``(B, T, 48)`` in ``[-0.5, +0.5]``.
        raw_targets: Binary slot occupancy targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        beta: Smooth-L1 transition threshold (default ``0.1``).

    Returns:
        Scalar float32 masked Smooth-L1 loss averaged over positive active slots.
    """
    delta_fp32 = as_fp32(pred_offset)
    tgt_fp32 = as_fp32(target_offset)
    raw_fp32 = as_fp32(raw_targets)
    mask_3d = as_fp32(beat_mask).unsqueeze(-1)
    pos_mask = (raw_fp32 > 0.5).to(dtype=torch.float32) * mask_3d
    per_slot = smooth_l1(delta_fp32, tgt_fp32, beta=float(beta))
    return (per_slot * pos_mask).sum() / torch.clamp(pos_mask.sum(), min=1.0)


__all__ = [
    "as_3d_slot_weights",
    "as_fp32",
    "bce_with_logits_elem",
    "compute_beat_aux_loss",
    "compute_beat_count_loss",
    "compute_chart_density_loss",
    "compute_kd_bernoulli_loss",
    "compute_soft_ece_loss",
    "compute_subslot_offset_loss",
    "grid_importance_weights",
    "match_fp32_device",
    "smooth_l1",
    "subdivision_pos_weights",
]
