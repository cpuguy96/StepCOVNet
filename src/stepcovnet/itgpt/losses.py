"""Masked grid-weighted placement, auxiliary beat, and R-Drop losses for ITGPT."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.itgpt import constants


def _as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` unchanged when already float32, else cast to float32."""
    return tensor if tensor.dtype == torch.float32 else tensor.float()


def _match_fp32_device(tensor: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` as float32 on ``ref.device`` without redundant copies."""
    if tensor.device == ref.device and tensor.dtype == torch.float32:
        return tensor
    return tensor.to(device=ref.device, dtype=torch.float32)


def _as_3d_slot_weights(weights: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    """Return slot weights broadcast-shaped ``(1, 1, n_slots)`` on ``ref.device``."""
    w = _match_fp32_device(weights, ref)
    return w.view(1, 1, -1) if w.ndim == 1 else w


def _bce_with_logits_elem(
    logits_fp32: torch.Tensor,
    targets_fp32: torch.Tensor,
    *,
    pos_weight: torch.Tensor | float | None = None,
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
    return weights


def _smooth_l1(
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
    mask_fp32 = _as_fp32(beat_mask)
    m3 = mask_fp32.unsqueeze(-1)
    valid_beats = torch.clamp(mask_fp32.sum(dim=1), min=1.0)
    pred_density = (_as_fp32(probs) * m3).sum(dim=(1, 2)) / valid_beats
    true_density = (_as_fp32(targets) * m3).sum(dim=(1, 2)) / valid_beats
    return _smooth_l1(pred_density, true_density, beta=float(beta)).mean()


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
    mask_fp32 = _as_fp32(beat_mask)
    pred_count = _as_fp32(probs).sum(dim=-1)
    true_count = _as_fp32(targets).sum(dim=-1)
    per_beat = _smooth_l1(pred_count, true_count, beta=float(beta)) * mask_fp32
    return per_beat.sum() / torch.clamp(mask_fp32.sum(), min=1.0)


def compute_soft_ece_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    bin_centers: torch.Tensor | None = None,
    sigma: float = 0.08,
    active_prob_threshold: float = 0.05,
) -> torch.Tensor:
    """Compute differentiable Gaussian-kernel Soft-ECE over active slots.

    Evaluates soft bin calibration over slots where ``(p >= 0.05) | (y >= 0.5)``
    within valid beats using static tensor shapes (TPU/XLA safe) and detached
    bin-mass denominators so gradients only pull predicted probabilities toward
    empirical accuracy.

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        bin_centers: Optional 1D bin center tensor (defaults to 8 centers in
            ``[0.15, 0.85]``).
        sigma: Gaussian kernel bandwidth (default ``0.08``).
        active_prob_threshold: Minimum predicted probability for inclusion when
            target is 0 (default ``0.05``).

    Returns:
        Scalar float32 Soft-ECE calibration loss.
    """
    p_fp32 = _as_fp32(probs)
    y_fp32 = _as_fp32(targets)
    m3 = _as_fp32(beat_mask).unsqueeze(-1)
    act_mask = (
        ((p_fp32.detach() >= float(active_prob_threshold)) | (y_fp32 >= 0.5))
        & (m3 > 0.5)
    ).float()
    if bin_centers is None:
        centers = torch.linspace(
            0.15, 0.85, 8, dtype=torch.float32, device=p_fp32.device
        ).view(1, -1)
    else:
        centers = _match_fp32_device(bin_centers, p_fp32)
        if centers.ndim == 1:
            centers = centers.view(1, -1)
    p_flat = p_fp32.reshape(-1, 1)
    y_flat = y_fp32.reshape(-1, 1)
    m_flat = act_mask.reshape(-1, 1)
    inv_two_var = 1.0 / (2.0 * float(sigma) * float(sigma))
    w = torch.softmax(-((p_flat - centers) ** 2) * inv_two_var, dim=-1) * m_flat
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
    z_s = _as_fp32(logits) / tau
    p_t = torch.clamp(_as_fp32(teacher_probs), 1e-5, 1.0 - 1e-5)
    q = torch.sigmoid(torch.logit(p_t) / tau)
    log_q = torch.log(torch.clamp(q, 1e-7, 1.0))
    log_1mq = torch.log(torch.clamp(1.0 - q, 1e-7, 1.0))
    kl = q * (log_q - nn_func.logsigmoid(z_s)) + (1.0 - q) * (
        log_1mq - nn_func.logsigmoid(-z_s)
    )
    if grid_weights is not None:
        per_beat = torch.mean(kl * _as_3d_slot_weights(grid_weights, z_s), dim=-1)
    else:
        per_beat = torch.mean(kl, dim=-1)
    mask_fp32 = _as_fp32(beat_mask)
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
    targets_fp32 = _as_fp32(targets)
    mask_fp32 = _as_fp32(beat_mask)
    denom = torch.clamp(mask_fp32.sum(), min=1.0)
    active_target = (targets_fp32.amax(dim=-1) >= 0.5).float()
    active_bce = _bce_with_logits_elem(_as_fp32(beat_active_logit), active_target)
    count_target = torch.log1p(targets_fp32.sum(dim=-1))
    count_l1 = _smooth_l1(_as_fp32(beat_count_pred), count_target)
    per_beat = 0.5 * (active_bce + count_l1)
    return (per_beat * mask_fp32).sum() / denom


class ItgptPlacementLoss(nn.Module):
    """Masked grid-weighted slot BCE-with-logits with smoothing, Dice, and calibration.

    Takes raw float32 logits for numerical stability under mixed precision.

    Args:
        label_smoothing: Binary label smoothing factor in ``[0, 1)`` mapping
            targets ``y -> y * (1 - eps) + 0.5 * eps`` (or ``y * (1 - eps)``
            when ``positive_only_smoothing=True``; default ``0.0``).
        dice_loss_weight: Non-negative weight for an additive masked soft-Dice
            term computed on ``sigmoid(logits)`` and raw binary targets over
            real beats (``0.0`` disables).
        bce_pos_weight: Positive class weight passed to
            ``binary_cross_entropy_with_logits`` (``1.0`` disables).
        dice_slot_scope: Slot subset over which soft-Dice is computed
            (``"all"`` uses all 48 slots; ``"fine_subdiv"`` restricts Dice to
            16th off-beats and 24th triplets with Laplace smoothing and
            zero-target gating so sparse charts without fine subdivisions
            receive zero Dice gradient).
        normalize_by_valid_beats: If True, divide masked beat losses by the
            number of real beats (``mask.sum()``). If False, divide by the
            total padded beat count (mean over batch and beat axes).
        positive_only_smoothing: When True and ``label_smoothing > 0``, smooth
            only positive targets (``1 -> 1 - eps``) while keeping ``0 -> 0.0``.
        chart_density_loss_weight: Weight on masked chart expected-density
            ``SmoothL1(beta=0.05)`` loss (``0.0`` disables).
        beat_count_loss_weight: Weight on masked per-beat expected step count
            ``SmoothL1(beta=0.25)`` loss (``0.0`` disables).
        soft_ece_loss_weight: Weight on differentiable Gaussian-kernel Soft-ECE
            calibration loss (``0.0`` disables).
        subdiv_quarter_pos_weight: Multiplicative ``pos_weight`` override for
            quarter slots ``[0]`` (``1.0`` disables).
        subdiv_16th_off_pos_weight: Multiplicative ``pos_weight`` override for
            16th off-beat slots ``[12, 36]`` (``1.0`` disables).
        subdiv_24th_pos_weight: Multiplicative ``pos_weight`` override for
            24th triplet slots ``[8, 16, 32, 40]`` (``1.0`` disables).

    Raises:
        ValueError: If ``label_smoothing`` is outside ``[0, 1)``, weights are
            negative, ``pos_weight`` overrides are not positive, or
            ``dice_slot_scope`` is invalid.
    """

    def __init__(
        self,
        label_smoothing: float = 0.0,
        dice_loss_weight: float = 0.0,
        bce_pos_weight: float = 1.0,
        *,
        dice_slot_scope: str = constants.DICE_SLOT_SCOPE_ALL,
        normalize_by_valid_beats: bool = False,
        positive_only_smoothing: bool = False,
        chart_density_loss_weight: float = 0.0,
        beat_count_loss_weight: float = 0.0,
        soft_ece_loss_weight: float = 0.0,
        subdiv_quarter_pos_weight: float = 1.0,
        subdiv_16th_off_pos_weight: float = 1.0,
        subdiv_24th_pos_weight: float = 1.0,
    ) -> None:
        super().__init__()
        if not 0.0 <= float(label_smoothing) < 1.0:
            raise ValueError(
                f"label_smoothing must be in [0, 1), got {label_smoothing}"
            )
        if float(dice_loss_weight) < 0.0:
            raise ValueError(f"dice_loss_weight must be >= 0, got {dice_loss_weight}")
        if float(bce_pos_weight) <= 0.0:
            raise ValueError(f"bce_pos_weight must be positive, got {bce_pos_weight}")
        if dice_slot_scope not in constants.DICE_SLOT_SCOPES:
            raise ValueError(
                f"dice_slot_scope must be one of {constants.DICE_SLOT_SCOPES}, "
                f"got {dice_slot_scope!r}"
            )
        for name, val in (
            ("chart_density_loss_weight", chart_density_loss_weight),
            ("beat_count_loss_weight", beat_count_loss_weight),
            ("soft_ece_loss_weight", soft_ece_loss_weight),
        ):
            if float(val) < 0.0:
                raise ValueError(f"{name} must be >= 0, got {val}")
        for name, val in (
            ("subdiv_quarter_pos_weight", subdiv_quarter_pos_weight),
            ("subdiv_16th_off_pos_weight", subdiv_16th_off_pos_weight),
            ("subdiv_24th_pos_weight", subdiv_24th_pos_weight),
        ):
            if float(val) <= 0.0:
                raise ValueError(f"{name} must be positive, got {val}")

        self.label_smoothing = float(label_smoothing)
        self.dice_loss_weight = float(dice_loss_weight)
        self.bce_pos_weight = float(bce_pos_weight)
        self.dice_slot_scope = str(dice_slot_scope)
        self.normalize_by_valid_beats = bool(normalize_by_valid_beats)
        self.positive_only_smoothing = bool(positive_only_smoothing)
        self.chart_density_loss_weight = float(chart_density_loss_weight)
        self.beat_count_loss_weight = float(beat_count_loss_weight)
        self.soft_ece_loss_weight = float(soft_ece_loss_weight)
        self.subdiv_quarter_pos_weight = float(subdiv_quarter_pos_weight)
        self.subdiv_16th_off_pos_weight = float(subdiv_16th_off_pos_weight)
        self.subdiv_24th_pos_weight = float(subdiv_24th_pos_weight)
        self._use_pos_weight = (
            self.bce_pos_weight != 1.0
            or self.subdiv_quarter_pos_weight != 1.0
            or self.subdiv_16th_off_pos_weight != 1.0
            or self.subdiv_24th_pos_weight != 1.0
        )

        grid_w = grid_importance_weights()
        slot_pos_w = subdivision_pos_weights(
            self.bce_pos_weight,
            quarter_pos_weight=self.subdiv_quarter_pos_weight,
            off16_pos_weight=self.subdiv_16th_off_pos_weight,
            triplet24_pos_weight=self.subdiv_24th_pos_weight,
        )
        ece_centers = torch.linspace(0.15, 0.85, 8, dtype=torch.float32)
        if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
            dice_mask = torch.zeros(constants.N_SLOTS, dtype=torch.float32)
            for slot_idx in constants.INDICES_FINE_SUBDIV:
                dice_mask[slot_idx] = 1.0
        else:
            dice_mask = torch.ones(constants.N_SLOTS, dtype=torch.float32)

        self.register_buffer("grid_weights", grid_w, persistent=False)
        self.register_buffer("slot_pos_weights", slot_pos_w, persistent=False)
        self.register_buffer("soft_ece_centers", ece_centers, persistent=False)
        self.register_buffer("dice_slot_mask", dice_mask, persistent=False)
        # Pre-shaped broadcast buffers avoid 1D get_attr constant-sinking crashes
        # in torch_tpu / XLA compiled graphs.
        self.register_buffer(
            "_grid_weights_3d", grid_w.view(1, 1, -1).clone(), persistent=False
        )
        self.register_buffer(
            "_slot_pos_weights_3d",
            slot_pos_w.view(1, 1, -1).clone(),
            persistent=False,
        )
        self.register_buffer(
            "_soft_ece_centers_2d",
            ece_centers.view(1, -1).clone(),
            persistent=False,
        )
        self.register_buffer(
            "_dice_slot_mask_3d",
            dice_mask.view(1, 1, -1).clone(),
            persistent=False,
        )

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        beat_mask: torch.Tensor,
        *,
        beat_loss_weights: torch.Tensor | None = None,
        grid_weights_3d: torch.Tensor | None = None,
        slot_pos_weights_3d: torch.Tensor | None = None,
        dice_slot_mask_3d: torch.Tensor | None = None,
        soft_ece_centers_2d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute scalar masked slot-weighted BCE plus Dice and calibration terms.

        Args:
            logits: Raw logits ``(batch, beats, 48)``.
            targets: Binary slot targets ``(batch, beats, 48)``.
            beat_mask: Real-beat mask ``(batch, beats)`` with 1 on real beats.
            beat_loss_weights: Optional per-beat loss multipliers
                ``(batch, beats)`` (e.g. MaskGIT uncertain-beat upweighting).
            grid_weights_3d: Optional pre-shaped ``(1, 1, 48)`` grid weights
                buffer passed explicitly to avoid FX ``get_attr`` nodes.
            slot_pos_weights_3d: Optional pre-shaped ``(1, 1, 48)`` positive
                class weights buffer.
            dice_slot_mask_3d: Optional pre-shaped ``(1, 1, 48)`` Dice slot mask.
            soft_ece_centers_2d: Optional pre-shaped ``(1, 8)`` Soft-ECE centers.

        Returns:
            Scalar float32 loss tensor.
        """
        logits_fp32 = _as_fp32(logits)
        raw_targets_fp32 = _as_fp32(targets)
        targets_fp32 = raw_targets_fp32
        if self.label_smoothing > 0.0:
            if self.positive_only_smoothing:
                targets_fp32 = raw_targets_fp32 * (1.0 - self.label_smoothing)
            else:
                targets_fp32 = (
                    raw_targets_fp32 * (1.0 - self.label_smoothing)
                    + 0.5 * self.label_smoothing
                )
        mask_fp32 = _as_fp32(beat_mask)
        pos_w_buf: torch.Tensor = (
            slot_pos_weights_3d
            if slot_pos_weights_3d is not None
            else self._slot_pos_weights_3d  # type: ignore[assignment]
        )
        pos_weight = (
            _as_3d_slot_weights(pos_w_buf, logits_fp32)
            if self._use_pos_weight
            else None
        )
        per_slot = _bce_with_logits_elem(
            logits_fp32, targets_fp32, pos_weight=pos_weight
        )
        grid_w_buf: torch.Tensor = (
            grid_weights_3d if grid_weights_3d is not None else self._grid_weights_3d  # type: ignore[assignment]
        )
        per_beat = torch.mean(
            per_slot * _as_3d_slot_weights(grid_w_buf, logits_fp32), dim=-1
        )
        masked = per_beat * mask_fp32
        if beat_loss_weights is not None:
            masked = masked * _as_fp32(beat_loss_weights)
        if self.normalize_by_valid_beats:
            denom = torch.clamp(mask_fp32.sum(), min=1.0)
            total_loss = masked.sum() / denom
        else:
            total_loss = masked.mean()

        needs_probs = (
            self.dice_loss_weight > 0.0
            or self.chart_density_loss_weight > 0.0
            or self.beat_count_loss_weight > 0.0
            or self.soft_ece_loss_weight > 0.0
        )
        if not needs_probs:
            return total_loss

        probs = torch.sigmoid(logits_fp32)
        if self.dice_loss_weight > 0.0:
            dice_mask_buf: torch.Tensor = (
                dice_slot_mask_3d
                if dice_slot_mask_3d is not None
                else self._dice_slot_mask_3d  # type: ignore[assignment]
            )
            slot_mask = mask_fp32.unsqueeze(-1) * _as_3d_slot_weights(
                dice_mask_buf, logits_fp32
            )
            masked_probs = probs * slot_mask
            masked_targets = raw_targets_fp32 * slot_mask
            if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
                target_sum = torch.sum(masked_targets)
                smooth = 1.0
                intersection = torch.sum(masked_probs * masked_targets)
                dice_denom = torch.sum(masked_probs) + target_sum + smooth
                raw_dice = 1.0 - (2.0 * intersection + smooth) / dice_denom
                dice_loss = raw_dice * (target_sum > 0.0).to(dtype=raw_dice.dtype)
            else:
                eps = 1e-6
                intersection = torch.sum(masked_probs * masked_targets)
                dice_denom = torch.sum(masked_probs) + torch.sum(masked_targets) + eps
                dice_loss = 1.0 - (2.0 * intersection + eps) / dice_denom
            total_loss = total_loss + self.dice_loss_weight * dice_loss

        if self.chart_density_loss_weight > 0.0:
            total_loss = total_loss + self.chart_density_loss_weight * (
                compute_chart_density_loss(probs, raw_targets_fp32, mask_fp32)
            )
        if self.beat_count_loss_weight > 0.0:
            total_loss = total_loss + self.beat_count_loss_weight * (
                compute_beat_count_loss(probs, raw_targets_fp32, mask_fp32)
            )
        if self.soft_ece_loss_weight > 0.0:
            centers_buf: torch.Tensor = (
                soft_ece_centers_2d
                if soft_ece_centers_2d is not None
                else self._soft_ece_centers_2d  # type: ignore[assignment]
            )
            total_loss = total_loss + self.soft_ece_loss_weight * (
                compute_soft_ece_loss(
                    probs, raw_targets_fp32, mask_fp32, bin_centers=centers_buf
                )
            )
        return total_loss


def compute_bernoulli_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    beat_mask: torch.Tensor,
    grid_weights: torch.Tensor | None = None,
    *,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted bidirectional Bernoulli KL for R-Drop.

    Args:
        logits1: First stochastic pass logits ``(batch, beats, n_slots)``.
        logits2: Second stochastic pass logits ``(batch, beats, n_slots)``.
        beat_mask: Real-beat mask ``(batch, beats)`` with 1 on real beats.
        grid_weights: Optional per-slot importance weights ``(n_slots,)``.
            Defaults to :func:`grid_importance_weights` on ``logits1``'s device.
        normalize_by_valid_beats: If True, average over valid beats
            (``beat_mask.sum()``); otherwise average over all padded beats to
            match :class:`ItgptPlacementLoss` default scaling.

    Returns:
        Scalar float32 symmetric KL loss tensor.
    """
    z1 = _as_fp32(logits1)
    z2 = _as_fp32(logits2)
    p1 = torch.sigmoid(z1)
    p2 = torch.sigmoid(z2)
    log_p1 = nn_func.logsigmoid(z1)
    log_1mp1 = nn_func.logsigmoid(-z1)
    log_p2 = nn_func.logsigmoid(z2)
    log_1mp2 = nn_func.logsigmoid(-z2)
    kl_12 = p1 * (log_p1 - log_p2) + (1.0 - p1) * (log_1mp1 - log_1mp2)
    kl_21 = p2 * (log_p2 - log_p1) + (1.0 - p2) * (log_1mp2 - log_1mp1)
    sym_kl = 0.5 * (kl_12 + kl_21)
    weights = (
        grid_importance_weights(device=z1.device).view(1, 1, -1)
        if grid_weights is None
        else _as_3d_slot_weights(grid_weights, z1)
    )
    per_beat = torch.mean(sym_kl * weights, dim=-1)
    mask_fp32 = _as_fp32(beat_mask)
    masked = per_beat * mask_fp32
    if normalize_by_valid_beats:
        denom = torch.clamp(mask_fp32.sum(), min=1.0)
        return masked.sum() / denom
    return masked.mean()


def compute_hold_event_loss(
    hold_start_logits: torch.Tensor,
    hold_end_logits: torch.Tensor,
    hold_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    grid_weights: torch.Tensor | None = None,
    pos_weight: float = 3.0,
    dice_weight: float = 0.0,
    normalize_by_valid_beats: bool = False,
) -> torch.Tensor:
    """Compute masked grid-weighted BCE (+ optional soft Dice) for hold heads.

    Args:
        hold_start_logits: Raw logits ``(B, T, 48)`` for hold-start slots (``2``).
        hold_end_logits: Raw logits ``(B, T, 48)`` for hold-end slots (``3``).
        hold_targets: Binary targets ``(B, T, 48, 2)`` where channel ``0`` is
            ``hold_start`` and channel ``1`` is ``hold_end``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        grid_weights: Optional per-slot importance weights ``(48,)``. Defaults
            to :func:`grid_importance_weights` on ``hold_start_logits``'s device.
        pos_weight: Positive class weight for both hold BCE channels.
        dice_weight: Non-negative weight on an additive per-channel masked soft
            Dice term for sparse hold events (``0.0`` disables).
        normalize_by_valid_beats: If True, average over valid beats
            (``beat_mask.sum()``); otherwise average over all padded beats.

    Returns:
        Scalar float32 mean loss.
    """
    hs_z = _as_fp32(hold_start_logits)
    he_z = _as_fp32(hold_end_logits)
    tgt = _as_fp32(hold_targets)
    mask_fp32 = _as_fp32(beat_mask)
    weights = (
        grid_importance_weights(device=hs_z.device).view(1, 1, -1)
        if grid_weights is None
        else _as_3d_slot_weights(grid_weights, hs_z)
    )
    pos_w = float(pos_weight) if float(pos_weight) != 1.0 else None

    def _masked_slot_bce(
        logits_fp32: torch.Tensor, target_fp32: torch.Tensor
    ) -> torch.Tensor:
        per_slot = _bce_with_logits_elem(logits_fp32, target_fp32, pos_weight=pos_w)
        per_beat = torch.mean(per_slot * weights, dim=-1)
        masked = per_beat * mask_fp32
        if normalize_by_valid_beats:
            denom = torch.clamp(mask_fp32.sum(), min=1.0)
            return masked.sum() / denom
        return masked.mean()

    hs_loss = _masked_slot_bce(hs_z, tgt[..., 0])
    he_loss = _masked_slot_bce(he_z, tgt[..., 1])
    total = 0.5 * (hs_loss + he_loss)
    dice_w = float(dice_weight)
    if dice_w > 0.0:
        slot_mask = mask_fp32.unsqueeze(-1)

        def _masked_soft_dice(
            logits_fp32: torch.Tensor, target_fp32: torch.Tensor
        ) -> torch.Tensor:
            probs = torch.sigmoid(logits_fp32) * slot_mask
            targets = target_fp32 * slot_mask
            target_sum = torch.sum(targets)
            smooth = 1.0
            intersection = torch.sum(probs * targets)
            denom = torch.sum(probs) + target_sum + smooth
            raw_dice = 1.0 - (2.0 * intersection + smooth) / denom
            return raw_dice * (target_sum > 0.0).to(dtype=raw_dice.dtype)

        hs_dice = _masked_soft_dice(hs_z, tgt[..., 0])
        he_dice = _masked_soft_dice(he_z, tgt[..., 1])
        total = total + dice_w * 0.5 * (hs_dice + he_dice)
    return total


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
    t_pm = 2.0 * (_as_fp32(targets) >= 0.5).float() - 1.0
    v_pm = 2.0 * _match_fp32_device(vocab_patterns, targets) - 1.0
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
    logits_fp32 = _as_fp32(trans_logits)
    if int(logits_fp32.shape[1]) <= 1:
        return torch.zeros((), dtype=torch.float32, device=logits_fp32.device)
    y_vocab = compute_beat_vocab_targets(targets, vocab_patterns)
    y_same = (y_vocab[:, 1:] == y_vocab[:, :-1]).to(dtype=torch.float32)
    mask_fp32 = _as_fp32(beat_mask)
    mask_pair = mask_fp32[:, 1:] * mask_fp32[:, :-1]
    per_pair = _bce_with_logits_elem(logits_fp32[:, 1:], y_same) * mask_pair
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
    vocab_z = _as_fp32(vocab_logits)
    mask_fp32 = _as_fp32(beat_mask)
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
        v_fp32 = _match_fp32_device(vocab_patterns, vocab_z)
        p_slot_v = (
            torch.matmul(p_v[..., :k_canon], v_fp32) / (1.0 - p_v[..., -1:] + 1e-6)
        ).clamp(1e-6, 1.0 - 1e-6)
        slot_z = _as_fp32(slot_logits)
        p_48_det = torch.sigmoid(slot_z).detach()
        bce_v_to_s = -(
            p_48_det * torch.log(p_slot_v)
            + (1.0 - p_48_det) * torch.log(1.0 - p_slot_v)
        )
        bce_s_to_v = _bce_with_logits_elem(slot_z, p_slot_v.detach())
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
            torch.sigmoid(_as_fp32(trans_logits)[:, 1:]).detach()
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
    card_z = _as_fp32(card_logits)
    mask_fp32 = _as_fp32(beat_mask)
    batch_size, n_beats, n_cls = card_z.shape
    card_target = (_as_fp32(targets) >= 0.5).sum(dim=-1).long().clamp(max=n_cls - 1)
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
    slot_z = _as_fp32(slot_logits)
    if bw <= 0.0:
        return slot_z
    vocab_z = _as_fp32(vocab_logits) / temp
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


def _blur_1d_sigma1(flat: torch.Tensor) -> torch.Tensor:
    """Return 1D Gaussian-blurred ``(B, L)`` tensor using ``(0.2, 0.6, 0.2)``.

    Args:
        flat: Input float32 tensor of shape ``(B, L)``.
    """
    padded = nn_func.pad(flat, (1, 1), mode="constant", value=0.0)
    return 0.2 * padded[:, :-2] + 0.6 * padded[:, 1:-1] + 0.2 * padded[:, 2:]


def _blur_1d_sigma2(flat: torch.Tensor) -> torch.Tensor:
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


def _soft_dice_1d(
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

    logits_fp32 = _as_fp32(logits)
    targets_fp32 = _as_fp32(targets)
    mask_3d = _as_fp32(beat_mask).unsqueeze(-1)
    batch_size = int(logits_fp32.shape[0])
    flat_mask = mask_3d.expand_as(logits_fp32).reshape(batch_size, -1)
    probs = torch.sigmoid(logits_fp32).reshape(batch_size, -1) * flat_mask
    y = targets_fp32.reshape(batch_size, -1) * flat_mask

    dice_s1 = _soft_dice_1d(
        _blur_1d_sigma1(probs) * flat_mask, _blur_1d_sigma1(y) * flat_mask
    )
    dice_s2 = _soft_dice_1d(
        _blur_1d_sigma2(probs) * flat_mask, _blur_1d_sigma2(y) * flat_mask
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
    logits_fp32 = _as_fp32(logits)
    targets_fp32 = _as_fp32(targets)
    mask_fp32 = _as_fp32(beat_mask)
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
    logits_fp32 = _as_fp32(logits)
    targets_fp32 = _as_fp32(targets)
    mask_3d = _as_fp32(beat_mask).unsqueeze(-1)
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
