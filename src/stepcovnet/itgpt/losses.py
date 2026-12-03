"""Masked grid-weighted placement, auxiliary beat, and R-Drop losses for ITGPT."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.itgpt import constants


def _as_fp32(tensor: torch.Tensor) -> torch.Tensor:
    """Return ``tensor`` unchanged when already float32, else cast to float32."""
    return tensor if tensor.dtype == torch.float32 else tensor.float()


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
    centers = (
        torch.linspace(0.15, 0.85, 8, dtype=torch.float32, device=p_fp32.device)
        if bin_centers is None
        else bin_centers.to(device=p_fp32.device, dtype=torch.float32)
    )
    p_flat = p_fp32.reshape(-1, 1)
    y_flat = y_fp32.reshape(-1, 1)
    m_flat = act_mask.reshape(-1, 1)
    inv_two_var = 1.0 / (2.0 * float(sigma) * float(sigma))
    w = (
        torch.softmax(-((p_flat - centers.view(1, -1)) ** 2) * inv_two_var, dim=-1)
        * m_flat
    )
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
        per_beat = torch.mean(
            kl * grid_weights.to(device=z_s.device, dtype=torch.float32), dim=-1
        )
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
    active_bce = nn_func.binary_cross_entropy_with_logits(
        _as_fp32(beat_active_logit),
        active_target,
        reduction="none",
    )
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

        self.register_buffer(
            "grid_weights",
            grid_importance_weights(),
            persistent=False,
        )
        self.register_buffer(
            "slot_pos_weights",
            subdivision_pos_weights(
                self.bce_pos_weight,
                quarter_pos_weight=self.subdiv_quarter_pos_weight,
                off16_pos_weight=self.subdiv_16th_off_pos_weight,
                triplet24_pos_weight=self.subdiv_24th_pos_weight,
            ),
            persistent=False,
        )
        self.register_buffer(
            "soft_ece_centers",
            torch.linspace(0.15, 0.85, 8, dtype=torch.float32),
            persistent=False,
        )
        if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
            dice_mask = torch.zeros(constants.N_SLOTS, dtype=torch.float32)
            for slot_idx in constants.INDICES_FINE_SUBDIV:
                dice_mask[slot_idx] = 1.0
        else:
            dice_mask = torch.ones(constants.N_SLOTS, dtype=torch.float32)
        self.register_buffer("dice_slot_mask", dice_mask, persistent=False)

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Compute scalar masked slot-weighted BCE plus Dice and calibration terms.

        Args:
            logits: Raw logits ``(batch, beats, 48)``.
            targets: Binary slot targets ``(batch, beats, 48)``.
            beat_mask: Real-beat mask ``(batch, beats)`` with 1 on real beats.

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
        slot_pos_weights: torch.Tensor = self.slot_pos_weights  # type: ignore[assignment]
        pos_weight = (
            slot_pos_weights.to(logits_fp32.device) if self._use_pos_weight else None
        )
        per_slot = nn_func.binary_cross_entropy_with_logits(
            logits_fp32,
            targets_fp32,
            pos_weight=pos_weight,
            reduction="none",
        )
        grid_weights: torch.Tensor = self.grid_weights  # type: ignore[assignment]
        per_beat = torch.mean(per_slot * grid_weights.to(logits_fp32.device), dim=-1)
        masked = per_beat * mask_fp32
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
            dice_slot_mask: torch.Tensor = self.dice_slot_mask  # type: ignore[assignment]
            slot_mask = mask_fp32.unsqueeze(-1) * dice_slot_mask.to(logits_fp32.device)
            masked_probs = probs * slot_mask
            masked_targets = raw_targets_fp32 * slot_mask
            if self.dice_slot_scope == constants.DICE_SLOT_SCOPE_FINE_SUBDIV:
                target_sum = torch.sum(masked_targets)
                smooth = 1.0
                intersection = torch.sum(masked_probs * masked_targets)
                dice_denom = torch.sum(masked_probs) + target_sum + smooth
                raw_dice = 1.0 - (2.0 * intersection + smooth) / dice_denom
                dice_loss = torch.where(
                    target_sum > 0.0, raw_dice, torch.zeros_like(raw_dice)
                )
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
            centers: torch.Tensor = self.soft_ece_centers  # type: ignore[assignment]
            total_loss = total_loss + self.soft_ece_loss_weight * (
                compute_soft_ece_loss(
                    probs, raw_targets_fp32, mask_fp32, bin_centers=centers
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
        grid_importance_weights(device=z1.device)
        if grid_weights is None
        else grid_weights.to(device=z1.device, dtype=torch.float32)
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
        grid_importance_weights(device=hs_z.device)
        if grid_weights is None
        else grid_weights.to(device=hs_z.device, dtype=torch.float32)
    )
    pw_tensor = (
        torch.tensor(float(pos_weight), dtype=torch.float32, device=hs_z.device)
        if float(pos_weight) != 1.0
        else None
    )

    def _masked_slot_bce(
        logits_fp32: torch.Tensor, target_fp32: torch.Tensor
    ) -> torch.Tensor:
        per_slot = nn_func.binary_cross_entropy_with_logits(
            logits_fp32,
            target_fp32,
            pos_weight=pw_tensor,
            reduction="none",
        )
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
            return torch.where(target_sum > 0.0, raw_dice, torch.zeros_like(raw_dice))

        hs_dice = _masked_soft_dice(hs_z, tgt[..., 0])
        he_dice = _masked_soft_dice(he_z, tgt[..., 1])
        total = total + dice_w * 0.5 * (hs_dice + he_dice)
    return total
