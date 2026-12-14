"""Shared float32 precision, subdivision weighting, and calibration/auxiliary losses for ITGPT."""

from __future__ import annotations

import torch
from torch.nn import functional as nn_func

from stepcovnet.stage1 import constants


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
    grid_weight_24th: float | None = None,
    grid_weight_swung16: float | None = None,
) -> torch.Tensor:
    """Return the ITGPT 48-slot BCE weights.

    Args:
        n_slots: Slot count (paper: 48).
        device: Optional tensor device.
        grid_weight_24th: Optional override for 24th-triplet slots
            ``(8, 16, 32, 40)`` (defaults to ``GRID_WEIGHT_24TH`` when ``None``).
        grid_weight_swung16: Optional override for swung-16th slots
            ``(15, 39)`` (defaults to ``GRID_WEIGHT_MICRO`` when ``None``).

    Returns:
        Float32 tensor of shape ``(n_slots,)``.

    Raises:
        ValueError: If ``grid_weight_24th`` or ``grid_weight_swung16`` is not
            positive.
    """
    w_24th = (
        constants.GRID_WEIGHT_24TH
        if grid_weight_24th is None
        else float(grid_weight_24th)
    )
    w_swung16 = (
        constants.GRID_WEIGHT_MICRO
        if grid_weight_swung16 is None
        else float(grid_weight_swung16)
    )
    if w_24th <= 0.0:
        raise ValueError(f"grid_weight_24th must be positive, got {grid_weight_24th}")
    if w_swung16 <= 0.0:
        raise ValueError(
            f"grid_weight_swung16 must be positive, got {grid_weight_swung16}"
        )
    weights = [constants.GRID_WEIGHT_MICRO] * n_slots
    for index in constants.INDICES_16TH:
        if index < n_slots:
            weights[index] = constants.GRID_WEIGHT_16TH
    for index in constants.INDICES_24TH:
        if index < n_slots:
            weights[index] = w_24th
    for index in constants.INDICES_32ND:
        if index < n_slots:
            weights[index] = 1.0
    for index in constants.INDICES_SWUNG16:
        if index < n_slots:
            weights[index] = w_swung16
    return torch.tensor(weights, dtype=torch.float32, device=device)


def subdivision_pos_weights(
    bce_pos_weight: float = 1.0,
    *,
    quarter_pos_weight: float = 1.0,
    off16_pos_weight: float = 1.0,
    triplet24_pos_weight: float = 1.0,
    subdiv_32nd_pos_weight: float = 1.0,
    swung16_pos_weight: float = 1.0,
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
        swung16_pos_weight: Multiplicative override for swung-16th slots
            ``[15, 39]``.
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
        for idx in constants.INDICES_16TH_OFF:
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
    if float(swung16_pos_weight) != 1.0:
        for idx in constants.INDICES_SWUNG16:
            if idx < n_slots:
                weights[idx] = weights[idx] * float(swung16_pos_weight)
    return weights


def subdivision_confusion_neg_weights(
    raw_targets: torch.Tensor,
    *,
    neg_weight: float = 1.0,
    micro_neighbor_neg_weight: float = 1.0,
) -> torch.Tensor:
    """Build XLA-static confusable-neighbor and micro-neighbor hard-negative BCE weights.

    Within each half-beat ``[0..24)`` and ``[24..48)``, upweights negative BCE
    on mutually-confusable neighbors when ``neg_weight > 1.0``:

    - ``GT=16th_off`` and ``y_24=0`` -> boosts ``24th`` and ``swung16`` slots.
    - ``GT=24th`` and ``y_16=0`` -> boosts ``16th_off`` and ``swung16`` slots.
    - ``GT=swung16`` and ``y_16=y_24=0`` -> boosts ``16th_off`` and upper
      ``24th`` (``16`` / ``40``) slots.

    When ``micro_neighbor_neg_weight > 1.0``, additionally upweights negative
    slots within ``±1, ±2`` slots of any positive target along the continuous
    slot stream (taking ``maximum`` over both weights so overlapping rules never
    double-penalize). Positive target slots always keep weight ``1.0`` even
    under label smoothing.

    Args:
        raw_targets: Binary ground-truth slot targets ``(..., 48)``.
        neg_weight: Confusable-neighbor multiplier ``>= 1.0`` (``1.0`` disables).
        micro_neighbor_neg_weight: ``±1, ±2`` micro-neighbor multiplier
            ``>= 1.0`` (``1.0`` disables).

    Returns:
        Float32 weight tensor matching ``raw_targets.shape``.

    Raises:
        ValueError: If ``neg_weight < 1.0``, ``micro_neighbor_neg_weight < 1.0``,
            or ``raw_targets.shape[-1] != 48``.
    """
    neg_w = float(neg_weight)
    micro_w = float(micro_neighbor_neg_weight)
    if neg_w < 1.0:
        raise ValueError(f"neg_weight must be >= 1.0, got {neg_weight}")
    if micro_w < 1.0:
        raise ValueError(
            f"micro_neighbor_neg_weight must be >= 1.0, got {micro_neighbor_neg_weight}"
        )
    if int(raw_targets.shape[-1]) != constants.N_SLOTS:
        raise ValueError(
            "subdivision_confusion_neg_weights requires 48 slots, "
            f"got {tuple(raw_targets.shape)}"
        )
    raw_fp32 = as_fp32(raw_targets)
    if neg_w == 1.0 and micro_w == 1.0:
        return torch.ones_like(raw_fp32)
    y_pos = raw_fp32 > 0.5
    if neg_w > 1.0:
        hb_pos = y_pos.reshape(*raw_fp32.shape[:-1], 2, 24)
        y_16 = hb_pos[..., 12]
        y_24 = hb_pos[..., 8] | hb_pos[..., 16]
        y_sw = hb_pos[..., 15]
        trig_16 = y_16 & (~y_24)
        trig_24 = y_24 & (~y_16)
        trig_sw = y_sw & (~y_16) & (~y_24)

        m8 = trig_16.float().unsqueeze(-1)
        m12 = (trig_24 | trig_sw).float().unsqueeze(-1)
        m15 = (trig_16 | trig_24).float().unsqueeze(-1)
        m16 = (trig_16 | trig_sw).float().unsqueeze(-1)
        zeros_8 = torch.zeros_like(
            raw_fp32.reshape(*raw_fp32.shape[:-1], 2, 24)[..., :8]
        )
        conf_mask = torch.cat(
            (
                zeros_8,
                m8,
                zeros_8[..., :3],
                m12,
                zeros_8[..., :2],
                m15,
                m16,
                zeros_8[..., :7],
            ),
            dim=-1,
        ).reshape_as(raw_fp32)
        conf_neg_mask = conf_mask * (1.0 - y_pos.to(dtype=torch.float32))
        out_w = 1.0 + (neg_w - 1.0) * conf_neg_mask
    else:
        out_w = torch.ones_like(raw_fp32)

    if micro_w > 1.0:
        y_pos_f = y_pos.to(dtype=torch.float32)
        if y_pos_f.ndim >= 2:
            lead_shape = y_pos_f.shape[:-2]
            n_beats = int(y_pos_f.shape[-2])
            y_stream = y_pos_f.reshape(*lead_shape, n_beats * constants.N_SLOTS)
        else:
            y_stream = y_pos_f
        y_pad = nn_func.pad(y_stream, (2, 2), mode="constant", value=0.0)
        neighbor_sum = (
            y_pad[..., :-4] + y_pad[..., 1:-3] + y_pad[..., 3:-1] + y_pad[..., 4:]
        )
        micro_neg_mask = (
            ((neighbor_sum > 0.5) & (~y_pos).reshape_as(neighbor_sum))
            .to(dtype=torch.float32)
            .reshape_as(raw_fp32)
        )
        w_micro = 1.0 + (micro_w - 1.0) * micro_neg_mask
        out_w = torch.maximum(out_w, w_micro)

    return out_w


def compute_subdiv_grouped_dice_loss(
    probs: torch.Tensor,
    raw_targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    smooth: float = 1.0,
    include_32nd: bool = False,
) -> torch.Tensor:
    """Compute zero-target-gated Soft-Dice over fine subdivision groups.

    Evaluates independent Laplace-smoothed Soft-Dice losses for ``16th_off``
    ``(12, 36)``, ``24th`` ``(8, 16, 32, 40)``, ``swung16`` ``(15, 39)``, and
    optionally ``32nd`` ``(6, 18, 30, 42)`` when ``include_32nd=True``, gating
    out groups with zero positive targets on valid beats and averaging over
    active groups (returning ``0.0`` safely when none are active).

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        raw_targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        smooth: Laplace smoothing constant (default ``1.0``).
        include_32nd: When True, include ``INDICES_32ND`` as a 4th group.

    Returns:
        Scalar float32 grouped Soft-Dice loss tensor.
    """
    smooth_f = float(smooth)
    mask_3d = as_fp32(beat_mask).unsqueeze(-1)
    p_m = as_fp32(probs) * mask_3d
    y_m = as_fp32(raw_targets) * mask_3d
    loss_sum = torch.zeros((), dtype=torch.float32, device=p_m.device)
    active_count = torch.zeros((), dtype=torch.float32, device=p_m.device)
    groups: tuple[tuple[int, ...], ...] = (
        (
            constants.INDICES_16TH_OFF,
            constants.INDICES_24TH,
            constants.INDICES_32ND,
            constants.INDICES_SWUNG16,
        )
        if include_32nd
        else (
            constants.INDICES_16TH_OFF,
            constants.INDICES_24TH,
            constants.INDICES_SWUNG16,
        )
    )
    for indices in groups:
        g_p = torch.stack([p_m[..., idx] for idx in indices], dim=-1)
        g_y = torch.stack([y_m[..., idx] for idx in indices], dim=-1)
        target_sum = torch.sum(g_y)
        active = (target_sum > 0.0).to(dtype=g_p.dtype)
        inter = torch.sum(g_p * g_y)
        denom = torch.sum(g_p) + target_sum + smooth_f
        raw_dice = 1.0 - (2.0 * inter + smooth_f) / denom
        loss_sum = loss_sum + raw_dice * active
        active_count = active_count + active
    return loss_sum / torch.clamp(active_count, min=1.0)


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


def compute_relative_density_loss(
    probs: torch.Tensor,
    targets: torch.Tensor,
    beat_mask: torch.Tensor,
    *,
    beta: float = 0.05,
    min_density: float = 0.5,
) -> torch.Tensor:
    """Compute masked chart-level relative expected density ``SmoothL1`` loss.

    Compares ``(pred_d - true_d) / clamp(true_d, min=min_density)`` against
    ``0`` per chart so sparse low/mid-density charts receive scale-invariant
    density calibration gradients.

    Args:
        probs: Predicted slot probabilities ``(B, T, 48)``.
        targets: Binary slot targets ``(B, T, 48)``.
        beat_mask: Real-beat mask ``(B, T)`` with 1 on real beats.
        beta: SmoothL1 transition threshold (default ``0.05``).
        min_density: Lower clamp bound on ``true_d`` denominator (default
            ``0.5``).

    Returns:
        Scalar float32 relative density loss.

    Raises:
        ValueError: If ``min_density <= 0.0``.
    """
    min_d = float(min_density)
    if min_d <= 0.0:
        raise ValueError(f"min_density must be > 0, got {min_density}")
    mask_fp32 = as_fp32(beat_mask)
    m3 = mask_fp32.unsqueeze(-1)
    valid_beats = torch.clamp(mask_fp32.sum(dim=1), min=1.0)
    pred_density = (as_fp32(probs) * m3).sum(dim=(1, 2)) / valid_beats
    true_density = (as_fp32(targets) * m3).sum(dim=(1, 2)) / valid_beats
    rel_err = (pred_density - true_density) / torch.clamp(true_density, min=min_d)
    return smooth_l1(rel_err, torch.zeros_like(rel_err), beta=float(beta)).mean()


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
    targets: torch.Tensor | None = None,
    mask_rare_fn_slots: bool = False,
    rare_fn_threshold: float = constants.KD_MASK_RARE_FN_THRESHOLD_DEFAULT,
    chart_kd_scale: torch.Tensor | None = None,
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
        targets: Optional binary slot targets ``(B, T, 48)`` required when
            ``mask_rare_fn_slots`` is True.
        mask_rare_fn_slots: When True, zero KD KL on rare subdivision slots
            ``(8, 15, 16, 32, 39, 40)`` where ``(targets > 0.5)`` and
            ``teacher_probs < rare_fn_threshold`` so teacher false negatives
            never suppress rare ground-truth positives.
        rare_fn_threshold: Teacher probability threshold in ``[0, 1]`` below
            which a rare positive slot's KD KL is masked (default ``0.35``).
        chart_kd_scale: Optional per-chart scale tensor ``(B,)`` or ``(B, 1)``
            applied strictly to the numerator so low-density charts attenuate
            KD without rescaling the valid-beat denominator.

    Returns:
        Scalar float32 KD KL loss tensor.

    Raises:
        ValueError: If ``temperature`` is not positive, ``rare_fn_threshold``
            is outside ``[0, 1]``, or ``mask_rare_fn_slots`` is True without
            ``targets``.
    """
    tau = float(temperature)
    if tau <= 0.0:
        raise ValueError(f"temperature must be positive, got {temperature}")
    thresh = float(rare_fn_threshold)
    if not 0.0 <= thresh <= 1.0:
        raise ValueError(
            f"rare_fn_threshold must be in [0, 1], got {rare_fn_threshold}"
        )
    if mask_rare_fn_slots and targets is None:
        raise ValueError("targets must be provided when mask_rare_fn_slots is True")
    z_s = as_fp32(logits) / tau
    p_t_raw = as_fp32(teacher_probs)
    p_t = torch.clamp(p_t_raw, 1e-5, 1.0 - 1e-5)
    q = torch.sigmoid(torch.logit(p_t) / tau)
    log_q = torch.log(torch.clamp(q, 1e-7, 1.0))
    log_1mq = torch.log(torch.clamp(1.0 - q, 1e-7, 1.0))
    kl = q * (log_q - nn_func.logsigmoid(z_s)) + (1.0 - q) * (
        log_1mq - nn_func.logsigmoid(-z_s)
    )
    if mask_rare_fn_slots:
        assert targets is not None
        n_slots = int(z_s.shape[-1])
        slot_idx = torch.arange(n_slots, device=z_s.device)
        is_rare_slot = torch.zeros((n_slots,), dtype=torch.bool, device=z_s.device)
        for idx in constants.INDICES_RARE_SUBDIV:
            if idx < n_slots:
                is_rare_slot = is_rare_slot | (slot_idx == idx)
        is_rare_fn = (
            is_rare_slot.view(1, 1, n_slots)
            & (as_fp32(targets) > 0.5)
            & (p_t_raw < thresh)
        )
        kl = kl * (~is_rare_fn).to(dtype=kl.dtype)
    if grid_weights is not None:
        per_beat = torch.mean(kl * as_3d_slot_weights(grid_weights, z_s), dim=-1)
    else:
        per_beat = torch.mean(kl, dim=-1)
    mask_fp32 = as_fp32(beat_mask)
    if chart_kd_scale is not None:
        scale_2d = as_fp32(chart_kd_scale).reshape(-1, 1)
        masked = per_beat * mask_fp32 * scale_2d * (tau * tau)
    else:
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
    "compute_relative_density_loss",
    "compute_soft_ece_loss",
    "compute_subdiv_grouped_dice_loss",
    "compute_subslot_offset_loss",
    "grid_importance_weights",
    "match_fp32_device",
    "smooth_l1",
    "subdivision_confusion_neg_weights",
    "subdivision_pos_weights",
]
