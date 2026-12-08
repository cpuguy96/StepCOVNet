"""Losses and ProphetNet ramping curriculum for Stage-2 step selection."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants

_NOTE_KIND_DEVICE_CACHE: dict[str, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}


def _get_note_kind_tables(
    device: torch.device,
) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
    """Return cached per-device 256->5 LUT and class index tensors."""
    key = str(device)
    cached = _NOTE_KIND_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    kind_lut = torch.as_tensor(
        constants.ARROW_TO_NOTE_KIND, dtype=torch.long, device=device
    )
    kind_indices = tuple(
        torch.as_tensor(idxs, dtype=torch.long, device=device)
        for idxs in constants.NOTE_KIND_CLASS_INDICES
    )
    pair = (kind_lut, kind_indices)
    _NOTE_KIND_DEVICE_CACHE[key] = pair
    # Normalize indexless devices (e.g. "tpu" -> "tpu:0") so pre-warming
    # before torch.compile hits inside Dynamo traces on the concrete tensor device.
    _NOTE_KIND_DEVICE_CACHE[str(kind_lut.device)] = pair
    return pair


def prophetnet_horizon_weights(
    step: int,
    total_steps: int,
    n_horizons: int,
) -> list[float]:
    """Compute ITGPT ProphetNet ramping multi-step weights (ITGPT §5.4.3).

    Step ``0`` (current step) always receives weight ``1.0``. Each future
    horizon ``i >= 1`` receives ``(progress) ** (1 + i / 4)`` where
    ``progress = clip(step / max(1, total_steps), 0, 1)``.

    Args:
        step: Current global optimizer step (0-based or 1-based).
        total_steps: Total planned optimizer steps in the run.
        n_horizons: Total prediction heads (``1`` returns ``[1.0]``).

    Returns:
        List of ``n_horizons`` positive floats.
    """
    if n_horizons <= 1:
        return [1.0]
    progress = min(1.0, max(0.0, float(step) / float(max(1, total_steps))))
    weights = [1.0]
    for i in range(1, int(n_horizons)):
        exponent = 1.0 + float(i) / 4.0
        weights.append(float(progress**exponent))
    return weights


def compute_selection_class_log_prior(
    charts: Sequence[Any],
    *,
    mirror_modes: Sequence[int] = (0,),
    smoothing: float = 1.0,
) -> torch.Tensor:
    """Compute smoothed empirical log-prior over the 256 arrow classes.

    Averages counts across ``mirror_modes`` so Klein-4 symmetric training keeps
    the resulting ``(256,)`` log-prior vector exactly K4-invariant.

    Args:
        charts: Training charts exposing ``get_mirrored_arrow_codes(mode)``.
        mirror_modes: Active Klein-4 mirror modes (e.g. ``(0, 1, 2, 3)``).
        smoothing: Additive Laplace smoothing pseudo-count (must be ``> 0``).

    Returns:
        Float32 CPU tensor of shape ``(256,)`` holding ``log(pi_c)``.
    """
    smooth = float(smoothing)
    if smooth <= 0.0:
        raise ValueError(f"smoothing must be > 0, got {smoothing}")
    modes = tuple(int(m) for m in mirror_modes) or (0,)
    counts = np.zeros(constants.N_ARROW_CLASSES, dtype=np.float64)
    for chart in charts:
        for mode in modes:
            codes = np.asarray(chart.get_mirrored_arrow_codes(mode), dtype=np.int64)
            counts += np.bincount(codes, minlength=constants.N_ARROW_CLASSES)
    counts = counts / float(len(modes)) + smooth
    probs = counts / counts.sum()
    return torch.from_numpy(np.log(probs).astype(np.float32))


def selection_step0_losses_from_log_probs(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    polyloss_eps: float = 0.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute step-0 supervised loss (with optional PolyLoss-1) and pure CE from log-probs.

    Args:
        log_probs: Precomputed log-probabilities ``(..., 256)`` in float32.
        targets: Int64 class targets matching ``log_probs.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        label_smoothing: Optional smoothing factor in ``[0, 1)``.
        polyloss_eps: Optional PolyLoss-1 perturbation ``eps >= 0`` adding
            ``eps * (1 - p_target)`` on valid steps (``0.0`` = exact CE).
        ignore_index: Target index excluded from the loss.

    Returns:
        Tuple ``(supervised_loss, step0_ce_loss)`` in float32.

    Raises:
        ValueError: If ``polyloss_eps < 0`` or ``label_smoothing`` is not in ``[0, 1)``.
    """
    eps = float(polyloss_eps)
    if eps < 0.0:
        raise ValueError(f"polyloss_eps must be >= 0, got {polyloss_eps}")
    ls = float(label_smoothing)
    if not (0.0 <= ls < 1.0):
        raise ValueError(f"label_smoothing must be in [0, 1), got {label_smoothing}")
    n_classes = int(log_probs.shape[-1])
    flat_lp = log_probs.float().reshape(-1, n_classes)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    denom = valid_f.sum().clamp(min=1.0)
    safe_targets = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    log_p_target = flat_lp.gather(-1, safe_targets.unsqueeze(-1)).squeeze(-1)
    if ls == 0.0:
        ce_per_step = -log_p_target
    else:
        ce_per_step = (1.0 - ls) * (-log_p_target) - ls * flat_lp.mean(dim=-1)
    ce_loss = (ce_per_step * valid_f).sum() / denom
    if eps > 0.0:
        p_target = log_p_target.exp()
        sup_per_step = ce_per_step + eps * (1.0 - p_target)
        sup_loss = (sup_per_step * valid_f).sum() / denom
    else:
        sup_loss = ce_loss
    return sup_loss, ce_loss


def selection_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    polyloss_eps: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute masked categorical cross-entropy (or PolyLoss-1) over 256 arrow classes.

    Args:
        logits: Float tensor of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        label_smoothing: Optional smoothing factor in ``[0, 1)``.
        polyloss_eps: Optional PolyLoss-1 perturbation ``eps >= 0`` adding
            ``eps * (1 - p_target)`` on valid steps (``0.0`` = exact standard CE).
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 cross-entropy (or PolyLoss-1) tensor.

    Raises:
        ValueError: If ``polyloss_eps < 0``.
    """
    eps = float(polyloss_eps)
    if eps < 0.0:
        raise ValueError(f"polyloss_eps must be >= 0, got {polyloss_eps}")
    n_classes = int(logits.shape[-1])
    flat_logits = logits.float().reshape(-1, n_classes)
    ls = float(label_smoothing)
    if eps > 0.0 and 0.0 <= ls < 1.0:
        log_probs = nn_func.log_softmax(flat_logits, dim=-1)
        sup_loss, _ = selection_step0_losses_from_log_probs(
            log_probs,
            targets,
            label_smoothing=ls,
            polyloss_eps=eps,
            ignore_index=ignore_index,
        )
        return sup_loss
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_targets = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    per_step = nn_func.cross_entropy(
        flat_logits,
        safe_targets,
        reduction="none",
        label_smoothing=ls,
    )
    return (per_step * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def compute_selection_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    future_logits: Sequence[torch.Tensor] | None = None,
    future_targets: torch.Tensor | None = None,
    horizon_weights: Sequence[float] | None = None,
    vq_loss: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    polyloss_eps: float = 0.0,
    logit_bias: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute total selection loss alongside pure step-0 cross-entropy.

    Always returns ``(total_loss, step0_ce_loss)`` so step-0 cross-entropy
    and perplexity remain strictly comparable across DDC, DDCL, and ITGPT
    regardless of ProphetNet/MTP horizons, PolyLoss-1, logit adjustment, or
    RVQ commitment terms.

    Args:
        logits: Current-step logits ``(B, L, 256)`` or ``(B, 256)``.
        targets: Target class indices ``(B, L)`` or ``(B,)``.
        future_logits: Optional list of future-horizon logits
            ``[head_1, head_2, ...]`` shaped ``(B, L, 256)`` (sequence models,
            predicting ``targets[:, k:]`` from ``[:, :-k]``) or ``(B, 256)``
            (step models like DDCL paired with ``future_targets``).
        future_targets: Optional integer tensor ``(B, K)`` holding future step
            targets ``t+1 .. t+K`` (with ``ignore_index`` past chart end) when
            ``logits.ndim == 2``.
        horizon_weights: Optional weights aligned with ``[step0, *future_logits]``.
        vq_loss: Optional scalar RVQ codebook + commitment loss.
        label_smoothing: Optional cross-entropy label smoothing.
        polyloss_eps: Optional PolyLoss-1 ``eps >= 0`` applied to supervised loss.
        logit_bias: Optional ``(256,)`` training-only logit-adjustment offset
            ``tau * log_prior`` added before supervised loss (``step0_ce_loss``
            always uses unadjusted ``logits``).
        ignore_index: Padding target value ignored by CE.

    Returns:
        Tuple ``(total_loss, step0_ce_loss)``.
    """
    bias_dev = (
        logit_bias.to(device=logits.device, dtype=torch.float32)
        if logit_bias is not None
        else None
    )
    eps = float(polyloss_eps)
    if eps < 0.0:
        raise ValueError(f"polyloss_eps must be >= 0, got {polyloss_eps}")
    ls = float(label_smoothing)
    if bias_dev is None and eps == 0.0:
        step0_ce = selection_cross_entropy(
            logits,
            targets,
            label_smoothing=ls,
            ignore_index=ignore_index,
        )
        step0_sup = step0_ce
    elif bias_dev is None and 0.0 <= ls < 1.0:
        n_classes = int(logits.shape[-1])
        log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)
        step0_sup, step0_ce = selection_step0_losses_from_log_probs(
            log_probs,
            targets,
            label_smoothing=ls,
            polyloss_eps=eps,
            ignore_index=ignore_index,
        )
    else:
        step0_ce = selection_cross_entropy(
            logits,
            targets,
            label_smoothing=ls,
            ignore_index=ignore_index,
        )
        sup_logits = logits.float() + bias_dev if bias_dev is not None else logits
        step0_sup = selection_cross_entropy(
            sup_logits,
            targets,
            label_smoothing=ls,
            polyloss_eps=eps,
            ignore_index=ignore_index,
        )
    w0 = float(horizon_weights[0]) if horizon_weights else 1.0
    total = step0_sup * w0

    if future_logits and future_targets is not None:
        n_fut_targets = int(future_targets.shape[-1])
        for offset_idx, fut_logits in enumerate(future_logits, start=1):
            if offset_idx - 1 >= n_fut_targets:
                continue
            w_k = (
                float(horizon_weights[offset_idx])
                if horizon_weights and offset_idx < len(horizon_weights)
                else 1.0
            )
            if w_k <= 0.0:
                continue
            sup_fut = (
                fut_logits.float() + bias_dev if bias_dev is not None else fut_logits
            )
            fut_ce = selection_cross_entropy(
                sup_fut,
                future_targets[..., offset_idx - 1],
                label_smoothing=label_smoothing,
                polyloss_eps=eps,
                ignore_index=ignore_index,
            )
            total = total + w_k * fut_ce
    elif future_logits and logits.ndim == 3:
        seq_len = int(targets.shape[1])
        for offset_idx, fut_logits in enumerate(future_logits, start=1):
            if offset_idx >= seq_len:
                continue
            w_k = (
                float(horizon_weights[offset_idx])
                if horizon_weights and offset_idx < len(horizon_weights)
                else 1.0
            )
            if w_k <= 0.0:
                continue
            shifted_logits = fut_logits[:, :-offset_idx, :]
            if bias_dev is not None:
                shifted_logits = shifted_logits.float() + bias_dev
            shifted_targets = targets[:, offset_idx:]
            fut_ce = selection_cross_entropy(
                shifted_logits,
                shifted_targets,
                label_smoothing=label_smoothing,
                polyloss_eps=eps,
                ignore_index=ignore_index,
            )
            total = total + w_k * fut_ce

    if vq_loss is not None:
        total = total + vq_loss.float()

    return total, step0_ce


def selection_rdrop_kl_from_log_probs(
    log_p1: torch.Tensor,
    log_p2: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute masked symmetric KL divergence from precomputed log-probabilities.

    Args:
        log_p1: First stochastic pass log-probabilities ``(..., 256)``.
        log_p2: Second stochastic pass log-probabilities ``(..., 256)``.
        targets: Int64 class targets matching ``log_p1.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from the KL average.

    Returns:
        Scalar float32 symmetric KL divergence tensor.
    """
    n_classes = int(log_p1.shape[-1])
    lp1 = log_p1.float().reshape(-1, n_classes)
    lp2 = log_p2.float().reshape(-1, n_classes)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid_f = (flat_targets != ignore_index).float()
    p1 = lp1.exp()
    p2 = lp2.exp()
    kl = 0.5 * torch.sum((p1 - p2) * (lp1 - lp2), dim=-1)
    return (kl * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def selection_rdrop_kl(
    logits1: torch.Tensor,
    logits2: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute masked symmetric KL divergence over 256-class R-Drop passes.

    Args:
        logits1: First stochastic pass logits ``(..., 256)``.
        logits2: Second stochastic pass logits ``(..., 256)``.
        targets: Int64 class targets matching ``logits1.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from the KL average.

    Returns:
        Scalar float32 symmetric KL divergence tensor.
    """
    n_classes = int(logits1.shape[-1])
    z1 = logits1.float().reshape(-1, n_classes)
    z2 = logits2.float().reshape(-1, n_classes)
    return selection_rdrop_kl_from_log_probs(
        nn_func.log_softmax(z1, dim=-1),
        nn_func.log_softmax(z2, dim=-1),
        targets,
        ignore_index=ignore_index,
    )


def selection_panel_marginal_ce_from_log_probs(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute marginal 4-panel quaternary CE from precomputed 256-way log-probs.

    Args:
        log_probs: Float32 log-probabilities ``(..., 256)``.
        targets: Int64 class targets matching ``log_probs.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 marginal 4-panel cross-entropy tensor.
    """
    flat_log_probs = log_probs.float().reshape(-1, constants.N_ARROW_CLASSES)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_t = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    log_probs_4d = flat_log_probs.reshape(-1, 4, 4, 4, 4)
    panel_targets = (
        torch.div(safe_t, 64, rounding_mode="floor") % 4,
        torch.div(safe_t, 16, rounding_mode="floor") % 4,
        torch.div(safe_t, 4, rounding_mode="floor") % 4,
        safe_t % 4,
    )
    other_dims = ((2, 3, 4), (1, 3, 4), (1, 2, 4), (1, 2, 3))
    denom = valid_f.sum().clamp(min=1.0)
    panel_losses = [
        (
            nn_func.nll_loss(
                torch.logsumexp(log_probs_4d, dim=dims),
                p_target,
                reduction="none",
            )
            * valid_f
        ).sum()
        / denom
        for dims, p_target in zip(other_dims, panel_targets, strict=True)
    ]
    return torch.stack(panel_losses).mean()


def selection_panel_marginal_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute marginal 4-panel quaternary CE directly from step-0 256-way logits.

    Reshapes ``log_softmax(logits, dim=-1)`` to ``(..., 4, 4, 4, 4)``,
    marginalizes over the other 3 panels via ``torch.logsumexp`` for each panel
    ``p in 0..3``, and averages masked NLL against the 4 quaternary panel
    targets ``(0=empty, 1=tap, 2=hold, 3=release)``.

    Args:
        logits: Step-0 logits of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 marginal 4-panel cross-entropy tensor.
    """
    n_classes = int(logits.shape[-1])
    log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)
    return selection_panel_marginal_ce_from_log_probs(
        log_probs, targets, ignore_index=ignore_index
    )


def selection_note_kind_marginal_ce_from_log_probs(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_weights: Sequence[float] | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute marginal 5-way note-kind CE from precomputed 256-way log-probs.

    Args:
        log_probs: Float32 log-probabilities ``(..., 256)``.
        targets: Int64 class targets matching ``log_probs.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        class_weights: Optional positive weights of length ``5`` aligned with
            ``constants.NOTE_KIND_NAMES``.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 marginal 5-way note-kind cross-entropy tensor.

    Raises:
        ValueError: If ``class_weights`` has invalid length or non-positive values.
    """
    n_classes = int(log_probs.shape[-1])
    flat_log_probs = log_probs.float().reshape(-1, n_classes)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_t = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))

    kind_lut, kind_indices = _get_note_kind_tables(flat_log_probs.device)
    kind_log_probs = torch.stack(
        [
            torch.logsumexp(flat_log_probs.index_select(-1, idx_t), dim=-1)
            for idx_t in kind_indices
        ],
        dim=-1,
    )
    kind_targets = kind_lut[safe_t]

    if class_weights is not None and len(class_weights) > 0:
        if len(class_weights) != constants.N_NOTE_KINDS:
            raise ValueError(
                f"class_weights must have length {constants.N_NOTE_KINDS}, "
                f"got {len(class_weights)}"
            )
        w_vals = [float(w) for w in class_weights]
        if any(w <= 0.0 for w in w_vals):
            raise ValueError(f"class_weights entries must be > 0, got {w_vals!r}")
        weight_t = torch.tensor(
            w_vals, dtype=torch.float32, device=flat_log_probs.device
        )
        per_step = nn_func.nll_loss(
            kind_log_probs,
            kind_targets,
            weight=weight_t,
            reduction="none",
        )
        denom = (weight_t[kind_targets] * valid_f).sum().clamp(min=1.0)
    else:
        per_step = nn_func.nll_loss(
            kind_log_probs,
            kind_targets,
            reduction="none",
        )
        denom = valid_f.sum().clamp(min=1.0)
    return (per_step * valid_f).sum() / denom


def selection_note_kind_marginal_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    class_weights: Sequence[float] | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute marginal 5-way note-kind cross-entropy from step-0 256-way logits.

    Aggregates ``log_softmax(logits, dim=-1)`` over the exhaustive 5-way note-kind
    partition ``(single_tap, jump_or_hand, hold_start, hold_end, empty)`` via
    ``torch.logsumexp`` and evaluates masked NLL against each step's note kind.

    Args:
        logits: Step-0 logits of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        class_weights: Optional positive weights of length ``5`` aligned with
            ``constants.NOTE_KIND_NAMES``.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 marginal 5-way note-kind cross-entropy tensor.

    Raises:
        ValueError: If ``class_weights`` has invalid length or non-positive values.
    """
    n_classes = int(logits.shape[-1])
    log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)
    return selection_note_kind_marginal_ce_from_log_probs(
        log_probs,
        targets,
        class_weights=class_weights,
        ignore_index=ignore_index,
    )


def selection_kd_kl_from_log_probs(
    student_log_probs: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute ``T=1`` masked KL divergence ``KL(p_teacher || p_student)`` from log-probs.

    Args:
        student_log_probs: Precomputed student log-probabilities ``(..., 256)``.
        teacher_probs: Canonical/mirrored teacher probability distributions at
            ``T=1``, matching ``student_log_probs.shape``.
        targets: Int64 class targets matching ``student_log_probs.shape[:-1]``
            with ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from the KL average.

    Returns:
        Scalar float32 KL divergence tensor.
    """
    n_classes = int(student_log_probs.shape[-1])
    log_q = student_log_probs.float().reshape(-1, n_classes)
    p_t = teacher_probs.float().reshape(-1, n_classes).clamp(min=0.0)
    flat_targets = targets.to(torch.long).reshape(-1)
    teacher_sum = p_t.sum(dim=-1)
    valid_f = ((flat_targets != ignore_index) & (teacher_sum > 0.0)).float()
    p_t_scaled = p_t / teacher_sum.clamp(min=1e-12).unsqueeze(-1)
    log_p_t = torch.log(p_t_scaled.clamp(min=1e-12))
    kl_elem = torch.where(
        p_t_scaled > 0.0,
        p_t_scaled * (log_p_t - log_q),
        torch.zeros_like(p_t_scaled),
    )
    per_step = kl_elem.sum(dim=-1)
    return (per_step * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def selection_kd_kl(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 1.5,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute temperature-scaled masked KL divergence ``KL(p_teacher_T || p_student_T) * T^2``.

    Padded steps (``targets == ignore_index``) and rows with zero teacher mass
    (e.g. charts omitted from a partial teacher bundle) are masked out cleanly
    so they contribute zero loss and zero gradient.

    Args:
        student_logits: Student logits ``(..., 256)``.
        teacher_probs: Canonical/mirrored teacher probability distributions at
            ``T=1``, matching ``student_logits.shape``.
        targets: Int64 class targets matching ``student_logits.shape[:-1]``
            with ``ignore_index`` marking padded positions.
        temperature: Positive distillation softmax temperature ``T``.
        ignore_index: Target index excluded from the KL average.

    Returns:
        Scalar float32 temperature-scaled KL divergence tensor.

    Raises:
        ValueError: If ``temperature <= 0``.
    """
    temp = float(temperature)
    if temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    n_classes = int(student_logits.shape[-1])
    z_s = student_logits.float().reshape(-1, n_classes)
    if temp == 1.0:
        return selection_kd_kl_from_log_probs(
            nn_func.log_softmax(z_s, dim=-1),
            teacher_probs,
            targets,
            ignore_index=ignore_index,
        )
    p_t = teacher_probs.float().reshape(-1, n_classes).clamp(min=0.0)
    flat_targets = targets.to(torch.long).reshape(-1)
    teacher_sum = p_t.sum(dim=-1)
    valid_f = ((flat_targets != ignore_index) & (teacher_sum > 0.0)).float()

    log_q_t = nn_func.log_softmax(z_s / temp, dim=-1)
    powered = p_t.pow(1.0 / temp)
    p_t_scaled = powered / powered.sum(dim=-1, keepdim=True).clamp(min=1e-12)

    log_p_t = torch.log(p_t_scaled.clamp(min=1e-12))
    kl_elem = torch.where(
        p_t_scaled > 0.0,
        p_t_scaled * (log_p_t - log_q_t),
        torch.zeros_like(p_t_scaled),
    )
    per_step = kl_elem.sum(dim=-1) * (temp * temp)
    return (per_step * valid_f).sum() / valid_f.sum().clamp(min=1.0)
