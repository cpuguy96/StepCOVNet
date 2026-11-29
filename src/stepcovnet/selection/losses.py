"""Losses and ProphetNet ramping curriculum for Stage-2 step selection."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch.nn import functional as nn_func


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


def selection_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute masked categorical cross-entropy over 256 arrow classes.

    Args:
        logits: Float tensor of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        label_smoothing: Optional smoothing factor in ``[0, 1)``.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 cross-entropy tensor.
    """
    n_classes = int(logits.shape[-1])
    flat_logits = logits.float().reshape(-1, n_classes)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_targets = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    per_step = nn_func.cross_entropy(
        flat_logits,
        safe_targets,
        reduction="none",
        label_smoothing=float(label_smoothing),
    )
    return (per_step * valid_f).sum() / valid_f.sum().clamp(min=1.0)


def compute_selection_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    future_logits: Sequence[torch.Tensor] | None = None,
    horizon_weights: Sequence[float] | None = None,
    vq_loss: torch.Tensor | None = None,
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute total selection loss alongside pure step-0 cross-entropy.

    Always returns ``(total_loss, step0_ce_loss)`` so step-0 cross-entropy
    and perplexity remain strictly comparable across DDC, DDCL, and ITGPT
    regardless of ProphetNet horizons or RVQ commitment terms.

    Args:
        logits: Current-step logits ``(B, L, 256)`` or ``(B, 256)``.
        targets: Target class indices ``(B, L)`` or ``(B,)``.
        future_logits: Optional list of future-horizon logits
            ``[head_1, head_2, ...]`` each shaped ``(B, L, 256)`` predicting
            ``targets[:, k:]`` from hidden state ``[:, :-k]``.
        horizon_weights: Optional weights aligned with ``[step0, *future_logits]``.
        vq_loss: Optional scalar RVQ codebook + commitment loss.
        label_smoothing: Optional cross-entropy label smoothing.
        ignore_index: Padding target value ignored by CE.

    Returns:
        Tuple ``(total_loss, step0_ce_loss)``.
    """
    step0_loss = selection_cross_entropy(
        logits,
        targets,
        label_smoothing=label_smoothing,
        ignore_index=ignore_index,
    )
    w0 = float(horizon_weights[0]) if horizon_weights else 1.0
    total = step0_loss * w0

    if future_logits and logits.ndim == 3:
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
            shifted_targets = targets[:, offset_idx:]
            fut_ce = selection_cross_entropy(
                shifted_logits,
                shifted_targets,
                label_smoothing=label_smoothing,
                ignore_index=ignore_index,
            )
            total = total + w_k * fut_ce

    if vq_loss is not None:
        total = total + vq_loss.float()

    return total, step0_loss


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
    flat_targets = targets.to(torch.long).reshape(-1)
    valid_f = (flat_targets != ignore_index).float()
    log_p1 = nn_func.log_softmax(z1, dim=-1)
    log_p2 = nn_func.log_softmax(z2, dim=-1)
    p1 = log_p1.exp()
    p2 = log_p2.exp()
    kl = 0.5 * (
        torch.sum(p1 * (log_p1 - log_p2), dim=-1)
        + torch.sum(p2 * (log_p2 - log_p1), dim=-1)
    )
    return (kl * valid_f).sum() / valid_f.sum().clamp(min=1.0)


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
    flat_logits = logits.float().reshape(-1, n_classes)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_t = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    log_probs_4d = nn_func.log_softmax(flat_logits, dim=-1).reshape(-1, 4, 4, 4, 4)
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
