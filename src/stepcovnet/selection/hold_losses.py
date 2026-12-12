"""Fused 4-panel hold-legality and active hold-end release losses."""

from __future__ import annotations

import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants

_PANEL_OTHER_DIMS: tuple[tuple[int, int, int], ...] = (
    (2, 3, 4),
    (1, 3, 4),
    (1, 2, 4),
    (1, 2, 3),
)


def compute_panel_log_probs_and_targets(
    log_probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute marginal 4-panel log-probs ``(N, 4, 4)``, panel targets, and valid mask.

    Args:
        log_probs: Float32 256-class log-probabilities ``(..., 256)``.
        targets: Int64 class targets matching ``log_probs.shape[:-1]`` with
            ``ignore_index`` marking padded positions.
        ignore_index: Target index excluded from losses.

    Returns:
        Tuple ``(panel_lp, panel_targets, valid_f)`` with shapes
        ``(N, 4, 4)``, ``(N, 4)``, and ``(N,)``.
    """
    flat_log_probs = log_probs.float().reshape(-1, constants.N_ARROW_CLASSES)
    flat_targets = targets.to(torch.long).reshape(-1)
    valid = flat_targets != ignore_index
    valid_f = valid.float()
    safe_t = torch.where(valid, flat_targets, torch.zeros_like(flat_targets))
    log_probs_4d = flat_log_probs.reshape(
        -1,
        constants.N_PANEL_STATES,
        constants.N_PANEL_STATES,
        constants.N_PANEL_STATES,
        constants.N_PANEL_STATES,
    )
    panel_lp = torch.stack(
        [torch.logsumexp(log_probs_4d, dim=dims) for dims in _PANEL_OTHER_DIMS],
        dim=1,
    )
    panel_targets = torch.stack(
        [
            torch.div(safe_t, 64, rounding_mode="floor") % 4,
            torch.div(safe_t, 16, rounding_mode="floor") % 4,
            torch.div(safe_t, 4, rounding_mode="floor") % 4,
            safe_t % 4,
        ],
        dim=-1,
    )
    return panel_lp, panel_targets, valid_f


def selection_panel_marginal_ce_from_panel_lp(
    panel_lp: torch.Tensor,
    panel_targets: torch.Tensor,
    valid_f: torch.Tensor,
) -> torch.Tensor:
    """Compute marginal 4-panel quaternary CE from precomputed ``panel_lp``.

    Args:
        panel_lp: Marginal 4-panel log-probabilities ``(N, 4, 4)``.
        panel_targets: Int64 panel state targets ``(N, 4)`` in ``0..3``.
        valid_f: Float32 step validity mask ``(N,)``.

    Returns:
        Scalar float32 marginal 4-panel cross-entropy tensor.
    """
    nll = -panel_lp.gather(-1, panel_targets.unsqueeze(-1)).squeeze(-1)
    denom = valid_f.sum().clamp(min=1.0)
    return (nll.mean(dim=-1) * valid_f).sum() / denom


def selection_hold_legality_loss_from_panel_lp(
    panel_lp: torch.Tensor,
    hold_prior: torch.Tensor,
    valid_f: torch.Tensor,
) -> torch.Tensor:
    """Compute masked 4-panel hold-state legality NLL from ``panel_lp``.

    Penalizes illegal panel transitions given causal ``hold_prior`` ``(..., 4)``:
    when ``hold_prior > 0.5``, states ``{1, 2}`` (tap / hold-start) are illegal;
    when ``hold_prior <= 0.5``, state ``{3}`` (release) is illegal. Minimizes
    ``-log(clamp(sum_{legal} exp(panel_lp), 1e-6))`` over valid steps.

    Args:
        panel_lp: Marginal 4-panel log-probabilities ``(N, 4, 4)``.
        hold_prior: Binary/float causal hold state prior ``(..., 4)``.
        valid_f: Float32 step validity mask ``(N,)``.

    Returns:
        Scalar float32 hold-legality loss tensor.
    """
    holding = hold_prior.reshape(-1, constants.N_PANELS) > 0.5
    panel_probs = panel_lp.exp()
    p_legal_hold = panel_probs[..., 0] + panel_probs[..., 3]
    p_legal_free = panel_probs[..., 0] + panel_probs[..., 1] + panel_probs[..., 2]
    p_legal = torch.where(holding, p_legal_hold, p_legal_free)
    legal_nll = -torch.log(p_legal.clamp(min=1e-6))
    denom = valid_f.sum().clamp(min=1.0)
    return (legal_nll.mean(dim=-1) * valid_f).sum() / denom


def selection_hold_end_active_loss_from_panel_lp(
    panel_lp: torch.Tensor,
    panel_targets: torch.Tensor,
    hold_prior: torch.Tensor,
    valid_f: torch.Tensor,
    *,
    pos_weight: float = 1.0,
) -> torch.Tensor:
    """Compute active-hold 2-way release CE from ``panel_lp``.

    Masked strictly to ``(hold_prior > 0.5) & valid``, evaluates binary CE
    between ``panel_lp[..., 3]`` (release) vs ``panel_lp[..., 0]`` (continue)
    against ``(panel_targets == 3)`` with positive-class weight ``pos_weight``.

    Args:
        panel_lp: Marginal 4-panel log-probabilities ``(N, 4, 4)``.
        panel_targets: Int64 panel state targets ``(N, 4)`` in ``0..3``.
        hold_prior: Binary/float causal hold state prior ``(..., 4)``.
        valid_f: Float32 step validity mask ``(N,)``.
        pos_weight: Positive-class multiplier ``> 0`` for release targets.

    Returns:
        Scalar float32 active-hold release CE tensor (``0.0`` when inactive).

    Raises:
        ValueError: If ``pos_weight <= 0``.
    """
    pos_w = float(pos_weight)
    if pos_w <= 0.0:
        raise ValueError(f"pos_weight must be > 0, got {pos_weight}")
    holding = hold_prior.reshape(-1, constants.N_PANELS) > 0.5
    active_mask = (holding & (valid_f > 0.5).unsqueeze(-1)).to(dtype=torch.float32)
    logit_diff = panel_lp[..., 3] - panel_lp[..., 0]
    is_release = (panel_targets == 3).to(dtype=torch.float32)
    per_panel = pos_w * is_release * nn_func.softplus(-logit_diff) + (
        1.0 - is_release
    ) * nn_func.softplus(logit_diff)
    denom = active_mask.sum().clamp(min=1.0)
    return (per_panel * active_mask).sum() / denom


def selection_hold_legality_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    hold_prior: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute 4-panel hold-state legality NLL directly from 256-way logits.

    Args:
        logits: Step-0 logits of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]``.
        hold_prior: Causal hold state prior ``(..., 4)``.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 hold-legality loss tensor.
    """
    n_classes = int(logits.shape[-1])
    log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)
    panel_lp, _panel_targets, valid_f = compute_panel_log_probs_and_targets(
        log_probs, targets, ignore_index=ignore_index
    )
    return selection_hold_legality_loss_from_panel_lp(panel_lp, hold_prior, valid_f)


def selection_hold_end_active_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    hold_prior: torch.Tensor,
    *,
    pos_weight: float = 1.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute active-hold release 2-way CE directly from 256-way logits.

    Args:
        logits: Step-0 logits of shape ``(..., 256)``.
        targets: Int64 class targets matching ``logits.shape[:-1]``.
        hold_prior: Causal hold state prior ``(..., 4)``.
        pos_weight: Positive-class multiplier ``> 0`` for release targets.
        ignore_index: Target index excluded from the loss.

    Returns:
        Scalar float32 active-hold release CE tensor.
    """
    n_classes = int(logits.shape[-1])
    log_probs = nn_func.log_softmax(logits.float().reshape(-1, n_classes), dim=-1)
    panel_lp, panel_targets, valid_f = compute_panel_log_probs_and_targets(
        log_probs, targets, ignore_index=ignore_index
    )
    return selection_hold_end_active_loss_from_panel_lp(
        panel_lp, panel_targets, hold_prior, valid_f, pos_weight=pos_weight
    )


def add_panel_aux_and_hold_losses(
    t_loss: torch.Tensor,
    log_probs: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    panel_aux_w: float,
    hold_prior_t: torch.Tensor | None,
    hold_legal_w: float,
    hold_end_active_w: float,
    hold_end_pos_w: float,
) -> torch.Tensor:
    """Add weighted 4-panel marginal CE, hold-legality, and active-release terms.

    Computes ``panel_lp`` via four ``torch.logsumexp`` marginals at most once
    and reuses it across all active panel-level losses.

    Args:
        t_loss: Running scalar loss tensor.
        log_probs: Precomputed 256-way log-probabilities ``(N, 256)``.
        targets_t: Ground-truth class targets matching ``logits.shape[:-1]``.
        panel_aux_w: Weight on marginal 4-panel quaternary CE.
        hold_prior_t: Optional causal hold-state prior ``(..., 4)``.
        hold_legal_w: Weight on 4-panel hold-state legality NLL.
        hold_end_active_w: Weight on active-hold release 2-way CE.
        hold_end_pos_w: Positive-class weight for release targets.

    Returns:
        Updated scalar float32 loss tensor.
    """
    need_legal = hold_legal_w > 0.0 and hold_prior_t is not None
    need_end = hold_end_active_w > 0.0 and hold_prior_t is not None
    if panel_aux_w <= 0.0 and not need_legal and not need_end:
        return t_loss
    panel_lp, panel_targets, valid_f = compute_panel_log_probs_and_targets(
        log_probs, targets_t
    )
    if panel_aux_w > 0.0:
        t_loss = t_loss + panel_aux_w * selection_panel_marginal_ce_from_panel_lp(
            panel_lp, panel_targets, valid_f
        )
    if need_legal:
        assert hold_prior_t is not None
        t_loss = t_loss + hold_legal_w * selection_hold_legality_loss_from_panel_lp(
            panel_lp, hold_prior_t, valid_f
        )
    if need_end:
        assert hold_prior_t is not None
        t_loss = (
            t_loss
            + hold_end_active_w
            * selection_hold_end_active_loss_from_panel_lp(
                panel_lp,
                panel_targets,
                hold_prior_t,
                valid_f,
                pos_weight=hold_end_pos_w,
            )
        )
    return t_loss


def selection_roll_bce_loss(
    roll_logits: torch.Tensor,
    targets: torch.Tensor,
    roll_targets: torch.Tensor,
    *,
    pos_weight: float = 4.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute masked per-panel BCE loss for roll heads strictly on sustain starts.

    Supervises only valid panels whose target digit is ``2`` (hold/roll head),
    distinguishing holds (``roll_targets == 0``) from rolls
    (``roll_targets == 1``) with positive-class multiplier ``pos_weight``.
    Pure static-shape tensor math (CPU/CUDA/TPU XLA & ``torch.compile`` safe).

    Args:
        roll_logits: Per-panel roll logits of shape ``(..., 4)``.
        targets: Target 256-class arrow codes of shape ``(...)`` with
            ``ignore_index`` on padded steps.
        roll_targets: Float binary targets of shape ``(..., 4)`` in ``{0, 1}``.
        pos_weight: Positive-class multiplier ``> 0`` for roll panels.
        ignore_index: Padded target sentinel to exclude from loss.

    Returns:
        Scalar float32 masked roll BCE loss (``0.0`` when no sustain starts).

    Raises:
        ValueError: If ``pos_weight <= 0``.
    """
    pos_w = float(pos_weight)
    if pos_w <= 0.0:
        raise ValueError(f"pos_weight must be > 0, got {pos_weight}")
    flat_logits = roll_logits.float().reshape(-1, constants.N_PANELS)
    flat_targets = targets.reshape(-1)
    flat_roll = roll_targets.float().reshape(-1, constants.N_PANELS)

    valid_step = flat_targets != int(ignore_index)
    safe_targets = torch.where(valid_step, flat_targets, torch.zeros_like(flat_targets))
    # Extract base-4 panel digits (L, D, U, R) without host/device LUT transfer.
    d0 = (safe_targets // 64) % 4
    d1 = (safe_targets // 16) % 4
    d2 = (safe_targets // 4) % 4
    d3 = safe_targets % 4
    panel_digits = torch.stack((d0, d1, d2, d3), dim=-1)

    sustain_mask = ((panel_digits == 2) & valid_step.unsqueeze(-1)).to(
        dtype=torch.float32
    )
    per_panel = pos_w * flat_roll * nn_func.softplus(-flat_logits) + (
        1.0 - flat_roll
    ) * nn_func.softplus(flat_logits)
    denom = sustain_mask.sum().clamp(min=1.0)
    return (per_panel * sustain_mask).sum() / denom


__all__ = [
    "add_panel_aux_and_hold_losses",
    "compute_panel_log_probs_and_targets",
    "selection_hold_end_active_loss",
    "selection_hold_end_active_loss_from_panel_lp",
    "selection_hold_legality_loss",
    "selection_hold_legality_loss_from_panel_lp",
    "selection_panel_marginal_ce_from_panel_lp",
    "selection_roll_bce_loss",
]
