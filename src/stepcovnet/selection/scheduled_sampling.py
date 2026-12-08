"""Compile-safe scheduled sampling, vectorized cummax hold-state refresh, and history dropout."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet.selection import constants

_ARROW_DIGITS_PAD = np.zeros((constants.VOCAB_SIZE, constants.N_PANELS), dtype=np.int64)
_ARROW_DIGITS_PAD[: constants.N_ARROW_CLASSES] = constants.ARROW_TO_DIGITS
_ARROW_DIGITS_CPU = torch.from_numpy(_ARROW_DIGITS_PAD)
_ARROW_DIGITS_DEVICE_CACHE: dict[str, torch.Tensor] = {}


def scheduled_sampling_prob(
    epoch: int,
    target_prob: float,
    warmup_epochs: int,
) -> float:
    """Compute linearly warmed-up scheduled sampling probability for 0-based ``epoch``.

    Args:
        epoch: Zero-based epoch index.
        target_prob: Maximum replacement probability in ``[0, 1]``.
        warmup_epochs: Number of epochs for linear ramp (``0`` disables ramp).

    Returns:
        Effective scheduled sampling probability in ``[0, 1]``.
    """
    p = float(target_prob)
    if p <= 0.0:
        return 0.0
    warm = int(warmup_epochs)
    if warm <= 0:
        return p
    return p * min(1.0, float(epoch + 1) / float(warm))


def get_arrow_digits_table(device: torch.device) -> torch.Tensor:
    """Return cached ``(258, 4)`` base-4 panel-digit LUT on ``device``.

    Args:
        device: Target PyTorch device.

    Returns:
        Int64 tensor of shape ``(258, 4)`` mapping arrow codes ``0..255`` to
        panel states ``0..3`` and special tokens ``256..257`` to zeros.
    """
    if device.type == "cpu":
        return _ARROW_DIGITS_CPU
    key = str(device)
    cached = _ARROW_DIGITS_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    table = _ARROW_DIGITS_CPU.to(device)
    _ARROW_DIGITS_DEVICE_CACHE[key] = table
    _ARROW_DIGITS_DEVICE_CACHE[str(table.device)] = table
    return table


def compute_causal_hold_states_torch(
    prev_tokens: torch.Tensor,
    init_hold: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute causal 4-panel hold states ``(B, L, 4)`` via vectorized ``torch.cummax``.

    Matches :func:`stepcovnet.selection.hold_state.compute_causal_hold_states`
    bit-exact while remaining compile-safe and XLA-safe (zero ``.item()`` calls
    and zero Python loops).

    Args:
        prev_tokens: Previous-step token IDs ``(B, L)`` where ``prev_tokens[:, 1:]``
            holds placed/predicted arrow codes for steps ``0..L-2`` (or
            ``START_TOKEN_ID`` / ``BLANK_TOKEN_ID``).
        init_hold: Optional ``(B, 4)`` binary/float initial hold state active at
            window position ``t = 0`` (e.g. ``aux_t[:, 0, h_lo:h_hi]``). Defaults
            to zeros when ``None``.

    Returns:
        Float32 tensor of shape ``(B, L, 4)`` with binary hold state prior to
        each position in the window (zeroed at ``BLANK_TOKEN_ID`` positions).
    """
    b_sz = int(prev_tokens.shape[0])
    seq_len = int(prev_tokens.shape[1])
    h0 = (
        init_hold > 0.5
        if init_hold is not None
        else torch.zeros(
            (b_sz, constants.N_PANELS), dtype=torch.bool, device=prev_tokens.device
        )
    )
    valid_tok = (prev_tokens != constants.BLANK_TOKEN_ID).unsqueeze(-1)
    if seq_len <= 1:
        return (h0.unsqueeze(1) & valid_tok).to(dtype=torch.float32)

    digits_lut = get_arrow_digits_table(prev_tokens.device)
    tail_toks = prev_tokens[:, 1:].to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
    digits = digits_lut[tail_toks]
    is_start_tail = digits == 2
    is_end_tail = digits == 3

    idx = torch.arange(1, seq_len, device=prev_tokens.device, dtype=torch.int32).view(
        1, seq_len - 1, 1
    )
    start_0 = torch.where(h0, 0, -1).to(torch.int32).unsqueeze(1)
    end_0 = torch.full_like(start_0, -1)
    start_seq = torch.cat([start_0, torch.where(is_start_tail, idx, -1)], dim=1)
    end_seq = torch.cat([end_0, torch.where(is_end_tail, idx, -1)], dim=1)

    last_start, _ = torch.cummax(start_seq, dim=1)
    last_end, _ = torch.cummax(end_seq, dim=1)
    return ((last_start > last_end) & valid_tok).to(dtype=torch.float32)


def sample_gumbel_tokens(logits: torch.Tensor) -> torch.Tensor:
    """Sample categorical arrow tokens via static Gumbel-max (compile/XLA-safe).

    Args:
        logits: Unnormalized logits ``(..., 256)``.

    Returns:
        Int64 sampled token indices matching ``logits.shape[:-1]``.
    """
    u = torch.rand(logits.shape, dtype=torch.float32, device=logits.device)
    gumbel_logits = logits.float() - torch.log(-torch.log(u.clamp(1e-6, 1.0 - 1e-6)))
    return gumbel_logits.argmax(dim=-1)


def apply_scheduled_sampling_and_hold_refresh(
    logits_p1: torch.Tensor,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    *,
    eff_ss_p: float,
    is_ddcl: bool,
    is_itgpt: bool,
    hold_state_slice: tuple[int, int] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Mix Pass-1 Gumbel-sampled predictions into ``prev_t`` and refresh hold state.

    Args:
        logits_p1: Pass-1 logits ``(B, L, 256)`` or ``(B, K, 256)``.
        prev_t: Clean previous-token tensor ``(B, L)``.
        aux_t: Clean auxiliary feature tensor ``(B, L, A)``.
        step_aux_t: Clean decoder step-aux tensor ``(B, L, A)``.
        targets_t: Target class tensor ``(B, L)`` or ``(B, K)``.
        eff_ss_p: Scheduled sampling replacement probability in ``(0, 1]``.
        is_ddcl: True when running a DDCL model.
        is_itgpt: True when running an ITGPT/GLA/DeltaNet sequence model.
        hold_state_slice: Optional ``(lo, hi)`` slice of hold-state aux columns.

    Returns:
        Tuple ``(prev_ss, aux_ss, step_aux_ss, new_hold)`` with refreshed hold
        features written into ``step_aux_ss`` (and ``aux_ss`` for non-ITGPT
        families) before K4 mirroring.
    """
    pred_toks = sample_gumbel_tokens(logits_p1)
    ss_p = float(eff_ss_p)
    if not is_ddcl:
        seq_len = int(prev_t.shape[1])
        pred_shifted = prev_t.clone()
        if seq_len > 1:
            pred_shifted[:, 1:] = pred_toks[:, :-1]
        ss_mask = (
            (torch.rand(prev_t.shape, device=prev_t.device) < ss_p)
            & (prev_t != constants.START_TOKEN_ID)
            & (prev_t != constants.BLANK_TOKEN_ID)
        )
        ss_mask[:, 0] = False
        prev_ss = torch.where(ss_mask, pred_shifted, prev_t)
    elif targets_t.ndim == 2 and int(targets_t.shape[1]) > 1:
        k_tgt = int(targets_t.shape[1])
        ctx_len = int(prev_t.shape[1])
        tail_prev = prev_t[:, -k_tgt:]
        pred_tail = tail_prev.clone()
        pred_tail[:, 1:] = pred_toks[:, :-1]
        tail_mask = (
            (torch.rand(tail_prev.shape, device=prev_t.device) < ss_p)
            & (tail_prev != constants.START_TOKEN_ID)
            & (tail_prev != constants.BLANK_TOKEN_ID)
        )
        tail_mask[:, 0] = False
        new_tail = torch.where(tail_mask, pred_tail, tail_prev)
        prev_ss = (
            torch.cat([prev_t[:, :-k_tgt], new_tail], dim=1)
            if k_tgt < ctx_len
            else new_tail
        )
    else:
        prev_ss = prev_t

    init_hold = (
        aux_t[:, 0, hold_state_slice[0] : hold_state_slice[1]]
        if hold_state_slice is not None
        else None
    )
    new_hold = compute_causal_hold_states_torch(prev_ss, init_hold=init_hold)
    if hold_state_slice is not None:
        h_lo, h_hi = hold_state_slice
        step_aux_ss = step_aux_t.clone()
        step_aux_ss[:, :, h_lo:h_hi] = new_hold.to(step_aux_ss.dtype)
        if is_ddcl or not is_itgpt:
            if step_aux_t is aux_t:
                aux_ss = step_aux_ss
            else:
                aux_ss = aux_t.clone()
                aux_ss[:, :, h_lo:h_hi] = new_hold.to(aux_ss.dtype)
        else:
            aux_ss = aux_t
    else:
        aux_ss = aux_t
        step_aux_ss = step_aux_t
    return prev_ss, aux_ss, step_aux_ss, new_hold


def resolve_hold_prior(
    *,
    hold_seq: torch.Tensor | None,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    targets_t: torch.Tensor,
    is_ddcl: bool,
    hold_state_slice: tuple[int, int] | None,
) -> torch.Tensor:
    """Return detached causal hold-state prior aligned with ``targets_t``.

    Args:
        hold_seq: Optional precomputed ``(B, L, 4)`` hold tensor from SS refresh.
        prev_t: Previous-token tensor ``(B, L)``.
        aux_t: Auxiliary feature tensor ``(B, L, A)``.
        targets_t: Target class tensor ``(B, L)``, ``(B, K)``, or ``(B,)``.
        is_ddcl: True when training a DDCL model.
        hold_state_slice: Optional ``(lo, hi)`` slice of hold-state aux columns.

    Returns:
        Detached float tensor ``(B, L, 4)``, ``(B, K, 4)``, or ``(B, 4)``.
    """
    if hold_seq is None:
        if hold_state_slice is not None:
            h_lo, h_hi = hold_state_slice
            hold_seq = aux_t[:, :, h_lo:h_hi]
        else:
            hold_seq = compute_causal_hold_states_torch(prev_t)
    if is_ddcl:
        if targets_t.ndim == 2:
            return hold_seq[:, -int(targets_t.shape[1]) :, :].detach()
        return hold_seq[:, -1, :].detach()
    return hold_seq.detach()


def apply_itgpt_history_dropout(
    prev_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    motif_cand_kwargs: dict[str, torch.Tensor],
    *,
    history_dropout_max: float,
    history_dropout_warmup_steps: int,
    global_step: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Apply linearly ramped step-history dropout to decoder inputs.

    Args:
        prev_t: Previous-token tensor ``(B, L)``.
        step_aux_t: Decoder step-aux tensor ``(B, L, A)``.
        motif_cand_kwargs: Optional Motif v3 candidate tensors.
        history_dropout_max: Maximum drop probability in ``[0, 1]``.
        history_dropout_warmup_steps: Linear ramp optimizer steps.
        global_step: Current global optimizer step.

    Returns:
        Tuple ``(prev_out, step_aux_out, motif_cand_out)``.
    """
    warm = max(1, int(history_dropout_warmup_steps))
    drop_p = float(history_dropout_max) * min(1.0, float(global_step) / float(warm))
    if drop_p <= 0.0 or int(prev_t.shape[1]) <= 1:
        return prev_t, step_aux_t, motif_cand_kwargs
    drop_mask = torch.rand(prev_t.shape, device=prev_t.device) < drop_p
    drop_mask[:, 0] = False
    drop_mask = drop_mask & (prev_t != constants.START_TOKEN_ID)
    prev_out = prev_t.masked_fill(drop_mask, constants.START_TOKEN_ID)
    step_aux_out = step_aux_t.masked_fill(drop_mask.unsqueeze(-1), 0.0)
    if "motif_cand_feats" not in motif_cand_kwargs:
        return prev_out, step_aux_out, motif_cand_kwargs
    cand_out = dict(motif_cand_kwargs)
    cand_out["motif_cand_feats"] = motif_cand_kwargs["motif_cand_feats"].masked_fill(
        drop_mask[:, :, None, None], 0.0
    )
    cand_out["motif_cand_valid"] = motif_cand_kwargs["motif_cand_valid"] & (
        ~drop_mask.unsqueeze(-1)
    )
    return prev_out, step_aux_out, cand_out


__all__ = [
    "apply_itgpt_history_dropout",
    "apply_scheduled_sampling_and_hold_refresh",
    "compute_causal_hold_states_torch",
    "get_arrow_digits_table",
    "resolve_hold_prior",
    "sample_gumbel_tokens",
    "scheduled_sampling_prob",
]
