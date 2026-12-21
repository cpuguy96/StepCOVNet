"""Compile-safe sequence-level tap-only hold-history dropout for Stage-2 decoders."""

from __future__ import annotations

import numpy as np
import torch

from stepcovnet.stage2 import constants

_PANEL_BASE4_WEIGHTS = np.array([64, 16, 4, 1], dtype=np.int64)


def _build_hold_tables_np() -> tuple[np.ndarray, np.ndarray]:
    """Build static hold-to-tap lookup tables for tap-only history dropout.

    Maps each arrow code ``0..255`` by converting ``HoldStart`` digits (``2``)
    to taps (``1``) and clearing ``HoldEnd`` digits (``3``) to ``0``; pure
    ``HoldEnd`` codes that collapse to ``0000`` map to ``START_TOKEN_ID``.

    Returns:
        Tuple ``(hold_to_tap_pad, pure_he_mask_pad)`` of shape ``(258,)``.
    """
    digits = constants.ARROW_TO_DIGITS.copy()
    mapped_digits = np.where(digits == 2, 1, np.where(digits == 3, 0, digits))
    new_codes = mapped_digits @ _PANEL_BASE4_WEIGHTS
    pure_he_256 = (np.any(digits == 3, axis=-1)) & (new_codes == 0)
    new_codes = np.where(pure_he_256, constants.START_TOKEN_ID, new_codes)

    hold_to_tap_pad = np.arange(constants.VOCAB_SIZE, dtype=np.int64)
    hold_to_tap_pad[: constants.N_ARROW_CLASSES] = new_codes
    pure_he_pad = np.zeros((constants.VOCAB_SIZE,), dtype=np.bool_)
    pure_he_pad[: constants.N_ARROW_CLASSES] = pure_he_256
    return hold_to_tap_pad, pure_he_pad


_HOLD_TO_TAP_NP, _PURE_HE_MASK_NP = _build_hold_tables_np()
_HOLD_TABLES_CPU = (
    torch.from_numpy(_HOLD_TO_TAP_NP),
    torch.from_numpy(_PURE_HE_MASK_NP),
)
_HOLD_TABLES_DEVICE_CACHE: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}


def get_hold_tables(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached ``(hold_to_tap, pure_he_mask)`` hold tables on ``device``."""
    if device.type == "cpu":
        return _HOLD_TABLES_CPU
    key = str(device)
    cached = _HOLD_TABLES_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    tables = (
        _HOLD_TABLES_CPU[0].to(device),
        _HOLD_TABLES_CPU[1].to(device),
    )
    _HOLD_TABLES_DEVICE_CACHE[key] = tables
    _HOLD_TABLES_DEVICE_CACHE[str(tables[0].device)] = tables
    return tables


def apply_hold_history_dropout(
    prev_t: torch.Tensor,
    step_aux_t: torch.Tensor,
    motif_cand_kwargs: dict[str, torch.Tensor],
    targets_t: torch.Tensor,
    *,
    hold_history_dropout_prob: float,
    compute_hold_states_fn,
    hold_state_slice: tuple[int, int] | None = None,
    hold_dur_targets_t: torch.Tensor | None = None,
    hold_prior_t: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    dict[str, torch.Tensor],
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Apply sequence-level tap-only hold-history dropout with legal target masking.

    For a random Bernoulli fraction ``hold_history_dropout_prob`` of sequences,
    replaces all past hold tokens in ``prev_t[:, 1:]`` with taps (``2 -> 1``) or
    masked releases (``3 -> 0``, pure ``HoldEnd`` -> ``START_TOKEN_ID``), clears
    initial hold state for those sequences, refreshes ``hold_state_slice`` (and
    optional ``hold_prior_t``), and sets ``targets_t`` / ``hold_dur_targets_t``
    to ``-100`` strictly on steps whose active 4-panel hold state changed.
    Non-overlapped ``HoldStart`` targets remain supervised against tap-only history.
    """
    hdrop_p = float(hold_history_dropout_prob)
    if hdrop_p <= 0.0 or int(prev_t.shape[1]) <= 0:
        return (
            prev_t,
            step_aux_t,
            motif_cand_kwargs,
            targets_t,
            hold_dur_targets_t,
            hold_prior_t,
        )

    hold_to_tap, pure_he_mask = get_hold_tables(prev_t.device)
    bsz = int(prev_t.shape[0])
    seq_drop = torch.rand((bsz, 1), device=prev_t.device) < hdrop_p
    seq_drop_3d = seq_drop.unsqueeze(-1)

    init_hold = (
        step_aux_t[:, 0, hold_state_slice[0] : hold_state_slice[1]]
        if hold_state_slice is not None
        else torch.zeros((bsz, constants.N_PANELS), device=prev_t.device)
    )
    orig_hold = compute_hold_states_fn(prev_t, init_hold=init_hold)

    prev_safe = prev_t.clamp(0, constants.VOCAB_SIZE - 1).to(torch.long)
    mapped_prev = hold_to_tap[prev_safe].to(dtype=prev_t.dtype)
    drop_pos = seq_drop.expand_as(prev_t).clone()
    drop_pos[:, 0] = False
    prev_out = torch.where(drop_pos, mapped_prev, prev_t)

    new_init_hold = torch.where(
        seq_drop.to(dtype=torch.bool), torch.zeros_like(init_hold), init_hold
    )
    new_hold = compute_hold_states_fn(prev_out, init_hold=new_init_hold)

    pure_he_zero = drop_pos & pure_he_mask[prev_safe]
    step_aux_out = step_aux_t.clone()
    if hold_state_slice is not None:
        h_lo, h_hi = hold_state_slice
        step_aux_out[:, :, h_lo:h_hi] = torch.where(
            seq_drop_3d,
            new_hold.to(step_aux_out.dtype),
            step_aux_t[:, :, h_lo:h_hi],
        )
    step_aux_out = step_aux_out.masked_fill(pure_he_zero.unsqueeze(-1), 0.0)

    cand_out = motif_cand_kwargs
    if "motif_cand_feats" in cand_out:
        cand_out = dict(cand_out)
        cand_out["motif_cand_feats"] = cand_out["motif_cand_feats"].masked_fill(
            pure_he_zero[:, :, None, None], 0.0
        )
        cand_out["motif_cand_valid"] = cand_out["motif_cand_valid"] & (
            ~pure_he_zero.unsqueeze(-1)
        )

    step_mismatch = seq_drop & (((orig_hold > 0.5) != (new_hold > 0.5)).any(dim=-1))
    targets_out = torch.where(
        step_mismatch, torch.full_like(targets_t, -100), targets_t
    )
    hold_dur_out = (
        torch.where(
            step_mismatch,
            torch.full_like(hold_dur_targets_t, -100),
            hold_dur_targets_t,
        )
        if hold_dur_targets_t is not None
        else None
    )
    hold_prior_out = (
        torch.where(
            seq_drop_3d,
            new_hold.to(dtype=hold_prior_t.dtype).detach(),
            hold_prior_t,
        )
        if hold_prior_t is not None
        else None
    )
    return (
        prev_out,
        step_aux_out,
        cand_out,
        targets_out,
        hold_dur_out,
        hold_prior_out,
    )


__all__ = [
    "apply_hold_history_dropout",
    "get_hold_tables",
]
