"""Context-aware stream-entry and downbeat jump loss upweighting for Stage-2 (#13)."""

from __future__ import annotations

import torch

from stepcovnet.stage2 import constants

STREAM_ENTRY_MIN_PREV_BEATS: float = 0.75
STREAM_ENTRY_MAX_NEXT_BEATS: float = 0.50
DOWNBEAT_PHASE_TOL: float = 0.08
DOWNBEAT_PHASE_HIGH: float = 1.0 - DOWNBEAT_PHASE_TOL
DENOM_CLAMP_MIN: float = 1.0

_IS_JUMP_DEVICE_CACHE: dict[str, torch.Tensor] = {}


def _get_is_jump_lut(device: torch.device) -> torch.Tensor:
    key = str(device)
    cached = _IS_JUMP_DEVICE_CACHE.get(key)
    if cached is not None:
        return cached
    lut = torch.as_tensor(constants.IS_JUMP_CLASS, dtype=torch.bool, device=device)
    _IS_JUMP_DEVICE_CACHE[key] = lut
    _IS_JUMP_DEVICE_CACHE[str(lut.device)] = lut
    return lut


def compute_stage2_jump_context_bonus(
    targets: torch.Tensor,
    aux: torch.Tensor,
    *,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
    use_beat_phase: bool = True,
) -> torch.Tensor:
    """Return additive per-token bonus weight ``>= 0`` on stream-entry / downbeat jumps.

    Args:
        targets: Integer target tensor of shape ``(B, T)`` with ``-100`` ignore index.
        aux: Float auxiliary tensor of shape ``(B, T, F)`` with ``dt_prev_b`` at
            col ``0``, ``dt_next_b`` at col ``1``, and optional ``beat_phase`` at col ``2``.
        stream_entry_jump_weight: Additive bonus for jumps entering a fast stream.
        downbeat_jump_weight: Additive bonus for jumps near beat/downbeat phase ``0``.
        use_beat_phase: Whether ``aux[..., 2]`` encodes ``beat_phase``.

    Returns:
        Float32 tensor of shape ``(B, T)`` holding per-token additive jump CE weights.
    """
    valid = targets >= 0
    safe_t = targets.clamp(0, constants.N_ARROW_CLASSES - 1).to(torch.long)
    is_jmp = (_get_is_jump_lut(targets.device)[safe_t] & valid).to(torch.float32)

    dt_prev_b = aux[..., 0].float()
    dt_next_b = aux[..., 1].float()
    is_stream_entry = (
        (dt_prev_b >= STREAM_ENTRY_MIN_PREV_BEATS)
        & (dt_next_b > 0.0)
        & (dt_next_b <= STREAM_ENTRY_MAX_NEXT_BEATS)
    ).to(torch.float32)

    bonus = float(stream_entry_jump_weight) * is_stream_entry
    db_w = float(downbeat_jump_weight)
    if db_w > 0.0 and use_beat_phase and int(aux.shape[-1]) > 2:
        bp = aux[..., 2].float()
        is_downbeat = ((bp <= DOWNBEAT_PHASE_TOL) | (bp >= DOWNBEAT_PHASE_HIGH)).to(
            torch.float32
        )
        bonus = bonus + db_w * is_downbeat
    return is_jmp * bonus


def jump_context_bonus_ce_from_log_probs(
    log_probs_flat: torch.Tensor,
    targets: torch.Tensor,
    aux: torch.Tensor,
    *,
    stream_entry_jump_weight: float,
    downbeat_jump_weight: float,
    use_beat_phase: bool = True,
) -> torch.Tensor:
    """Compute additive jump-context CE bonus ``sum(bonus * NLL) / |valid|``."""
    valid = targets >= 0
    safe_t = targets.reshape(-1).clamp(0, constants.N_ARROW_CLASSES - 1).to(torch.long)
    nll = (
        -log_probs_flat.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1).reshape_as(targets)
    )
    bonus = compute_stage2_jump_context_bonus(
        targets,
        aux,
        stream_entry_jump_weight=stream_entry_jump_weight,
        downbeat_jump_weight=downbeat_jump_weight,
        use_beat_phase=use_beat_phase,
    )
    denom = valid.to(torch.float32).sum().clamp_min(DENOM_CLAMP_MIN)
    return (nll.float() * bonus).sum() / denom


__all__ = [
    "DENOM_CLAMP_MIN",
    "DOWNBEAT_PHASE_HIGH",
    "DOWNBEAT_PHASE_TOL",
    "STREAM_ENTRY_MAX_NEXT_BEATS",
    "STREAM_ENTRY_MIN_PREV_BEATS",
    "compute_stage2_jump_context_bonus",
    "jump_context_bonus_ce_from_log_probs",
]
