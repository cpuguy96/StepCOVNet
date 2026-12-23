"""Fast-transition pad playability guards (rapid single-tap jacks & jump-overlaps).

Targets two Stage-2 pad-ergonomics failure modes that occur on rapid passages
(``dt < 180 ms``, i.e. faster than 167 BPM 8th notes):
1. **Fast single-tap jacks** (``0010 -> 0010`` at ``< 180 ms``), which fall
   below ``DEFAULT_STREAK_SOFT_START = 5`` and are ignored by
   :func:`apply_same_panel_streak_guard`.
2. **Fast tap<->jump overlaps** (``1000 -> 1001`` or ``0110 -> 0100`` at
   ``< 180 ms``), where a jump shares a panel with an immediately adjacent
   rapid step, forcing a fast single-foot jack into/out of a jump while
   disjoint jumps and clean alternating taps remain unpenalized.

Both guards use precomputed ``O(1)`` 256-class lookup tables, preserve exact
Klein-4 mirror equivariance (``L<->R`` and ``U<->D``), and default to ``0.0``
(bit-exact disabled) unless activated via :func:`fast_transition_guard_scope`.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Sequence

import numpy as np

from stepcovnet.stage2 import constants

__all__ = [
    "DEFAULT_FAST_TRANSITION_MAX_DT_SEC",
    "FastTransitionGuardConfig",
    "apply_fast_transition_guards",
    "apply_fast_transition_guards_inplace",
    "fast_transition_guard_scope",
    "get_active_fast_transition_guard",
    "validate_fast_transition_max_dt_sec",
    "validate_fast_transition_penalty",
]

DEFAULT_FAST_TRANSITION_MAX_DT_SEC: float = 0.180
_LOOKBACK_STEPS: int = 4

# Precomputed press masks (digits 1=tap, 2=hold-start; pure releases 3 are NOT presses).
_PRESS_DIGITS_MASK: np.ndarray = (constants.ARROW_TO_DIGITS == 1) | (
    constants.ARROW_TO_DIGITS == 2
)
_PRESS_COUNT: np.ndarray = np.sum(_PRESS_DIGITS_MASK, axis=-1)
_HAS_PRESS_MASK: np.ndarray = _PRESS_COUNT >= 1
_SINGLE_PRESS_MASK: np.ndarray = _PRESS_COUNT == 1

_PANEL_SINGLE_STEP_MASKS: tuple[np.ndarray, ...] = tuple(
    _SINGLE_PRESS_MASK & _PRESS_DIGITS_MASK[:, p] for p in range(constants.N_PANELS)
)
_SINGLE_STEP_PANEL: np.ndarray = np.full(constants.N_ARROW_CLASSES, -1, dtype=np.int8)
for _p_idx in range(constants.N_PANELS):
    _SINGLE_STEP_PANEL[_PANEL_SINGLE_STEP_MASKS[_p_idx]] = _p_idx


def _build_fast_jump_overlap_masks() -> np.ndarray:
    """Precompute ``(256, 256)`` boolean mask of jump-overlap targets per prev code.

    - If ``prev_code`` is a single press on panel ``p``, penalize jump actions
      (``IS_JUMP_CLASS``) that also press panel ``p``.
    - If ``prev_code`` is a jump/hand pressing panels ``P``, penalize any
      action that presses any panel in ``P`` (pure hold releases ``3`` are not
      presses and remain unpenalized).
    """
    n_cls = constants.N_ARROW_CLASSES
    table = np.zeros((n_cls, n_cls), dtype=bool)
    for prev_code in range(n_cls):
        n_prev = int(_PRESS_COUNT[prev_code])
        if n_prev == 0:
            continue
        prev_panels = _PRESS_DIGITS_MASK[prev_code]  # (4,)
        shares_panel = np.any(_PRESS_DIGITS_MASK & prev_panels[None, :], axis=-1)
        if n_prev == 1:
            table[prev_code] = constants.IS_JUMP_CLASS & shares_panel
        else:
            table[prev_code] = shares_panel
    return table


_FAST_JUMP_OVERLAP_MASKS: np.ndarray = _build_fast_jump_overlap_masks()


@dataclasses.dataclass(frozen=True)
class FastTransitionGuardConfig:
    """Active fast-transition Stage-2 pad playability guard configuration."""

    fast_jack_penalty: float = 0.0
    fast_jump_overlap_penalty: float = 0.0
    max_dt_sec: float = DEFAULT_FAST_TRANSITION_MAX_DT_SEC

    @property
    def is_active(self) -> bool:
        """Return True when either fast-transition penalty is positive."""
        return (
            float(self.fast_jack_penalty) > 0.0
            or float(self.fast_jump_overlap_penalty) > 0.0
        )


_INACTIVE_CONFIG = FastTransitionGuardConfig()

_ACTIVE_FAST_TRANSITION_GUARD: contextvars.ContextVar[FastTransitionGuardConfig] = (
    contextvars.ContextVar(
        "_ACTIVE_FAST_TRANSITION_GUARD",
        default=_INACTIVE_CONFIG,
    )
)


def validate_fast_transition_penalty(value: float, *, name: str) -> float:
    """Validate non-negative finite fast-transition logit penalty."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-bool float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be finite and >= 0.0, got {value!r}")
    return val


def validate_fast_transition_max_dt_sec(
    value: float, *, name: str = "max_dt_sec"
) -> float:
    """Validate strictly positive finite fast-transition gap threshold in seconds."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a non-bool float > 0.0, got {value!r}")
    dt = float(value)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"{name} must be finite and > 0.0, got {value!r}")
    return dt


def get_active_fast_transition_guard() -> FastTransitionGuardConfig:
    """Return the active :class:`FastTransitionGuardConfig` in this context."""
    return _ACTIVE_FAST_TRANSITION_GUARD.get()


@contextlib.contextmanager
def fast_transition_guard_scope(
    *,
    fast_jack_penalty: float = 0.0,
    fast_jump_overlap_penalty: float = 0.0,
    max_dt_sec: float = DEFAULT_FAST_TRANSITION_MAX_DT_SEC,
) -> Iterator[FastTransitionGuardConfig]:
    """Activate fast-transition Stage-2 playability guards within a ``with`` block."""
    fj = validate_fast_transition_penalty(
        fast_jack_penalty, name="selection_fast_jack_penalty"
    )
    fjo = validate_fast_transition_penalty(
        fast_jump_overlap_penalty, name="selection_fast_jump_overlap_penalty"
    )
    dt = validate_fast_transition_max_dt_sec(max_dt_sec, name="max_dt_sec")
    cfg = FastTransitionGuardConfig(
        fast_jack_penalty=fj,
        fast_jump_overlap_penalty=fjo,
        max_dt_sec=dt,
    )
    token = _ACTIVE_FAST_TRANSITION_GUARD.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_FAST_TRANSITION_GUARD.reset(token)


def _find_prev_active_press(
    generated: Sequence[int],
    times_sec: np.ndarray,
    t_idx: int,
    max_dt_sec: float,
) -> int | None:
    """Return the most recent pressed arrow code within ``(0, max_dt_sec)`` seconds."""
    n_avail = min(len(generated), t_idx)
    if n_avail <= 0 or t_idx >= int(times_sec.shape[0]):
        return None
    cur_t = float(times_sec[t_idx])
    lo = max(0, n_avail - _LOOKBACK_STEPS)
    for idx in range(n_avail - 1, lo - 1, -1):
        code = int(generated[idx])
        if 0 <= code < constants.N_ARROW_CLASSES and bool(_HAS_PRESS_MASK[code]):
            dt = cur_t - float(times_sec[idx])
            if 0.0 < dt < max_dt_sec:
                return code
            return None
    return None


def apply_fast_transition_guards_inplace(
    logits_row: np.ndarray,
    generated: Sequence[int],
    times_sec: np.ndarray | None,
    t_idx: int,
    *,
    fast_jack_penalty: float | None = None,
    fast_jump_overlap_penalty: float | None = None,
    max_dt_sec: float | None = None,
) -> None:
    """Apply active fast jack & fast jump-overlap logit penalties in place."""
    active = _ACTIVE_FAST_TRANSITION_GUARD.get()
    fj = (
        active.fast_jack_penalty
        if fast_jack_penalty is None
        else validate_fast_transition_penalty(
            fast_jack_penalty, name="fast_jack_penalty"
        )
    )
    fjo = (
        active.fast_jump_overlap_penalty
        if fast_jump_overlap_penalty is None
        else validate_fast_transition_penalty(
            fast_jump_overlap_penalty, name="fast_jump_overlap_penalty"
        )
    )
    dt_lim = (
        active.max_dt_sec
        if max_dt_sec is None
        else validate_fast_transition_max_dt_sec(max_dt_sec, name="max_dt_sec")
    )
    if (fj <= 0.0 and fjo <= 0.0) or times_sec is None or t_idx <= 0 or not generated:
        return
    prev_code = _find_prev_active_press(generated, times_sec, t_idx, dt_lim)
    if prev_code is None:
        return
    if fj > 0.0:
        prev_panel = int(_SINGLE_STEP_PANEL[prev_code])
        if prev_panel >= 0:
            logits_row[_PANEL_SINGLE_STEP_MASKS[prev_panel]] -= np.float32(fj)
    if fjo > 0.0:
        logits_row[_FAST_JUMP_OVERLAP_MASKS[prev_code]] -= np.float32(fjo)


def apply_fast_transition_guards(
    logits: np.ndarray,
    generated: Sequence[int],
    times_sec: np.ndarray | None,
    t_idx: int,
    *,
    fast_jack_penalty: float | None = None,
    fast_jump_overlap_penalty: float | None = None,
    max_dt_sec: float | None = None,
) -> np.ndarray:
    """Return copy of ``logits`` with fast jack & fast jump-overlap guards applied."""
    active = _ACTIVE_FAST_TRANSITION_GUARD.get()
    fj = (
        active.fast_jack_penalty
        if fast_jack_penalty is None
        else validate_fast_transition_penalty(
            fast_jack_penalty, name="fast_jack_penalty"
        )
    )
    fjo = (
        active.fast_jump_overlap_penalty
        if fast_jump_overlap_penalty is None
        else validate_fast_transition_penalty(
            fast_jump_overlap_penalty, name="fast_jump_overlap_penalty"
        )
    )
    dt_lim = (
        active.max_dt_sec
        if max_dt_sec is None
        else validate_fast_transition_max_dt_sec(max_dt_sec, name="max_dt_sec")
    )
    if (fj <= 0.0 and fjo <= 0.0) or times_sec is None or t_idx <= 0 or not generated:
        return logits
    prev_code = _find_prev_active_press(generated, times_sec, t_idx, dt_lim)
    if prev_code is None:
        return logits
    out = logits.copy()
    if fj > 0.0:
        prev_panel = int(_SINGLE_STEP_PANEL[prev_code])
        if prev_panel >= 0:
            out[_PANEL_SINGLE_STEP_MASKS[prev_panel]] -= np.float32(fj)
    if fjo > 0.0:
        out[_FAST_JUMP_OVERLAP_MASKS[prev_code]] -= np.float32(fjo)
    return out
