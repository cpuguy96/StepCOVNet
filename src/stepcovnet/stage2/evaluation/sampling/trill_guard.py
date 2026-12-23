"""Klein-4 equivariant 2-panel alternating trill damping guard for Stage-2 decoding.

Targets robotic long 2-panel alternating single-tap trills
(``A -> B -> A -> B -> ...`` with distinct pure single-tap panels ``A != B``)
without penalizing short natural 2- to 4-step alternations, jumps, holds, or
same-panel jacks (which are governed by ``streak_penalty`` and
``fast_transition_guard_scope``).

When a trailing pure single-tap alternating run reaches ``run_len >= min_run``
(default ``4``, so the 5th alternating tap is the first damped step), subtracts
a bounded progressive logit penalty
``min(max_penalty, penalty * (run_len - min_run + 1))`` strictly from the
single-tap arrow code ``A`` that would extend the trill.

Preserves exact Klein-4 mirror equivariance (``L<->R`` and ``U<->D``) and
defaults to ``0.0`` (bit-exact no-op) unless activated via
:func:`trill_guard_scope` or an explicit positive ``penalty``.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Sequence

import numpy as np

from stepcovnet.stage2 import constants

DEFAULT_TRILL_PENALTY: float = 0.0
DEFAULT_TRILL_MIN_RUN: int = 4
DEFAULT_TRILL_MAX_PENALTY: float = 6.0

_IS_SINGLE_TAP: np.ndarray = constants.IS_SINGLE_TAP_CLASS


def validate_trill_penalty(value: float) -> float:
    """Validate that ``trill_penalty`` is finite and non-negative.

    Args:
        value: Per-step progressive logit penalty strength.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"trill_penalty must be a finite float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"trill_penalty must be finite and >= 0.0, got {value!r}")
    return val


def validate_trill_min_run(min_run: int) -> int:
    """Validate that ``trill_min_run`` is an integer ``>= 2``.

    Args:
        min_run: Minimum trailing alternating single-tap steps before damping
            the next continuation step.

    Returns:
        Validated integer ``>= 2``.

    Raises:
        ValueError: If ``min_run`` is a ``bool``, non-integer, or ``< 2``.
    """
    if isinstance(min_run, bool) or not isinstance(min_run, (int, np.integer)):
        raise ValueError(f"trill_min_run must be an integer >= 2, got {min_run!r}")
    val = int(min_run)
    if val < 2:
        raise ValueError(f"trill_min_run must be >= 2, got {min_run!r}")
    return val


def validate_trill_max_penalty(value: float) -> float:
    """Validate that ``trill_max_penalty`` is finite and non-negative.

    Args:
        value: Maximum capped logit penalty applied to a trill continuation.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"trill_max_penalty must be a finite float >= 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"trill_max_penalty must be finite and >= 0.0, got {value!r}")
    return val


@dataclasses.dataclass(frozen=True)
class TrillGuardConfig:
    """Active 2-panel alternating trill damping configuration."""

    penalty: float = DEFAULT_TRILL_PENALTY
    min_run: int = DEFAULT_TRILL_MIN_RUN
    max_penalty: float = DEFAULT_TRILL_MAX_PENALTY

    @property
    def is_active(self) -> bool:
        """Return True when both ``penalty`` and ``max_penalty`` are positive."""
        return float(self.penalty) > 0.0 and float(self.max_penalty) > 0.0


_INACTIVE_CONFIG = TrillGuardConfig()

_ACTIVE_TRILL_GUARD: contextvars.ContextVar[TrillGuardConfig] = contextvars.ContextVar(
    "_ACTIVE_TRILL_GUARD", default=_INACTIVE_CONFIG
)


def get_active_trill_guard() -> TrillGuardConfig:
    """Return the active :class:`TrillGuardConfig` in this context."""
    return _ACTIVE_TRILL_GUARD.get()


@contextlib.contextmanager
def trill_guard_scope(
    *,
    penalty: float = DEFAULT_TRILL_PENALTY,
    min_run: int = DEFAULT_TRILL_MIN_RUN,
    max_penalty: float = DEFAULT_TRILL_MAX_PENALTY,
) -> Iterator[TrillGuardConfig]:
    """Activate the 2-panel alternating trill damping guard within a ``with`` block."""
    pen = validate_trill_penalty(penalty)
    m_run = validate_trill_min_run(min_run)
    max_pen = validate_trill_max_penalty(max_penalty)
    cfg = TrillGuardConfig(penalty=pen, min_run=m_run, max_penalty=max_pen)
    token = _ACTIVE_TRILL_GUARD.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_TRILL_GUARD.reset(token)


def detect_alternating_trill_continuation(
    generated: Sequence[int],
    *,
    min_run: int = DEFAULT_TRILL_MIN_RUN,
) -> tuple[int, int] | None:
    """Detect a trailing pure single-tap 2-panel alternating trill.

    Scans backward from the end of ``generated`` for strictly alternating
    distinct pure single-panel tap codes ``A, B, A, B, ...`` (``A != B``,
    ``constants.IS_SINGLE_TAP_CLASS``).

    Args:
        generated: Previously emitted Stage-2 arrow codes.
        min_run: Minimum trailing alternating run length (``>= 2``) required
            to return a continuation hit.

    Returns:
        ``(next_trill_code, run_len)`` where ``next_trill_code`` is the
        single-tap code that would extend the alternating trill and ``run_len``
        is the exact trailing alternating run length ``>= min_run``, or
        ``None`` when no qualifying trailing trill is present.
    """
    m_run = validate_trill_min_run(min_run)
    n = len(generated)
    if n < m_run:
        return None
    last_c = int(generated[n - 1])
    prev_c = int(generated[n - 2])
    if (
        not (0 <= last_c < constants.N_ARROW_CLASSES)
        or not (0 <= prev_c < constants.N_ARROW_CLASSES)
        or last_c == prev_c
        or not bool(_IS_SINGLE_TAP[last_c])
        or not bool(_IS_SINGLE_TAP[prev_c])
    ):
        return None
    run_len = 2
    idx = n - 3
    while idx >= 0:
        expected = last_c if (run_len % 2 == 0) else prev_c
        if int(generated[idx]) != expected:
            break
        run_len += 1
        idx -= 1
    if run_len < m_run:
        return None
    return (prev_c, run_len)


def _resolve_trill_hit(
    generated: Sequence[int],
    *,
    penalty: float | None,
    min_run: int | None,
    max_penalty: float | None,
) -> tuple[int, float] | None:
    """Resolve effective ``(next_code, eff_penalty)`` or ``None`` when no-op."""
    active = _ACTIVE_TRILL_GUARD.get()
    pen = active.penalty if penalty is None else validate_trill_penalty(penalty)
    m_run = active.min_run if min_run is None else validate_trill_min_run(min_run)
    max_pen = (
        active.max_penalty
        if max_penalty is None
        else validate_trill_max_penalty(max_penalty)
    )
    if pen <= 0.0 or max_pen <= 0.0 or len(generated) < m_run:
        return None
    hit = detect_alternating_trill_continuation(generated, min_run=m_run)
    if hit is None:
        return None
    next_code, run_len = hit
    eff_pen = min(max_pen, pen * float(run_len - m_run + 1))
    return (next_code, eff_pen)


def apply_trill_damping_inplace(
    logits_row: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    min_run: int | None = None,
    max_penalty: float | None = None,
) -> None:
    """Subtract bounded progressive trill penalty from ``logits_row`` in place."""
    resolved = _resolve_trill_hit(
        generated,
        penalty=penalty,
        min_run=min_run,
        max_penalty=max_penalty,
    )
    if resolved is None:
        return
    next_code, eff_pen = resolved
    if next_code < int(logits_row.shape[0]):
        logits_row[next_code] -= np.float32(eff_pen)


def apply_trill_damping(
    logits: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    min_run: int | None = None,
    max_penalty: float | None = None,
) -> np.ndarray:
    """Return copy of ``logits`` with bounded 2-panel trill damping applied."""
    resolved = _resolve_trill_hit(
        generated,
        penalty=penalty,
        min_run=min_run,
        max_penalty=max_penalty,
    )
    if resolved is None:
        return logits
    next_code, eff_pen = resolved
    if next_code >= int(logits.shape[0]):
        return logits
    out = logits.copy()
    out[next_code] -= np.float32(eff_pen)
    return out


__all__ = [
    "DEFAULT_TRILL_MAX_PENALTY",
    "DEFAULT_TRILL_MIN_RUN",
    "DEFAULT_TRILL_PENALTY",
    "TrillGuardConfig",
    "apply_trill_damping",
    "apply_trill_damping_inplace",
    "detect_alternating_trill_continuation",
    "get_active_trill_guard",
    "trill_guard_scope",
    "validate_trill_max_penalty",
    "validate_trill_min_run",
    "validate_trill_penalty",
]
