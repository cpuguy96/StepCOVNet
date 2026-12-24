"""Klein-4 equivariant periodic cycle damping guard for Stage-2 decoding.

Targets long robotic periodic limit cycles of period ``p`` in
``[min_period, max_period]`` (default ``3..16``, catching 8-step candle-stream
loops and 12- to 16-step bar loops that evade short 2-panel trill damping and
shallow n-gram penalties) without penalizing natural human phrasing or
short motif echoes.

For each period ``p``, once the trailing exact cycle reaches
``run_len >= max(min_run, p + min_extra)`` (default ``12`` for ``p <= 6``,
``14`` for ``p = 8``, ``18`` for ``p = 12``, ``22`` for ``p = 16``), subtracts
a bounded progressive logit penalty
``min(max_penalty, penalty * (run_len - trigger + 1))`` strictly from the
single arrow code ``generated[-p]`` that would extend the cycle. Degenerate
constant period-1 streaks and pure period-2 alternations are excluded so
same-panel streak and 2-panel trill guards own them cleanly.

Preserves exact Klein-4 mirror equivariance (``L<->R`` and ``U<->D``) and
defaults to ``0.0`` (bit-exact no-op) unless activated via
:func:`cycle_guard_scope` or an explicit positive ``penalty``.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Sequence

import numpy as np

from stepcovnet.stage2 import constants

DEFAULT_CYCLE_PENALTY: float = 0.0
DEFAULT_CYCLE_MIN_PERIOD: int = 3
DEFAULT_CYCLE_MAX_PERIOD: int = 16
DEFAULT_CYCLE_MIN_RUN: int = 12
DEFAULT_CYCLE_MIN_EXTRA: int = 6
DEFAULT_CYCLE_MAX_PENALTY: float = 6.0

_MAX_EXCESS_SCAN: int = 32


def validate_cycle_penalty(value: float) -> float:
    """Validate that ``cycle_penalty`` is finite and non-negative.

    Args:
        value: Per-step progressive logit penalty strength.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"cycle_penalty must be a finite float >= 0.0, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"cycle_penalty must be finite and >= 0.0, got {value!r}")
    return val


def validate_cycle_max_penalty(value: float) -> float:
    """Validate that ``cycle_max_penalty`` is finite and non-negative.

    Args:
        value: Maximum capped logit penalty applied to a cycle continuation.

    Returns:
        Validated non-negative finite float.

    Raises:
        ValueError: If ``value`` is a ``bool``, non-finite, or negative.
    """
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"cycle_max_penalty must be a finite float >= 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"cycle_max_penalty must be finite and >= 0.0, got {value!r}")
    return val


def validate_cycle_period_bounds(min_period: int, max_period: int) -> tuple[int, int]:
    """Validate inclusive periodic-cycle bounds ``3 <= min_period <= max_period``.

    Args:
        min_period: Shortest cycle period checked (must be an int ``>= 3``).
        max_period: Longest cycle period checked (must be an int ``>= min_period``).

    Returns:
        Validated ``(min_period, max_period)`` integer pair.

    Raises:
        ValueError: If either bound is a ``bool``, non-integer, or violates
            ``3 <= min_period <= max_period``.
    """
    if isinstance(min_period, bool) or not isinstance(min_period, (int, np.integer)):
        raise ValueError(
            f"cycle_min_period must be an integer >= 3, got {min_period!r}"
        )
    if isinstance(max_period, bool) or not isinstance(max_period, (int, np.integer)):
        raise ValueError(
            f"cycle_max_period must be an integer >= cycle_min_period, got {max_period!r}"
        )
    lo = int(min_period)
    hi = int(max_period)
    if lo < 3:
        raise ValueError(f"cycle_min_period must be >= 3, got {min_period!r}")
    if hi < lo:
        raise ValueError(f"cycle_max_period ({hi}) must be >= cycle_min_period ({lo})")
    return lo, hi


def validate_cycle_min_run(min_run: int) -> int:
    """Validate that ``cycle_min_run`` is an integer ``>= 4``.

    Args:
        min_run: Minimum trailing cycle run length floor across all periods.

    Returns:
        Validated integer ``>= 4``.

    Raises:
        ValueError: If ``min_run`` is a ``bool``, non-integer, or ``< 4``.
    """
    if isinstance(min_run, bool) or not isinstance(min_run, (int, np.integer)):
        raise ValueError(f"cycle_min_run must be an integer >= 4, got {min_run!r}")
    val = int(min_run)
    if val < 4:
        raise ValueError(f"cycle_min_run must be >= 4, got {min_run!r}")
    return val


def validate_cycle_min_extra(min_extra: int) -> int:
    """Validate that ``cycle_min_extra`` is an integer ``>= 1``.

    Args:
        min_extra: Minimum matching continuation steps beyond one period ``p``
            before penalizing ``generated[-p]``.

    Returns:
        Validated integer ``>= 1``.

    Raises:
        ValueError: If ``min_extra`` is a ``bool``, non-integer, or ``< 1``.
    """
    if isinstance(min_extra, bool) or not isinstance(min_extra, (int, np.integer)):
        raise ValueError(f"cycle_min_extra must be an integer >= 1, got {min_extra!r}")
    val = int(min_extra)
    if val < 1:
        raise ValueError(f"cycle_min_extra must be >= 1, got {min_extra!r}")
    return val


@dataclasses.dataclass(frozen=True)
class CycleGuardConfig:
    """Active periodic-cycle damping configuration.

    Attributes:
        penalty: Per-step progressive logit penalty strength.
        min_period: Shortest cycle period checked (inclusive, ``>= 3``).
        max_period: Longest cycle period checked (inclusive, ``>= min_period``).
        min_run: Global minimum cycle run length floor (``>= 4``).
        min_extra: Minimum matching continuation steps beyond ``p`` (``>= 1``).
        max_penalty: Maximum capped logit penalty applied to any arrow code.
    """

    penalty: float = DEFAULT_CYCLE_PENALTY
    min_period: int = DEFAULT_CYCLE_MIN_PERIOD
    max_period: int = DEFAULT_CYCLE_MAX_PERIOD
    min_run: int = DEFAULT_CYCLE_MIN_RUN
    min_extra: int = DEFAULT_CYCLE_MIN_EXTRA
    max_penalty: float = DEFAULT_CYCLE_MAX_PENALTY

    @property
    def is_active(self) -> bool:
        """Return True when both ``penalty`` and ``max_penalty`` are positive."""
        return float(self.penalty) > 0.0 and float(self.max_penalty) > 0.0


_INACTIVE_CONFIG = CycleGuardConfig()

_ACTIVE_CYCLE_GUARD: contextvars.ContextVar[CycleGuardConfig] = contextvars.ContextVar(
    "_ACTIVE_CYCLE_GUARD", default=_INACTIVE_CONFIG
)


def get_active_cycle_guard() -> CycleGuardConfig:
    """Return the active :class:`CycleGuardConfig` in this context."""
    return _ACTIVE_CYCLE_GUARD.get()


@contextlib.contextmanager
def cycle_guard_scope(
    *,
    penalty: float = DEFAULT_CYCLE_PENALTY,
    min_period: int = DEFAULT_CYCLE_MIN_PERIOD,
    max_period: int = DEFAULT_CYCLE_MAX_PERIOD,
    min_run: int = DEFAULT_CYCLE_MIN_RUN,
    min_extra: int = DEFAULT_CYCLE_MIN_EXTRA,
    max_penalty: float = DEFAULT_CYCLE_MAX_PENALTY,
) -> Iterator[CycleGuardConfig]:
    """Activate the periodic-cycle damping guard within a ``with`` block."""
    pen = validate_cycle_penalty(penalty)
    lo_p, hi_p = validate_cycle_period_bounds(min_period, max_period)
    m_run = validate_cycle_min_run(min_run)
    m_extra = validate_cycle_min_extra(min_extra)
    max_pen = validate_cycle_max_penalty(max_penalty)
    cfg = CycleGuardConfig(
        penalty=pen,
        min_period=lo_p,
        max_period=hi_p,
        min_run=m_run,
        min_extra=m_extra,
        max_penalty=max_pen,
    )
    token = _ACTIVE_CYCLE_GUARD.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_CYCLE_GUARD.reset(token)


def _is_degenerate_short_period(generated: Sequence[int], n: int, period: int) -> bool:
    """Return True if the trailing ``period`` tokens are period-1 or pure period-2."""
    c0 = int(generated[n - 1])
    if all(int(generated[n - 1 - k]) == c0 for k in range(1, period)):
        return True
    if period % 2 == 0:
        c1 = int(generated[n - 2])
        if all(
            int(generated[n - 1 - k]) == (c0 if (k % 2 == 0) else c1)
            for k in range(2, period)
        ):
            return True
    return False


def detect_periodic_cycle_continuations(
    generated: Sequence[int],
    *,
    min_period: int = DEFAULT_CYCLE_MIN_PERIOD,
    max_period: int = DEFAULT_CYCLE_MAX_PERIOD,
    min_run: int = DEFAULT_CYCLE_MIN_RUN,
    min_extra: int = DEFAULT_CYCLE_MIN_EXTRA,
) -> dict[int, int]:
    """Detect trailing exact periodic cycles and return next-code excess counts.

    For each period ``p`` in ``[min_period, max_period]``, triggers when the
    trailing sequence satisfies ``generated[i] == generated[i - p]`` for a total
    run length ``run_len >= max(min_run, p + min_extra)`` and is neither a
    constant period-1 streak nor a pure period-2 alternation.

    Args:
        generated: Previously emitted Stage-2 arrow codes.
        min_period: Shortest cycle period checked (inclusive, ``>= 3``).
        max_period: Longest cycle period checked (inclusive, ``>= min_period``).
        min_run: Global minimum trailing run length floor (``>= 4``).
        min_extra: Minimum matching continuation steps beyond ``p`` (``>= 1``).

    Returns:
        Dictionary mapping each offending next arrow code ``generated[-p]`` to
        its maximum progressive excess step count ``run_len - trigger + 1 >= 1``.
    """
    lo_p, hi_p = validate_cycle_period_bounds(min_period, max_period)
    m_run = validate_cycle_min_run(min_run)
    m_extra = validate_cycle_min_extra(min_extra)
    n = len(generated)
    if n < m_run:
        return {}
    hits: dict[int, int] = {}
    upper_p = min(hi_p, n - m_extra)
    for p in range(lo_p, upper_p + 1):
        trigger = max(m_run, p + m_extra)
        if int(generated[n - 1]) != int(generated[n - 1 - p]):
            continue
        next_code = int(generated[n - p])
        if not (0 <= next_code < constants.N_ARROW_CLASSES):
            continue
        min_idx = max(p, n - (trigger - p) - _MAX_EXCESS_SCAN)
        run_len = p + 1
        idx = n - 2
        while idx >= min_idx and int(generated[idx]) == int(generated[idx - p]):
            run_len += 1
            idx -= 1
        if run_len < trigger:
            continue
        if _is_degenerate_short_period(generated, n, p):
            continue
        excess = run_len - trigger + 1
        prev = hits.get(next_code, 0)
        if excess > prev:
            hits[next_code] = excess
    return hits


def _resolve_cycle_hits(
    generated: Sequence[int],
    *,
    penalty: float | None,
    min_period: int | None,
    max_period: int | None,
    min_run: int | None,
    min_extra: int | None,
    max_penalty: float | None,
) -> list[tuple[int, float]]:
    """Resolve active ``(next_code, eff_penalty)`` pairs or empty list when no-op."""
    active = _ACTIVE_CYCLE_GUARD.get()
    pen = active.penalty if penalty is None else validate_cycle_penalty(penalty)
    max_pen = (
        active.max_penalty
        if max_penalty is None
        else validate_cycle_max_penalty(max_penalty)
    )
    if pen <= 0.0 or max_pen <= 0.0:
        return []
    lo_p = active.min_period if min_period is None else min_period
    hi_p = active.max_period if max_period is None else max_period
    lo_p, hi_p = validate_cycle_period_bounds(lo_p, hi_p)
    m_run = active.min_run if min_run is None else validate_cycle_min_run(min_run)
    m_extra = (
        active.min_extra if min_extra is None else validate_cycle_min_extra(min_extra)
    )
    if len(generated) < m_run:
        return []
    hits = detect_periodic_cycle_continuations(
        generated,
        min_period=lo_p,
        max_period=hi_p,
        min_run=m_run,
        min_extra=m_extra,
    )
    if not hits:
        return []
    return [(code, min(max_pen, pen * float(excess))) for code, excess in hits.items()]


def apply_cycle_damping_inplace(
    logits_row: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    min_period: int | None = None,
    max_period: int | None = None,
    min_run: int | None = None,
    min_extra: int | None = None,
    max_penalty: float | None = None,
) -> None:
    """Subtract bounded progressive periodic-cycle penalties from ``logits_row`` in place."""
    resolved = _resolve_cycle_hits(
        generated,
        penalty=penalty,
        min_period=min_period,
        max_period=max_period,
        min_run=min_run,
        min_extra=min_extra,
        max_penalty=max_penalty,
    )
    if not resolved:
        return
    n_cls = int(logits_row.shape[0])
    for next_code, eff_pen in resolved:
        if next_code < n_cls:
            logits_row[next_code] -= np.float32(eff_pen)


def apply_cycle_damping(
    logits: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    min_period: int | None = None,
    max_period: int | None = None,
    min_run: int | None = None,
    min_extra: int | None = None,
    max_penalty: float | None = None,
) -> np.ndarray:
    """Return copy of ``logits`` with bounded periodic-cycle damping applied."""
    resolved = _resolve_cycle_hits(
        generated,
        penalty=penalty,
        min_period=min_period,
        max_period=max_period,
        min_run=min_run,
        min_extra=min_extra,
        max_penalty=max_penalty,
    )
    if not resolved:
        return logits
    n_cls = int(logits.shape[0])
    applicable = [(c, p) for c, p in resolved if c < n_cls]
    if not applicable:
        return logits
    out = logits.copy()
    for next_code, eff_pen in applicable:
        out[next_code] -= np.float32(eff_pen)
    return out


__all__ = [
    "CycleGuardConfig",
    "DEFAULT_CYCLE_MAX_PENALTY",
    "DEFAULT_CYCLE_MAX_PERIOD",
    "DEFAULT_CYCLE_MIN_EXTRA",
    "DEFAULT_CYCLE_MIN_RUN",
    "DEFAULT_CYCLE_MIN_PERIOD",
    "DEFAULT_CYCLE_PENALTY",
    "apply_cycle_damping",
    "apply_cycle_damping_inplace",
    "cycle_guard_scope",
    "detect_periodic_cycle_continuations",
    "get_active_cycle_guard",
    "validate_cycle_max_penalty",
    "validate_cycle_min_extra",
    "validate_cycle_min_run",
    "validate_cycle_penalty",
    "validate_cycle_period_bounds",
]
