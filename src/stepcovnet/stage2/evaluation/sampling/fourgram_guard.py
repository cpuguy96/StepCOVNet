"""O(1) ring-buffer 4-gram repetition penalty guard and fast-jack ms validation."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Sequence

import numpy as np

from stepcovnet.stage2 import constants
from stepcovnet.stage2.evaluation.sampling import fast_transitions

MS_PER_SEC: float = 1000.0
DEFAULT_FAST_JACK_MAX_MS: float = (
    fast_transitions.DEFAULT_FAST_TRANSITION_MAX_DT_SEC * MS_PER_SEC
)
DEFAULT_FOURGRAM_WINDOW: int = 32
DEFAULT_FOURGRAM_REP_PENALTY: float = 0.0

_PREFIX_BITS: int = 8
_PREFIX_MASK: int = (1 << 24) - 1
_CODE_MASK: int = (1 << 8) - 1


def validate_fast_jack_max_ms(value: float) -> float:
    """Validate that ``selection_fast_jack_max_ms`` is finite and strictly positive."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"selection_fast_jack_max_ms must be a non-bool float > 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"selection_fast_jack_max_ms must be finite and > 0.0, got {value!r}"
        )
    return val


def validate_fourgram_rep_penalty(value: float) -> float:
    """Validate that ``fourgram_rep_penalty`` is finite and non-negative."""
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"fourgram_rep_penalty must be finite and >= 0.0, got {value!r}"
        )
    return val


def validate_fourgram_window(window: int) -> int:
    """Validate that the 4-gram rolling window size is a positive integer."""
    w = int(window)
    if w < 1:
        raise ValueError(f"fourgram_window must be >= 1, got {window!r}")
    return w


@dataclasses.dataclass(frozen=True)
class FourgramRepGuardConfig:
    """Active 4-gram repetition penalty configuration."""

    penalty: float = DEFAULT_FOURGRAM_REP_PENALTY
    window: int = DEFAULT_FOURGRAM_WINDOW

    @property
    def is_active(self) -> bool:
        """Return True when the 4-gram repetition penalty is strictly positive."""
        return float(self.penalty) > 0.0


_INACTIVE_CONFIG = FourgramRepGuardConfig()

_ACTIVE_FOURGRAM_GUARD: contextvars.ContextVar[FourgramRepGuardConfig] = (
    contextvars.ContextVar("_ACTIVE_FOURGRAM_GUARD", default=_INACTIVE_CONFIG)
)


def get_active_fourgram_rep_guard() -> FourgramRepGuardConfig:
    """Return the active :class:`FourgramRepGuardConfig` in this context."""
    return _ACTIVE_FOURGRAM_GUARD.get()


@contextlib.contextmanager
def fourgram_rep_guard_scope(
    *,
    penalty: float = DEFAULT_FOURGRAM_REP_PENALTY,
    window: int = DEFAULT_FOURGRAM_WINDOW,
) -> Iterator[FourgramRepGuardConfig]:
    """Activate the rolling 4-gram repetition guard within a ``with`` block."""
    pen = validate_fourgram_rep_penalty(penalty)
    win = validate_fourgram_window(window)
    cfg = FourgramRepGuardConfig(penalty=pen, window=win)
    token = _ACTIVE_FOURGRAM_GUARD.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_FOURGRAM_GUARD.reset(token)


class FourgramRingBuffer:
    """Fixed-size O(1) ring buffer tracking recent exact 4-gram continuations."""

    def __init__(self, window: int = DEFAULT_FOURGRAM_WINDOW) -> None:
        self.window = validate_fourgram_window(window)
        self._prefixes: list[int] = [0] * self.window
        self._nexts: list[int] = [0] * self.window
        self._pos: int = 0
        self._filled: int = 0
        self._by_prefix: dict[int, dict[int, int]] = {}
        self._rolling_prefix: int = 0
        self._n_seen: int = 0

    def reset(self) -> None:
        """Clear all tracked 4-grams and rolling history."""
        self._pos = 0
        self._filled = 0
        self._by_prefix.clear()
        self._rolling_prefix = 0
        self._n_seen = 0

    def push(self, code: int) -> None:
        """Advance the ring buffer by one emitted arrow code in O(1) time."""
        c = int(code) & _CODE_MASK
        if self._n_seen >= 3:
            p3 = self._rolling_prefix
            if self._filled == self.window:
                old_p3 = self._prefixes[self._pos]
                old_c = self._nexts[self._pos]
                old_bucket = self._by_prefix[old_p3]
                old_cnt = old_bucket[old_c] - 1
                if old_cnt <= 0:
                    del old_bucket[old_c]
                    if not old_bucket:
                        del self._by_prefix[old_p3]
                else:
                    old_bucket[old_c] = old_cnt
            else:
                self._filled += 1
            self._prefixes[self._pos] = p3
            self._nexts[self._pos] = c
            self._pos = (self._pos + 1) % self.window
            bucket = self._by_prefix.get(p3)
            if bucket is None:
                self._by_prefix[p3] = {c: 1}
            else:
                bucket[c] = bucket.get(c, 0) + 1
        self._rolling_prefix = (
            (self._rolling_prefix << _PREFIX_BITS) | c
        ) & _PREFIX_MASK
        self._n_seen += 1

    def rebuild(self, generated: Sequence[int]) -> None:
        """Resynchronize the ring buffer from the trailing window of ``generated``."""
        self.reset()
        keep = self.window + 3
        tail = generated[-keep:] if len(generated) > keep else generated
        for code in tail:
            ci = int(code)
            if 0 <= ci < constants.N_ARROW_CLASSES:
                self.push(ci)

    def matched_next_codes(self) -> dict[int, int] | None:
        """Return candidate next-code counts matching the current 3-step prefix."""
        if self._n_seen < 3:
            return None
        return self._by_prefix.get(self._rolling_prefix)


def _scan_matching_next_codes(
    generated: Sequence[int],
    window: int,
) -> list[int]:
    """Return unique next codes completing a 4-gram from the last ``window`` entries."""
    n = len(generated)
    p0 = int(generated[n - 3]) & _CODE_MASK
    p1 = int(generated[n - 2]) & _CODE_MASK
    p2 = int(generated[n - 1]) & _CODE_MASK
    lo = max(0, n - window - 3)
    hits: set[int] = set()
    for i in range(lo, n - 3):
        if (
            (int(generated[i]) & _CODE_MASK) == p0
            and (int(generated[i + 1]) & _CODE_MASK) == p1
            and (int(generated[i + 2]) & _CODE_MASK) == p2
        ):
            hits.add(int(generated[i + 3]) & _CODE_MASK)
    return list(hits)


def apply_fourgram_rep_penalty_inplace(
    logits_row: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    window: int | None = None,
    ring_buffer: FourgramRingBuffer | None = None,
) -> None:
    """Subtract ``penalty`` from logits of codes completing a recent exact 4-gram."""
    active = _ACTIVE_FOURGRAM_GUARD.get()
    pen = active.penalty if penalty is None else float(penalty)
    if pen <= 0.0 or len(generated) < 3:
        return
    if ring_buffer is not None:
        matches = ring_buffer.matched_next_codes()
        if not matches:
            return
        pen_f = np.float32(pen)
        for code in matches:
            logits_row[code] -= pen_f
        return
    win = active.window if window is None else validate_fourgram_window(window)
    hits = _scan_matching_next_codes(generated, win)
    if hits:
        logits_row[hits] -= np.float32(pen)


def apply_fourgram_rep_penalty(
    logits: np.ndarray,
    generated: Sequence[int],
    *,
    penalty: float | None = None,
    window: int | None = None,
    ring_buffer: FourgramRingBuffer | None = None,
) -> np.ndarray:
    """Return copy of ``logits`` with rolling 4-gram repetition penalty applied."""
    active = _ACTIVE_FOURGRAM_GUARD.get()
    pen = active.penalty if penalty is None else float(penalty)
    if pen <= 0.0 or len(generated) < 3:
        return logits
    if ring_buffer is not None:
        matches = ring_buffer.matched_next_codes()
        if not matches:
            return logits
        out = logits.copy()
        pen_f = np.float32(pen)
        for code in matches:
            out[code] -= pen_f
        return out
    win = active.window if window is None else validate_fourgram_window(window)
    hits = _scan_matching_next_codes(generated, win)
    if not hits:
        return logits
    out = logits.copy()
    out[hits] -= np.float32(pen)
    return out


__all__ = [
    "DEFAULT_FAST_JACK_MAX_MS",
    "DEFAULT_FOURGRAM_REP_PENALTY",
    "DEFAULT_FOURGRAM_WINDOW",
    "FourgramRepGuardConfig",
    "FourgramRingBuffer",
    "MS_PER_SEC",
    "apply_fourgram_rep_penalty",
    "apply_fourgram_rep_penalty_inplace",
    "fourgram_rep_guard_scope",
    "get_active_fourgram_rep_guard",
    "validate_fast_jack_max_ms",
    "validate_fourgram_rep_penalty",
    "validate_fourgram_window",
]
