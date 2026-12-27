"""Drum-stem-guided repeated-percussion jack guard relaxation for Stage-2 decoding.

When isolated HDemucs drum-stem similarity (``stems48_44k`` drum + kick/snare/
hi-hat subband channels via :func:`SelectionChart.get_drum_local_sim_features`)
detects consecutive identical percussive hits at playable jack tempos
(``0.18s <= dt <= 0.42s``) with no active open holds, this guard:
  1. Exempts repeating the immediately previous single-panel step from the
     4–8-gram repetition penalty.
  2. Raises ``apply_same_panel_streak_guard`` from ``(5, 6)`` to
     ``(streak_soft_start, streak_hard_cap)`` (default ``(6, 6)``, removing the
     soft penalty on a 6th consecutive hit while respecting the pad playability
     hard cap of 6 so E2E streak guardrails never fail).
  3. Optionally applies a bounded Klein-4-equivariant ``jack_bonus`` to the
     pure single-tap continuation on the trailing panel (when not held).

Defaults to ``enabled=False`` (bit-exact no-op) unless activated via
:func:`drum_repeat_guard_scope` or explicit per-row decoding overrides.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants

DEFAULT_DRUM_REPEAT_STREAK_SOFT_START: int = 6
DEFAULT_DRUM_REPEAT_STREAK_HARD_CAP: int = 6
DEFAULT_DRUM_REPEAT_JACK_BONUS: float = 0.0
DEFAULT_DRUM_REPEAT_MIN_COS_RAW: float = 0.93
DEFAULT_DRUM_REPEAT_MIN_ENERGY_Z: float = -0.5
DEFAULT_DRUM_REPEAT_MIN_SIM_EMA: float = -1.0
DEFAULT_DRUM_REPEAT_MIN_DT_SEC: float = 0.18
DEFAULT_DRUM_REPEAT_MAX_DT_SEC: float = 0.42

_COL_COS1_RAW: int = 1
_COL_ENERGY_Z: int = 4
_COL_SIM_EMA: int = 5
_SINGLE_TAP_CODE_BY_PANEL: tuple[int, ...] = (64, 16, 4, 1)


def validate_drum_repeat_jack_bonus(value: float) -> float:
    """Validate that ``drum_repeat_jack_bonus`` is finite and non-negative."""
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(
            f"drum_repeat_jack_bonus must be a finite float >= 0.0, got {value!r}"
        )
    val = float(value)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"drum_repeat_jack_bonus must be finite and >= 0.0, got {value!r}"
        )
    return val


@dataclasses.dataclass(frozen=True)
class DrumRepeatGuardConfig:
    """Active drum-stem repeated-percussion jack relaxation configuration."""

    enabled: bool = False
    streak_soft_start: int = DEFAULT_DRUM_REPEAT_STREAK_SOFT_START
    streak_hard_cap: int = DEFAULT_DRUM_REPEAT_STREAK_HARD_CAP
    jack_bonus: float = DEFAULT_DRUM_REPEAT_JACK_BONUS
    min_cos_raw: float = DEFAULT_DRUM_REPEAT_MIN_COS_RAW
    min_energy_z: float = DEFAULT_DRUM_REPEAT_MIN_ENERGY_Z
    min_sim_ema: float = DEFAULT_DRUM_REPEAT_MIN_SIM_EMA
    min_dt_sec: float = DEFAULT_DRUM_REPEAT_MIN_DT_SEC
    max_dt_sec: float = DEFAULT_DRUM_REPEAT_MAX_DT_SEC

    @property
    def is_active(self) -> bool:
        """Return True when drum-repeat guard relaxation is enabled."""
        return bool(self.enabled)


_INACTIVE_CONFIG = DrumRepeatGuardConfig()

_ACTIVE_DRUM_REPEAT_GUARD: contextvars.ContextVar[DrumRepeatGuardConfig] = (
    contextvars.ContextVar("_ACTIVE_DRUM_REPEAT_GUARD", default=_INACTIVE_CONFIG)
)


def get_active_drum_repeat_guard() -> DrumRepeatGuardConfig:
    """Return the active :class:`DrumRepeatGuardConfig` in this context."""
    return _ACTIVE_DRUM_REPEAT_GUARD.get()


def resolve_row_drum_repeat_override(
    rd: dict[str, Any] | None,
    active: DrumRepeatGuardConfig | None = None,
) -> tuple[bool, float] | None:
    """Resolve per-row ``(enabled, jack_bonus)`` override from ``rd``.

    Explicitly passing ``{"drum_repeat_guard": False}`` without
    ``"drum_repeat_jack_bonus"`` resets ``jack_bonus`` to ``0.0`` so a row
    can cleanly disable an active ambient ``jack_bonus > 0`` scope.
    """
    if rd is None or (
        "drum_repeat_guard" not in rd and "drum_repeat_jack_bonus" not in rd
    ):
        return None
    cur = active if active is not None else get_active_drum_repeat_guard()
    if "drum_repeat_guard" in rd and not bool(rd["drum_repeat_guard"]):
        jb = (
            validate_drum_repeat_jack_bonus(rd["drum_repeat_jack_bonus"])
            if "drum_repeat_jack_bonus" in rd
            else 0.0
        )
        return (jb > 0.0, jb)
    en = bool(rd.get("drum_repeat_guard", cur.enabled))
    jb = (
        validate_drum_repeat_jack_bonus(rd["drum_repeat_jack_bonus"])
        if "drum_repeat_jack_bonus" in rd
        else float(cur.jack_bonus)
    )
    return (en, jb)


@contextlib.contextmanager
def drum_repeat_guard_scope(
    *,
    enabled: bool = False,
    streak_soft_start: int = DEFAULT_DRUM_REPEAT_STREAK_SOFT_START,
    streak_hard_cap: int = DEFAULT_DRUM_REPEAT_STREAK_HARD_CAP,
    jack_bonus: float = DEFAULT_DRUM_REPEAT_JACK_BONUS,
    min_cos_raw: float = DEFAULT_DRUM_REPEAT_MIN_COS_RAW,
    min_energy_z: float = DEFAULT_DRUM_REPEAT_MIN_ENERGY_Z,
    min_sim_ema: float = DEFAULT_DRUM_REPEAT_MIN_SIM_EMA,
    min_dt_sec: float = DEFAULT_DRUM_REPEAT_MIN_DT_SEC,
    max_dt_sec: float = DEFAULT_DRUM_REPEAT_MAX_DT_SEC,
) -> Iterator[DrumRepeatGuardConfig]:
    """Activate drum-repeat jack relaxation within a ``with`` block."""
    jb = validate_drum_repeat_jack_bonus(jack_bonus)
    eff_enabled = bool(enabled) or jb > 0.0
    soft_s = max(1, int(streak_soft_start))
    hard_c = max(soft_s, int(streak_hard_cap))
    cfg = DrumRepeatGuardConfig(
        enabled=eff_enabled,
        streak_soft_start=soft_s,
        streak_hard_cap=hard_c,
        jack_bonus=jb,
        min_cos_raw=float(min_cos_raw),
        min_energy_z=float(min_energy_z),
        min_sim_ema=float(min_sim_ema),
        min_dt_sec=float(min_dt_sec),
        max_dt_sec=float(max_dt_sec),
    )
    token = _ACTIVE_DRUM_REPEAT_GUARD.set(cfg)
    try:
        yield cfg
    finally:
        _ACTIVE_DRUM_REPEAT_GUARD.reset(token)


def compute_drum_repeat_mask(
    chart: Any,
    cfg: DrumRepeatGuardConfig,
) -> np.ndarray | None:
    """Compute (and cache on ``chart``) per-step boolean mask of repeated drum hits."""
    if chart is None or not cfg.is_active:
        return None
    cache_key = (
        cfg.min_cos_raw,
        cfg.min_energy_z,
        cfg.min_sim_ema,
        cfg.min_dt_sec,
        cfg.max_dt_sec,
    )
    cached = getattr(chart, "_drum_repeat_mask_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    get_dsim = getattr(chart, "get_drum_local_sim_features", None)
    if not callable(get_dsim):
        return None
    dsim = np.asarray(get_dsim(), dtype=np.float32)
    n_steps = int(dsim.shape[0])
    mask = np.zeros((n_steps,), dtype=bool)
    if (
        dsim.ndim == 2
        and dsim.shape[1] >= constants.DRUM_LOCAL_SIM_DIM
        and n_steps >= 2
    ):
        times = np.asarray(getattr(chart, "times_sec", ()), dtype=np.float64).reshape(
            -1
        )
        if times.shape[0] == n_steps:
            dt_prev = np.zeros((n_steps,), dtype=np.float64)
            dt_prev[1:] = np.diff(times)
            mask[1:] = (
                (dsim[1:, _COL_COS1_RAW] >= cfg.min_cos_raw)
                & (dsim[1:, _COL_ENERGY_Z] >= cfg.min_energy_z)
                & (dsim[1:, _COL_SIM_EMA] >= cfg.min_sim_ema)
                & (dt_prev[1:] >= cfg.min_dt_sec - 1e-9)
                & (dt_prev[1:] <= cfg.max_dt_sec + 1e-9)
            )
    mask.setflags(write=False)
    with contextlib.suppress(AttributeError):
        chart._drum_repeat_mask_cache = (cache_key, mask)
    return mask


def is_drum_repeat_step(
    chart: Any,
    t_idx: int,
    cfg: DrumRepeatGuardConfig | None = None,
) -> bool:
    """Return True if step ``t_idx`` of ``chart`` is an active repeated-drum hit."""
    eff_cfg = _ACTIVE_DRUM_REPEAT_GUARD.get() if cfg is None else cfg
    if not eff_cfg.is_active or t_idx <= 0:
        return False
    mask = compute_drum_repeat_mask(chart, eff_cfg)
    if mask is None or t_idx >= int(mask.shape[0]):
        return False
    return bool(mask[t_idx])


def single_tap_code_for_panel(panel: int) -> int:
    """Return the pure single-tap arrow class code for ``panel`` in ``0..3``."""
    return _SINGLE_TAP_CODE_BY_PANEL[int(panel)]


__all__ = [
    "DEFAULT_DRUM_REPEAT_JACK_BONUS",
    "DEFAULT_DRUM_REPEAT_MAX_DT_SEC",
    "DEFAULT_DRUM_REPEAT_MIN_COS_RAW",
    "DEFAULT_DRUM_REPEAT_MIN_DT_SEC",
    "DEFAULT_DRUM_REPEAT_MIN_ENERGY_Z",
    "DEFAULT_DRUM_REPEAT_MIN_SIM_EMA",
    "DEFAULT_DRUM_REPEAT_STREAK_HARD_CAP",
    "DEFAULT_DRUM_REPEAT_STREAK_SOFT_START",
    "DrumRepeatGuardConfig",
    "compute_drum_repeat_mask",
    "drum_repeat_guard_scope",
    "get_active_drum_repeat_guard",
    "is_drum_repeat_step",
    "resolve_row_drum_repeat_override",
    "single_tap_code_for_panel",
    "validate_drum_repeat_jack_bonus",
]
