"""PAD note-kind rate controller, target bands, and Stage-1 hold rate-control scaling."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Mapping

import numpy as np

from stepcovnet.stage2 import constants, hold_state
from stepcovnet.stage2.evaluation.sampling import guards

__all__ = [
    "CP0_HIHOLD2_PAD_NOTE_KIND_BANDS",
    "CP0_HIHOLD2_S2AJMP_BANDS_NAME",
    "CP0_HIHOLD_PAD_NOTE_KIND_BANDS",
    "CP0_PAD_NOTE_KIND_BANDS",
    "DEFAULT_PAD_HOLD_TAP_CAPS",
    "DEFAULT_PAD_NOTE_KIND_BANDS",
    "DEFAULT_STREAM_JUMP_DT_SEC",
    "NoteKindRateController",
    "S2A_ADAPTIVE_BANDS_NAME",
    "S2A_ADAPTIVE_HOLD_MARGIN",
    "S2A_ADAPTIVE_HOLD_MIN_WIDTH",
    "S2A_ADAPTIVE_HUMAN_BOUNDS",
    "S2A_ADAPTIVE_JUMP_MARGIN",
    "S2A_ADAPTIVE_JUMP_MIN_WIDTH",
    "S2A_JUMP_MAX_CEILING_BY_DIFF",
    "VALID_RATE_CONTROL_BANDS",
    "get_active_stream_jump_damping",
    "get_s1_hold_prob_at_step",
    "rate_control_bands_scope",
    "resolve_pad_rate_control_spec",
    "resolve_s1_hold_rate_bands",
    "resolve_s2a_adaptive_bands",
    "resolve_s2a_chart_rate_adaptive_bands",
    "resolve_s2a_jump_adaptive_bands",
    "resolve_stream_jump_min",
    "stream_jump_damping_scope",
    "validate_rate_control_bands",
    "validate_s1_hold_rate_control",
    "validate_s1_hold_rc_gate",
    "validate_stream_jump_damping",
]


DEFAULT_PAD_NOTE_KIND_BANDS: dict[
    str, tuple[tuple[float, float], tuple[float, float]]
] = {
    "beginner": ((0.0, 0.025), (0.010, 0.040)),
    "easy": ((0.025, 0.095), (0.015, 0.050)),
    "medium": ((0.045, 0.130), (0.030, 0.065)),
    "hard": ((0.065, 0.150), (0.035, 0.075)),
    "challenge": ((0.065, 0.160), (0.040, 0.085)),
}


CP0_PAD_NOTE_KIND_BANDS: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "beginner": ((0.0, 0.010), (0.010, 0.040)),
    "easy": ((0.015, 0.045), (0.015, 0.050)),
    "medium": ((0.035, 0.080), (0.030, 0.065)),
    "hard": ((0.045, 0.095), (0.035, 0.075)),
    "challenge": ((0.025, 0.085), (0.040, 0.085)),
}


def _with_hold_max_overrides(
    base_bands: Mapping[str, tuple[tuple[float, float], tuple[float, float]]],
    hold_max_by_diff: Mapping[str, float],
) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """Return a copy of ``base_bands`` overriding only ``hold_max`` per difficulty."""
    return {
        diff: ((float(hold_band[0]), float(hold_max_by_diff[diff])), jump_band)
        for diff, (hold_band, jump_band) in base_bands.items()
    }


CP0_HIHOLD_PAD_NOTE_KIND_BANDS: dict[
    str, tuple[tuple[float, float], tuple[float, float]]
] = _with_hold_max_overrides(
    CP0_PAD_NOTE_KIND_BANDS,
    {
        "beginner": 0.03,
        "easy": 0.10,
        "medium": 0.18,
        "hard": 0.22,
        "challenge": 0.22,
    },
)


CP0_HIHOLD2_PAD_NOTE_KIND_BANDS: dict[
    str, tuple[tuple[float, float], tuple[float, float]]
] = _with_hold_max_overrides(
    CP0_PAD_NOTE_KIND_BANDS,
    {
        "beginner": 0.04,
        "easy": 0.14,
        "medium": 0.25,
        "hard": 0.28,
        "challenge": 0.28,
    },
)


S2A_ADAPTIVE_BANDS_NAME: str = "s2a_adaptive"
CP0_HIHOLD2_S2AJMP_BANDS_NAME: str = "cp0_hihold2_s2ajmp"
S2A_ADAPTIVE_HOLD_MARGIN: float = 0.03
S2A_ADAPTIVE_JUMP_MARGIN: float = 0.02
S2A_ADAPTIVE_HOLD_MIN_WIDTH: float = 0.02
S2A_ADAPTIVE_JUMP_MIN_WIDTH: float = 0.015
_S2A_JUMP_ADAPTIVE_SCALE: float = 1.40
_S2A_JUMP_ADAPTIVE_OFFSET: float = 0.03
S2A_JUMP_MAX_CEILING_BY_DIFF: dict[str, float] = {
    "beginner": 0.06,
    "easy": 0.10,
    "medium": 0.14,
    "hard": 0.18,
    "challenge": 0.22,
}
_S2A_JUMP_MAX_FALLBACK_CEILING: float = 0.20
_S2A_PROB_COL_JUMP: int = 1
_S2A_PROB_COL_HOLD_START: int = 2
_S2A_MIN_ACTIVE_KINDS: int = 4
_S2A_SOFTMAX_EPS: float = 1e-12
_UNKNOWN_DIFF_FALLBACK_BANDS: tuple[tuple[float, float], tuple[float, float]] = (
    (0.030, 0.085),
    (0.035, 0.075),
)
S2A_ADAPTIVE_HUMAN_BOUNDS: dict[
    str, tuple[tuple[float, float], tuple[float, float]]
] = {
    "beginner": ((0.0, 0.08), (0.0, 0.06)),
    "easy": ((0.01, 0.20), (0.005, 0.09)),
    "medium": ((0.02, 0.30), (0.01, 0.12)),
    "hard": ((0.02, 0.35), (0.015, 0.14)),
    "challenge": ((0.015, 0.35), (0.015, 0.15)),
}
_S2A_ADAPTIVE_FALLBACK_HUMAN_BOUNDS: tuple[tuple[float, float], tuple[float, float]] = (
    (0.015, 0.35),
    (0.015, 0.15),
)


_RATE_CONTROL_BAND_TABLES: dict[
    str, dict[str, tuple[tuple[float, float], tuple[float, float]]]
] = {
    "v4": DEFAULT_PAD_NOTE_KIND_BANDS,
    "cp0": CP0_PAD_NOTE_KIND_BANDS,
    "cp0_hihold": CP0_HIHOLD_PAD_NOTE_KIND_BANDS,
    "cp0_hihold2": CP0_HIHOLD2_PAD_NOTE_KIND_BANDS,
    S2A_ADAPTIVE_BANDS_NAME: CP0_HIHOLD2_PAD_NOTE_KIND_BANDS,
    CP0_HIHOLD2_S2AJMP_BANDS_NAME: CP0_HIHOLD2_PAD_NOTE_KIND_BANDS,
}


VALID_RATE_CONTROL_BANDS: tuple[str, ...] = (
    "v4",
    "cp0",
    "cp0_hihold",
    "cp0_hihold2",
    S2A_ADAPTIVE_BANDS_NAME,
    CP0_HIHOLD2_S2AJMP_BANDS_NAME,
)


_ACTIVE_RATE_CONTROL_BANDS: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_ACTIVE_RATE_CONTROL_BANDS", default="v4"
)


def validate_rate_control_bands(bands: str) -> str:
    """Validate note-kind rate control band preset name."""
    norm = str(bands).strip().lower()
    if norm not in VALID_RATE_CONTROL_BANDS:
        raise ValueError(
            f"rate_control_bands must be one of {VALID_RATE_CONTROL_BANDS}, got {bands!r}"
        )
    return norm


@contextlib.contextmanager
def rate_control_bands_scope(bands: str) -> Iterator[str]:
    """Temporarily bind the active rate-control band preset in the current context."""
    norm = validate_rate_control_bands(bands)
    token = _ACTIVE_RATE_CONTROL_BANDS.set(norm)
    try:
        yield norm
    finally:
        _ACTIVE_RATE_CONTROL_BANDS.reset(token)


DEFAULT_PAD_HOLD_TAP_CAPS: dict[str, int] = {
    "beginner": 1,
    "easy": 1,
    "medium": 2,
    "hard": 3,
    "challenge": 3,
}


def validate_s1_hold_rate_control(strength: float) -> float:
    """Validate Stage-1 hold-guided rate control blend strength in ``[0.0, 1.0]``."""
    s = float(strength)
    if not math.isfinite(s) or not (0.0 <= s <= 1.0):
        raise ValueError(
            f"s1_hold_rate_control must be finite and in [0.0, 1.0], got {strength!r}"
        )
    return s


def validate_s1_hold_rc_gate(gate: float) -> float:
    """Validate Stage-1 hold-prob step gate for rate-control boosts in ``[0.0, 1.0]``."""
    g = float(gate)
    if not math.isfinite(g) or not (0.0 <= g <= 1.0):
        raise ValueError(
            f"s1_hold_rc_gate must be finite and in [0.0, 1.0], got {gate!r}"
        )
    return g


DEFAULT_STREAM_JUMP_DT_SEC: float = 0.180

_ACTIVE_STREAM_JUMP_DAMPING: contextvars.ContextVar[tuple[float, float]] = (
    contextvars.ContextVar(
        "_ACTIVE_STREAM_JUMP_DAMPING",
        default=(0.0, DEFAULT_STREAM_JUMP_DT_SEC),
    )
)


def validate_stream_jump_damping(strength: float) -> float:
    """Validate stream-density jump-floor damping strength in ``[0.0, 1.0]``."""
    s = float(strength)
    if not math.isfinite(s) or not (0.0 <= s <= 1.0):
        raise ValueError(
            f"stream_jump_damping must be finite and in [0.0, 1.0], got {strength!r}"
        )
    return s


def get_active_stream_jump_damping() -> tuple[float, float]:
    """Return active ``(strength, fast_dt_sec)`` stream jump-floor damping settings."""
    return _ACTIVE_STREAM_JUMP_DAMPING.get()


@contextlib.contextmanager
def stream_jump_damping_scope(
    strength: float = 0.0,
    *,
    fast_dt_sec: float = DEFAULT_STREAM_JUMP_DT_SEC,
) -> Iterator[tuple[float, float]]:
    """Temporarily bind stream-density-aware jump-floor damping in this context."""
    s = validate_stream_jump_damping(strength)
    dt = float(fast_dt_sec)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"fast_dt_sec must be finite and > 0.0, got {fast_dt_sec!r}")
    val = (s, dt)
    token = _ACTIVE_STREAM_JUMP_DAMPING.set(val)
    try:
        yield val
    finally:
        _ACTIVE_STREAM_JUMP_DAMPING.reset(token)


def resolve_stream_jump_min(
    base_jump_min: float,
    times_sec: np.ndarray | None,
    *,
    fast_dt_sec: float = DEFAULT_STREAM_JUMP_DT_SEC,
    strength: float = 0.0,
) -> float:
    """Scale ``base_jump_min`` by the chart's fraction of non-interior-stream steps.

    Steps with both ``dt_prev < fast_dt_sec`` and ``dt_next < fast_dt_sec`` are
    treated as interior stamina-stream steps (``1.74%`` GT jump rate vs.
    ``10.13%`` on gallop landings and ``8.88%`` on slow steps in AllPAD 94v).
    Gallop landings (``dt_prev < fast_dt_sec <= dt_next``), stream entries, and
    slow charts remain untouched. At ``strength == 0.0`` or when no interior
    stream steps exist, ``base_jump_min`` is returned bit-exact unchanged.
    """
    s = validate_stream_jump_damping(strength)
    base_lo = float(base_jump_min)
    if s == 0.0 or base_lo <= 0.0 or times_sec is None:
        return base_lo
    arr = np.asarray(times_sec, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        return base_lo
    dt = float(fast_dt_sec)
    if not math.isfinite(dt) or dt <= 0.0:
        raise ValueError(f"fast_dt_sec must be finite and > 0.0, got {fast_dt_sec!r}")
    diffs = np.diff(arr)
    dp = diffs[:-1]
    dn = diffs[1:]
    n_interior = int(
        np.sum(
            np.isfinite(dp)
            & np.isfinite(dn)
            & (dp > 0.0)
            & (dn > 0.0)
            & (dp < dt)
            & (dn < dt)
        )
    )
    non_stream_frac = float(arr.size - n_interior) / float(arr.size)
    return float(base_lo * ((1.0 - s) + s * non_stream_frac))


def get_s1_hold_prob_at_step(
    s1_hold_probs: np.ndarray | None,
    t_idx: int,
) -> float | None:
    """Return scalar Stage-1 hold probability at ``t_idx``, or ``None`` if absent."""
    if s1_hold_probs is None or t_idx < 0 or t_idx >= int(s1_hold_probs.shape[0]):
        return None
    return float(s1_hold_probs[t_idx])


def resolve_s1_hold_rate_bands(
    base_hold_min: float,
    base_hold_max: float,
    s1_hold_probs: np.ndarray | None,
    *,
    strength: float = 0.0,
) -> tuple[float, float]:
    """Blend chart-level Stage-1 ``mean(s1_hold_probs)`` into ``(hold_min, hold_max)``.

    Args:
        base_hold_min: Base difficulty hold-start rate lower bound.
        base_hold_max: Base difficulty hold-start rate upper bound.
        s1_hold_probs: Optional 1D Stage-1 hold-start probabilities for the chart.
        strength: Blend weight in ``[0.0, 1.0]`` (``0.0`` returns base band).

    Returns:
        Effective ``(hold_min, hold_max)`` tuple.
    """
    s = validate_s1_hold_rate_control(strength)
    base_lo = float(base_hold_min)
    base_hi = float(base_hold_max)
    if s == 0.0 or s1_hold_probs is None:
        return base_lo, base_hi
    arr = np.asarray(s1_hold_probs, dtype=np.float64).reshape(-1)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return base_lo, base_hi
    mean_hp = float(np.mean(np.clip(finite, 0.0, 1.0)))
    target_lo = (
        0.0 if base_lo <= 0.0 else float(np.clip(0.50 * (mean_hp - 0.02), 0.0, 0.50))
    )
    target_hi = float(np.clip(max(mean_hp + 0.02, target_lo + 0.02), target_lo, 0.65))
    eff_lo = (1.0 - s) * base_lo + s * target_lo
    eff_hi = max(eff_lo, (1.0 - s) * base_hi + s * target_hi)
    return float(eff_lo), float(eff_hi)


def _clamp_adaptive_interval(
    center: float,
    *,
    margin: float,
    min_width: float,
    floor: float,
    ceiling: float,
) -> tuple[float, float]:
    """Build a bounded ``(lo, hi)`` interval around ``center`` within human limits."""
    lo = float(np.clip(center - margin, floor, ceiling))
    hi = float(np.clip(center + margin, floor, ceiling))
    if hi < lo + min_width:
        hi = min(ceiling, lo + min_width)
        lo = max(floor, hi - min_width)
    return lo, hi


def resolve_s2a_adaptive_bands(
    difficulty: str,
    stage2a_posteriors: np.ndarray | None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Compute song-adaptive ``((hold_min, hold_max), (jump_min, jump_max))`` bands.

    Derives chart-level target hold-start and jump rates from Stage-2A's
    full-song active-kind posteriors ``[log_p_tap, log_p_jump, log_p_hs, log_p_he, ...]``
    and surrounds them with symmetric margins clamped to safe human chart
    floors/ceilings per difficulty. Falls back cleanly to ``cp0_hihold2`` when
    ``stage2a_posteriors`` is absent, malformed, or contains no finite rows.
    """
    key = str(difficulty).strip().lower()
    fallback = CP0_HIHOLD2_PAD_NOTE_KIND_BANDS.get(key, _UNKNOWN_DIFF_FALLBACK_BANDS)
    if stage2a_posteriors is None:
        return fallback
    arr = np.asarray(stage2a_posteriors, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < _S2A_MIN_ACTIVE_KINDS:
        return fallback
    cols = arr[:, :_S2A_MIN_ACTIVE_KINDS]
    valid_rows = np.all(np.isfinite(cols), axis=1)
    if not bool(np.any(valid_rows)):
        return fallback
    valid_cols = cols[valid_rows]
    row_max = np.max(valid_cols, axis=1, keepdims=True)
    exp_v = np.exp(valid_cols - row_max)
    probs = exp_v / np.maximum(np.sum(exp_v, axis=1, keepdims=True), _S2A_SOFTMAX_EPS)
    mean_jump = float(np.mean(probs[:, _S2A_PROB_COL_JUMP]))
    mean_hs = float(np.mean(probs[:, _S2A_PROB_COL_HOLD_START]))
    (h_floor, h_ceil), (j_floor, j_ceil) = S2A_ADAPTIVE_HUMAN_BOUNDS.get(
        key, _S2A_ADAPTIVE_FALLBACK_HUMAN_BOUNDS
    )
    hold_band = _clamp_adaptive_interval(
        mean_hs,
        margin=S2A_ADAPTIVE_HOLD_MARGIN,
        min_width=S2A_ADAPTIVE_HOLD_MIN_WIDTH,
        floor=h_floor,
        ceiling=h_ceil,
    )
    jump_band = _clamp_adaptive_interval(
        mean_jump,
        margin=S2A_ADAPTIVE_JUMP_MARGIN,
        min_width=S2A_ADAPTIVE_JUMP_MIN_WIDTH,
        floor=j_floor,
        ceiling=j_ceil,
    )
    return hold_band, jump_band


def resolve_s2a_chart_rate_adaptive_bands(
    difficulty: str,
    predicted_chart_rates: tuple[float, float] | None,
    *,
    stage2a_posteriors: np.ndarray | None = None,
    hold_margin: float = S2A_ADAPTIVE_HOLD_MARGIN,
    jump_margin: float = S2A_ADAPTIVE_JUMP_MARGIN,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Build difficulty-bounded bands from auxiliary ``(jump_rate, hold_rate)`` head.

    Falls back to :func:`resolve_s2a_adaptive_bands` when ``predicted_chart_rates``
    is ``None`` or non-finite.
    """
    if predicted_chart_rates is None or len(predicted_chart_rates) != 2:
        return resolve_s2a_adaptive_bands(difficulty, stage2a_posteriors)
    j_rate = float(predicted_chart_rates[0])
    h_rate = float(predicted_chart_rates[1])
    if not (math.isfinite(j_rate) and math.isfinite(h_rate)):
        return resolve_s2a_adaptive_bands(difficulty, stage2a_posteriors)
    key = str(difficulty).strip().lower()
    (h_floor, h_ceil), (j_floor, j_ceil) = S2A_ADAPTIVE_HUMAN_BOUNDS.get(
        key, _S2A_ADAPTIVE_FALLBACK_HUMAN_BOUNDS
    )
    hold_band = _clamp_adaptive_interval(
        float(np.clip(h_rate, 0.0, 1.0)),
        margin=float(hold_margin),
        min_width=S2A_ADAPTIVE_HOLD_MIN_WIDTH,
        floor=h_floor,
        ceiling=h_ceil,
    )
    jump_band = _clamp_adaptive_interval(
        float(np.clip(j_rate, 0.0, 1.0)),
        margin=float(jump_margin),
        min_width=S2A_ADAPTIVE_JUMP_MIN_WIDTH,
        floor=j_floor,
        ceiling=j_ceil,
    )
    return hold_band, jump_band


def resolve_s2a_jump_adaptive_bands(
    difficulty: str,
    stage2a_posteriors: np.ndarray | None,
    *,
    predicted_chart_rates: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Keep exact ``cp0_hihold2`` hold bands and ``jump_min`` while adapting ``jump_max``.

    Widens ``jump_max`` upward (bounded by ``S2A_JUMP_MAX_CEILING_BY_DIFF``)
    when Stage-2A predicts a jump-heavy song so bell/chorus jump bursts are not
    pushed down at ``8.5%``, without touching hold bands or weakening ``jump_min``.
    When ``predicted_chart_rates`` is provided (opt-in auxiliary chart-rate head),
    its finite ``target_jump_rate`` overrides the posterior mean; default ``None``
    is bit-exact with shipped ``cp0_hihold2_s2ajmp``.
    """
    key = str(difficulty).strip().lower()
    hold_band, (j_min, j_max) = CP0_HIHOLD2_PAD_NOTE_KIND_BANDS.get(
        key, _UNKNOWN_DIFF_FALLBACK_BANDS
    )
    mean_jump: float | None = None
    if predicted_chart_rates is not None and len(predicted_chart_rates) == 2:
        cand_j = float(predicted_chart_rates[0])
        if math.isfinite(cand_j):
            mean_jump = float(np.clip(cand_j, 0.0, 1.0))
    if mean_jump is None:
        if stage2a_posteriors is None:
            return hold_band, (j_min, j_max)
        arr = np.asarray(stage2a_posteriors, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < _S2A_MIN_ACTIVE_KINDS:
            return hold_band, (j_min, j_max)
        cols = arr[:, :_S2A_MIN_ACTIVE_KINDS]
        valid_rows = np.all(np.isfinite(cols), axis=1)
        if not bool(np.any(valid_rows)):
            return hold_band, (j_min, j_max)
        valid_cols = cols[valid_rows]
        row_max = np.max(valid_cols, axis=1, keepdims=True)
        exp_v = np.exp(valid_cols - row_max)
        probs = exp_v / np.maximum(
            np.sum(exp_v, axis=1, keepdims=True), _S2A_SOFTMAX_EPS
        )
        mean_jump = float(np.mean(probs[:, _S2A_PROB_COL_JUMP]))
    j_ceil = S2A_JUMP_MAX_CEILING_BY_DIFF.get(key, _S2A_JUMP_MAX_FALLBACK_CEILING)
    eff_j_max = max(
        float(j_max),
        min(
            float(j_ceil),
            mean_jump * _S2A_JUMP_ADAPTIVE_SCALE + _S2A_JUMP_ADAPTIVE_OFFSET,
        ),
    )
    return hold_band, (float(j_min), float(eff_j_max))


def resolve_pad_rate_control_spec(
    difficulty: str,
    *,
    bands: str | None = None,
    stage2a_posteriors: np.ndarray | None = None,
    predicted_chart_rates: tuple[float, float] | None = None,
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Return ``((hold_min, hold_max), (jump_min, jump_max), tap_cap)``."""
    key = str(difficulty).strip().lower()
    band_mode = validate_rate_control_bands(
        _ACTIVE_RATE_CONTROL_BANDS.get() if bands is None else bands
    )
    if band_mode == S2A_ADAPTIVE_BANDS_NAME:
        if predicted_chart_rates is not None:
            hold_band, jump_band = resolve_s2a_chart_rate_adaptive_bands(
                key,
                predicted_chart_rates,
                stage2a_posteriors=stage2a_posteriors,
            )
        else:
            hold_band, jump_band = resolve_s2a_adaptive_bands(key, stage2a_posteriors)
    elif band_mode == CP0_HIHOLD2_S2AJMP_BANDS_NAME:
        hold_band, jump_band = resolve_s2a_jump_adaptive_bands(
            key,
            stage2a_posteriors,
            predicted_chart_rates=predicted_chart_rates,
        )
    else:
        band_table = _RATE_CONTROL_BAND_TABLES[band_mode]
        hold_band, jump_band = band_table.get(key, _UNKNOWN_DIFF_FALLBACK_BANDS)
    tap_cap = DEFAULT_PAD_HOLD_TAP_CAPS.get(key, 3)
    return hold_band, jump_band, tap_cap


@dataclasses.dataclass
class NoteKindRateController:
    """Deadband note-kind/crossover rate controller and active-hold tap-cap release guard."""

    hold_min: float
    hold_max: float
    jump_min: float
    jump_max: float
    max_taps_while_held: int = 2
    gain: float = 80.0
    prior_steps: float = 25.0
    min_bias: float = -1.5
    max_bias: float = 2.5
    min_hold_gap_beats: float = 0.50
    min_raw_hold_prob: float = 0.06
    min_raw_jump_prob: float = 0.005
    crossover_min: float = 0.0
    crossover_max: float = 1.0
    crossover_deadband: float = 0.0
    crossover_min_raw_prob: float = guards.DEFAULT_CROSSOVER_MIN_RAW_PROB
    s1_hold_rc_gate: float = 0.0
    stream_jump_damping: float = 0.0
    min_jump_gap_sec: float = DEFAULT_STREAM_JUMP_DT_SEC
    apply_note_kind: bool = True
    steps: int = 0
    n_holds: int = 0
    n_jumps: int = 0
    n_single_steps: int = 0
    n_crossovers: int = 0
    active_holds: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=bool)
    )
    taps_while_held: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=np.int32)
    )

    def __post_init__(self) -> None:
        self.crossover_deadband = guards.validate_crossover_deadband(
            self.crossover_deadband
        )
        self.crossover_min_raw_prob = float(self.crossover_min_raw_prob)
        self.s1_hold_rc_gate = validate_s1_hold_rc_gate(self.s1_hold_rc_gate)
        self.stream_jump_damping = validate_stream_jump_damping(
            self.stream_jump_damping
        )
        mjg = float(self.min_jump_gap_sec)
        if not math.isfinite(mjg) or mjg <= 0.0:
            raise ValueError(
                f"min_jump_gap_sec must be finite and > 0.0, got {self.min_jump_gap_sec!r}"
            )
        self.min_jump_gap_sec = mjg

    @classmethod
    def for_difficulty(
        cls,
        difficulty: str,
        *,
        bands: str | None = None,
        crossover_deadband: float = 0.0,
        apply_note_kind: bool = True,
        s1_hold_start_probs: np.ndarray | None = None,
        s1_hold_rate_control: float = 0.0,
        s1_hold_rc_gate: float = 0.0,
        times_sec: np.ndarray | None = None,
        stream_jump_damping: float | None = None,
        fast_stream_dt_sec: float | None = None,
        stage2a_posteriors: np.ndarray | None = None,
        predicted_chart_rates: tuple[float, float] | None = None,
    ) -> NoteKindRateController:
        """Construct a controller configured for ``difficulty``."""
        (h_min, h_max), (j_min, j_max), tap_cap = resolve_pad_rate_control_spec(
            difficulty,
            bands=bands,
            stage2a_posteriors=stage2a_posteriors,
            predicted_chart_rates=predicted_chart_rates,
        )
        h_min, h_max = resolve_s1_hold_rate_bands(
            h_min,
            h_max,
            s1_hold_start_probs,
            strength=s1_hold_rate_control,
        )
        ctx_damp, ctx_dt = _ACTIVE_STREAM_JUMP_DAMPING.get()
        eff_damp = validate_stream_jump_damping(
            ctx_damp if stream_jump_damping is None else stream_jump_damping
        )
        eff_dt = float(ctx_dt if fast_stream_dt_sec is None else fast_stream_dt_sec)
        if not math.isfinite(eff_dt) or eff_dt <= 0.0:
            raise ValueError(
                f"fast_stream_dt_sec must be finite and > 0.0, got {eff_dt!r}"
            )
        j_min = resolve_stream_jump_min(
            j_min,
            times_sec,
            fast_dt_sec=eff_dt,
            strength=eff_damp,
        )
        c_min, c_max = guards.resolve_pad_crossover_band(difficulty)
        return cls(
            hold_min=h_min,
            hold_max=h_max,
            jump_min=j_min,
            jump_max=j_max,
            max_taps_while_held=tap_cap,
            crossover_min=c_min,
            crossover_max=c_max,
            crossover_deadband=guards.validate_crossover_deadband(crossover_deadband),
            s1_hold_rc_gate=validate_s1_hold_rc_gate(s1_hold_rc_gate),
            stream_jump_damping=eff_damp,
            min_jump_gap_sec=eff_dt,
            apply_note_kind=bool(apply_note_kind),
        )

    def _deadband_delta(self, rate: float, lo: float, hi: float) -> float:
        if lo > 0.0 and rate < lo:
            return float(np.clip((lo - rate) * self.gain, 0.0, self.max_bias))
        if rate > hi:
            return float(np.clip((hi - rate) * self.gain, self.min_bias, 0.0))
        return 0.0

    def _crossover_deadband_delta(self) -> float:
        if self.crossover_deadband <= 0.0 or self.crossover_min <= 0.0:
            return 0.0
        denom = float(self.n_single_steps) + self.prior_steps
        if denom <= 0.0:
            return 0.0
        c_rate = (
            float(self.n_crossovers) + self.prior_steps * self.crossover_min * 0.5
        ) / denom
        if c_rate < self.crossover_min:
            return float(
                np.clip(
                    (self.crossover_min - c_rate) * self.gain,
                    0.0,
                    self.crossover_deadband,
                )
            )
        return 0.0

    def apply(
        self,
        logits: np.ndarray,
        *,
        holding: np.ndarray,
        delta_beat_next: float,
        foot_state: hold_state.FootStanceState | None = None,
        step_beat: float | None = None,
        step_time_sec: float | None = None,
        dt_prev_sec: float | None = None,
        dt_next_sec: float | None = None,
        legal_mask: np.ndarray | None = None,
        precomputed_crossed_mask: np.ndarray | None = None,
        s1_hold_prob: float | None = None,
    ) -> np.ndarray:
        """Apply deadband hold/jump/crossover adjustments and hold tap-cap pressure."""
        h_delta = 0.0
        j_delta = 0.0
        hold_bits = hold_state.holding_to_bits(holding)
        overheld_panels: list[int] = []
        if self.apply_note_kind:
            denom = float(self.steps) + self.prior_steps
            h_rate = (
                float(self.n_holds) + self.prior_steps * self.hold_min * 0.5
            ) / denom
            j_rate = (
                float(self.n_jumps) + self.prior_steps * self.jump_min * 0.5
            ) / denom
            h_delta = self._deadband_delta(h_rate, self.hold_min, self.hold_max)
            j_delta = self._deadband_delta(j_rate, self.jump_min, self.jump_max)

            if h_delta > 0.0 and (
                float(np.sum(holding)) > 0.5
                or float(delta_beat_next) < self.min_hold_gap_beats
            ):
                h_delta = 0.0

            if (
                h_delta > 0.0
                and self.s1_hold_rc_gate > 0.0
                and s1_hold_prob is not None
            ):
                hp_f = float(s1_hold_prob)
                if not math.isfinite(hp_f) or hp_f < self.s1_hold_rc_gate:
                    h_delta = 0.0

            if (
                j_delta > 0.0
                and self.stream_jump_damping > 0.0
                and self.min_jump_gap_sec > 0.0
                and dt_prev_sec is not None
                and dt_next_sec is not None
                and math.isfinite(dt_prev_sec)
                and math.isfinite(dt_next_sec)
                and 0.0 < dt_prev_sec < self.min_jump_gap_sec
                and 0.0 < dt_next_sec < self.min_jump_gap_sec
            ):
                j_delta *= 1.0 - self.stream_jump_damping

            if h_delta > 0.0 or j_delta > 0.0:
                raw_probs = guards._compute_raw_probs(logits)
                if raw_probs is not None:
                    if (
                        h_delta > 0.0
                        and float(raw_probs[constants.IS_HOLD_START_CLASS].sum())
                        < self.min_raw_hold_prob
                    ):
                        h_delta = 0.0
                    if (
                        j_delta > 0.0
                        and float(
                            raw_probs[hold_state.two_foot_jump_mask(hold_bits)].sum()
                        )
                        < self.min_raw_jump_prob
                    ):
                        j_delta = 0.0

            overheld_panels = [
                p
                for p in range(constants.N_PANELS)
                if holding[p] > 0.5
                and int(self.taps_while_held[p]) >= self.max_taps_while_held
            ]

        c_delta = self._crossover_deadband_delta() if foot_state is not None else 0.0
        if h_delta == 0.0 and j_delta == 0.0 and not overheld_panels and c_delta == 0.0:
            return logits

        out = logits
        if h_delta != 0.0 or j_delta != 0.0 or overheld_panels:
            out = logits.copy()
            if h_delta > 0.0:
                out[guards._SINGLE_HOLD_START_CLASS] += h_delta
            elif h_delta < 0.0:
                out[constants.IS_HOLD_START_CLASS] += h_delta
            if j_delta != 0.0:
                out[hold_state.two_foot_pure_jump_mask(hold_bits)] += j_delta
            for p in overheld_panels:
                not_release = constants.ARROW_TO_DIGITS[:, p] != 3
                pen = (
                    20.0
                    if int(self.taps_while_held[p]) > self.max_taps_while_held
                    else 4.0
                )
                out[not_release] -= pen

        if c_delta > 0.0 and foot_state is not None:
            out = guards.apply_crossover_penalty(
                out,
                foot_state,
                penalty=-c_delta,
                step_beat=step_beat,
                step_time_sec=step_time_sec,
                legal_mask=legal_mask,
                precomputed_crossed_mask=precomputed_crossed_mask,
                min_raw_prob=self.crossover_min_raw_prob,
            )
        return out

    def update(self, code: int, *, is_crossover: bool = False) -> None:
        """Advance step, note-kind, crossover, and taps-while-held counters."""
        self.steps += 1
        code_i = int(code)
        if constants.IS_HOLD_START_CLASS[code_i]:
            self.n_holds += 1
        if constants.IS_JUMP_CLASS[code_i]:
            self.n_jumps += 1
        if 0 <= code_i < constants.N_ARROW_CLASSES and bool(
            guards._SINGLE_PRESS_MASK[code_i]
        ):
            self.n_single_steps += 1
            if is_crossover:
                self.n_crossovers += 1
        digits = constants.ARROW_TO_DIGITS[code_i]
        for p in range(constants.N_PANELS):
            if int(digits[p]) == 3:
                self.active_holds[p] = False
                self.taps_while_held[p] = 0
        if bool(np.any(self.active_holds)) and bool(
            np.any((digits == 1) | (digits == 2))
        ):
            for p in range(constants.N_PANELS):
                if bool(self.active_holds[p]):
                    self.taps_while_held[p] += 1
        for p in range(constants.N_PANELS):
            if int(digits[p]) == 2:
                self.active_holds[p] = True
                self.taps_while_held[p] = 0
