"""Physical playability guards: hold chains, same-panel streaks, crossovers, and doublesteps."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence

import numpy as np

from stepcovnet.stage2 import constants, hold_state, playability

__all__ = [
    "DEFAULT_CROSSOVER_MIN_RAW_PROB",
    "DEFAULT_HOLD_CHAIN_PENALTY",
    "DEFAULT_PAD_CROSSOVER_BANDS",
    "DEFAULT_STREAK_HARD_CAP",
    "DEFAULT_STREAK_PENALTY",
    "DEFAULT_STREAK_SOFT_START",
    "TorsoFacingState",
    "apply_crossover_penalty",
    "apply_doublestep_penalty",
    "apply_extreme_twist_penalty",
    "apply_same_panel_streak_guard",
    "apply_short_hold_chain_guard",
    "compute_extreme_twist_mask",
    "resolve_pad_crossover_band",
    "update_torso_facing_state",
    "validate_crossover_deadband",
    "validate_extreme_twist_penalty",
]


_SHORT_HOLD_MAX_BEATS = 0.5 + 1e-6


_SHORT_HOLD_CHAIN_WINDOW_BEATS = 1.0 + 1e-6


DEFAULT_HOLD_CHAIN_PENALTY = 3.0


_HOLD_CHAIN_LOOKBACK_STEPS = 16


_IS_HOLD_END_AND_START_CLASS: np.ndarray = (
    constants.IS_HOLD_END_CLASS & constants.IS_HOLD_START_CLASS
)


def apply_short_hold_chain_guard(
    logits: np.ndarray,
    generated: Sequence[int],
    beats: np.ndarray | None,
    t_idx: int,
    holding: np.ndarray,
    *,
    penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
) -> np.ndarray:
    """Damp self-reinforcing loops of rapid (``<= 0.5`` beat) alternating holds.

    When an active hold has lasted ``<= 0.5`` beats, simultaneous
    ``hold_end + hold_start`` tokens (e.g. ``0032`` -> ``0203`` -> ``0320``) are
    penalized so clean releases win, while leaving normal ``>= 1.0``-beat holds
    completely untouched. If two or more ``<= 0.5``-beat holds just ended
    consecutively within ``1.0`` beat, subsequent hold-starts are damped
    proportionally to the excess chain length (leaving a single legitimate short
    hold unpenalized).

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        generated: Previously generated arrow codes ``[0 .. t_idx - 1]``.
        beats: Optional beat position array covering at least ``t_idx + 1``.
        t_idx: Current step index.
        holding: Current 4-panel active hold mask prior to ``t_idx``.
        penalty: Logit penalty scale (``<= 0`` disables).

    Returns:
        Penalized copy of ``logits``, or ``logits`` unchanged when inactive.
    """
    if (
        penalty <= 0.0
        or beats is None
        or t_idx <= 0
        or not generated
        or t_idx >= int(beats.shape[0])
    ):
        return logits

    n_gen = min(len(generated), t_idx, int(beats.shape[0]))
    start = max(0, n_gen - _HOLD_CHAIN_LOOKBACK_STEPS)
    open_start: dict[int, float] = {}
    short_end_beats: list[float] = []
    for i in range(start, n_gen):
        digits = constants.ARROW_TO_DIGITS[int(generated[i])]
        b = float(beats[i])
        for p in range(constants.N_PANELS):
            d = int(digits[p])
            if d == 3 and p in open_start:
                dur = b - open_start.pop(p)
                if dur <= _SHORT_HOLD_MAX_BEATS:
                    short_end_beats.append(b)
        for p in range(constants.N_PANELS):
            if int(digits[p]) == 2:
                open_start[p] = b

    cur_beat = float(beats[t_idx])
    has_active_short_hold = any(
        holding[p] > 0.5
        and p in open_start
        and (cur_beat - open_start[p]) <= _SHORT_HOLD_MAX_BEATS
        for p in range(constants.N_PANELS)
    )
    n_short_recent = 0
    ref_beat = cur_beat
    for eb in reversed(short_end_beats):
        if 0.0 <= ref_beat - eb <= _SHORT_HOLD_CHAIN_WINDOW_BEATS:
            n_short_recent += 1
            ref_beat = eb
        else:
            break

    if not has_active_short_hold and n_short_recent < 2:
        return logits

    out = logits.copy()
    if has_active_short_hold:
        out[_IS_HOLD_END_AND_START_CLASS] -= float(penalty) * float(1 + n_short_recent)
    if n_short_recent >= 2:
        out[constants.IS_HOLD_START_CLASS] -= float(penalty) * float(n_short_recent - 1)
    return out


_PURE_JUMP_CLASS: np.ndarray = constants.IS_JUMP_CLASS & ~constants.IS_HOLD_START_CLASS


_SINGLE_HOLD_START_CLASS: np.ndarray = (
    constants.IS_HOLD_START_CLASS
    & ~constants.IS_JUMP_CLASS
    & ~constants.IS_HOLD_END_CLASS
)


_NON_JUMP_HOLD_START_CLASS: np.ndarray = (
    constants.IS_HOLD_START_CLASS & ~constants.IS_JUMP_CLASS
)


_PRESS_DIGITS_MASK: np.ndarray = (constants.ARROW_TO_DIGITS == 1) | (
    constants.ARROW_TO_DIGITS == 2
)


_SINGLE_PRESS_MASK: np.ndarray = np.sum(_PRESS_DIGITS_MASK, axis=-1) == 1


_SINGLE_PRESS_CODES: np.ndarray = np.flatnonzero(_SINGLE_PRESS_MASK)


_SINGLE_PRESS_CODES_BY_PANEL: tuple[np.ndarray, ...] = tuple(
    np.flatnonzero(_SINGLE_PRESS_MASK & _PRESS_DIGITS_MASK[:, p])
    for p in range(constants.N_PANELS)
)


DEFAULT_STREAK_SOFT_START: int = 5
DEFAULT_STREAK_HARD_CAP: int = 6
DEFAULT_STREAK_PENALTY: float = 1.5
_STREAK_HARD_PENALTY: float = 20.0


_PANEL_SINGLE_STEP_MASKS: tuple[np.ndarray, ...] = tuple(
    _SINGLE_PRESS_MASK & _PRESS_DIGITS_MASK[:, p] for p in range(constants.N_PANELS)
)


_SINGLE_STEP_PANEL: np.ndarray = np.full(constants.N_ARROW_CLASSES, -1, dtype=np.int8)
for _p_idx, _p_codes in enumerate(_SINGLE_PRESS_CODES_BY_PANEL):
    _SINGLE_STEP_PANEL[_p_codes] = _p_idx


def apply_same_panel_streak_guard(
    logits: np.ndarray,
    generated: Sequence[int],
    *,
    soft_start: int = DEFAULT_STREAK_SOFT_START,
    hard_cap: int = DEFAULT_STREAK_HARD_CAP,
    penalty: float = DEFAULT_STREAK_PENALTY,
) -> np.ndarray:
    """Damp excessive consecutive single-panel steps on the same panel.

    Streaks below ``soft_start`` (e.g. 2–5 note jacks under default
    ``soft_start=5``) are untouched; streaks ``>= soft_start`` apply an
    escalating finite logit penalty to single-panel actions on that panel
    (jumping to ``_STREAK_HARD_PENALTY`` at ``hard_cap``).

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        generated: Previously generated arrow codes.
        soft_start: Minimum trailing same-panel streak before damping begins.
        hard_cap: Streak length at which ``_STREAK_HARD_PENALTY`` applies
            (``<= 0`` disables the hard tier).
        penalty: Per-step linear penalty above ``soft_start - 1``
            (``<= 0`` disables the guard).

    Returns:
        Penalized copy of ``logits``, or ``logits`` unchanged when inactive.
    """
    if penalty <= 0.0 or not generated or len(generated) < int(soft_start):
        return logits
    last_code = int(generated[-1])
    if not (0 <= last_code < constants.N_ARROW_CLASSES):
        return logits
    last_panel = int(_SINGLE_STEP_PANEL[last_code])
    if last_panel < 0:
        return logits

    streak = 0
    for code in reversed(generated):
        c_idx = int(code)
        if (
            0 <= c_idx < constants.N_ARROW_CLASSES
            and int(_SINGLE_STEP_PANEL[c_idx]) == last_panel
        ):
            streak += 1
        else:
            break
    if streak < int(soft_start):
        return logits

    out = logits.copy()
    step_pen = (
        _STREAK_HARD_PENALTY
        if int(hard_cap) > 0 and streak >= int(hard_cap)
        else float(penalty) * float(streak - int(soft_start) + 1)
    )
    out[_PANEL_SINGLE_STEP_MASKS[last_panel]] -= step_pen
    return out


_SINGLE_TAP_CODE_BY_PANEL: tuple[int, ...] = (64, 16, 4, 1)


_PIN_ALIVE_MASK: np.ndarray = (constants.ARROW_TO_DIGITS != 3) & (~_PRESS_DIGITS_MASK)

_PANEL_RELEASE_MASKS: tuple[np.ndarray, ...] = tuple(
    constants.ARROW_TO_DIGITS[:, p] == 3 for p in range(constants.N_PANELS)
)
_FAST_HOLD_JACK_MAX_DT_SEC: float = 0.180


DEFAULT_CROSSOVER_MIN_RAW_PROB: float = 0.04


DEFAULT_PAD_CROSSOVER_BANDS: dict[str, tuple[float, float]] = {
    "beginner": (0.0, 0.030),
    "easy": (0.040, 0.100),
    "medium": (0.100, 0.160),
    "hard": (0.140, 0.210),
    "challenge": (0.160, 0.220),
}


def resolve_pad_crossover_band(difficulty: str) -> tuple[float, float]:
    """Return ``(crossover_min, crossover_max)`` target band for ``difficulty``."""
    key = str(difficulty).strip().lower()
    return DEFAULT_PAD_CROSSOVER_BANDS.get(key, (0.120, 0.200))


def validate_crossover_deadband(crossover_deadband: float) -> float:
    """Validate that crossover deadband max logit bonus is finite and ``>= 0.0``.

    Args:
        crossover_deadband: Maximum upward logit bonus for crossover deadband.

    Returns:
        Validated finite ``float`` ``>= 0.0``.

    Raises:
        ValueError: If ``crossover_deadband`` is non-finite or ``< 0.0``.
    """
    val = float(crossover_deadband)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"crossover_deadband must be finite and >= 0.0, got {crossover_deadband!r}"
        )
    return val


def _compute_raw_probs(
    logits: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray | None:
    """Compute softmax probabilities over finite (and optionally legal) logits."""
    finite = logits > -1e8
    if valid_mask is not None:
        finite = finite & np.asarray(valid_mask, dtype=bool)
    if not np.any(finite):
        return None
    scaled = np.where(finite, logits.astype(np.float64), -np.inf)
    scaled -= float(np.max(scaled[finite]))
    raw_probs = np.exp(scaled)
    raw_total = float(raw_probs.sum())
    if not np.isfinite(raw_total) or raw_total <= 0.0:
        return None
    return raw_probs / raw_total


def _doublestep_single_press_mask(
    foot_state: hold_state.FootStanceState,
    *,
    step_time_sec: float | None = None,
    fast_hold_jack_max_dt_sec: float = _FAST_HOLD_JACK_MAX_DT_SEC,
) -> np.ndarray | None:
    """Return boolean mask of hold-coincident single presses forcing a doublestep or fast 1-foot jack."""
    if (
        foot_state.last_foot not in ("L", "R")
        or foot_state.prev_panel is None
        or not foot_state.held_owner
    ):
        return None

    pinned_l = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
    pinned_r = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
    has_other = False
    for p_h, owner in foot_state.held_owner:
        if owner == "L":
            pinned_l |= _PIN_ALIVE_MASK[:, int(p_h)]
            if foot_state.last_foot == "R":
                has_other = True
        elif owner == "R":
            pinned_r |= _PIN_ALIVE_MASK[:, int(p_h)]
            if foot_state.last_foot == "L":
                has_other = True
    if not has_other:
        return None

    other_pinned = (
        pinned_r & (~pinned_l)
        if foot_state.last_foot == "L"
        else pinned_l & (~pinned_r)
    )
    fast_hold_jack = (
        step_time_sec is not None
        and foot_state.prev_single_time is not None
        and 0.0
        < (float(step_time_sec) - float(foot_state.prev_single_time))
        < (float(fast_hold_jack_max_dt_sec) - 1e-9)
    )
    doublestep_mask = (
        _SINGLE_PRESS_MASK & other_pinned
        if fast_hold_jack
        else (
            _SINGLE_PRESS_MASK
            & (~_PRESS_DIGITS_MASK[:, int(foot_state.prev_panel)])
            & other_pinned
        )
    )
    return doublestep_mask if np.any(doublestep_mask) else None


def apply_crossover_penalty(
    logits: np.ndarray,
    foot_state: hold_state.FootStanceState,
    *,
    penalty: float = 0.0,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
    legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    min_raw_prob: float = DEFAULT_CROSSOVER_MIN_RAW_PROB,
) -> np.ndarray:
    """Adjust logits on single-panel presses resulting in a crossed stance.

    When ``penalty > 0.0``, subtracts ``penalty`` from single-panel actions
    (taps or hold-starts, including simultaneous hold releases) where
    ``x(L) > x(R)`` after the step. When ``penalty < 0.0``, applies an additive
    crossover bonus ``-penalty`` strictly to legal, non-doublestep single-tap
    candidates (``IS_SINGLE_TAP_CLASS``) whose raw softmax probability meets
    ``raw_p >= min_raw_prob``, preserving strict Klein-4 symmetry.

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        foot_state: Causal 2-foot stance prior to the current step.
        penalty: Signed additive logit penalty (``0.0`` disables; ``> 0``
            penalizes crossed steps; ``< 0`` boosts eligible crossed taps).
        step_beat: Optional beat position of the current step for jack checks.
        step_time_sec: Optional timestamp in seconds of the current step.
        legal_mask: Optional boolean ``(256,)`` validity mask used when
            ``penalty < 0.0`` to ensure only legal actions are boosted.
        precomputed_crossed_mask: Optional ``(256,)`` float/bool indicator of
            crossed-stance single-panel actions matching ``foot_state``.
        min_raw_prob: Minimum raw legal probability required before a negative
            ``penalty`` boosts a crossed tap candidate (default ``0.04``).

    Returns:
        Adjusted copy of ``logits``, or ``logits`` unchanged when inactive or
        when no eligible candidate matches.

    Raises:
        ValueError: If ``penalty`` is non-finite.
    """
    pen_f = float(penalty)
    if not math.isfinite(pen_f):
        raise ValueError(f"crossover_penalty must be finite, got {penalty!r}")
    if pen_f == 0.0:
        return logits

    if pen_f > 0.0:
        if precomputed_crossed_mask is not None:
            crossed = precomputed_crossed_mask > 0.0
            if not np.any(crossed):
                return logits
            out = logits.copy()
            out[crossed] -= pen_f
            return out
        penalized_codes: list[int] = []
        if not foot_state.held_owner:
            for panel in range(constants.N_PANELS):
                nxt = hold_state.update_foot_stance_state(
                    foot_state,
                    _SINGLE_TAP_CODE_BY_PANEL[panel],
                    step_beat,
                    step_time_sec,
                )
                if hold_state.is_crossed_stance(nxt):
                    penalized_codes.extend(_SINGLE_PRESS_CODES_BY_PANEL[panel].tolist())
        else:
            for code_i in _SINGLE_PRESS_CODES.tolist():
                nxt = hold_state.update_foot_stance_state(
                    foot_state,
                    code_i,
                    step_beat,
                    step_time_sec,
                )
                if hold_state.is_crossed_stance(nxt):
                    penalized_codes.append(code_i)
        if not penalized_codes:
            return logits
        out = logits.copy()
        out[penalized_codes] -= pen_f
        return out

    bonus = -pen_f
    if legal_mask is not None:
        eff_legal = np.asarray(legal_mask, dtype=bool) & (logits > -1e8)
    elif foot_state.held_owner:
        held_arr = np.zeros((constants.N_PANELS,), dtype=np.float32)
        for p_h, _owner in foot_state.held_owner:
            if 0 <= int(p_h) < constants.N_PANELS:
                held_arr[int(p_h)] = 1.0
        eff_legal = hold_state.valid_action_mask(held_arr, is_last_step=False) & (
            logits > -1e8
        )
    else:
        eff_legal = logits > -1e8

    raw_probs = _compute_raw_probs(logits, valid_mask=eff_legal)
    if raw_probs is None:
        return logits
    cand_mask = (
        constants.IS_SINGLE_TAP_CLASS & eff_legal & (raw_probs >= float(min_raw_prob))
    )
    if not np.any(cand_mask):
        return logits

    ds_mask = _doublestep_single_press_mask(foot_state, step_time_sec=step_time_sec)
    if ds_mask is not None:
        cand_mask &= ~ds_mask
        if not np.any(cand_mask):
            return logits

    if precomputed_crossed_mask is not None:
        cand_mask &= precomputed_crossed_mask > 0.0
        if not np.any(cand_mask):
            return logits
        out = logits.copy()
        out[cand_mask] += bonus
        return out

    crossed_hits: list[int] = []
    for code_i in np.flatnonzero(cand_mask).tolist():
        nxt = hold_state.update_foot_stance_state(
            foot_state,
            code_i,
            step_beat,
            step_time_sec,
        )
        if hold_state.is_crossed_stance(nxt):
            crossed_hits.append(code_i)
    if not crossed_hits:
        return logits
    out = logits.copy()
    out[crossed_hits] += bonus
    return out


def apply_doublestep_penalty(
    logits: np.ndarray,
    foot_state: hold_state.FootStanceState,
    *,
    penalty: float = 0.0,
    step_time_sec: float | None = None,
) -> np.ndarray:
    """Subtract ``penalty`` from hold-coincident single steps forcing a doublestep or fast 1-foot jack.

    Targets the causal hold-coincident mechanism where an active hold owned by
    the opposite foot remains unreleased (``row[p_h] != 3``) while the chart
    emits a single press forcing ``chosen == last_foot`` (moving to another
    panel at any tempo, or repeating ``prev_panel`` at ``dt < 180 ms``).
    Releasing the hold, repeating ``prev_panel`` at ``dt >= 180 ms``, or
    playing a jump remain unpenalized.

    Preserves strict Klein-4 mirror equivariance because ``last_foot`` and
    ``held_owner`` swap roles identically under ``L<->R`` reflections while panel
    indices permute equivariantly.

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        foot_state: Causal 2-foot stance prior to the current step.
        penalty: Non-negative additive logit penalty (``<= 0`` disables).
        step_time_sec: Optional current step timestamp in seconds used to guard
            rapid (``< 180 ms``) one-foot jacks while the other foot is held.

    Returns:
        Penalized copy of ``logits``, or ``logits`` unchanged when inactive or
        when no single-panel action triggers a hold-coincident doublestep.
    """
    if isinstance(penalty, (bool, np.bool_)) or not math.isfinite(float(penalty)):
        raise ValueError(f"doublestep_penalty must be a finite float, got {penalty!r}")
    if float(penalty) <= 0.0:
        return logits
    doublestep_mask = _doublestep_single_press_mask(
        foot_state, step_time_sec=step_time_sec
    )
    if doublestep_mask is None:
        return logits
    out = logits.copy()
    out[doublestep_mask] -= float(penalty)
    return out


@dataclasses.dataclass(frozen=True)
class TorsoFacingState:
    """Lightweight O(1) 2D torso-facing state mirroring ``playability._update_facing_state``.

    Attributes:
        facing_deg: Cumulative unwrapped 2D torso-facing angle in degrees.
        spin_deg: Signed rotation accumulated since the last front/sideways reset.
        prev_facing_delta_deg: Angular change in degrees of the previous single step.
    """

    facing_deg: float = 0.0
    spin_deg: float = 0.0
    prev_facing_delta_deg: float = 0.0


def validate_extreme_twist_penalty(penalty: float) -> float:
    """Validate that ``extreme_twist_penalty`` is finite and ``>= 0.0``."""
    val = float(penalty)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(
            f"extreme_twist_penalty must be finite and >= 0.0, got {penalty!r}"
        )
    return val


def _extract_twist_context(
    foot_state: hold_state.FootStanceState | None,
    facing_state: TorsoFacingState | playability.BioMechState | None,
) -> (
    tuple[
        int | None,
        int | None,
        str | None,
        int | None,
        tuple[tuple[int, str], ...],
        float | None,
        float | None,
        float,
        float,
        float,
    ]
    | None
):
    """Extract unified stance and torso-facing context for twist evaluation."""
    if facing_state is None:
        return None
    if isinstance(facing_state, playability.BioMechState):
        return (
            facing_state.foot_l_panel,
            facing_state.foot_r_panel,
            facing_state.last_foot,
            facing_state.prev_panel,
            facing_state.held_owner,
            facing_state.prev_single_beat,
            facing_state.prev_single_time,
            facing_state.facing_deg,
            facing_state.spin_deg,
            facing_state.prev_facing_delta_deg,
        )
    if foot_state is None:
        return None
    return (
        foot_state.foot_l_panel,
        foot_state.foot_r_panel,
        foot_state.last_foot,
        foot_state.prev_panel,
        foot_state.held_owner,
        foot_state.prev_single_beat,
        foot_state.prev_single_time,
        facing_state.facing_deg,
        facing_state.spin_deg,
        facing_state.prev_facing_delta_deg,
    )


def _panel_single_foot_is_twist(
    panel: int,
    chosen: str,
    *,
    foot_l_panel: int | None,
    foot_r_panel: int | None,
    facing_deg: float,
    spin_deg: float,
    prev_facing_delta_deg: float,
) -> bool:
    foot_l = panel if chosen == "L" else foot_l_panel
    foot_r = panel if chosen == "R" else foot_r_panel
    _, _, _, is_twist = playability._update_facing_state(
        foot_l if foot_l is not None else -1,
        foot_r if foot_r is not None else -1,
        facing_deg,
        spin_deg,
        prev_facing_delta_deg,
    )
    return is_twist


def update_torso_facing_state(
    facing_state: TorsoFacingState,
    foot_state: hold_state.FootStanceState,
    arrow_code: int,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
) -> TorsoFacingState:
    """Advance :class:`TorsoFacingState` by one arrow code using ``playability`` physics.

    Matches :func:`playability._update_facing_state` exactly: no-press steps
    preserve state, jumps/hands reset to ``(0.0, 0.0, 0.0)``, and single-panel
    presses unwrap the foot-line angle via ``playability._update_facing_state``.
    """
    code = int(arrow_code)
    if not 0 <= code < constants.N_ARROW_CLASSES:
        return facing_state
    row = constants.ARROW_TO_DIGITS[code]
    pressed = [p for p in range(constants.N_PANELS) if int(row[p]) in (1, 2)]
    if not pressed:
        return facing_state
    if len(pressed) >= 2:
        return TorsoFacingState()
    panel = pressed[0]
    held_owner = dict(foot_state.held_owner)
    playability._apply_releases(row, held_owner)
    delta_beats = (
        float(step_beat) - foot_state.prev_single_beat
        if (step_beat is not None and foot_state.prev_single_beat is not None)
        else None
    )
    delta_times = (
        float(step_time_sec) - foot_state.prev_single_time
        if (step_time_sec is not None and foot_state.prev_single_time is not None)
        else None
    )
    chosen = playability._choose_single_foot(
        panel,
        last_foot=foot_state.last_foot,
        prev_panel=foot_state.prev_panel,
        held_owner=held_owner,
        delta_beats=delta_beats,
        delta_times=delta_times,
    )
    foot_l = panel if chosen == "L" else foot_state.foot_l_panel
    foot_r = panel if chosen == "R" else foot_state.foot_r_panel
    next_facing, next_spin, delta_deg, _ = playability._update_facing_state(
        foot_l if foot_l is not None else -1,
        foot_r if foot_r is not None else -1,
        facing_state.facing_deg,
        facing_state.spin_deg,
        facing_state.prev_facing_delta_deg,
    )
    return TorsoFacingState(
        facing_deg=next_facing,
        spin_deg=next_spin,
        prev_facing_delta_deg=delta_deg,
    )


def compute_extreme_twist_mask(
    foot_state: hold_state.FootStanceState | None,
    facing_state: TorsoFacingState | playability.BioMechState | None,
    *,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
) -> np.ndarray | None:
    """Return boolean ``(256,)`` mask of single-panel presses causing ``extreme_twist``.

    Runs in O(1) time (at most 4 calls to ``playability._update_facing_state``
    with no active holds, and at most 12 calls with active holds) with zero
    drift from :func:`playability.analyze_choreography`.
    """
    ctx = _extract_twist_context(foot_state, facing_state)
    if ctx is None:
        return None
    (
        foot_l_panel,
        foot_r_panel,
        last_foot,
        prev_panel,
        held_owner,
        prev_single_beat,
        prev_single_time,
        facing_deg,
        spin_deg,
        prev_facing_delta_deg,
    ) = ctx
    if foot_l_panel is None or foot_r_panel is None:
        return None

    delta_beats = (
        float(step_beat) - prev_single_beat
        if (step_beat is not None and prev_single_beat is not None)
        else None
    )
    delta_times = (
        float(step_time_sec) - prev_single_time
        if (step_time_sec is not None and prev_single_time is not None)
        else None
    )

    twist_mask: np.ndarray | None = None
    has_lr_hold = any(owner in ("L", "R") for _p, owner in held_owner)
    if not has_lr_hold:
        for panel in range(constants.N_PANELS):
            chosen = playability._choose_single_foot(
                panel,
                last_foot=last_foot,
                prev_panel=prev_panel,
                held_owner={},
                delta_beats=delta_beats,
                delta_times=delta_times,
            )
            if _panel_single_foot_is_twist(
                panel,
                chosen,
                foot_l_panel=foot_l_panel,
                foot_r_panel=foot_r_panel,
                facing_deg=facing_deg,
                spin_deg=spin_deg,
                prev_facing_delta_deg=prev_facing_delta_deg,
            ):
                if twist_mask is None:
                    twist_mask = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
                twist_mask |= _PANEL_SINGLE_STEP_MASKS[panel]
        return twist_mask

    for panel in range(constants.N_PANELS):
        p_mask = _PANEL_SINGLE_STEP_MASKS[panel]
        pin_l_mask = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
        pin_r_mask = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
        for p_held, owner in held_owner:
            if int(p_held) == panel:
                continue
            if owner == "L":
                pin_l_mask |= _PIN_ALIVE_MASK[:, int(p_held)]
            elif owner == "R":
                pin_r_mask |= _PIN_ALIVE_MASK[:, int(p_held)]

        unpinned_chosen = playability._choose_single_foot(
            panel,
            last_foot=last_foot,
            prev_panel=prev_panel,
            held_owner={},
            delta_beats=delta_beats,
            delta_times=delta_times,
        )
        choices = (
            ("R", p_mask & pin_l_mask & (~pin_r_mask)),
            ("L", p_mask & pin_r_mask & (~pin_l_mask)),
            (unpinned_chosen, p_mask & (pin_l_mask == pin_r_mask)),
        )
        for chosen, sub_mask in choices:
            if not bool(np.any(sub_mask)):
                continue
            if _panel_single_foot_is_twist(
                panel,
                chosen,
                foot_l_panel=foot_l_panel,
                foot_r_panel=foot_r_panel,
                facing_deg=facing_deg,
                spin_deg=spin_deg,
                prev_facing_delta_deg=prev_facing_delta_deg,
            ):
                if twist_mask is None:
                    twist_mask = np.zeros((constants.N_ARROW_CLASSES,), dtype=bool)
                twist_mask |= sub_mask
    return twist_mask


def apply_extreme_twist_penalty(
    logits: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    facing_state: TorsoFacingState | playability.BioMechState | None,
    *,
    penalty: float = 0.0,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
) -> np.ndarray:
    """Subtract ``penalty`` from single-panel presses triggering ``extreme_twist``.

    Preserves smooth ``45°``/``90°`` spins and returns to the front/sideways
    window untouched, matching :func:`playability.analyze_choreography` exactly.
    """
    pen_f = validate_extreme_twist_penalty(penalty)
    if pen_f <= 0.0:
        return logits
    twist_mask = compute_extreme_twist_mask(
        foot_state,
        facing_state,
        step_beat=step_beat,
        step_time_sec=step_time_sec,
    )
    if twist_mask is None:
        return logits
    out = logits.copy()
    out[twist_mask] -= pen_f
    return out
