"""Standalone 2-foot DDR/ITG choreography, hold-duration, and confusion analyzer."""

from __future__ import annotations

import dataclasses
import math
import typing

import numpy as np

from stepcovnet.stage2 import constants

FAST_CROSSOVER_MAX_SEC: float = 0.18
FULL_TURN_DEG: float = 360.0
HALF_TURN_DEG: float = 180.0
SIDEWAYS_NORMALIZE_WINDOW_DEG: float = 90.0
SPIN_STEP_DEG: float = 90.0
EXTREME_TWIST_DEG: float = 225.0


@dataclasses.dataclass(frozen=True)
class BioMechState:
    """Immutable O(1) causal 2-foot state mirroring :func:`analyze_choreography`.

    Attributes:
        held_owner: Sorted ``(panel, foot_label)`` pairs for currently held panels.
        foot_l_panel: Current panel index ``0..3`` for the left foot, or ``None``.
        foot_r_panel: Current panel index ``0..3`` for the right foot, or ``None``.
        last_foot: Foot used on the previous single step (``"L"``, ``"R"``, or ``None``).
        prev_panel: Panel pressed on the previous single step, or ``None``.
        prev_single_beat: Beat position of the previous single step, or ``None``.
        prev_single_time: Timestamp in seconds of the previous single step, or ``None``.
        single_tail: Up to 2 most recent consecutive single-step panels for candle detection.
        facing_deg: Cumulative unwrapped 2D torso-facing angle in degrees (``0.0``
            faces the screen; reset to ``0.0`` on jumps).
        spin_deg: Signed rotation accumulated since the last front/sideways reset
            (within ``±SIDEWAYS_NORMALIZE_WINDOW_DEG`` of ``0° mod 360°``; reset on
            jumps and zero-span same-panel stances).
        prev_facing_delta_deg: Angular change in degrees of the previous single step
            (used to distinguish smooth 360° spins from involuntary twists).
    """

    held_owner: tuple[tuple[int, str], ...] = ()
    foot_l_panel: int | None = None
    foot_r_panel: int | None = None
    last_foot: str | None = None
    prev_panel: int | None = None
    prev_single_beat: float | None = None
    prev_single_time: float | None = None
    single_tail: tuple[int, ...] = ()
    facing_deg: float = 0.0
    spin_deg: float = 0.0
    prev_facing_delta_deg: float = 0.0


@dataclasses.dataclass(frozen=True)
class BioMechTransition:
    """Per-step 2-foot biomechanical transition flags emitted in O(1) time.

    Attributes:
        doublestep: Same foot pressed a different panel on consecutive single steps.
        fast_jack: Same-panel repeat within the jack threshold.
        slow_repeat: Same-panel same-foot repeat slower than the jack threshold.
        footswitch: Same panel hit by alternating feet.
        crossover: Left foot rests strictly right of right foot after the step.
        fast_crossover: Crossover occurring with ``dt_prev < fast_crossover_max_sec``.
        candle: Trailing 3 consecutive single steps form a candle triple.
        is_jump: Step presses 2 or more panels simultaneously.
        is_hand: Pressed panels plus active held panels total 3 or more.
        extreme_twist: Involuntary back-turned twist reaching ``>= 225°`` without
            continuing a smooth ``45°``/``90°`` same-sign spin or unwinding into
            the sideways-or-front window (``±90°``).
    """

    doublestep: bool = False
    fast_jack: bool = False
    slow_repeat: bool = False
    footswitch: bool = False
    crossover: bool = False
    fast_crossover: bool = False
    candle: bool = False
    is_jump: bool = False
    is_hand: bool = False
    extreme_twist: bool = False


_PANEL_X: tuple[int, ...] = (-1, 0, 0, 1)  # Left=-1, Down=0, Up=0, Right=+1
_PANEL_Y: tuple[int, ...] = (0, -1, 1, 0)  # Left=0, Down=-1, Up=+1, Right=0
_ANGLE_TOL_DEG: float = 1e-6
_CANDLE_TRIPLES: frozenset[tuple[int, int, int]] = frozenset(
    {
        (0, 1, 3),
        (0, 2, 3),
        (3, 1, 0),
        (3, 2, 0),
    }
)
_FAST_JACK_MAX_BEATS = 0.25 + 1e-6
_FAST_JACK_MAX_SEC = 0.15 + 1e-6
_OUTER_JACK_MAX_BEATS = 0.5 + 1e-6
_OUTER_JACK_MAX_SEC = 0.30 + 1e-6
_POPCOUNT16: tuple[int, ...] = tuple(bin(i).count("1") for i in range(16))
_PANEL_BIT: tuple[int, ...] = (1, 2, 4, 8)
_INV_PANEL_BIT: tuple[int, ...] = (0xE, 0xD, 0xB, 0x7)
_IS_OUTER_PANEL: tuple[bool, ...] = (True, False, False, True)


def _build_choreo_tables() -> tuple[
    tuple[int, ...],
    tuple[int, ...],
    tuple[int, ...],
    tuple[bool, ...],
    tuple[tuple[int, int, int, int, int] | None, ...],
]:
    """Precompute 256-entry arrow-code lookup tables for ``analyze_choreography``."""
    rel_inv: list[int] = []
    n_pressed: list[int] = []
    single_panel: list[int] = []
    single_is_hold: list[bool] = []
    jump_info: list[tuple[int, int, int, int, int] | None] = []
    for code in range(constants.N_ARROW_CLASSES):
        row = constants.ARROW_TO_DIGITS[code]
        rel_mask = 0
        pressed: list[int] = []
        for p in range(constants.N_PANELS):
            d = int(row[p])
            if d == 3:
                rel_mask |= 1 << p
            elif d in (1, 2):
                pressed.append(p)
        rel_inv.append((~rel_mask) & 0xF)
        cnt = len(pressed)
        n_pressed.append(cnt)
        if cnt == 1:
            p0 = pressed[0]
            single_panel.append(p0)
            single_is_hold.append(int(row[p0]) == 2)
            jump_info.append(None)
        elif cnt >= 2:
            p0 = pressed[0]
            plast = pressed[-1]
            jl = (1 << p0) if int(row[p0]) == 2 else 0
            jr = (1 << plast) if int(row[plast]) == 2 else 0
            for p_extra in pressed[1:-1]:
                if int(row[p_extra]) == 2:
                    if p_extra <= 1:
                        jl |= 1 << p_extra
                    else:
                        jr |= 1 << p_extra
            j_clear = (~(jl | jr)) & 0xF
            single_panel.append(-1)
            single_is_hold.append(False)
            jump_info.append((p0, plast, j_clear, jl, jr))
        else:
            single_panel.append(-1)
            single_is_hold.append(False)
            jump_info.append(None)
    return (
        tuple(rel_inv),
        tuple(n_pressed),
        tuple(single_panel),
        tuple(single_is_hold),
        tuple(jump_info),
    )


(
    _REL_INV_MASK,
    _N_PRESSED,
    _SINGLE_PANEL,
    _SINGLE_IS_HOLD,
    _JUMP_INFO,
) = _build_choreo_tables()


def _as_valid_codes(arrow_codes: typing.Sequence[int] | np.ndarray) -> np.ndarray:
    """Validate and coerce 1D arrow codes to an int64 array in ``0..255``.

    Args:
        arrow_codes: 1D sequence or array of integer arrow class codes.

    Returns:
        1D int64 NumPy array of arrow codes.

    Raises:
        ValueError: If any code is outside ``0..255``.
    """
    arr = np.asarray(arrow_codes, dtype=np.int64).reshape(-1)
    if arr.size > 0 and (
        int(arr.min()) < 0 or int(arr.max()) >= constants.N_ARROW_CLASSES
    ):
        raise ValueError(
            f"arrow_codes must lie in [0, {constants.N_ARROW_CLASSES - 1}]"
        )
    return arr


def _as_optional_1d_float(
    values: typing.Sequence[float] | np.ndarray | None,
    *,
    expected_len: int,
    name: str,
) -> np.ndarray | None:
    """Validate an optional 1D float vector matching ``expected_len``.

    Args:
        values: Optional 1D beat or timestamp sequence.
        expected_len: Expected length matching ``arrow_codes``.
        name: Argument name used in error messages.

    Returns:
        Float64 array of shape ``(expected_len,)`` or ``None``.

    Raises:
        ValueError: If length does not match ``expected_len``.
    """
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if int(arr.shape[0]) != expected_len:
        raise ValueError(
            f"{name} length ({int(arr.shape[0])}) must match arrow_codes ({expected_len})"
        )
    return arr


def _within_repeat_window(
    delta_beats: float | None,
    delta_times: float | None,
    *,
    max_beats: float,
    max_sec: float,
    default_if_untimed: bool,
) -> bool:
    """Return True when a repeat gap falls inside a beat or second threshold."""
    if delta_beats is not None:
        return delta_beats <= max_beats
    if delta_times is not None:
        return delta_times <= max_sec
    return default_if_untimed


def _is_fast_jack_repeat(
    panel: int,
    delta_beats: float | None,
    delta_times: float | None,
) -> bool:
    """Return True when a same-panel repeat should stay on the same foot as a jack.

    Outer panels (Left/Right) always stay on the same foot; center panels
    (Down/Up) stay on the same foot when repeated rapidly (``<= 0.25`` beats or
    ``<= 0.15`` seconds when beats are absent), and otherwise alternate as a
    footswitch.

    Args:
        panel: Panel index in ``0..3``.
        delta_beats: Beat gap since the previous single step, or ``None``.
        delta_times: Time gap in seconds since the previous single step, or ``None``.

    Returns:
        True for same-foot attribution, False for alternating footswitch.
    """
    if panel in (0, 3):
        return True
    return _within_repeat_window(
        delta_beats,
        delta_times,
        max_beats=_FAST_JACK_MAX_BEATS,
        max_sec=_FAST_JACK_MAX_SEC,
        default_if_untimed=False,
    )


def _is_jack_repeat(
    panel: int,
    delta_beats: float | None,
    delta_times: float | None,
) -> bool:
    """Return True when a same-foot repeat is fast enough to count as a jack.

    Outer panels (Left/Right) count as jacks at 8th-note pace or faster
    (``<= 0.5`` beats or ``<= 0.30`` seconds when beats are absent); slower
    repeats are tracked separately as slow repeats rather than jacks. Center
    panels (Down/Up) count as jacks only at 16th-note pace or faster
    (``<= 0.25`` beats or ``<= 0.15`` seconds).

    Args:
        panel: Panel index in ``0..3``.
        delta_beats: Beat gap since the previous single step, or ``None``.
        delta_times: Time gap in seconds since the previous single step, or ``None``.

    Returns:
        True if the repeat qualifies as a jack, False otherwise.
    """
    if panel in (0, 3):
        return _within_repeat_window(
            delta_beats,
            delta_times,
            max_beats=_OUTER_JACK_MAX_BEATS,
            max_sec=_OUTER_JACK_MAX_SEC,
            default_if_untimed=True,
        )
    return _within_repeat_window(
        delta_beats,
        delta_times,
        max_beats=_FAST_JACK_MAX_BEATS,
        max_sec=_FAST_JACK_MAX_SEC,
        default_if_untimed=False,
    )


def _choose_single_foot(
    panel: int,
    *,
    last_foot: str | None,
    prev_panel: int | None,
    held_owner: dict[int, str],
    delta_beats: float | None,
    delta_times: float | None,
) -> str:
    """Assign ``"L"`` or ``"R"`` to a single-panel press under greedy alternation.

    Args:
        panel: Pressed panel index in ``0..3``.
        last_foot: Foot used on the immediately preceding single step, or ``None``.
        prev_panel: Panel pressed on the preceding single step, or ``None``.
        held_owner: Mapping from active held panel index to holding foot.
        delta_beats: Beat gap since the preceding single step.
        delta_times: Time gap in seconds since the preceding single step.

    Returns:
        Chosen foot label (``"L"`` or ``"R"``).
    """
    pinned = {owner for p_held, owner in held_owner.items() if p_held != panel}
    if "L" in pinned and "R" not in pinned:
        return "R"
    if "R" in pinned and "L" not in pinned:
        return "L"
    if last_foot is None:
        return "L" if panel in (0, 1) else "R"

    alt_foot = "R" if last_foot == "L" else "L"
    if (
        prev_panel is not None
        and panel == prev_panel
        and _is_fast_jack_repeat(panel, delta_beats, delta_times)
    ):
        return last_foot
    return alt_foot


def _apply_releases(digits_row: np.ndarray, held_owner: dict[int, str]) -> None:
    """Release any panels marked ``3`` in ``digits_row`` from ``held_owner``.

    Args:
        digits_row: Length-4 panel state array for the current step.
        held_owner: Mutable map from held panel index to owning foot.
    """
    for panel in range(constants.N_PANELS):
        if int(digits_row[panel]) == 3:
            held_owner.pop(panel, None)


def _is_crossed_stance(foot_panel: dict[str, int | None]) -> bool:
    """Return True when the left foot rests strictly right of the right foot.

    Args:
        foot_panel: Current panel indices for ``"L"`` and ``"R"``.

    Returns:
        True if both feet have known panels and ``x(L) > x(R)``.
    """
    left_p = foot_panel["L"]
    right_p = foot_panel["R"]
    if left_p is None or right_p is None:
        return False
    return _PANEL_X[left_p] > _PANEL_X[right_p]


def _wrap_angle_to_half_turn(angle_deg: float) -> float:
    """Wrap an angle in degrees into ``(-180.0, 180.0]``.

    Args:
        angle_deg: Angle in degrees.

    Returns:
        Equivalent angle normalized to ``(-HALF_TURN_DEG, HALF_TURN_DEG]``.
    """
    wrapped = (angle_deg + HALF_TURN_DEG) % FULL_TURN_DEG - HALF_TURN_DEG
    if wrapped <= -HALF_TURN_DEG:
        wrapped += FULL_TURN_DEG
    return wrapped


def _update_facing_state(
    foot_l: int,
    foot_r: int,
    facing_deg: float,
    spin_deg: float,
    prev_delta_deg: float,
) -> tuple[float, float, float, bool]:
    """Advance cumulative 2D torso-facing angle and flag involuntary extreme twists.

    Computes the foot-line vector ``R - L`` on the 4-panel pad (``L=(-1,0)``,
    ``D=(0,-1)``, ``U=(0,+1)``, ``R=(+1,0)``), unwraps the shortest signed step
    delta onto ``facing_deg``, and distinguishes valid smooth ``45°``/``90°``
    same-sign spins (and returns into the sideways-or-front window
    ``abs(front_offset) <= 90°``) from awkward ``>= 225°`` back-turned twists,
    abrupt flips, or stalls. Same-panel stances (``dx == 0 and dy == 0``) carry
    no torso-line constraint, so ``facing_deg``, ``spin_deg``, and ``delta_deg``
    all reset to ``0.0`` (matching jump resets and preserving
    ``spin_deg ≡ facing_deg (mod 360°)``).

    Args:
        foot_l: Current left-foot panel index ``0..3`` or ``-1`` if unknown.
        foot_r: Current right-foot panel index ``0..3`` or ``-1`` if unknown.
        facing_deg: Prior cumulative unwrapped torso-facing angle in degrees.
        spin_deg: Prior signed rotation accumulated since last front/sideways reset.
        prev_delta_deg: Angular change in degrees of the preceding single step.

    Returns:
        Tuple ``(next_facing_deg, next_spin_deg, delta_deg, extreme_twist)``.
    """
    if foot_l < 0 or foot_r < 0:
        return facing_deg, spin_deg, 0.0, False
    dx = _PANEL_X[foot_r] - _PANEL_X[foot_l]
    dy = _PANEL_Y[foot_r] - _PANEL_Y[foot_l]
    if dx == 0 and dy == 0:
        return 0.0, 0.0, 0.0, False

    raw_deg = math.degrees(math.atan2(dy, dx))
    delta_deg = _wrap_angle_to_half_turn(raw_deg - facing_deg)
    if abs(abs(delta_deg) - HALF_TURN_DEG) <= _ANGLE_TOL_DEG and prev_delta_deg < 0.0:
        delta_deg = -HALF_TURN_DEG
    next_facing = facing_deg + delta_deg
    next_spin = spin_deg + delta_deg

    front_offset = _wrap_angle_to_half_turn(next_spin)
    if abs(front_offset) <= SIDEWAYS_NORMALIZE_WINDOW_DEG + _ANGLE_TOL_DEG:
        return next_facing, front_offset, delta_deg, False

    if abs(next_spin) < EXTREME_TWIST_DEG - _ANGLE_TOL_DEG:
        return next_facing, next_spin, delta_deg, False

    is_smooth_spin = (
        0.0 < abs(delta_deg) <= SPIN_STEP_DEG + _ANGLE_TOL_DEG
        and 0.0 < abs(prev_delta_deg) <= SPIN_STEP_DEG + _ANGLE_TOL_DEG
        and delta_deg * prev_delta_deg > 0.0
    )
    return next_facing, next_spin, delta_deg, not is_smooth_spin


def step_biomech_transition(
    state: BioMechState,
    action_code: int,
    *,
    beat: float | None = None,
    time_sec: float | None = None,
    fast_crossover_max_sec: float = FAST_CROSSOVER_MAX_SEC,
) -> tuple[BioMechState, BioMechTransition]:
    """Advance :class:`BioMechState` by one arrow code in O(1) time.

    Args:
        state: Prior immutable biomechanical state.
        action_code: StepMania arrow class code in ``0..255``.
        beat: Optional beat position of the current step.
        time_sec: Optional timestamp in seconds of the current step.
        fast_crossover_max_sec: Time delta threshold (seconds) below which a
            crossed stance is flagged as ``fast_crossover``.

    Returns:
        Tuple ``(next_state, transition_flags)`` matching
        :func:`analyze_choreography` rules exactly.

    Raises:
        ValueError: If ``action_code`` lies outside ``0..255``.
    """
    code = int(action_code)
    if code < 0 or code >= constants.N_ARROW_CLASSES:
        raise ValueError(
            f"action_code must lie in [0, {constants.N_ARROW_CLASSES - 1}], got {code}"
        )
    row = constants.ARROW_TO_DIGITS[code]
    held_owner = dict(state.held_owner)
    _apply_releases(row, held_owner)
    pressed = [p for p in range(constants.N_PANELS) if int(row[p]) in (1, 2)]
    if not pressed:
        next_held = tuple(sorted(held_owner.items()))
        if next_held == state.held_owner:
            return state, BioMechTransition()
        return dataclasses.replace(state, held_owner=next_held), BioMechTransition()

    is_hand = (len(pressed) + len(held_owner)) >= 3
    if len(pressed) >= 2:
        if int(row[pressed[0]]) == 2:
            held_owner[pressed[0]] = "L"
        if int(row[pressed[-1]]) == 2:
            held_owner[pressed[-1]] = "R"
        for p_extra in pressed[1:-1]:
            if int(row[p_extra]) == 2:
                held_owner[p_extra] = "L" if p_extra <= 1 else "R"
        return (
            BioMechState(
                held_owner=tuple(sorted(held_owner.items())),
                foot_l_panel=pressed[0],
                foot_r_panel=pressed[-1],
                last_foot=None,
                prev_panel=None,
                prev_single_beat=None,
                prev_single_time=None,
                single_tail=(),
                facing_deg=0.0,
                spin_deg=0.0,
                prev_facing_delta_deg=0.0,
            ),
            BioMechTransition(is_jump=True, is_hand=is_hand),
        )

    panel = pressed[0]
    delta_beats = (
        float(beat) - state.prev_single_beat
        if (beat is not None and state.prev_single_beat is not None)
        else None
    )
    delta_times = (
        float(time_sec) - state.prev_single_time
        if (time_sec is not None and state.prev_single_time is not None)
        else None
    )
    chosen = _choose_single_foot(
        panel,
        last_foot=state.last_foot,
        prev_panel=state.prev_panel,
        held_owner=held_owner,
        delta_beats=delta_beats,
        delta_times=delta_times,
    )
    doublestep = False
    fast_jack = False
    slow_repeat = False
    footswitch = False
    if state.last_foot is not None and state.prev_panel is not None:
        if chosen == state.last_foot:
            if panel == state.prev_panel:
                if _is_jack_repeat(panel, delta_beats, delta_times):
                    fast_jack = True
                else:
                    slow_repeat = True
            else:
                doublestep = True
        elif panel == state.prev_panel:
            footswitch = True

    foot_l = panel if chosen == "L" else state.foot_l_panel
    foot_r = panel if chosen == "R" else state.foot_r_panel
    crossover = _is_crossed_stance({"L": foot_l, "R": foot_r})
    fast_crossover = bool(
        crossover
        and delta_times is not None
        and delta_times < float(fast_crossover_max_sec)
    )
    next_facing, next_spin, delta_deg, extreme_twist = _update_facing_state(
        foot_l if foot_l is not None else -1,
        foot_r if foot_r is not None else -1,
        state.facing_deg,
        state.spin_deg,
        state.prev_facing_delta_deg,
    )
    if int(row[panel]) == 2:
        held_owner[panel] = chosen

    candle = (
        len(state.single_tail) == 2
        and (state.single_tail[0], state.single_tail[1], panel) in _CANDLE_TRIPLES
    )
    next_tail = (state.single_tail + (panel,))[-2:]
    next_state = BioMechState(
        held_owner=tuple(sorted(held_owner.items())),
        foot_l_panel=foot_l,
        foot_r_panel=foot_r,
        last_foot=chosen,
        prev_panel=panel,
        prev_single_beat=float(beat) if beat is not None else None,
        prev_single_time=float(time_sec) if time_sec is not None else None,
        single_tail=next_tail,
        facing_deg=next_facing,
        spin_deg=next_spin,
        prev_facing_delta_deg=delta_deg,
    )
    return (
        next_state,
        BioMechTransition(
            doublestep=doublestep,
            fast_jack=fast_jack,
            slow_repeat=slow_repeat,
            footswitch=footswitch,
            crossover=crossover,
            fast_crossover=fast_crossover,
            candle=candle,
            is_jump=False,
            is_hand=is_hand,
            extreme_twist=extreme_twist,
        ),
    )


def analyze_choreography(
    arrow_codes: typing.Sequence[int] | np.ndarray,
    beats: typing.Sequence[float] | np.ndarray | None = None,
    times: typing.Sequence[float] | np.ndarray | None = None,
) -> dict[str, float | int]:
    """Analyze 2-foot DDR/ITG playability under greedy L/R alternation.

    Args:
        arrow_codes: 1D sequence of StepMania arrow class codes ``0..255``.
        beats: Optional 1D sequence of beat positions matching ``arrow_codes``.
        times: Optional 1D sequence of timestamps in seconds matching ``arrow_codes``.

    Returns:
        Dictionary with step counts and rates for doublesteps, footswitches,
        jacks, slow outer-panel repeats, crossovers, extreme twists, candles,
        jumps, and hands.
    """
    codes = _as_valid_codes(arrow_codes)
    n_steps = int(codes.shape[0])
    beat_arr = _as_optional_1d_float(beats, expected_len=n_steps, name="beats")
    time_arr = _as_optional_1d_float(times, expected_len=n_steps, name="times")

    if n_steps == 0:
        return {
            "n_steps": 0,
            "n_active_steps": 0,
            "n_single_steps": 0,
            "n_single_transitions": 0,
            "n_single_triples": 0,
            "n_doublesteps": 0,
            "n_footswitches": 0,
            "n_jacks": 0,
            "n_slow_repeats": 0,
            "n_crossovers": 0,
            "n_extreme_twists": 0,
            "n_candles": 0,
            "n_jumps": 0,
            "n_hands": 0,
            "doublestep_rate": 0.0,
            "footswitch_rate": 0.0,
            "jack_rate": 0.0,
            "slow_repeat_rate": 0.0,
            "crossover_rate": 0.0,
            "extreme_twist_rate": 0.0,
            "candle_rate": 0.0,
            "jump_rate": 0.0,
            "hand_rate": 0.0,
        }

    codes_list = codes.tolist()
    beats_list = beat_arr.tolist() if beat_arr is not None else None
    times_list = time_arr.tolist() if time_arr is not None else None
    has_beats = beats_list is not None
    has_times = times_list is not None

    rel_inv_tbl = _REL_INV_MASK
    n_pressed_tbl = _N_PRESSED
    single_panel_tbl = _SINGLE_PANEL
    single_hold_tbl = _SINGLE_IS_HOLD
    jump_info_tbl = _JUMP_INFO
    popcount16 = _POPCOUNT16
    panel_bit_tbl = _PANEL_BIT
    inv_bit_tbl = _INV_PANEL_BIT
    is_outer_tbl = _IS_OUTER_PANEL
    panel_x = _PANEL_X
    fast_jack_beats = _FAST_JACK_MAX_BEATS
    fast_jack_sec = _FAST_JACK_MAX_SEC
    outer_jack_beats = _OUTER_JACK_MAX_BEATS
    outer_jack_sec = _OUTER_JACK_MAX_SEC

    held_l = 0
    held_r = 0
    foot_l = -1
    foot_r = -1
    last_foot = -1  # -1=None, 0=L, 1=R
    prev_panel = -1
    prev_single_idx = -1
    tail2 = -1
    tail1 = -1
    facing_deg = 0.0
    spin_deg = 0.0
    prev_facing_delta_deg = 0.0

    n_active_steps = 0
    n_single_steps = 0
    n_single_transitions = 0
    n_single_triples = 0
    n_doublesteps = 0
    n_footswitches = 0
    n_jacks = 0
    n_slow_repeats = 0
    n_crossovers = 0
    n_extreme_twists = 0
    n_candles = 0
    n_jumps = 0
    n_hands = 0

    for t_idx, code in enumerate(codes_list):
        if code == 0:
            continue
        rm = rel_inv_tbl[code]
        if rm != 0xF:
            held_l &= rm
            held_r &= rm
        n_p = n_pressed_tbl[code]
        if n_p == 0:
            continue
        n_active_steps += 1
        if n_p + popcount16[held_l | held_r] >= 3:
            n_hands += 1

        if n_p >= 2:
            n_jumps += 1
            j_info = jump_info_tbl[code]
            assert j_info is not None
            foot_l, foot_r, j_clear, jl_set, jr_set = j_info
            held_l = (held_l & j_clear) | jl_set
            held_r = (held_r & j_clear) | jr_set
            last_foot = -1
            prev_panel = -1
            prev_single_idx = -1
            tail2 = -1
            tail1 = -1
            facing_deg = 0.0
            spin_deg = 0.0
            prev_facing_delta_deg = 0.0
            continue

        panel = single_panel_tbl[code]
        n_single_steps += 1
        bit = panel_bit_tbl[panel]
        inv_bit = inv_bit_tbl[panel]
        l_pin = held_l & inv_bit
        r_pin = held_r & inv_bit
        is_repeat = last_foot >= 0 and panel == prev_panel
        is_outer = is_outer_tbl[panel]
        db = 0.0
        dt = 0.0
        if is_repeat:
            if has_beats:
                db = beats_list[t_idx] - beats_list[prev_single_idx]  # type: ignore[index]
            elif has_times:
                dt = times_list[t_idx] - times_list[prev_single_idx]  # type: ignore[index]

        if l_pin and not r_pin:
            chosen = 1
        elif r_pin and not l_pin:
            chosen = 0
        elif last_foot < 0:
            chosen = 0 if panel <= 1 else 1
        elif is_repeat and (
            is_outer
            or (
                db <= fast_jack_beats
                if has_beats
                else (dt <= fast_jack_sec if has_times else False)
            )
        ):
            chosen = last_foot
        else:
            chosen = 1 - last_foot

        if last_foot >= 0:
            n_single_transitions += 1
            if chosen == last_foot:
                if is_repeat:
                    if is_outer:
                        is_jack = (
                            db <= outer_jack_beats
                            if has_beats
                            else (dt <= outer_jack_sec if has_times else True)
                        )
                    else:
                        is_jack = (
                            db <= fast_jack_beats
                            if has_beats
                            else (dt <= fast_jack_sec if has_times else False)
                        )
                    if is_jack:
                        n_jacks += 1
                    else:
                        n_slow_repeats += 1
                else:
                    n_doublesteps += 1
            elif is_repeat:
                n_footswitches += 1

        if chosen == 0:
            foot_l = panel
        else:
            foot_r = panel
        if foot_l >= 0 and foot_r >= 0 and panel_x[foot_l] > panel_x[foot_r]:
            n_crossovers += 1
        facing_deg, spin_deg, prev_facing_delta_deg, is_twist = _update_facing_state(
            foot_l, foot_r, facing_deg, spin_deg, prev_facing_delta_deg
        )
        if is_twist:
            n_extreme_twists += 1
        if single_hold_tbl[code]:
            if chosen == 0:
                held_l |= bit
                held_r &= inv_bit
            else:
                held_r |= bit
                held_l &= inv_bit

        if tail2 >= 0:
            n_single_triples += 1
            if (tail1 == 1 or tail1 == 2) and (
                (tail2 == 0 and panel == 3) or (tail2 == 3 and panel == 0)
            ):
                n_candles += 1
        tail2 = tail1
        tail1 = panel

        last_foot = chosen
        prev_panel = panel
        prev_single_idx = t_idx

    return {
        "n_steps": n_steps,
        "n_active_steps": n_active_steps,
        "n_single_steps": n_single_steps,
        "n_single_transitions": n_single_transitions,
        "n_single_triples": n_single_triples,
        "n_doublesteps": n_doublesteps,
        "n_footswitches": n_footswitches,
        "n_jacks": n_jacks,
        "n_slow_repeats": n_slow_repeats,
        "n_crossovers": n_crossovers,
        "n_extreme_twists": n_extreme_twists,
        "n_candles": n_candles,
        "n_jumps": n_jumps,
        "n_hands": n_hands,
        "doublestep_rate": float(n_doublesteps / n_single_transitions)
        if n_single_transitions > 0
        else 0.0,
        "footswitch_rate": float(n_footswitches / n_single_transitions)
        if n_single_transitions > 0
        else 0.0,
        "jack_rate": float(n_jacks / n_single_transitions)
        if n_single_transitions > 0
        else 0.0,
        "slow_repeat_rate": float(n_slow_repeats / n_single_transitions)
        if n_single_transitions > 0
        else 0.0,
        "crossover_rate": float(n_crossovers / n_single_steps)
        if n_single_steps > 0
        else 0.0,
        "extreme_twist_rate": float(n_extreme_twists / n_single_steps)
        if n_single_steps > 0
        else 0.0,
        "candle_rate": float(n_candles / n_single_triples)
        if n_single_triples > 0
        else 0.0,
        "jump_rate": float(n_jumps / n_steps),
        "hand_rate": float(n_hands / n_steps),
    }


def _summarize_durations(
    values: list[float],
    edges: tuple[tuple[str, float], ...],
    overflow_label: str,
) -> dict[str, typing.Any]:
    """Summarize numeric hold durations into percentiles and bucket counts.

    Args:
        values: Non-empty or empty list of hold durations.
        edges: Ordered ``(label, upper_bound)`` pairs for histogram buckets.
        overflow_label: Label for values exceeding the final upper bound.

    Returns:
        Dictionary containing ``count``, summary quantiles, and ``buckets``.
    """
    buckets: dict[str, int] = {label: 0 for label, _ in edges}
    buckets[overflow_label] = 0
    if not values:
        return {
            "count": 0,
            "min": 0.0,
            "max": 0.0,
            "mean": 0.0,
            "median": 0.0,
            "p90": 0.0,
            "buckets": buckets,
        }
    arr = np.asarray(values, dtype=np.float64)
    for val in values:
        placed = False
        for label, upper in edges:
            if val <= upper:
                buckets[label] += 1
                placed = True
                break
        if not placed:
            buckets[overflow_label] += 1
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "p90": float(np.percentile(arr, 90.0)),
        "buckets": buckets,
    }


def compute_hold_duration_distribution(
    arrow_codes: typing.Sequence[int] | np.ndarray,
    beats: typing.Sequence[float] | np.ndarray | None = None,
    times: typing.Sequence[float] | np.ndarray | None = None,
) -> dict[str, typing.Any]:
    """Compute completed hold duration statistics in steps, beats, and seconds.

    Args:
        arrow_codes: 1D sequence of arrow class codes ``0..255``.
        beats: Optional 1D sequence of beat positions matching ``arrow_codes``.
        times: Optional 1D sequence of timestamps in seconds matching ``arrow_codes``.

    Returns:
        Dictionary with completed/unterminated/unmatched counts and duration
        summaries for ``steps``, plus ``beats`` and ``seconds`` when provided.
    """
    codes = _as_valid_codes(arrow_codes)
    n_steps = int(codes.shape[0])
    beat_arr = _as_optional_1d_float(beats, expected_len=n_steps, name="beats")
    time_arr = _as_optional_1d_float(times, expected_len=n_steps, name="times")

    digits = constants.ARROW_TO_DIGITS[codes]
    open_holds: dict[int, int] = {}
    step_durs: list[float] = []
    beat_durs: list[float] = []
    sec_durs: list[float] = []
    nested_holds = 0
    unmatched_releases = 0

    for t_idx in range(n_steps):
        row = digits[t_idx]
        for panel in range(constants.N_PANELS):
            state = int(row[panel])
            if state == 2:
                if panel in open_holds:
                    nested_holds += 1
                else:
                    open_holds[panel] = t_idx
            elif state == 3:
                start_idx = open_holds.pop(panel, None)
                if start_idx is None:
                    unmatched_releases += 1
                else:
                    step_durs.append(float(t_idx - start_idx))
                    if beat_arr is not None:
                        beat_durs.append(float(beat_arr[t_idx] - beat_arr[start_idx]))
                    if time_arr is not None:
                        sec_durs.append(float(time_arr[t_idx] - time_arr[start_idx]))

    return {
        "n_completed_holds": len(step_durs),
        "n_unterminated_holds": len(open_holds),
        "n_nested_holds": nested_holds,
        "n_unmatched_releases": unmatched_releases,
        "steps": _summarize_durations(
            step_durs,
            (("1", 1.0), ("2-4", 4.0), ("5-8", 8.0), ("9-16", 16.0)),
            ">16",
        ),
        "beats": (
            _summarize_durations(
                beat_durs,
                (("<=0.5", 0.5), ("0.5-1.0", 1.0), ("1.0-2.0", 2.0), ("2.0-4.0", 4.0)),
                ">4.0",
            )
            if beat_arr is not None
            else None
        ),
        "seconds": (
            _summarize_durations(
                sec_durs,
                (
                    ("<=0.25", 0.25),
                    ("0.25-0.5", 0.5),
                    ("0.5-1.0", 1.0),
                    ("1.0-2.0", 2.0),
                ),
                ">2.0",
            )
            if time_arr is not None
            else None
        ),
    }


def _confusion_3x3(
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    names: tuple[str, str, str],
) -> dict[str, int]:
    """Build exact 3x3 confusion counts keyed as ``gt_<g>_pred_<p>``.

    Args:
        gt_labels: Integer category array in ``{0, 1, 2}`` for ground truth.
        pred_labels: Integer category array in ``{0, 1, 2}`` for predictions.
        names: Category names corresponding to labels ``0``, ``1``, ``2``.

    Returns:
        Dictionary of 9 confusion cell counts.
    """
    counts: dict[str, int] = {}
    for g_idx, g_name in enumerate(names):
        g_mask = gt_labels == g_idx
        for p_idx, p_name in enumerate(names):
            counts[f"gt_{g_name}_pred_{p_name}"] = int(
                np.sum(g_mask & (pred_labels == p_idx))
            )
    return counts


def compute_note_confusion(
    pred_codes: typing.Sequence[int] | np.ndarray,
    gt_codes: typing.Sequence[int] | np.ndarray,
) -> dict[str, typing.Any]:
    """Compute ``hold_start``-vs-``tap`` and ``jump``-vs-``single`` confusions.

    Args:
        pred_codes: Predicted 1D arrow codes ``0..255``.
        gt_codes: Ground-truth 1D arrow codes ``0..255``.

    Returns:
        Dictionary with ``n_steps``, ``exact_match``, ``hold_start_vs_tap``,
        and ``jump_vs_single`` 3x3 count dicts.

    Raises:
        ValueError: If ``pred_codes`` and ``gt_codes`` differ in length.
    """
    pred = _as_valid_codes(pred_codes)
    gt = _as_valid_codes(gt_codes)
    if int(pred.shape[0]) != int(gt.shape[0]):
        raise ValueError(
            f"pred_codes ({int(pred.shape[0])}) and gt_codes ({int(gt.shape[0])}) "
            "must have equal length"
        )

    n_steps = int(gt.shape[0])
    digits = constants.ARROW_TO_DIGITS
    has_hold_start = np.any(digits == 2, axis=-1)
    has_hold_end = np.any(digits == 3, axis=-1)
    n_taps = np.sum(digits == 1, axis=-1)
    is_tap_only = (~has_hold_start) & (~has_hold_end) & (n_taps >= 1)

    # 0 = hold_start, 1 = tap, 2 = other
    hs_tap_lut = np.full((constants.N_ARROW_CLASSES,), 2, dtype=np.int64)
    hs_tap_lut[is_tap_only] = 1
    hs_tap_lut[has_hold_start] = 0

    # 0 = jump (>=2 pressed), 1 = single (1 pressed), 2 = other (0 pressed)
    n_pressed = np.sum((digits == 1) | (digits == 2), axis=-1)
    jump_single_lut = np.full((constants.N_ARROW_CLASSES,), 2, dtype=np.int64)
    jump_single_lut[n_pressed == 1] = 1
    jump_single_lut[n_pressed >= 2] = 0

    return {
        "n_steps": n_steps,
        "exact_match": int(np.sum(pred == gt)),
        "hold_start_vs_tap": _confusion_3x3(
            hs_tap_lut[gt],
            hs_tap_lut[pred],
            ("hold_start", "tap", "other"),
        ),
        "jump_vs_single": _confusion_3x3(
            jump_single_lut[gt],
            jump_single_lut[pred],
            ("jump", "single", "other"),
        ),
    }


def analyze_playability(
    pred_codes: typing.Sequence[int] | np.ndarray,
    gt_codes: typing.Sequence[int] | np.ndarray | None = None,
    *,
    beats: typing.Sequence[float] | np.ndarray | None = None,
    times: typing.Sequence[float] | np.ndarray | None = None,
) -> dict[str, typing.Any]:
    """Run full 2-foot choreography, hold-duration, and optional GT confusion analysis.

    Args:
        pred_codes: Predicted 1D arrow class codes ``0..255``.
        gt_codes: Optional ground-truth 1D arrow codes matching ``pred_codes``.
        beats: Optional beat positions matching ``pred_codes``.
        times: Optional timestamps in seconds matching ``pred_codes``.

    Returns:
        Combined dictionary with ``choreography``, ``hold_durations``, and when
        ``gt_codes`` is provided, ``gt_choreography``, ``gt_hold_durations``,
        and ``confusion``.
    """
    report: dict[str, typing.Any] = {
        "choreography": analyze_choreography(pred_codes, beats=beats, times=times),
        "hold_durations": compute_hold_duration_distribution(
            pred_codes, beats=beats, times=times
        ),
    }
    if gt_codes is not None:
        report["gt_choreography"] = analyze_choreography(
            gt_codes, beats=beats, times=times
        )
        report["gt_hold_durations"] = compute_hold_duration_distribution(
            gt_codes, beats=beats, times=times
        )
        report["confusion"] = compute_note_confusion(pred_codes, gt_codes)
    return report
