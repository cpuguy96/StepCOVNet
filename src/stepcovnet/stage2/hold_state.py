"""Mirror symmetries, 4-panel hold-state tracking, and validity masks."""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from stepcovnet.core import metrics
from stepcovnet.stage2 import constants

_PANEL_X: tuple[int, ...] = (-1, 0, 0, 1)
_FAST_JACK_MAX_BEATS = 0.25 + 1e-6
_FAST_JACK_MAX_SEC = 0.15 + 1e-6
_MAX_DU_STREAK = 16.0
_MAX_STEPS_SINCE = 32.0
MAX_ACTIVE_PANELS: int = 2


def mirror_arrow_codes(codes: np.ndarray, mode: int) -> np.ndarray:
    """Apply a 4-panel mirror symmetry to arrow class indices.

    Preserves special tokens ``START_TOKEN_ID`` and ``BLANK_TOKEN_ID`` unchanged.

    Args:
        codes: Integer array of arrow codes (``0..255`` or special tokens).
        mode: Symmetry id in ``{0, 1, 2, 3}`` (``0=id``, ``1=L<->R``,
            ``2=D<->U``, ``3=180 deg``).

    Returns:
        Mirrored int64 array with the same shape as ``codes``.

    Raises:
        ValueError: If ``mode`` is not in ``MIRROR_MODES``.
    """
    mode_i = int(mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    arr = np.asarray(codes, dtype=np.int64)
    if mode_i == 0:
        return arr.copy()
    out = arr.copy()
    valid = (arr >= 0) & (arr < constants.N_ARROW_CLASSES)
    out[valid] = constants.MIRROR_TABLES[mode_i, arr[valid]]
    return out


def mirror_panel_features(features: np.ndarray, mode: int) -> np.ndarray:
    """Apply 4-panel mirror permutation to ``(..., 4)`` per-panel features.

    Args:
        features: Array whose final axis has length 4 (L, D, U, R).
        mode: Symmetry id in ``{0, 1, 2, 3}``.

    Returns:
        Mirrored array with the same shape and dtype as ``features``.

    Raises:
        ValueError: If ``mode`` is not in ``MIRROR_MODES``.
    """
    mode_i = int(mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    if mode_i == 0:
        return features
    perm = constants.MIRROR_PANEL_PERMS[mode_i]
    return features[..., perm]


def mirror_class_distribution(probs: np.ndarray, mode: int) -> np.ndarray:
    """Permute a 256-class probability or logit distribution under mirror ``mode``.

    Because every Klein-4 symmetry in ``MIRROR_TABLES`` is an involution,
    gathering along ``MIRROR_TABLES[mode]`` satisfies
    ``out[..., MIRROR_TABLES[mode, c]] == probs[..., c]`` for all classes
    ``c in 0..255``.

    Args:
        probs: Array whose trailing axis has length ``N_ARROW_CLASSES`` (256).
        mode: Symmetry id in ``{0, 1, 2, 3}``.

    Returns:
        Mirrored array with the same shape and dtype as ``probs``.

    Raises:
        ValueError: If ``mode`` is not in ``MIRROR_MODES`` or trailing axis is not 256.
    """
    mode_i = int(mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    arr = np.asarray(probs)
    if arr.shape[-1] != constants.N_ARROW_CLASSES:
        raise ValueError(
            f"expected trailing class axis {constants.N_ARROW_CLASSES}, got {arr.shape[-1]}"
        )
    if mode_i == 0:
        return arr
    return arr[..., constants.MIRROR_TABLES[mode_i]]


def compute_causal_hold_states(codes: np.ndarray) -> np.ndarray:
    """Compute causal 4-panel ``FREE (0) / HOLDING (1)`` state prior to each step.

    ``states[t, c]`` is ``1.0`` iff panel ``c`` has an active open hold started
    strictly before step ``t`` (and not yet released before step ``t``).

    Args:
        codes: 1D integer array of chart arrow codes ``(N,)`` in ``0..255``.

    Returns:
        Float32 array of shape ``(N, 4)`` with binary hold state before each step.
    """
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    n_steps = int(arr.shape[0])
    states = np.zeros((n_steps, constants.N_PANELS), dtype=np.float32)
    if n_steps <= 1:
        return states
    valid = (arr >= 0) & (arr < constants.N_ARROW_CLASSES)
    safe = np.where(valid, arr, 0)
    digits = constants.ARROW_TO_DIGITS[safe]
    idx = np.arange(n_steps, dtype=np.int64)[:, np.newaxis]
    is_start = (digits == 2) & valid[:, np.newaxis]
    is_end = (digits == 3) & valid[:, np.newaxis]
    last_start = np.maximum.accumulate(np.where(is_start, idx, -1), axis=0)
    last_end = np.maximum.accumulate(np.where(is_end, idx, -1), axis=0)
    states[1:] = (last_start[:-1] > last_end[:-1]).astype(np.float32)
    return states


def _build_valid_action_mask_lut() -> np.ndarray:
    """Precompute a read-only ``(16, 2, 2, 256)`` 2-foot hold-state validity LUT."""
    lut = np.ones((16, 2, 2, constants.N_ARROW_CLASSES), dtype=bool)
    digits = constants.ARROW_TO_DIGITS  # (256, 4)
    pressed = (digits == 1) | (digits == 2)
    released = digits == 3
    for hold_bits in range(16):
        h = [(hold_bits >> col) & 1 for col in range(constants.N_PANELS)]
        held_vec = np.array([bool(bit) for bit in h], dtype=bool)
        still_held = held_vec[None, :] & (~released)
        within_two_feet = np.sum(still_held | pressed, axis=-1) <= MAX_ACTIVE_PANELS
        for last_i, is_last_step in enumerate((False, True)):
            base = within_two_feet.copy()
            for col in range(constants.N_PANELS):
                col_d = digits[:, col]
                if h[col]:
                    base &= (
                        (col_d == 3) if is_last_step else ((col_d == 0) | (col_d == 3))
                    )
                else:
                    base &= (
                        ((col_d == 0) | (col_d == 1))
                        if is_last_step
                        else ((col_d == 0) | (col_d == 1) | (col_d == 2))
                    )
            lut[hold_bits, last_i, 1] = base
            non_empty = base.copy()
            non_empty[0] = False
            lut[hold_bits, last_i, 0] = non_empty if np.any(non_empty) else base
    lut.setflags(write=False)
    return lut


_VALID_ACTION_MASK_LUT = _build_valid_action_mask_lut()


def _build_two_foot_jump_mask_luts() -> tuple[np.ndarray, np.ndarray]:
    """Precompute read-only ``(16, 256)`` hold-legal 2-foot jump and pure-jump LUTs."""
    jump_lut = np.zeros((16, constants.N_ARROW_CLASSES), dtype=bool)
    for bits in range(16):
        jump_lut[bits] = _VALID_ACTION_MASK_LUT[bits, 0, 0] & constants.IS_JUMP_CLASS
    pure_jump_lut = jump_lut & (~constants.IS_HOLD_START_CLASS[None, :])
    jump_lut.setflags(write=False)
    pure_jump_lut.setflags(write=False)
    return jump_lut, pure_jump_lut


_TWO_FOOT_JUMP_MASK_LUT, _TWO_FOOT_PURE_JUMP_MASK_LUT = _build_two_foot_jump_mask_luts()


def _validate_hold_bits(hold_bits: int) -> int:
    """Validate that ``hold_bits`` is a non-bool integer in ``[0, 15]``."""
    if isinstance(hold_bits, (bool, np.bool_)) or not isinstance(
        hold_bits, (int, np.integer)
    ):
        raise ValueError(f"hold_bits must be an int in [0, 15], got {hold_bits!r}")
    bits = int(hold_bits)
    if not (0 <= bits < 16):
        raise ValueError(f"hold_bits must be in [0, 15], got {hold_bits!r}")
    return bits


def holding_to_bits(holding: np.ndarray) -> int:
    """Pack a length-4 active-hold indicator array into a 4-bit mask in ``[0, 15]``.

    Args:
        holding: Array of active hold indicators for panels ``(L, D, U, R)``.

    Returns:
        Integer bitmask in ``[0, 15]`` with bit ``c`` set when panel ``c`` is held.
    """
    arr = np.asarray(holding, dtype=np.float32).reshape(-1)
    bits = 0
    for col in range(min(constants.N_PANELS, int(arr.shape[0]))):
        if float(arr[col]) > 0.5:
            bits |= 1 << col
    return bits


def two_foot_jump_mask_table() -> np.ndarray:
    """Return the read-only ``(16, 256)`` mask LUT of 2-foot jumps (<= 2 active)."""
    return _TWO_FOOT_JUMP_MASK_LUT


def two_foot_pure_jump_mask_table() -> np.ndarray:
    """Return the read-only ``(16, 256)`` mask LUT of 2-foot non-hold jumps."""
    return _TWO_FOOT_PURE_JUMP_MASK_LUT


def two_foot_jump_mask(hold_bits: int) -> np.ndarray:
    """Return read-only ``(256,)`` mask of hold-legal 2-foot jump classes.

    Args:
        hold_bits: 4-bit active-hold bitmask in ``[0, 15]``.

    Returns:
        Read-only boolean array of shape ``(256,)``.

    Raises:
        ValueError: If ``hold_bits`` is not an int in ``[0, 15]``.
    """
    return _TWO_FOOT_JUMP_MASK_LUT[_validate_hold_bits(hold_bits)]


def two_foot_pure_jump_mask(hold_bits: int) -> np.ndarray:
    """Return read-only ``(256,)`` mask of hold-legal non-hold-start 2-foot jumps.

    Args:
        hold_bits: 4-bit active-hold bitmask in ``[0, 15]``.

    Returns:
        Read-only boolean array of shape ``(256,)``.

    Raises:
        ValueError: If ``hold_bits`` is not an int in ``[0, 15]``.
    """
    return _TWO_FOOT_PURE_JUMP_MASK_LUT[_validate_hold_bits(hold_bits)]


def count_hand_steps(codes: np.ndarray) -> tuple[int, int]:
    """Count steps exceeding 2 simultaneous active panels (hands and quads).

    A panel counts as active at step ``t`` when it is newly pressed (``1`` or
    ``2``) or held from an earlier step without being released (``3``) at ``t``.
    Out-of-range special tokens (``< 0`` or ``>= 256``) are treated as no-ops,
    matching :func:`compute_causal_hold_states`.

    Args:
        codes: 1D integer array of chart arrow codes ``(N,)`` in ``0..255``.

    Returns:
        Tuple ``(n_hands, n_quads)`` where ``n_hands`` counts steps with
        ``>= 3`` active panels (including quads) and ``n_quads`` counts steps
        with ``== 4`` active panels.
    """
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return 0, 0
    valid = (arr >= 0) & (arr < constants.N_ARROW_CLASSES)
    safe = np.where(valid, arr, 0)
    digits = constants.ARROW_TO_DIGITS[safe]
    held_before = compute_causal_hold_states(arr) > 0.5
    still_held = held_before & (digits != 3)
    pressed = ((digits == 1) | (digits == 2)) & valid[:, np.newaxis]
    n_active = np.sum(still_held | pressed, axis=-1)
    return int(np.sum(n_active >= 3)), int(np.sum(n_active == 4))


def _build_hold_bits_tables() -> tuple[np.ndarray, np.ndarray]:
    """Precompute read-only ``(16, 4)`` vector and ``(16, 256)`` transition LUTs."""
    vec_lut = np.zeros((16, constants.N_PANELS), dtype=np.float32)
    next_lut = np.zeros((16, constants.N_ARROW_CLASSES), dtype=np.uint8)
    digits = constants.ARROW_TO_DIGITS
    start_mask = np.sum(
        ((digits == 2).astype(np.int64)) << np.arange(constants.N_PANELS), axis=-1
    )
    end_mask = np.sum(
        ((digits == 3).astype(np.int64)) << np.arange(constants.N_PANELS), axis=-1
    )
    for bits in range(16):
        for col in range(constants.N_PANELS):
            vec_lut[bits, col] = 1.0 if ((bits >> col) & 1) else 0.0
        next_lut[bits] = ((bits | start_mask) & ~end_mask).astype(np.uint8)
    vec_lut.setflags(write=False)
    next_lut.setflags(write=False)
    return vec_lut, next_lut


_HOLD_BITS_VEC_LUT, _HOLD_BITS_NEXT_LUT = _build_hold_bits_tables()


def valid_action_mask_table() -> np.ndarray:
    """Return the read-only ``(16, 2, 2, 256)`` hold-state validity mask LUT."""
    return _VALID_ACTION_MASK_LUT


def hold_bits_vec_table() -> np.ndarray:
    """Return the read-only ``(16, 4)`` float32 hold-state vector LUT."""
    return _HOLD_BITS_VEC_LUT


def hold_bits_next_table() -> np.ndarray:
    """Return the read-only ``(16, 256)`` uint8 hold-bits transition LUT."""
    return _HOLD_BITS_NEXT_LUT


def valid_action_mask(
    holding: np.ndarray,
    *,
    is_last_step: bool = False,
    allow_empty: bool = False,
) -> np.ndarray:
    """Return a boolean ``(256,)`` mask of 2-foot StepMania-valid arrow classes.

    Enforces exact 2-state per-panel hold validity plus a 2-foot active-panel
    cap (``<= MAX_ACTIVE_PANELS`` simultaneous held-or-pressed panels):
      - ``FREE (0)`` panel: allows ``0`` (empty), ``1`` (tap), or ``2``
        (hold start, disallowed on ``is_last_step``); forbids ``3``.
      - ``HOLDING (1)`` panel: allows ``0`` (continue hold, disallowed on
        ``is_last_step``) or ``3`` (release); forbids ``1`` and ``2``.
      - Total active panels ``count(still_held | pressed) <= 2`` so 3-panel
        hands, 4-panel quads, and jumps during active holds are disallowed.

    Args:
        holding: Length-4 binary/boolean array indicating active holds prior to
            the current step.
        is_last_step: When True, requires every open hold to release and forbids
            starting new holds so no hold is left unterminated.
        allow_empty: When False, forbids class ``0`` (``0000``) unless no other
            valid action exists.

    Returns:
        Boolean array of shape ``(256,)`` where ``True`` marks legal classes.
    """
    h = np.asarray(holding, dtype=np.float32).reshape(constants.N_PANELS) > 0.5
    hold_bits = (
        int(bool(h[0]))
        | (int(bool(h[1])) << 1)
        | (int(bool(h[2])) << 2)
        | (int(bool(h[3])) << 3)
    )
    return _VALID_ACTION_MASK_LUT[
        hold_bits, int(bool(is_last_step)), int(bool(allow_empty))
    ].copy()


def fill_valid_action_mask(
    out_row: np.ndarray,
    holding: np.ndarray,
    *,
    is_last_step: bool = False,
    allow_empty: bool = False,
) -> None:
    """Copy the ``(256,)`` StepMania validity mask into ``out_row`` in-place.

    Args:
        out_row: Destination boolean array of shape ``(256,)``.
        holding: Length-4 active hold indicator array before the step.
        is_last_step: Whether this step is the final chart step (forbids hold starts).
        allow_empty: Whether the empty class (``0``) is permitted.
    """
    hold_bits = (
        (1 if float(holding[0]) > 0.5 else 0)
        | (2 if float(holding[1]) > 0.5 else 0)
        | (4 if float(holding[2]) > 0.5 else 0)
        | (8 if float(holding[3]) > 0.5 else 0)
    )
    np.copyto(
        out_row,
        _VALID_ACTION_MASK_LUT[
            hold_bits, 1 if is_last_step else 0, 1 if allow_empty else 0
        ],
    )


def update_hold_state(holding: np.ndarray, arrow_code: int) -> np.ndarray:
    """Advance a 4-panel hold state vector by one emitted arrow class.

    Args:
        holding: Length-4 float/bool array of active holds before ``arrow_code``.
        arrow_code: Emitted arrow class in ``0..255``.

    Returns:
        Updated length-4 float32 hold state vector.
    """
    nxt = (
        np.asarray(holding, dtype=np.float32).reshape(constants.N_PANELS) > 0.5
    ).astype(np.float32)
    code = int(arrow_code)
    if 0 <= code < constants.N_ARROW_CLASSES:
        digits = constants.ARROW_TO_DIGITS[code]
        for col in range(constants.N_PANELS):
            d = int(digits[col])
            if d == 2:
                nxt[col] = 1.0
            elif d == 3:
                nxt[col] = 0.0
    return nxt


def panel_recency_features(
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    current_beat: float,
    *,
    max_beats: float = constants.MAX_DELTA_BEATS,
) -> np.ndarray:
    """Compute normalized ``log1p(beats_since_last_active)`` 4-panel features.

    Panels that have never been active prior to ``current_beat`` saturate at
    ``1.0``.

    Args:
        last_active_beat: Float64 length-4 beat timestamps of each panel's last
            active press (tap or hold start).
        has_active: Boolean length-4 mask indicating which panels have been
            active at least once.
        current_beat: Beat position of the current step.
        max_beats: Saturation horizon in beats (default ``16.0``).

    Returns:
        Float32 array of shape ``(4,)`` in ``[0.0, 1.0]``.
    """
    denom = math.log1p(float(max_beats))
    out = np.ones((constants.N_PANELS,), dtype=np.float32)
    active = np.asarray(has_active, dtype=bool).reshape(constants.N_PANELS)
    if np.any(active):
        last_b = np.asarray(last_active_beat, dtype=np.float64).reshape(
            constants.N_PANELS
        )
        delta = np.clip(float(current_beat) - last_b[active], 0.0, float(max_beats))
        out[active] = (np.log1p(delta) / denom).astype(np.float32)
    return out


def update_panel_recency_state(
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    arrow_code: int,
    step_beat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Advance panel-recency tracking state by one emitted arrow class.

    Args:
        last_active_beat: Float64 length-4 beat timestamps before ``arrow_code``.
        has_active: Boolean length-4 mask of panels active before ``arrow_code``.
        arrow_code: Emitted arrow class in ``0..255``.
        step_beat: Beat position of the emitted step.

    Returns:
        Updated ``(last_active_beat, has_active)`` tuple.
    """
    nxt_beat = np.asarray(last_active_beat, dtype=np.float64).copy()
    nxt_active = np.asarray(has_active, dtype=bool).copy()
    code = int(arrow_code)
    if 0 <= code < constants.N_ARROW_CLASSES:
        digits = constants.ARROW_TO_DIGITS[code]
        for col in range(constants.N_PANELS):
            d = int(digits[col])
            if d in (1, 2):
                nxt_active[col] = True
                nxt_beat[col] = float(step_beat)
    return nxt_beat, nxt_active


def compute_causal_panel_recency(
    codes: np.ndarray,
    beats: np.ndarray,
    *,
    max_beats: float = constants.MAX_DELTA_BEATS,
) -> np.ndarray:
    """Compute strictly causal 4-panel recency features prior to each step.

    ``recency[t, c]`` equals
    ``log1p(beats_since_last_active) / log1p(max_beats)`` computed solely from
    steps ``< t`` where panel ``c`` had a tap (``1``) or hold start (``2``).
    Before a panel's first active step, its value saturates at ``1.0``.

    Args:
        codes: 1D integer array of chart arrow codes ``(N,)`` in ``0..255``.
        beats: 1D float array of step beat positions ``(N,)``.
        max_beats: Saturation horizon in beats (default ``16.0``).

    Returns:
        Float32 array of shape ``(N, 4)`` in ``[0.0, 1.0]``.
    """
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    beat_arr = np.asarray(beats, dtype=np.float64).reshape(-1)
    n_steps = int(arr.shape[0])
    recency = np.ones((n_steps, constants.N_PANELS), dtype=np.float32)
    if n_steps <= 1:
        return recency
    valid = (arr >= 0) & (arr < constants.N_ARROW_CLASSES)
    safe = np.where(valid, arr, 0)
    digits = constants.ARROW_TO_DIGITS[safe]
    active = ((digits == 1) | (digits == 2)) & valid[:, np.newaxis]
    ev_beat = np.where(active, beat_arr[:, np.newaxis], -np.inf)
    last_beat = np.maximum.accumulate(ev_beat, axis=0)
    prev_beat = last_beat[:-1]
    has_active = np.isfinite(prev_beat)
    max_b = float(max_beats)
    denom = math.log1p(max_b)
    delta = np.clip(
        beat_arr[1:, np.newaxis] - np.where(has_active, prev_beat, 0.0),
        0.0,
        max_b,
    )
    vals = (np.log1p(delta) / denom).astype(np.float32)
    recency[1:] = np.where(has_active, vals, np.float32(1.0))
    return recency


def compute_sequence_ergonomics(
    codes: np.ndarray,
    delta_beats_prev: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute chart validity and basic DDR choreography ergonomics metrics.

    Args:
        codes: 1D array of arrow codes ``(N,)`` in ``0..255``.
        delta_beats_prev: Optional ``(N,)`` beat intervals since previous step,
            used to flag rapid same-panel repeats (jacks <= 0.5 beats).

    Returns:
        Dictionary with validity rate, violation count, panel balance, jump
        rate, hold-start rate, and same-panel repeat/jack rates.
    """
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    n_steps = int(arr.shape[0])
    if n_steps == 0:
        return {
            "n_steps": 0.0,
            "hard_validity": 1.0,
            "n_violations": 0.0,
            "hold_start_rate": 0.0,
            "jump_rate": 0.0,
            "same_panel_repeat_rate": 0.0,
            "fast_jack_rate": 0.0,
            "panel_entropy": 0.0,
        }
    clipped = np.clip(arr, 0, constants.N_ARROW_CLASSES - 1)
    violations, _hold_ends, _examples = metrics.compute_chart_validity_violations(
        clipped
    )
    hard_validity = float(np.clip(1.0 - violations / max(1.0, 4.0 * n_steps), 0.0, 1.0))

    digits = constants.ARROW_TO_DIGITS[clipped]  # (N, 4)
    active = (digits == 1) | (digits == 2)  # (N, 4) newly pressed panels
    hold_start_rate = float(np.mean(np.any(digits == 2, axis=-1)))
    jump_rate = float(np.mean(np.sum(active, axis=-1) >= 2))

    # Same-panel repeat: step t presses a panel that step t-1 also pressed.
    if n_steps > 1:
        repeats = np.any(active[1:] & active[:-1], axis=-1)
        same_panel_repeat_rate = float(np.mean(repeats))
        if delta_beats_prev is not None:
            db = np.asarray(delta_beats_prev, dtype=np.float64).reshape(-1)
            fast_mask = db[1:] <= 0.5001
            fast_jack_rate = (
                float(np.mean(repeats[fast_mask])) if np.any(fast_mask) else 0.0
            )
        else:
            fast_jack_rate = same_panel_repeat_rate
    else:
        same_panel_repeat_rate = 0.0
        fast_jack_rate = 0.0

    panel_counts = active.sum(axis=0).astype(np.float64)
    total_presses = float(panel_counts.sum())
    if total_presses > 0.0:
        probs = panel_counts / total_presses
        nz = probs[probs > 0.0]
        panel_entropy = float(-np.sum(nz * np.log2(nz)) / 2.0)  # normalized to [0, 1]
    else:
        panel_entropy = 0.0

    return {
        "n_steps": float(n_steps),
        "hard_validity": hard_validity,
        "n_violations": float(violations),
        "hold_start_rate": hold_start_rate,
        "jump_rate": jump_rate,
        "same_panel_repeat_rate": same_panel_repeat_rate,
        "fast_jack_rate": fast_jack_rate,
        "panel_entropy": panel_entropy,
    }


@dataclasses.dataclass(frozen=True)
class FootStanceState:
    """Strictly causal 2-foot DDR/ITG stance state prior to the current step.

    Attributes:
        last_foot: Foot used on the previous single step (``"L"``, ``"R"``, or
            ``None``).
        foot_l_panel: Current panel index ``0..3`` for the left foot, or ``None``.
        foot_r_panel: Current panel index ``0..3`` for the right foot, or ``None``.
        held_owner: Sorted ``(panel, foot_label)`` pairs for active holds.
        prev_panel: Panel pressed on the immediately preceding single step.
        prev_single_beat: Beat position of the preceding single step.
        prev_single_time: Timestamp in seconds of the preceding single step.
        consec_du_count: Count of consecutive single-foot center (D/U) steps.
        steps_since_jump: Steps elapsed since the last jump/hand (``0`` right
            after a jump, ``None`` before the first jump).
        steps_since_hold_end: Steps elapsed since the last hold release (``0``
            right after a hold end, ``None`` before the first hold end).
    """

    last_foot: str | None = None
    foot_l_panel: int | None = None
    foot_r_panel: int | None = None
    held_owner: tuple[tuple[int, str], ...] = ()
    prev_panel: int | None = None
    prev_single_beat: float | None = None
    prev_single_time: float | None = None
    consec_du_count: int = 0
    steps_since_jump: int | None = None
    steps_since_hold_end: int | None = None


def _is_fast_jack_repeat(
    panel: int,
    delta_beats: float | None,
    delta_times: float | None,
) -> bool:
    """Return True when a same-panel repeat stays on the same foot as a jack.

    Args:
        panel: Panel index in ``0..3``.
        delta_beats: Beat gap since the preceding single step, or ``None``.
        delta_times: Time gap in seconds since the preceding single step, or ``None``.

    Returns:
        True for same-foot jack, False for alternating footswitch.
    """
    if panel in (0, 3):
        return True
    if delta_beats is not None:
        return delta_beats <= _FAST_JACK_MAX_BEATS
    if delta_times is not None:
        return delta_times <= _FAST_JACK_MAX_SEC
    return False


def is_crossed_stance(state: FootStanceState) -> bool:
    """Return True when the left foot rests strictly right of the right foot.

    Args:
        state: Causal 2-foot stance state.

    Returns:
        True iff both feet have known panels and ``x(L) > x(R)``.
    """
    return (
        state.foot_l_panel is not None
        and state.foot_r_panel is not None
        and _PANEL_X[int(state.foot_l_panel)] > _PANEL_X[int(state.foot_r_panel)]
    )


def foot_stance_features(state: FootStanceState) -> np.ndarray:
    """Encode a causal :class:`FootStanceState` into a 15-dim float32 vector.

    Layout (``constants.FOOT_STANCE_DIM = 15``):
      - ``[0:3]``: ``last_foot`` one-hot ``[is_L, is_R, is_none]``
      - ``[3:7]``: ``foot_L_panel`` 4-panel one-hot (zeros if unknown)
      - ``[7:11]``: ``foot_R_panel`` 4-panel one-hot (zeros if unknown)
      - ``[11]``: ``crossed`` flag (``1.0`` iff both feet known and ``x(L) > x(R)``)
      - ``[12]``: normalized ``log1p(consec_DU_count)`` in ``[0, 1]``
      - ``[13]``: normalized ``log1p(steps_since_jump)`` (``1.0`` before first jump)
      - ``[14]``: normalized ``log1p(steps_since_hold_end)`` (``1.0`` before first end)

    Args:
        state: Causal 2-foot stance prior to the current step.

    Returns:
        Float32 array of shape ``(15,)``.
    """
    out = np.zeros((constants.FOOT_STANCE_DIM,), dtype=np.float32)
    if state.last_foot == "L":
        out[0] = 1.0
    elif state.last_foot == "R":
        out[1] = 1.0
    else:
        out[2] = 1.0

    if state.foot_l_panel is not None:
        out[3 + int(state.foot_l_panel)] = 1.0
    if state.foot_r_panel is not None:
        out[7 + int(state.foot_r_panel)] = 1.0

    if is_crossed_stance(state):
        out[11] = 1.0

    du_clipped = min(float(max(0, state.consec_du_count)), _MAX_DU_STREAK)
    out[12] = float(math.log1p(du_clipped) / math.log1p(_MAX_DU_STREAK))

    if state.steps_since_jump is None:
        out[13] = 1.0
    else:
        j_clipped = min(float(max(0, state.steps_since_jump)), _MAX_STEPS_SINCE)
        out[13] = float(math.log1p(j_clipped) / math.log1p(_MAX_STEPS_SINCE))

    if state.steps_since_hold_end is None:
        out[14] = 1.0
    else:
        h_clipped = min(float(max(0, state.steps_since_hold_end)), _MAX_STEPS_SINCE)
        out[14] = float(math.log1p(h_clipped) / math.log1p(_MAX_STEPS_SINCE))

    return out


def update_foot_stance_state(
    state: FootStanceState,
    arrow_code: int,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
) -> FootStanceState:
    """Advance causal 2-foot stance state by one emitted/observed arrow class.

    Preserves strict Klein-4 mirror equivariance: under ``L<->R`` reflections
    (modes ``1`` and ``3``), ``L`` and ``R`` foot roles swap symmetrically while
    panels permute under ``MIRROR_PANEL_PERMS[mode]``; under ``D<->U`` (mode
    ``2``), ``L``/``R`` roles remain fixed while panels permute.

    Args:
        state: Causal stance prior to ``arrow_code``.
        arrow_code: Emitted/observed arrow class in ``0..255``.
        step_beat: Optional beat position of the step for jack detection.
        step_time_sec: Optional timestamp in seconds for jack detection.

    Returns:
        Updated :class:`FootStanceState`.
    """
    next_since_jump = (
        state.steps_since_jump + 1 if state.steps_since_jump is not None else None
    )
    next_since_he = (
        state.steps_since_hold_end + 1
        if state.steps_since_hold_end is not None
        else None
    )
    code = int(arrow_code)
    if not 0 <= code < constants.N_ARROW_CLASSES:
        return dataclasses.replace(
            state,
            steps_since_jump=next_since_jump,
            steps_since_hold_end=next_since_he,
        )

    row = constants.ARROW_TO_DIGITS[code]
    held = dict(state.held_owner)
    had_release = False
    for panel in range(constants.N_PANELS):
        if int(row[panel]) == 3:
            held.pop(panel, None)
            had_release = True
    if had_release:
        next_since_he = 0

    pressed = [p for p in range(constants.N_PANELS) if int(row[p]) in (1, 2)]
    if not pressed:
        return FootStanceState(
            last_foot=state.last_foot,
            foot_l_panel=state.foot_l_panel,
            foot_r_panel=state.foot_r_panel,
            held_owner=tuple(sorted(held.items())),
            prev_panel=state.prev_panel,
            prev_single_beat=state.prev_single_beat,
            prev_single_time=state.prev_single_time,
            consec_du_count=state.consec_du_count,
            steps_since_jump=next_since_jump,
            steps_since_hold_end=next_since_he,
        )

    if len(pressed) >= 2:
        new_l: int | None
        new_r: int | None
        has_l_panel = 0 in pressed
        has_r_panel = 3 in pressed
        if has_l_panel and has_r_panel:
            new_l, new_r = 0, 3
        elif has_l_panel:
            new_l = 0
            if len(pressed) == 2:
                new_r = pressed[1]
            else:
                new_r = state.foot_r_panel if state.foot_r_panel in (1, 2) else None
        elif has_r_panel:
            new_r = 3
            if len(pressed) == 2:
                new_l = pressed[0]
            else:
                new_l = state.foot_l_panel if state.foot_l_panel in (1, 2) else None
        else:
            # Pure D+U jump: preserve known L/R assignment if exactly one/both
            # center panels were already anchored; otherwise stay L/R-symmetric.
            if state.foot_l_panel in (1, 2) and state.foot_r_panel not in (1, 2):
                new_l = state.foot_l_panel
                new_r = 3 - new_l
            elif state.foot_r_panel in (1, 2) and state.foot_l_panel not in (1, 2):
                new_r = state.foot_r_panel
                new_l = 3 - new_r
            elif (
                state.foot_l_panel in (1, 2)
                and state.foot_r_panel in (1, 2)
                and state.foot_l_panel != state.foot_r_panel
            ):
                new_l = state.foot_l_panel
                new_r = state.foot_r_panel
            else:
                new_l, new_r = None, None

        for p in pressed:
            if int(row[p]) == 2:
                if p == new_l:
                    held[p] = "L"
                elif p == new_r:
                    held[p] = "R"
                else:
                    held[p] = "?"
        return FootStanceState(
            last_foot=None,
            foot_l_panel=new_l,
            foot_r_panel=new_r,
            held_owner=tuple(sorted(held.items())),
            prev_panel=None,
            prev_single_beat=None,
            prev_single_time=None,
            consec_du_count=0,
            steps_since_jump=0,
            steps_since_hold_end=next_since_he,
        )

    panel = pressed[0]
    next_du = state.consec_du_count + 1 if panel in (1, 2) else 0
    delta_beats = (
        float(step_beat) - state.prev_single_beat
        if (step_beat is not None and state.prev_single_beat is not None)
        else None
    )
    delta_times = (
        float(step_time_sec) - state.prev_single_time
        if (step_time_sec is not None and state.prev_single_time is not None)
        else None
    )

    pinned = {
        owner
        for p_held, owner in held.items()
        if p_held != panel and owner in ("L", "R")
    }
    chosen: str | None
    if "L" in pinned and "R" not in pinned:
        chosen = "R"
    elif "R" in pinned and "L" not in pinned:
        chosen = "L"
    elif state.last_foot is not None:
        if (
            state.prev_panel is not None
            and panel == state.prev_panel
            and _is_fast_jack_repeat(panel, delta_beats, delta_times)
        ):
            chosen = state.last_foot
        else:
            chosen = "R" if state.last_foot == "L" else "L"
    else:
        if panel == 0:
            chosen = "L"
        elif panel == 3:
            chosen = "R"
        elif state.foot_l_panel in (0, 3) and state.foot_r_panel in (1, 2):
            chosen = "R" if panel == state.foot_r_panel else "L"
        elif state.foot_r_panel in (0, 3) and state.foot_l_panel in (1, 2):
            chosen = "L" if panel == state.foot_l_panel else "R"
        else:
            chosen = None

    new_l = panel if chosen == "L" else state.foot_l_panel
    new_r = panel if chosen == "R" else state.foot_r_panel
    if int(row[panel]) == 2:
        held[panel] = chosen if chosen is not None else "?"

    return FootStanceState(
        last_foot=chosen,
        foot_l_panel=new_l,
        foot_r_panel=new_r,
        held_owner=tuple(sorted(held.items())),
        prev_panel=panel,
        prev_single_beat=float(step_beat) if step_beat is not None else None,
        prev_single_time=float(step_time_sec) if step_time_sec is not None else None,
        consec_du_count=next_du,
        steps_since_jump=next_since_jump,
        steps_since_hold_end=next_since_he,
    )


def compute_causal_foot_stance(
    codes: np.ndarray,
    beats: np.ndarray | None = None,
    times_sec: np.ndarray | None = None,
) -> np.ndarray:
    """Compute strictly causal 2-foot stance features ``(N, 15)`` prior to each step.

    Args:
        codes: 1D integer array of chart arrow codes ``(N,)`` in ``0..255``.
        beats: Optional 1D float array of step beat positions ``(N,)``.
        times_sec: Optional 1D float array of step timestamps in seconds ``(N,)``.

    Returns:
        Float32 array of shape ``(N, constants.FOOT_STANCE_DIM)``.
    """
    arr = np.asarray(codes, dtype=np.int64).reshape(-1)
    n_steps = int(arr.shape[0])
    beat_arr = (
        np.asarray(beats, dtype=np.float64).reshape(-1) if beats is not None else None
    )
    time_arr = (
        np.asarray(times_sec, dtype=np.float64).reshape(-1)
        if times_sec is not None
        else None
    )
    out = np.zeros((n_steps, constants.FOOT_STANCE_DIM), dtype=np.float32)
    state = FootStanceState()
    for t_idx in range(n_steps):
        out[t_idx] = foot_stance_features(state)
        b_val = float(beat_arr[t_idx]) if beat_arr is not None else None
        t_val = float(time_arr[t_idx]) if time_arr is not None else None
        state = update_foot_stance_state(state, int(arr[t_idx]), b_val, t_val)
    return out


def mirror_foot_stance_features(features: np.ndarray, mode: int) -> np.ndarray:
    """Apply Klein-4 mirror symmetry to ``(..., 15)`` causal 2-foot stance features.

    Under ``L<->R`` symmetries (``mode in {1, 3}``), swaps ``L``/``R`` foot
    assignments (``last_foot[0:2]`` and ``foot_L_panel <-> foot_R_panel``) while
    permuting both 4-panel one-hots via ``MIRROR_PANEL_PERMS[mode]``. Under
    ``D<->U`` (``mode == 2``), permutes the panel axes without swapping feet.

    Args:
        features: Float array of shape ``(..., 15)``.
        mode: Mirror symmetry id in ``{0, 1, 2, 3}``.

    Returns:
        Mirrored array with the same shape and dtype as ``features``.

    Raises:
        ValueError: If ``mode`` is not in ``MIRROR_MODES``.
    """
    mode_i = int(mode)
    if mode_i not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror mode must be in {constants.MIRROR_MODES}, got {mode_i}"
        )
    if mode_i == 0:
        return features
    out = np.array(features, copy=True)
    l_panel = mirror_panel_features(features[..., 3:7], mode_i)
    r_panel = mirror_panel_features(features[..., 7:11], mode_i)
    if mode_i in (1, 3):
        out[..., 0] = features[..., 1]
        out[..., 1] = features[..., 0]
        out[..., 3:7] = r_panel
        out[..., 7:11] = l_panel
    else:
        out[..., 3:7] = l_panel
        out[..., 7:11] = r_panel
    return out
