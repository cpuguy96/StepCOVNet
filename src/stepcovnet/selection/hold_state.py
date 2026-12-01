"""Mirror symmetries, 4-panel hold-state tracking, and validity masks."""

from __future__ import annotations

import math

import numpy as np

from stepcovnet import metrics
from stepcovnet.selection import constants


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


def valid_action_mask(
    holding: np.ndarray,
    *,
    is_last_step: bool = False,
    allow_empty: bool = False,
) -> np.ndarray:
    """Return a boolean ``(256,)`` mask of StepMania-valid arrow classes.

    Enforces exact 2-state per-panel hold validity:
      - ``FREE (0)`` panel: allows ``0`` (empty), ``1`` (tap), or ``2``
        (hold start, disallowed on ``is_last_step``); forbids ``3``.
      - ``HOLDING (1)`` panel: allows ``0`` (continue hold, disallowed on
        ``is_last_step``) or ``3`` (release); forbids ``1`` and ``2``.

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
    digits = constants.ARROW_TO_DIGITS  # (256, 4)
    mask = np.ones((constants.N_ARROW_CLASSES,), dtype=bool)
    for col in range(constants.N_PANELS):
        col_d = digits[:, col]
        if h[col]:
            if is_last_step:
                mask &= col_d == 3
            else:
                mask &= (col_d == 0) | (col_d == 3)
        else:
            if is_last_step:
                mask &= (col_d == 0) | (col_d == 1)
            else:
                mask &= (col_d == 0) | (col_d == 1) | (col_d == 2)
    if not allow_empty:
        non_empty = mask.copy()
        non_empty[0] = False
        if np.any(non_empty):
            mask = non_empty
    return mask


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
