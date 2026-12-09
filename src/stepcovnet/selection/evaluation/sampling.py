"""Sampling, playability guards, rate control, and ensemble logit blending."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import math
from collections.abc import Iterator, Mapping, Sequence

import numpy as np
import torch

from stepcovnet.selection import constants, hold_state

SEQ_ATTN_MODEL_TYPES = (
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
    constants.MODEL_TYPE_K4_DELTANET,
    constants.MODEL_TYPE_K4_ITGPT,
)


FREERUN_CACHE_MODES = ("auto", "exact", "off")


_NOTE_KIND_CLASS_ARRAYS: tuple[np.ndarray, ...] = tuple(
    np.asarray(idx, dtype=np.int64) for idx in constants.NOTE_KIND_CLASS_INDICES
)


NOTE_KIND_MASK_MAT: np.ndarray = np.zeros(
    (len(constants.NOTE_KIND_CLASS_INDICES), constants.N_ARROW_CLASSES),
    dtype=np.float64,
)


for _nk_row_i, _nk_cols in enumerate(_NOTE_KIND_CLASS_ARRAYS):
    NOTE_KIND_MASK_MAT[_nk_row_i, _nk_cols] = 1.0


def validate_freerun_cache_mode(freerun_cache_mode: str) -> str:
    """Validate free-run cache mode selector against supported values."""
    if freerun_cache_mode not in FREERUN_CACHE_MODES:
        raise ValueError(
            f"freerun_cache_mode must be one of {FREERUN_CACHE_MODES}, got {freerun_cache_mode!r}"
        )
    return freerun_cache_mode


def supports_incremental_freerun_cache(model: torch.nn.Module) -> bool:
    """Return True when ``model`` supports ``freerun_cache_mode='auto'`` stepping."""
    return (
        hasattr(model, "forward_step")
        and hasattr(model, "init_freerun_cache")
        and bool(getattr(model, "supports_freerun_cache", True))
    )


def apply_itgpt_repetition_penalty(
    logits: np.ndarray,
    history: list[int],
    *,
    base: float = 1.07,
    window: int = 20,
    min_ngram: int = 4,
    max_ngram: int = 8,
) -> np.ndarray:
    """Apply ITGPT §5.1 scaling n-gram repetition penalty over recent history.

    If emitting token ``c`` would repeat an n-gram of length ``l in [4, 8]``
    within the last ``window`` steps, penalizes logit ``c`` by
    ``scale = base ** (l - 3)``: for positive logits ``val / scale`` (matching
    standard NLP repetition penalty), and using a shift-invariant
    ``math.log(scale)`` floor so negative log-probabilities near ``0.0`` (from
    ``blend_selection_logits`` or ``CausalEnsembleMetaStacker``) are still
    damped by at least ``p' <= p / scale``.

    Args:
        logits: 1D float32 array of shape ``(256,)``.
        history: Previously emitted arrow codes.
        base: Repetition penalty base (ITGPT: ``1.07``; ``<= 1.0`` disables).
        window: Number of recent steps inspected (ITGPT: ``20``).
        min_ngram: Shortest n-gram length penalized (ITGPT: ``4``).
        max_ngram: Longest n-gram length penalized (ITGPT: ``8``).

    Returns:
        Penalized copy of ``logits``.
    """
    if base <= 1.0 or len(history) < min_ngram:
        return logits
    recent = history[-int(window) :]
    penalized = logits.copy()
    max_scale: dict[int, float] = {}
    for length in range(int(min_ngram), min(int(max_ngram), len(recent)) + 1):
        prefix = recent[-(length - 1) :]
        for start in range(0, len(recent) - length + 1):
            if recent[start : start + length - 1] == prefix:
                offending = recent[start + length - 1]
                scale = float(base ** (length - 3))
                prev = max_scale.get(offending, 1.0)
                if scale > prev:
                    max_scale[offending] = scale
    for token_id, scale in max_scale.items():
        if 0 <= token_id < penalized.shape[0]:
            val = float(penalized[token_id])
            delta = val - val / scale if val > 0.0 else abs(val * scale - val)
            penalized[token_id] = val - max(delta, math.log(scale))
    return penalized


def validate_note_kind_temperature(note_kind_temperature: float) -> float:
    """Validate that note-kind softmax temperature is finite and strictly positive.

    Args:
        note_kind_temperature: Candidate note-kind temperature ``T_nk``.

    Returns:
        Validated finite ``float`` strictly greater than ``0.0``.

    Raises:
        ValueError: If ``note_kind_temperature`` is non-finite or ``<= 0.0``.
    """
    t_nk = float(note_kind_temperature)
    if not math.isfinite(t_nk) or t_nk <= 0.0:
        raise ValueError(
            f"note_kind_temperature must be finite and > 0.0, got {note_kind_temperature!r}"
        )
    return t_nk


def _scale_kind_probs(
    kind_probs: np.ndarray,
    note_kind_temperature: float,
) -> np.ndarray:
    """Apply note-kind temperature ``T_nk`` to non-zero kind marginals.

    Computes ``p_k ** (1 / T_nk)`` in log-space so masked-out (zero) kinds
    never regain mass and very small ``T_nk`` values do not underflow to all
    zeros.
    """
    t_nk = validate_note_kind_temperature(note_kind_temperature)
    if abs(t_nk - 1.0) <= 1e-12:
        return kind_probs
    pos = kind_probs > 0.0
    if not np.any(pos):
        return kind_probs
    log_k = np.log(kind_probs[pos]) / t_nk
    log_k -= float(np.max(log_k))
    out = np.zeros_like(kind_probs)
    out[pos] = np.exp(log_k)
    return out


def sample_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = False,
    note_kind_temperature: float = 1.0,
) -> int:
    """Select one arrow class from ``(256,)`` logits via argmax or nucleus sampling.

    Args:
        logits: Unnormalized class scores of shape ``(256,)``.
        rng: NumPy random generator used when sampling stochastically.
        greedy: When True, return ``argmax(logits)``.
        temperature: Softmax sampling temperature for arrow direction logits
            (``<= 0`` falls back to greedy).
        top_p: Cumulative probability mass kept for nucleus sampling.
        kind_preserving_top_p: When True and ``top_p > 0``, first sample
            note kind (``single_tap``, ``jump_or_hand``, ``hold_start``,
            ``hold_end``, ``empty``) from its ``T=1.0`` marginal distribution
            (optionally tempered by ``note_kind_temperature``), then apply
            ``temperature`` and ``top_p`` nucleus truncation within that note
            kind. Prevents ``temperature < 1`` and ``top_p`` from suppressing
            hold-start and jump tails under sharp single-tap peaks.
        note_kind_temperature: Independent softmax temperature ``T_nk`` for
            note-kind marginals (must be finite and ``> 0.0``; ``1.0``
            preserves exact unsharpened marginals; ``< 1.0`` sharpens note-kind
            selection without sharpening within-kind arrow entropy).

    Returns:
        Sampled arrow class integer in ``0..255``.
    """
    t_nk = validate_note_kind_temperature(note_kind_temperature)
    if greedy or temperature <= 0.0:
        return int(np.argmax(logits))
    logits_f64 = logits.astype(np.float64)
    invalid_mask = logits <= -1e8
    raw_scaled = logits_f64 - float(np.max(logits_f64))
    raw_probs = np.exp(raw_scaled)
    raw_probs[~np.isfinite(raw_probs) | invalid_mask] = 0.0
    raw_total = float(raw_probs.sum())
    if abs(float(temperature) - 1.0) <= 1e-12:
        total = raw_total
        if not np.isfinite(total) or total <= 0.0:
            return int(np.argmax(logits))
        probs = raw_probs / total
        kind_src = probs
    else:
        scaled = logits_f64 / float(temperature)
        scaled -= float(np.max(scaled))
        probs = np.exp(scaled)
        probs[~np.isfinite(probs) | invalid_mask] = 0.0
        total = float(probs.sum())
        if not np.isfinite(total) or total <= 0.0:
            return int(np.argmax(logits))
        probs /= total
        kind_src = (
            raw_probs / raw_total
            if (np.isfinite(raw_total) and raw_total > 0.0)
            else probs
        )

    has_nk_temp = abs(t_nk - 1.0) > 1e-12

    if kind_preserving_top_p and top_p > 0.0:
        kind_probs = NOTE_KIND_MASK_MAT @ kind_src
        if has_nk_temp:
            kind_probs = _scale_kind_probs(kind_probs, t_nk)
        kind_total = float(kind_probs.sum())
        if np.isfinite(kind_total) and kind_total > 0.0:
            kind_probs /= kind_total
            chosen_kind = int(rng.choice(len(kind_probs), p=kind_probs))
            class_idx = _NOTE_KIND_CLASS_ARRAYS[chosen_kind]
            sub_probs = probs[class_idx]
            sub_total = float(sub_probs.sum())
            if np.isfinite(sub_total) and sub_total > 0.0:
                sub_probs = sub_probs / sub_total
                if top_p < 1.0:
                    order = np.argsort(sub_probs)[::-1]
                    sorted_sub = sub_probs[order]
                    cum = np.cumsum(sorted_sub)
                    cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
                    cutoff = max(1, min(cutoff, class_idx.shape[0]))
                    kept_idx = class_idx[order[:cutoff]]
                    kept_probs = sorted_sub[:cutoff]
                    kept_probs = kept_probs / float(kept_probs.sum())
                    return int(rng.choice(kept_idx, p=kept_probs))
                return int(rng.choice(class_idx, p=sub_probs))

    if has_nk_temp:
        kind_probs = _scale_kind_probs(NOTE_KIND_MASK_MAT @ kind_src, t_nk)
        factored = np.zeros_like(probs)
        for k_i, class_idx in enumerate(_NOTE_KIND_CLASS_ARRAYS):
            k_mass = float(kind_probs[k_i])
            if k_mass <= 0.0:
                continue
            sub = probs[class_idx]
            sub_sum = float(sub.sum())
            if np.isfinite(sub_sum) and sub_sum > 0.0:
                factored[class_idx] = k_mass * (sub / sub_sum)
        f_total = float(factored.sum())
        if np.isfinite(f_total) and f_total > 0.0:
            probs = factored / f_total

    if 0.0 < top_p < 1.0:
        order = np.argsort(probs)[::-1]
        sorted_probs = probs[order]
        cum = np.cumsum(sorted_probs)
        cutoff = int(np.searchsorted(cum, top_p, side="left")) + 1
        cutoff = max(1, min(cutoff, probs.shape[0]))
        kept_idx = order[:cutoff]
        kept_probs = sorted_probs[:cutoff]
        kept_probs = kept_probs / float(kept_probs.sum())
        return int(rng.choice(kept_idx, p=kept_probs))
    return int(rng.choice(probs.shape[0], p=probs))


VALID_ENSEMBLE_BLEND_MODES: tuple[str, ...] = ("probs", "logits")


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


_RATE_CONTROL_BAND_TABLES: dict[
    str, dict[str, tuple[tuple[float, float], tuple[float, float]]]
] = {
    "v4": DEFAULT_PAD_NOTE_KIND_BANDS,
    "cp0": CP0_PAD_NOTE_KIND_BANDS,
    "cp0_hihold": CP0_HIHOLD_PAD_NOTE_KIND_BANDS,
    "cp0_hihold2": CP0_HIHOLD2_PAD_NOTE_KIND_BANDS,
}


VALID_RATE_CONTROL_BANDS: tuple[str, ...] = (
    "v4",
    "cp0",
    "cp0_hihold",
    "cp0_hihold2",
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
) -> np.ndarray | None:
    """Return boolean mask of single-panel presses forcing a hold-coincident doublestep."""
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
    doublestep_mask = (
        _SINGLE_PRESS_MASK
        & (~_PRESS_DIGITS_MASK[:, int(foot_state.prev_panel)])
        & other_pinned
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

    ds_mask = _doublestep_single_press_mask(foot_state)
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
) -> np.ndarray:
    """Subtract ``penalty`` from hold-coincident single steps forcing a doublestep.

    Targets the causal hold-coincident doublestep mechanism where an active hold
    owned by the opposite foot remains unreleased (``row[p_h] != 3``) while the
    chart emits a single press on a panel different from ``foot_state.prev_panel``,
    forcing ``chosen == last_foot``. Releasing the hold, repeating
    ``prev_panel``, or playing a jump remain unpenalized.

    Preserves strict Klein-4 mirror equivariance because ``last_foot`` and
    ``held_owner`` swap roles identically under ``L<->R`` reflections while panel
    indices permute equivariantly.

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        foot_state: Causal 2-foot stance prior to the current step.
        penalty: Non-negative additive logit penalty (``<= 0`` disables).

    Returns:
        Penalized copy of ``logits``, or ``logits`` unchanged when inactive or
        when no single-panel action triggers a hold-coincident doublestep.
    """
    if penalty <= 0.0:
        return logits
    doublestep_mask = _doublestep_single_press_mask(foot_state)
    if doublestep_mask is None:
        return logits
    out = logits.copy()
    out[doublestep_mask] -= float(penalty)
    return out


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


def resolve_pad_rate_control_spec(
    difficulty: str,
    *,
    bands: str | None = None,
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Return ``((hold_min, hold_max), (jump_min, jump_max), tap_cap)``."""
    key = str(difficulty).strip().lower()
    band_mode = validate_rate_control_bands(
        _ACTIVE_RATE_CONTROL_BANDS.get() if bands is None else bands
    )
    band_table = _RATE_CONTROL_BAND_TABLES[band_mode]
    hold_band, jump_band = band_table.get(key, ((0.030, 0.085), (0.035, 0.075)))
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
    crossover_min_raw_prob: float = DEFAULT_CROSSOVER_MIN_RAW_PROB
    s1_hold_rc_gate: float = 0.0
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
        self.crossover_deadband = validate_crossover_deadband(self.crossover_deadband)
        self.crossover_min_raw_prob = float(self.crossover_min_raw_prob)
        self.s1_hold_rc_gate = validate_s1_hold_rc_gate(self.s1_hold_rc_gate)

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
    ) -> NoteKindRateController:
        """Construct a controller configured for ``difficulty``."""
        (h_min, h_max), (j_min, j_max), tap_cap = resolve_pad_rate_control_spec(
            difficulty, bands=bands
        )
        h_min, h_max = resolve_s1_hold_rate_bands(
            h_min,
            h_max,
            s1_hold_start_probs,
            strength=s1_hold_rate_control,
        )
        c_min, c_max = resolve_pad_crossover_band(difficulty)
        return cls(
            hold_min=h_min,
            hold_max=h_max,
            jump_min=j_min,
            jump_max=j_max,
            max_taps_while_held=tap_cap,
            crossover_min=c_min,
            crossover_max=c_max,
            crossover_deadband=validate_crossover_deadband(crossover_deadband),
            s1_hold_rc_gate=validate_s1_hold_rc_gate(s1_hold_rc_gate),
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
        legal_mask: np.ndarray | None = None,
        precomputed_crossed_mask: np.ndarray | None = None,
        s1_hold_prob: float | None = None,
    ) -> np.ndarray:
        """Apply deadband hold/jump/crossover adjustments and hold tap-cap pressure."""
        h_delta = 0.0
        j_delta = 0.0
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

            if h_delta > 0.0 or j_delta > 0.0:
                raw_probs = _compute_raw_probs(logits)
                if raw_probs is not None:
                    if (
                        h_delta > 0.0
                        and float(raw_probs[constants.IS_HOLD_START_CLASS].sum())
                        < self.min_raw_hold_prob
                    ):
                        h_delta = 0.0
                    if (
                        j_delta > 0.0
                        and float(raw_probs[constants.IS_JUMP_CLASS].sum())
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
                out[_SINGLE_HOLD_START_CLASS] += h_delta
            elif h_delta < 0.0:
                out[constants.IS_HOLD_START_CLASS] += h_delta
            if j_delta != 0.0:
                out[_PURE_JUMP_CLASS] += j_delta
            for p in overheld_panels:
                not_release = constants.ARROW_TO_DIGITS[:, p] != 3
                pen = (
                    20.0
                    if int(self.taps_while_held[p]) > self.max_taps_while_held
                    else 4.0
                )
                out[not_release] -= pen

        if c_delta > 0.0 and foot_state is not None:
            out = apply_crossover_penalty(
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
        if 0 <= code_i < constants.N_ARROW_CLASSES and bool(_SINGLE_PRESS_MASK[code_i]):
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


DEFAULT_S1_HOLD_PRIOR_ALPHA: float = 1.0
DEFAULT_S1_HOLD_PRIOR_CENTER: float = 0.25
DEFAULT_S1_HOLD_END_ALPHA: float = 0.0
DEFAULT_S1_HOLD_END_CENTER: float = 0.68
DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD: str = "none"
VALID_S1_HOLD_PRIOR_JUMP_GUARDS: tuple[str, ...] = (
    "none",
    "scale_non_jump",
    "gate_jump",
    "preserve_jump_odds",
)
DEFAULT_S1_SLOT_PROB_GATE_WIDTH: float = 0.15


def validate_s1_hold_prior_jump_guard(jump_guard: str) -> str:
    """Validate Stage-1 hold-prior jump-guard mode.

    Args:
        jump_guard: Jump-protection mode for positive Stage-1 hold prior.

    Returns:
        Normalized jump-guard mode string.

    Raises:
        ValueError: If ``jump_guard`` is not in ``VALID_S1_HOLD_PRIOR_JUMP_GUARDS``.
    """
    norm = str(jump_guard).strip().lower()
    if norm not in VALID_S1_HOLD_PRIOR_JUMP_GUARDS:
        raise ValueError(
            "s1_hold_prior_jump_guard must be one of "
            f"{VALID_S1_HOLD_PRIOR_JUMP_GUARDS}, got {jump_guard!r}"
        )
    return norm


DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY: dict[str, tuple[float, float]] = {
    "beginner": (0.0, 0.25),
    "easy": (1.0, 0.12),
    "medium": (1.0, 0.18),
    "hard": (1.0, 0.25),
    "challenge": (1.0, 0.25),
}


def resolve_s1_hold_prior_params(
    difficulty: str,
    *,
    alpha: float = DEFAULT_S1_HOLD_PRIOR_ALPHA,
    center: float = DEFAULT_S1_HOLD_PRIOR_CENTER,
    per_difficulty: bool = False,
) -> tuple[float, float]:
    """Resolve effective ``(alpha, center)`` for Stage-1 hold-start prior."""
    alpha_f = float(alpha)
    center_f = float(center)
    if not per_difficulty or alpha_f == 0.0:
        return alpha_f, center_f
    key = str(difficulty).strip().lower()
    spec = DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY.get(key)
    if spec is None:
        return alpha_f, center_f
    diff_alpha, diff_center = spec
    scale = alpha_f / DEFAULT_S1_HOLD_PRIOR_ALPHA
    return float(diff_alpha * scale), float(diff_center)


def compute_s1_slot_confidence_gate(
    slot_prob: float,
    *,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Return smooth confidence gate in ``[0, 1]`` from Stage-1 ``slot_prob``.

    Returns ``1.0`` when ``slot_gate <= 0.0`` or inputs are non-finite.
    """
    gate_f = float(slot_gate)
    if not math.isfinite(gate_f) or gate_f <= 0.0:
        return 1.0
    p_f = float(slot_prob)
    if not math.isfinite(p_f):
        return 1.0
    width_f = float(slot_gate_width)
    if not math.isfinite(width_f) or width_f <= 1e-6:
        return 1.0 if p_f >= gate_f else 0.0
    lo = gate_f - width_f
    return float(min(max((p_f - lo) / width_f, 0.0), 1.0))


def calibrate_s1_hold_start_probs(
    s1_hold_probs: np.ndarray | None,
    s1_slot_probs: np.ndarray | None,
    *,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> np.ndarray | None:
    """Gate Stage-1 ``hold_start`` probabilities using Stage-1 ``slot_prob`` confidence."""
    if s1_hold_probs is None or s1_slot_probs is None:
        return s1_hold_probs
    gate_f = float(slot_gate)
    if not math.isfinite(gate_f) or gate_f <= 0.0:
        return s1_hold_probs
    hp = np.asarray(s1_hold_probs, dtype=np.float32).reshape(-1)
    sp = np.asarray(s1_slot_probs, dtype=np.float32).reshape(-1)
    if hp.shape[0] != sp.shape[0]:
        raise ValueError(
            f"s1_slot_probs length ({sp.shape[0]}) must match s1_hold_probs ({hp.shape[0]})"
        )
    if hp.size == 0:
        return hp.copy()
    width_f = float(slot_gate_width)
    sp_clean = np.where(np.isfinite(sp), np.clip(sp, 0.0, 1.0), 1.0)
    if not math.isfinite(width_f) or width_f <= 1e-6:
        gates = np.where(sp_clean >= gate_f, 1.0, 0.0).astype(np.float32)
    else:
        gates = np.clip((sp_clean - (gate_f - width_f)) / width_f, 0.0, 1.0).astype(
            np.float32
        )
    hp_clean = np.where(np.isfinite(hp), np.clip(hp, 0.0, 1.0), 0.0).astype(np.float32)
    return (hp_clean * gates).astype(np.float32)


def compute_s1_hold_prior_bias(
    s1_hold_probs: np.ndarray | None,
    t_idx: int,
    *,
    alpha: float = DEFAULT_S1_HOLD_PRIOR_ALPHA,
    center: float = DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_slot_probs: np.ndarray | None = None,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Compute additive Stage-2 hold-start logit prior from Stage-1 ``hold_event`` prob.

    Args:
        s1_hold_probs: Optional 1D array of per-step Stage-1 hold-start
            probabilities aligned with the decoded onset sequence.
        t_idx: Current step index.
        alpha: Scaling weight multiplying ``(clip(p, 0, 1) * gate - center)``.
        center: Centering probability threshold above which hold starts are boosted.
        s1_slot_probs: Optional 1D array of per-step Stage-1 slot probabilities.
        slot_gate: Confidence floor below which ``s1_hold_probs`` is attenuated
            (``<= 0.0`` disables slot-probability gating).
        slot_gate_width: Linear transition width below ``slot_gate``.

    Returns:
        Scalar logit bias to add to ``hold_start_bias``, or ``0.0`` when inactive.
    """
    alpha_f = float(alpha)
    if (
        s1_hold_probs is None
        or alpha_f == 0.0
        or t_idx < 0
        or t_idx >= int(s1_hold_probs.shape[0])
    ):
        return 0.0
    p = float(s1_hold_probs[t_idx])
    if not math.isfinite(p):
        return 0.0
    p_eff = min(max(p, 0.0), 1.0)
    if (
        s1_slot_probs is not None
        and float(slot_gate) > 0.0
        and 0 <= t_idx < int(s1_slot_probs.shape[0])
    ):
        p_eff *= compute_s1_slot_confidence_gate(
            float(s1_slot_probs[t_idx]),
            slot_gate=slot_gate,
            slot_gate_width=slot_gate_width,
        )
    return alpha_f * (p_eff - float(center))


def validate_s1_hold_end_params(alpha: float, center: float) -> tuple[float, float]:
    """Validate Stage-1 ``hold_end`` prior scaling ``alpha`` and ``center``."""
    alpha_f = float(alpha)
    if not math.isfinite(alpha_f) or alpha_f < 0.0:
        raise ValueError(f"s1_hold_end_alpha must be finite and >= 0.0, got {alpha!r}")
    center_f = float(center)
    if not math.isfinite(center_f) or not (0.0 <= center_f <= 1.0):
        raise ValueError(
            f"s1_hold_end_center must be finite and in [0.0, 1.0], got {center!r}"
        )
    return alpha_f, center_f


def compute_s1_hold_end_bias(
    s1_hold_end_probs: np.ndarray | None,
    t_idx: int,
    *,
    holding: np.ndarray | None,
    alpha: float = DEFAULT_S1_HOLD_END_ALPHA,
    center: float = DEFAULT_S1_HOLD_END_CENTER,
    s1_slot_probs: np.ndarray | None = None,
    slot_gate: float = 0.0,
    slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
) -> float:
    """Compute active-hold-gated Stage-2 ``hold_end`` logit bias from Stage-1 probs.

    Returns ``0.0`` when ``alpha == 0.0``, ``s1_hold_end_probs`` is ``None`` or
    out of bounds, or no panel is currently held (``not np.any(holding > 0)``).
    """
    alpha_f = float(alpha)
    if (
        s1_hold_end_probs is None
        or not math.isfinite(alpha_f)
        or alpha_f == 0.0
        or holding is None
        or not bool(np.any(np.asarray(holding) > 0.0))
        or t_idx < 0
        or t_idx >= int(s1_hold_end_probs.shape[0])
    ):
        return 0.0
    p = float(s1_hold_end_probs[t_idx])
    if not math.isfinite(p):
        return 0.0
    delta = min(max(p, 0.0), 1.0) - float(center)
    if (
        s1_slot_probs is not None
        and float(slot_gate) > 0.0
        and 0 <= t_idx < int(s1_slot_probs.shape[0])
    ):
        delta *= compute_s1_slot_confidence_gate(
            float(s1_slot_probs[t_idx]),
            slot_gate=slot_gate,
            slot_gate_width=slot_gate_width,
        )
    return alpha_f * delta


def apply_s1_hold_prior_with_jump_guard(
    logits: np.ndarray,
    delta: float,
    *,
    jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Apply Stage-1 hold-start prior ``delta`` with optional jump protection.

    Args:
        logits: 1D array of pre-prior Stage-2 class logits of shape ``(256,)``.
        delta: Signed Stage-1 hold-start prior logit bias.
        jump_guard: Jump-protection mode (``"none"``, ``"scale_non_jump"``,
            ``"gate_jump"``, or ``"preserve_jump_odds"``).
        valid_mask: Optional boolean legality mask restricting the pre-prior
            softmax probability calculation.

    Returns:
        Logit array with the guarded Stage-1 hold prior applied.
    """
    guard = validate_s1_hold_prior_jump_guard(jump_guard)
    delta_f = float(delta)
    if delta_f == 0.0 or not math.isfinite(delta_f):
        return logits
    if guard == "none" or delta_f < 0.0:
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += delta_f
        return out
    probs = _compute_raw_probs(logits, valid_mask=valid_mask)
    if probs is None:
        return logits
    if guard == "scale_non_jump":
        p_jump = float(probs[constants.IS_JUMP_CLASS].sum())
        eff_delta = delta_f * min(max(1.0 - p_jump, 0.0), 1.0)
        if eff_delta == 0.0:
            return logits
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += eff_delta
        return out
    if guard == "gate_jump":
        p_jump = float(probs[constants.IS_JUMP_CLASS].sum())
        p_hold_start = float(probs[constants.IS_HOLD_START_CLASS].sum())
        if p_jump > p_hold_start:
            return logits
        out = logits.copy()
        out[constants.IS_HOLD_START_CLASS] += delta_f
        return out
    p_non_jump = float(probs[~constants.IS_JUMP_CLASS].sum())
    p_hold = float(probs[_NON_JUMP_HOLD_START_CLASS].sum())
    if p_hold <= 0.0 or p_non_jump <= 0.0:
        return logits
    frac = min(max(p_hold / p_non_jump, 0.0), 1.0)
    jump_shift = (
        delta_f + math.log(frac)
        if delta_f > 500.0
        else math.log1p(math.expm1(delta_f) * frac)
    )
    out = logits.copy()
    out[_NON_JUMP_HOLD_START_CLASS] += delta_f
    if jump_shift != 0.0:
        out[constants.IS_JUMP_CLASS] += jump_shift
    return out


VALID_MBR_MODES: tuple[str, ...] = ("mbr", "map")


def validate_hold_lookahead_options(
    hold_lookahead: int,
    mbr_beam: int,
    *,
    hold_lookahead_margin: float = 0.0,
    mbr_mode: str = "mbr",
) -> tuple[int, int, float, str]:
    """Validate constrained hold-state lookahead and MBR decoding parameters.

    Args:
        hold_lookahead: Lookahead horizon ``H >= 0`` (``0`` disables lookahead).
        mbr_beam: Candidate beam width ``K >= 1`` (``<= 1`` disables branching).
        hold_lookahead_margin: Finite non-negative log-probability gap gate
            above which lookahead is skipped (``0.0`` triggers on all steps
            with hold-state divergence in top-``K``).
        mbr_mode: Trajectory aggregation rule (``"mbr"`` or ``"map"``).

    Returns:
        Validated ``(horizon, beam_width, margin, mbr_mode)`` tuple.

    Raises:
        ValueError: If any parameter is out of bounds or non-finite.
    """
    if isinstance(hold_lookahead, bool) or int(hold_lookahead) < 0:
        raise ValueError(
            f"hold_lookahead must be an integer >= 0, got {hold_lookahead!r}"
        )
    if isinstance(mbr_beam, bool) or int(mbr_beam) < 1:
        raise ValueError(f"mbr_beam must be an integer >= 1, got {mbr_beam!r}")
    margin_f = float(hold_lookahead_margin)
    if not math.isfinite(margin_f) or margin_f < 0.0:
        raise ValueError(
            f"hold_lookahead_margin must be finite and >= 0.0, got {hold_lookahead_margin!r}"
        )
    mode_s = str(mbr_mode).strip().lower()
    if mode_s not in VALID_MBR_MODES:
        raise ValueError(f"mbr_mode must be one of {VALID_MBR_MODES}, got {mbr_mode!r}")
    return int(hold_lookahead), int(mbr_beam), margin_f, mode_s


def score_step_logits(
    raw_logits: np.ndarray,
    *,
    generated: list[int],
    holding: np.ndarray,
    is_last_step: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    beats: np.ndarray | None = None,
    t_idx: int = 0,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    foot_state: hold_state.FootStanceState | None = None,
    times_sec: np.ndarray | None = None,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    streak_penalty: float = DEFAULT_STREAK_PENALTY,
    s1_slot_prob: float | None = None,
    s1_slot_gate: float = 0.0,
    s1_slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    s1_slot_penalty: float = 0.0,
    s1_hold_prior_bias: float = 0.0,
    s1_hold_prior_jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_bias: float = 0.0,
    hold_dur_release_bias: np.ndarray | None = None,
) -> np.ndarray:
    """Apply repetition, hold, playability penalties, and validity mask to step logits."""
    guard = validate_s1_hold_prior_jump_guard(s1_hold_prior_jump_guard)
    logits_v = apply_itgpt_repetition_penalty(
        raw_logits, generated, base=repetition_penalty_base
    )
    legal_mask: np.ndarray | None = (
        (
            precomputed_legal_mask
            if precomputed_legal_mask is not None
            else hold_state.valid_action_mask(holding, is_last_step=is_last_step)
        )
        if (enforce_validity or float(crossover_penalty) < 0.0)
        else None
    )
    if guard == "none":
        total_hold_bias = float(hold_start_bias) + float(s1_hold_prior_bias)
        if total_hold_bias != 0.0:
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] += total_hold_bias
    else:
        if hold_start_bias != 0.0:
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] += float(hold_start_bias)
        if float(s1_hold_prior_bias) != 0.0:
            logits_v = apply_s1_hold_prior_with_jump_guard(
                logits_v,
                float(s1_hold_prior_bias),
                jump_guard=guard,
                valid_mask=legal_mask if enforce_validity else None,
            )
    he_bias = float(s1_hold_end_bias)
    if (
        he_bias != 0.0
        and math.isfinite(he_bias)
        and bool(np.any(np.asarray(holding) > 0.0))
    ):
        he_mask = (
            legal_mask
            if legal_mask is not None
            else (
                precomputed_legal_mask
                if precomputed_legal_mask is not None
                else hold_state.valid_action_mask(holding, is_last_step=is_last_step)
            )
        )
        if bool(np.any(he_mask[constants.IS_HOLD_END_CLASS])):
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_END_CLASS] += he_bias
    if hold_dur_release_bias is not None and bool(np.any(np.asarray(holding) > 0.5)):
        hd_arr = np.asarray(hold_dur_release_bias, dtype=np.float32).reshape(-1)
        if hd_arr.shape[0] == constants.N_PANELS:
            for p_idx in range(constants.N_PANELS):
                if float(holding[p_idx]) > 0.5:
                    b_p = float(hd_arr[p_idx])
                    if math.isfinite(b_p) and abs(b_p) > 1e-6:
                        if logits_v is raw_logits:
                            logits_v = logits_v.copy()
                        logits_v[_PANEL_RELEASE_MASKS[p_idx]] += b_p
    if (
        s1_slot_prob is not None
        and float(s1_slot_gate) > 0.0
        and float(s1_slot_penalty) > 0.0
    ):
        gate = compute_s1_slot_confidence_gate(
            float(s1_slot_prob),
            slot_gate=s1_slot_gate,
            slot_gate_width=s1_slot_gate_width,
        )
        if gate < 1.0:
            pen = float(s1_slot_penalty) * (1.0 - gate)
            logits_v = logits_v.copy()
            logits_v[constants.IS_HOLD_START_CLASS] -= pen
            logits_v[_PURE_JUMP_CLASS] -= pen
    logits_v = apply_short_hold_chain_guard(
        logits_v,
        generated,
        beats,
        t_idx,
        holding,
        penalty=hold_chain_penalty,
    )
    logits_v = apply_same_panel_streak_guard(
        logits_v, generated, penalty=streak_penalty
    )
    if float(crossover_penalty) != 0.0 and foot_state is not None:
        step_beat = (
            float(beats[t_idx])
            if beats is not None and 0 <= t_idx < int(beats.shape[0])
            else None
        )
        step_time = (
            float(times_sec[t_idx])
            if times_sec is not None and 0 <= t_idx < int(times_sec.shape[0])
            else None
        )
        logits_v = apply_crossover_penalty(
            logits_v,
            foot_state,
            penalty=crossover_penalty,
            step_beat=step_beat,
            step_time_sec=step_time,
            legal_mask=legal_mask if float(crossover_penalty) < 0.0 else None,
            precomputed_crossed_mask=precomputed_crossed_mask,
        )
    if doublestep_penalty > 0.0 and foot_state is not None:
        logits_v = apply_doublestep_penalty(
            logits_v,
            foot_state,
            penalty=doublestep_penalty,
        )
    if enforce_validity:
        assert legal_mask is not None
        logits_v = np.where(legal_mask, logits_v, -1e9)
    return logits_v


def finalize_step_choice(
    raw_logits: np.ndarray,
    *,
    generated: list[int],
    holding: np.ndarray,
    is_last_step: bool,
    rng: np.random.Generator,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    beats: np.ndarray | None = None,
    t_idx: int = 0,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    foot_state: hold_state.FootStanceState | None = None,
    times_sec: np.ndarray | None = None,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    precomputed_legal_mask: np.ndarray | None = None,
    precomputed_crossed_mask: np.ndarray | None = None,
    streak_penalty: float = DEFAULT_STREAK_PENALTY,
    note_kind_temperature: float = 1.0,
    s1_slot_prob: float | None = None,
    s1_slot_gate: float = 0.0,
    s1_slot_gate_width: float = DEFAULT_S1_SLOT_PROB_GATE_WIDTH,
    s1_slot_penalty: float = 0.0,
    s1_hold_prior_bias: float = 0.0,
    s1_hold_prior_jump_guard: str = DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_bias: float = 0.0,
    hold_dur_release_bias: np.ndarray | None = None,
) -> int:
    """Apply repetition penalty, hold/playability penalties, legality mask, and sample one token."""
    logits_v = score_step_logits(
        raw_logits,
        generated=generated,
        holding=holding,
        is_last_step=is_last_step,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        beats=beats,
        t_idx=t_idx,
        hold_chain_penalty=hold_chain_penalty,
        foot_state=foot_state,
        times_sec=times_sec,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        precomputed_legal_mask=precomputed_legal_mask,
        precomputed_crossed_mask=precomputed_crossed_mask,
        streak_penalty=streak_penalty,
        s1_slot_prob=s1_slot_prob,
        s1_slot_gate=s1_slot_gate,
        s1_slot_gate_width=s1_slot_gate_width,
        s1_slot_penalty=s1_slot_penalty,
        s1_hold_prior_bias=s1_hold_prior_bias,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_bias=s1_hold_end_bias,
        hold_dur_release_bias=hold_dur_release_bias,
    )
    return sample_from_logits(
        logits_v,
        rng,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        note_kind_temperature=note_kind_temperature,
    )


def normalize_ensemble_weights(
    n_models: int, weights: Sequence[float] | None
) -> tuple[float, ...]:
    """Validate and normalize ensemble weights so they sum to 1.0.

    Args:
        n_models: Number of ensemble members.
        weights: Optional sequence of non-negative weights.

    Returns:
        Normalized tuple of floats summing to 1.0.

    Raises:
        ValueError: If ``n_models < 1``, lengths mismatch, or weights sum ``<= 0``.
    """
    if n_models < 1:
        raise ValueError(f"Expected at least 1 model, got {n_models}")
    if weights is None:
        return tuple(1.0 / float(n_models) for _ in range(n_models))
    if len(weights) != n_models:
        raise ValueError(
            f"weights length ({len(weights)}) must match checkpoints ({n_models})"
        )
    vals = [float(w) for w in weights]
    if any(w < 0.0 or not math.isfinite(w) for w in vals):
        raise ValueError(f"weights must be finite non-negative, got {vals!r}")
    total = sum(vals)
    if total <= 0.0:
        raise ValueError(f"weights must have positive sum, got {vals!r}")
    return tuple(w / total for w in vals)


def blend_selection_logits(
    logits_list: Sequence[np.ndarray],
    weights: Sequence[float],
    *,
    mode: str = "probs",
) -> np.ndarray:
    """Blend ``(..., 256)`` logit arrays across models via probs or logits.

    Args:
        logits_list: Per-model float32 logit arrays of identical shape.
        weights: Normalized model weights summing to 1.0.
        mode: ``"probs"`` (weighted softmax average converted to log-probs) or
            ``"logits"`` (weighted linear combination of raw logits).

    Returns:
        Blended float32 logit array matching ``logits_list[0].shape``.

    Raises:
        ValueError: If ``mode`` is invalid or inputs are empty/mismatched.
    """
    if not logits_list or len(logits_list) != len(weights):
        raise ValueError("logits_list and weights must be non-empty of equal length")
    if mode not in VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(f"mode must be in {VALID_ENSEMBLE_BLEND_MODES}, got {mode!r}")

    if mode == "logits":
        blended = np.zeros_like(logits_list[0], dtype=np.float64)
        for arr, w in zip(logits_list, weights, strict=True):
            blended += float(w) * np.asarray(arr, dtype=np.float64)
        return blended.astype(np.float32)

    blended_probs = np.zeros_like(logits_list[0], dtype=np.float64)
    for arr, w in zip(logits_list, weights, strict=True):
        x = np.asarray(arr, dtype=np.float64)
        x_max = np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(x - x_max)
        probs = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        blended_probs += float(w) * probs
    return np.log(np.clip(blended_probs, 1e-12, None)).astype(np.float32)


__all__ = [
    "SEQ_ATTN_MODEL_TYPES",
    "FREERUN_CACHE_MODES",
    "NOTE_KIND_MASK_MAT",
    "validate_freerun_cache_mode",
    "validate_note_kind_temperature",
    "supports_incremental_freerun_cache",
    "apply_itgpt_repetition_penalty",
    "sample_from_logits",
    "VALID_ENSEMBLE_BLEND_MODES",
    "DEFAULT_HOLD_CHAIN_PENALTY",
    "apply_short_hold_chain_guard",
    "DEFAULT_STREAK_SOFT_START",
    "DEFAULT_STREAK_HARD_CAP",
    "DEFAULT_STREAK_PENALTY",
    "apply_same_panel_streak_guard",
    "DEFAULT_PAD_NOTE_KIND_BANDS",
    "CP0_PAD_NOTE_KIND_BANDS",
    "CP0_HIHOLD_PAD_NOTE_KIND_BANDS",
    "CP0_HIHOLD2_PAD_NOTE_KIND_BANDS",
    "VALID_RATE_CONTROL_BANDS",
    "validate_rate_control_bands",
    "rate_control_bands_scope",
    "DEFAULT_PAD_HOLD_TAP_CAPS",
    "DEFAULT_S1_HOLD_PRIOR_ALPHA",
    "DEFAULT_S1_HOLD_PRIOR_CENTER",
    "DEFAULT_S1_HOLD_END_ALPHA",
    "DEFAULT_S1_HOLD_END_CENTER",
    "DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD",
    "VALID_S1_HOLD_PRIOR_JUMP_GUARDS",
    "DEFAULT_S1_SLOT_PROB_GATE_WIDTH",
    "DEFAULT_S1_HOLD_PRIOR_BY_DIFFICULTY",
    "validate_s1_hold_prior_jump_guard",
    "validate_s1_hold_end_params",
    "resolve_s1_hold_prior_params",
    "compute_s1_slot_confidence_gate",
    "calibrate_s1_hold_start_probs",
    "compute_s1_hold_prior_bias",
    "compute_s1_hold_end_bias",
    "apply_s1_hold_prior_with_jump_guard",
    "DEFAULT_CROSSOVER_MIN_RAW_PROB",
    "DEFAULT_PAD_CROSSOVER_BANDS",
    "resolve_pad_crossover_band",
    "validate_crossover_deadband",
    "apply_crossover_penalty",
    "apply_doublestep_penalty",
    "resolve_pad_rate_control_spec",
    "validate_s1_hold_rate_control",
    "validate_s1_hold_rc_gate",
    "get_s1_hold_prob_at_step",
    "resolve_s1_hold_rate_bands",
    "NoteKindRateController",
    "VALID_MBR_MODES",
    "validate_hold_lookahead_options",
    "score_step_logits",
    "finalize_step_choice",
    "normalize_ensemble_weights",
    "blend_selection_logits",
]
