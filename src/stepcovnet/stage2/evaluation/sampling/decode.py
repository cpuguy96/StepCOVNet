"""Core autoregressive step sampling, temperature scaling, and ensemble logit blending."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import torch

from stepcovnet.stage2 import constants

__all__ = [
    "FREERUN_CACHE_MODES",
    "NOTE_KIND_MASK_MAT",
    "SEQ_ATTN_MODEL_TYPES",
    "VALID_ENSEMBLE_BLEND_MODES",
    "apply_itgpt_repetition_penalty",
    "blend_selection_logits",
    "normalize_ensemble_weights",
    "sample_from_logits",
    "supports_incremental_freerun_cache",
    "validate_freerun_cache_mode",
    "validate_note_kind_temperature",
]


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
    exempt_code: int | None = None,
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
        exempt_code: Optional token id exempted from repetition damping (e.g.
            same-panel jack continuation during active repeated drum hits).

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
                if exempt_code is not None and offending == int(exempt_code):
                    continue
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
