"""Soft Forward-Backward HMM beat-pattern marginal decoding (train-only priors)."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, overload

import numpy as np
import torch

from stepcovnet.dataset_prep import training_index
from stepcovnet.itgpt import config, constants, datasets, losses

_PROB_EPS = 1e-6


def _safe_logit_np(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities to clipped float64 logits."""
    clipped = np.clip(np.asarray(probs, dtype=np.float64), _PROB_EPS, 1.0 - _PROB_EPS)
    return np.log(clipped / (1.0 - clipped))


def _sigmoid_np(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable float64 sigmoid."""
    z = np.clip(np.asarray(logits, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-z))


def _logsumexp_np(
    values: np.ndarray,
    *,
    axis: int,
    keepdims: bool = False,
) -> np.ndarray:
    """Compute numerically stable log-sum-exp along ``axis`` in float64."""
    max_val = np.max(values, axis=axis, keepdims=True)
    shifted = values - max_val
    out = max_val + np.log(np.sum(np.exp(shifted), axis=axis, keepdims=True))
    if not keepdims:
        return np.squeeze(out, axis=axis)
    return out


def mine_beat_vocab_transitions(
    train_charts: Sequence[Any],
    vocab_patterns: np.ndarray | torch.Tensor | None = None,
    vocab_size: int = 126,
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mine canonical beat-pattern unigram and bigram HMM log-priors from train charts.

    Args:
        train_charts: Training split chart objects exposing ``.slots`` ``(T, 48)``.
        vocab_patterns: Optional canonical binary table ``(K + 1, 48)`` (row ``0``
            must be empty ``0^48``; e.g. ``model.beat_vocab_patterns``). When None,
            mines top-``vocab_size`` non-empty patterns strictly from ``train_charts``.
        vocab_size: Number of non-empty canonical patterns to mine when
            ``vocab_patterns`` is None (default ``126`` -> ``K+1 = 127`` states).
        smoothing: Positive Laplace smoothing scale (default ``1.0`` uses ``0.5``
            unigram and ``0.05`` bigram pseudo-counts).

    Returns:
        Tuple ``(vocab_patterns, log_uni, log_trans)`` where:
            - ``vocab_patterns``: Float64 binary array ``(K + 1, 48)``.
            - ``log_uni``: Float64 canonical log unigram probabilities ``(K + 1,)``.
            - ``log_trans``: Float64 canonical log transition matrix ``(K + 1, K + 1)``
              with rows summing to canonical-or-other probability mass cleanly.

    Raises:
        ValueError: If ``train_charts`` is empty, ``smoothing <= 0``, or
            ``vocab_patterns`` has invalid shape.
    """
    if not train_charts:
        raise ValueError("train_charts must be non-empty when mining HMM transitions")
    smooth = float(smoothing)
    if smooth <= 0.0:
        raise ValueError(f"smoothing must be > 0, got {smoothing}")

    if vocab_patterns is None:
        vocab_np = (
            losses.mine_beat_vocab_patterns(train_charts, vocab_size=int(vocab_size))
            .detach()
            .cpu()
            .numpy()
            .astype(np.float64)
        )
    else:
        if isinstance(vocab_patterns, torch.Tensor):
            vocab_raw = vocab_patterns.detach().cpu().numpy()
        else:
            vocab_raw = np.asarray(vocab_patterns)
        if vocab_raw.ndim != 2 or vocab_raw.shape[1] != constants.N_SLOTS:
            raise ValueError(
                f"Expected vocab_patterns shape (K+1, {constants.N_SLOTS}), "
                f"got {vocab_raw.shape}"
            )
        if vocab_raw.shape[0] < 1:
            raise ValueError("vocab_patterns must contain at least row 0 (empty)")
        vocab_np = (vocab_raw >= 0.5).astype(np.float64)

    k_canon = int(vocab_np.shape[0])
    n_cls = k_canon + 1  # state k_canon holds out-of-vocab ("other") beats
    shifts = np.arange(constants.N_SLOTS, dtype=np.uint64)
    vocab_bits_u64 = (vocab_np >= 0.5).astype(np.uint64)
    vocab_codes = np.asarray(
        np.sum(vocab_bits_u64 << shifts[None, :], axis=1, dtype=np.uint64),
        dtype=np.uint64,
    )
    pat_to_id: dict[int, int] = {0: 0}
    for idx in range(1, k_canon):
        code_int = int(vocab_codes[idx])
        if code_int != 0:
            pat_to_id.setdefault(code_int, idx)

    uni_c = np.full(n_cls, 0.5 * smooth, dtype=np.float64)
    bi_c = np.full((n_cls, n_cls), 0.05 * smooth, dtype=np.float64)
    for chart in train_charts:
        slots = getattr(chart, "slots", None)
        if slots is None or len(slots) == 0:
            continue
        sb = (np.asarray(slots, dtype=np.float32) >= 0.5).astype(np.uint64)
        codes = np.asarray(
            np.sum(sb << shifts[None, :], axis=1, dtype=np.uint64),
            dtype=np.uint64,
        )
        ids = np.array(
            [pat_to_id.get(int(val), k_canon) for val in codes],
            dtype=np.int64,
        )
        np.add.at(uni_c, ids, 1.0)
        if ids.size > 1:
            np.add.at(bi_c, (ids[:-1], ids[1:]), 1.0)

    p_uni = uni_c / uni_c.sum()
    p_cond = bi_c / bi_c.sum(axis=1, keepdims=True)
    log_uni = np.log(p_uni[:k_canon])
    log_trans = np.log(p_cond[:k_canon, :k_canon])
    return vocab_np, log_uni, log_trans


def mine_transitions_for_split(
    dataset_config: config.ItgptDatasetConfig,
    *,
    split: str = training_index.SPLIT_TRAIN,
    vocab_patterns: np.ndarray | torch.Tensor | None = None,
    vocab_size: int = 126,
    smoothing: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mine HMM transitions strictly from the ``train`` split (refuses val/test).

    Loads training metadata with lazy MERT caching and ``cache_features=False``
    so mining ``.slots`` does not preload audio tensors into host RAM.
    """
    norm_split = str(split).strip().lower()
    if norm_split != training_index.SPLIT_TRAIN:
        raise ValueError(
            "HMM beat transitions must be mined strictly from the 'train' split "
            f"(refusing split={split!r} to prevent evaluation leakage)"
        )
    train_ds_cfg = dataclasses.replace(
        dataset_config,
        lazy_mert_cache_size=max(1, int(dataset_config.lazy_mert_cache_size or 8)),
        cache_features=False,
    )
    train_charts = datasets.load_split_charts(train_ds_cfg, training_index.SPLIT_TRAIN)
    return mine_beat_vocab_transitions(
        train_charts,
        vocab_patterns=vocab_patterns,
        vocab_size=vocab_size,
        smoothing=smoothing,
    )


def resolve_gamma_bounds(
    gamma_min: float | None,
    gamma_max: float | None,
) -> tuple[float, float] | None:
    """Validate optional dynamic transition exponent bounds ``(gamma_min, gamma_max)``."""
    if (gamma_min is None) != (gamma_max is None):
        raise ValueError(
            "gamma_min and gamma_max must either both be provided or both be None"
        )
    if gamma_min is None or gamma_max is None:
        return None
    g_min = float(gamma_min)
    g_max = float(gamma_max)
    if g_min < 0.0 or g_max < 0.0:
        raise ValueError(
            f"gamma_min and gamma_max must be >= 0, got {(gamma_min, gamma_max)}"
        )
    return g_min, g_max


def soft_forward_backward_hmm_probs(
    slot_logits: np.ndarray,
    vocab_patterns: np.ndarray,
    log_uni: np.ndarray,
    log_trans: np.ndarray,
    *,
    gamma: float = 0.15,
    same_pattern_probs: np.ndarray | torch.Tensor | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> np.ndarray:
    """Compute exact log-space Forward-Backward HMM slot marginals for one sequence.

    Args:
        slot_logits: Raw slot logits ``(L, 48)``.
        vocab_patterns: Binary canonical pattern table ``(K + 1, 48)``.
        log_uni: Log unigram probabilities ``(K + 1,)``.
        log_trans: Log transition probabilities ``(K + 1, K + 1)``.
        gamma: Non-negative static transition (and t=0 unigram) prior weight.
        same_pattern_probs: Optional per-beat repeat probabilities ``(L,)`` in
            ``[0, 1]`` (e.g. ``sigmoid(beat_transition_logits)``). When provided
            alongside ``gamma_min``/``gamma_max``, step ``t >= 1`` uses
            ``gamma_t = gamma_min + (gamma_max - gamma_min) * same_pattern_probs[t]``.
        gamma_min: Optional lower transition exponent bound (``p_same = 0``).
        gamma_max: Optional upper transition exponent bound (``p_same = 1``).

    Returns:
        Float64 marginal slot probabilities ``(L, 48)`` clipped to ``[1e-6, 1 - 1e-6]``.
    """
    logits_f64 = np.asarray(slot_logits, dtype=np.float64)
    if logits_f64.ndim != 2 or logits_f64.shape[1] != constants.N_SLOTS:
        raise ValueError(
            f"Expected 2D slot_logits (L, {constants.N_SLOTS}), got {logits_f64.shape}"
        )
    g_val = float(gamma)
    if g_val < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    bounds = resolve_gamma_bounds(gamma_min, gamma_max)

    p_same_f64: np.ndarray | None = None
    seq_len = int(logits_f64.shape[0])
    if same_pattern_probs is not None:
        raw_p_same = (
            same_pattern_probs.detach().cpu().numpy()
            if isinstance(same_pattern_probs, torch.Tensor)
            else np.asarray(same_pattern_probs)
        )
        p_same_f64 = np.asarray(raw_p_same, dtype=np.float64)
        if p_same_f64.ndim != 1 or p_same_f64.shape[0] != seq_len:
            raise ValueError(
                f"Expected 1D same_pattern_probs ({seq_len},), got {p_same_f64.shape}"
            )
        if not np.isfinite(p_same_f64).all():
            raise ValueError("same_pattern_probs must be finite")
        p_same_f64 = np.clip(p_same_f64, 0.0, 1.0)

    if seq_len == 0:
        return np.empty((0, constants.N_SLOTS), dtype=np.float64)

    vocab_f64 = np.asarray(vocab_patterns, dtype=np.float64)
    k_canon = int(vocab_f64.shape[0])
    log_uni_f64 = np.asarray(log_uni, dtype=np.float64)
    log_trans_f64 = np.asarray(log_trans, dtype=np.float64)

    g_uni = g_val * log_uni_f64
    emit = logits_f64 @ vocab_f64.T
    emit = emit - emit.max(axis=1, keepdims=True)

    gamma_t: np.ndarray | None = None
    if bounds is not None and p_same_f64 is not None:
        g_min, g_max = bounds
        gamma_t = g_min + (g_max - g_min) * p_same_f64

    log_alpha = np.empty((seq_len, k_canon), dtype=np.float64)
    a0 = g_uni + emit[0]
    log_alpha[0] = a0 - float(_logsumexp_np(a0, axis=0))
    if gamma_t is None:
        g_trans = g_val * log_trans_f64
        for t in range(1, seq_len):
            nxt = _logsumexp_np(log_alpha[t - 1, :, None] + g_trans, axis=0) + emit[t]
            log_alpha[t] = nxt - float(_logsumexp_np(nxt, axis=0))

        log_beta = np.zeros((seq_len, k_canon), dtype=np.float64)
        for t in range(seq_len - 2, -1, -1):
            b_t = _logsumexp_np(
                g_trans + (emit[t + 1] + log_beta[t + 1])[None, :],
                axis=1,
            )
            log_beta[t] = b_t - float(_logsumexp_np(b_t, axis=0))
    else:
        for t in range(1, seq_len):
            g_trans_t = float(gamma_t[t]) * log_trans_f64
            nxt = _logsumexp_np(log_alpha[t - 1, :, None] + g_trans_t, axis=0) + emit[t]
            log_alpha[t] = nxt - float(_logsumexp_np(nxt, axis=0))

        log_beta = np.zeros((seq_len, k_canon), dtype=np.float64)
        for t in range(seq_len - 2, -1, -1):
            g_trans_nxt = float(gamma_t[t + 1]) * log_trans_f64
            b_t = _logsumexp_np(
                g_trans_nxt + (emit[t + 1] + log_beta[t + 1])[None, :],
                axis=1,
            )
            log_beta[t] = b_t - float(_logsumexp_np(b_t, axis=0))

    log_post = log_alpha + log_beta
    log_post = log_post - _logsumexp_np(log_post, axis=1, keepdims=True)
    post = np.exp(log_post)
    return np.clip(post @ vocab_f64, _PROB_EPS, 1.0 - _PROB_EPS)


@overload
def soft_forward_backward_hmm_blend(
    slot_logits: np.ndarray,
    vocab_patterns: np.ndarray | torch.Tensor,
    log_uni: np.ndarray | torch.Tensor,
    log_trans: np.ndarray | torch.Tensor,
    *,
    gamma: float = 0.15,
    alpha: float = 0.35,
    audio_nonzero: np.ndarray | torch.Tensor | None = None,
    same_pattern_probs: np.ndarray | torch.Tensor | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> np.ndarray: ...


@overload
def soft_forward_backward_hmm_blend(
    slot_logits: torch.Tensor,
    vocab_patterns: np.ndarray | torch.Tensor,
    log_uni: np.ndarray | torch.Tensor,
    log_trans: np.ndarray | torch.Tensor,
    *,
    gamma: float = 0.15,
    alpha: float = 0.35,
    audio_nonzero: np.ndarray | torch.Tensor | None = None,
    same_pattern_probs: np.ndarray | torch.Tensor | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> torch.Tensor: ...


def soft_forward_backward_hmm_blend(
    slot_logits: np.ndarray | torch.Tensor,
    vocab_patterns: np.ndarray | torch.Tensor,
    log_uni: np.ndarray | torch.Tensor,
    log_trans: np.ndarray | torch.Tensor,
    *,
    gamma: float = 0.15,
    alpha: float = 0.35,
    audio_nonzero: np.ndarray | torch.Tensor | None = None,
    same_pattern_probs: np.ndarray | torch.Tensor | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> np.ndarray | torch.Tensor:
    """Blend raw slot logits with Soft Forward-Backward HMM beat marginals.

    Computes ``(1 - alpha) * slot_logits + alpha * logit(P_hmm)`` while
    preserving ``slot_logits`` identically wherever ``~audio_nonzero``.

    Args:
        slot_logits: Raw logits ``(L, 48)`` or ``(B, L, 48)`` (NumPy or Torch).
        vocab_patterns: Canonical binary pattern table ``(K + 1, 48)``.
        log_uni: Log unigram probabilities ``(K + 1,)``.
        log_trans: Log transition probabilities ``(K + 1, K + 1)``.
        gamma: Non-negative static transition prior weight (default ``0.15``).
        alpha: Blend weight in ``[0, 1]`` toward HMM log-odds (default ``0.35``).
        audio_nonzero: Optional boolean mask ``(L,)`` or ``(B, L)`` gating beats
            with nonzero audio so exact-zero audio stays untouched.
        same_pattern_probs: Optional per-beat repeat probabilities ``(L,)`` or
            ``(B, L)`` in ``[0, 1]`` (gated to ``0`` wherever ``~audio_nonzero``).
        gamma_min: Optional lower dynamic transition exponent bound.
        gamma_max: Optional upper dynamic transition exponent bound.

    Returns:
        Blended logits matching input container type, shape, dtype, and device.

    Raises:
        ValueError: If ``alpha`` is outside ``[0, 1]``, ``gamma < 0``,
            ``gamma_min``/``gamma_max`` are invalid, or shapes mismatch.
    """
    alpha_f = float(alpha)
    gamma_f = float(gamma)
    if not 0.0 <= alpha_f <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    if gamma_f < 0.0:
        raise ValueError(f"gamma must be >= 0, got {gamma}")
    resolve_gamma_bounds(gamma_min, gamma_max)

    is_tensor = isinstance(slot_logits, torch.Tensor)
    if alpha_f == 0.0:
        return slot_logits

    logits_np = (
        slot_logits.detach().cpu().numpy()
        if isinstance(slot_logits, torch.Tensor)
        else np.asarray(slot_logits)
    )
    if logits_np.ndim not in (2, 3) or logits_np.shape[-1] != constants.N_SLOTS:
        raise ValueError(
            f"Expected slot_logits shape (L, {constants.N_SLOTS}) or "
            f"(B, L, {constants.N_SLOTS}), got {logits_np.shape}"
        )

    nz_np: np.ndarray | None = None
    if audio_nonzero is not None:
        nz_np = (
            audio_nonzero.detach().cpu().numpy()
            if isinstance(audio_nonzero, torch.Tensor)
            else np.asarray(audio_nonzero)
        ).astype(bool)
        if nz_np.shape != logits_np.shape[:-1]:
            raise ValueError(
                f"Expected audio_nonzero shape {logits_np.shape[:-1]}, "
                f"got {nz_np.shape}"
            )

    p_same_np: np.ndarray | None = None
    if same_pattern_probs is not None:
        p_same_raw = (
            same_pattern_probs.detach().cpu().numpy()
            if isinstance(same_pattern_probs, torch.Tensor)
            else np.asarray(same_pattern_probs)
        )
        p_same_np = np.asarray(p_same_raw, dtype=np.float64)
        if p_same_np.shape != logits_np.shape[:-1]:
            raise ValueError(
                f"Expected same_pattern_probs shape {logits_np.shape[:-1]}, "
                f"got {p_same_np.shape}"
            )
        if not np.isfinite(p_same_np).all():
            raise ValueError("same_pattern_probs must be finite")
        p_same_np = np.clip(p_same_np, 0.0, 1.0)
        if nz_np is not None:
            p_same_np = np.where(nz_np, p_same_np, 0.0)

    vocab_np = (
        vocab_patterns.detach().cpu().numpy()
        if isinstance(vocab_patterns, torch.Tensor)
        else np.asarray(vocab_patterns)
    )
    uni_np = (
        log_uni.detach().cpu().numpy()
        if isinstance(log_uni, torch.Tensor)
        else np.asarray(log_uni)
    )
    trans_np = (
        log_trans.detach().cpu().numpy()
        if isinstance(log_trans, torch.Tensor)
        else np.asarray(log_trans)
    )

    if logits_np.ndim == 2:
        p_hmm = soft_forward_backward_hmm_probs(
            logits_np,
            vocab_np,
            uni_np,
            trans_np,
            gamma=gamma_f,
            same_pattern_probs=p_same_np,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
        )
        logit_hmm = _safe_logit_np(p_hmm)
        blended = (1.0 - alpha_f) * logits_np.astype(np.float64) + alpha_f * logit_hmm
    else:
        batch_size = int(logits_np.shape[0])
        blended = np.empty_like(logits_np, dtype=np.float64)
        for b_idx in range(batch_size):
            p_same_b = p_same_np[b_idx] if p_same_np is not None else None
            p_hmm = soft_forward_backward_hmm_probs(
                logits_np[b_idx],
                vocab_np,
                uni_np,
                trans_np,
                gamma=gamma_f,
                same_pattern_probs=p_same_b,
                gamma_min=gamma_min,
                gamma_max=gamma_max,
            )
            logit_hmm = _safe_logit_np(p_hmm)
            blended[b_idx] = (1.0 - alpha_f) * logits_np[b_idx].astype(
                np.float64
            ) + alpha_f * logit_hmm

    if nz_np is not None:
        blended = np.where(nz_np[..., None], blended, logits_np)

    out_np = blended.astype(logits_np.dtype, copy=False)
    if is_tensor:
        assert isinstance(slot_logits, torch.Tensor)
        return torch.from_numpy(np.ascontiguousarray(out_np)).to(
            device=slot_logits.device, dtype=slot_logits.dtype
        )
    return out_np


def apply_soft_hmm_prob_blend_flat(
    probs: np.ndarray,
    chart_offsets: np.ndarray,
    vocab_patterns: np.ndarray,
    log_uni: np.ndarray,
    log_trans: np.ndarray,
    *,
    gamma: float = 0.15,
    alpha: float = 0.35,
    audio_nonzero: np.ndarray | None = None,
    same_pattern_probs: np.ndarray | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> np.ndarray:
    """Apply Soft Forward-Backward HMM blend on packed flat ``(N_total, 48)`` probs.

    Designed for offline ``.npz`` ensemble evaluation where charts are packed
    contiguously and indexed by ``chart_offsets`` of shape ``(n_charts + 1,)``.
    """
    resolve_gamma_bounds(gamma_min, gamma_max)
    probs_arr = np.asarray(probs)
    alpha_f = float(alpha)
    if alpha_f == 0.0:
        return probs_arr.copy()
    offsets = np.asarray(chart_offsets, dtype=np.int64)
    if offsets.ndim != 1 or offsets.size < 2:
        raise ValueError(
            f"chart_offsets must be 1D with length >= 2, got shape {offsets.shape}"
        )
    out = np.empty_like(probs_arr, dtype=np.float32)
    nz_flat = (
        np.asarray(audio_nonzero, dtype=bool) if audio_nonzero is not None else None
    )
    p_same_flat: np.ndarray | None = None
    if same_pattern_probs is not None:
        p_same_flat = np.asarray(same_pattern_probs, dtype=np.float64)
        if p_same_flat.shape != (int(probs_arr.shape[0]),):
            raise ValueError(
                f"Expected flat same_pattern_probs shape ({probs_arr.shape[0]},), "
                f"got {p_same_flat.shape}"
            )
    for idx in range(int(offsets.size) - 1):
        start, end = int(offsets[idx]), int(offsets[idx + 1])
        chart_probs = probs_arr[start:end]
        raw_logits = _safe_logit_np(chart_probs)
        chart_nz = nz_flat[start:end] if nz_flat is not None else None
        chart_p_same = p_same_flat[start:end] if p_same_flat is not None else None
        blended_logits = soft_forward_backward_hmm_blend(
            raw_logits,
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=gamma,
            alpha=alpha_f,
            audio_nonzero=chart_nz,
            same_pattern_probs=chart_p_same,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
        )
        chart_out = _sigmoid_np(blended_logits).astype(np.float32)
        if chart_nz is not None:
            chart_out = np.where(
                chart_nz[:, None], chart_out, np.asarray(chart_probs, dtype=np.float32)
            )
        out[start:end] = chart_out
    return out


def blend_chart_prob_predictions(
    charts: Sequence[Any],
    predictions: Sequence[np.ndarray],
    vocab_patterns: np.ndarray,
    log_uni: np.ndarray,
    log_trans: np.ndarray,
    *,
    gamma: float = 0.15,
    alpha: float = 0.35,
    same_pattern_probs: Sequence[np.ndarray] | None = None,
    gamma_min: float | None = None,
    gamma_max: float | None = None,
) -> list[np.ndarray]:
    """Apply Soft Forward-Backward HMM blend to per-chart probability arrays.

    Gated beat-by-beat using each chart's ``beat_audio`` energy so exact-zero
    beats preserve raw predictions unchanged (maintaining ``zeros_n_pred == 0``).
    """
    resolve_gamma_bounds(gamma_min, gamma_max)
    if len(charts) != len(predictions):
        raise ValueError(
            f"charts length ({len(charts)}) != predictions length ({len(predictions)})"
        )
    if same_pattern_probs is not None and len(same_pattern_probs) != len(charts):
        raise ValueError(
            f"same_pattern_probs length ({len(same_pattern_probs)}) != "
            f"charts length ({len(charts)})"
        )
    alpha_f = float(alpha)
    if alpha_f == 0.0:
        return [np.asarray(p, dtype=np.float32) for p in predictions]
    blended_list: list[np.ndarray] = []
    for idx, (chart, pred) in enumerate(zip(charts, predictions, strict=True)):
        pred_arr = np.asarray(pred, dtype=np.float32)
        n_beats = int(pred_arr.shape[0])
        beat_audio = getattr(chart, "beat_audio", None)
        if beat_audio is not None and n_beats > 0:
            audio_slice = np.asarray(beat_audio[:n_beats])
            reduce_axes = tuple(range(1, audio_slice.ndim))
            audio_nz = np.max(np.abs(audio_slice), axis=reduce_axes) > 0.0
        else:
            audio_nz = np.ones((n_beats,), dtype=bool)
        chart_p_same = (
            np.asarray(same_pattern_probs[idx][:n_beats], dtype=np.float64)
            if same_pattern_probs is not None
            else None
        )
        raw_logits = _safe_logit_np(pred_arr)
        blended_logits = soft_forward_backward_hmm_blend(
            raw_logits,
            vocab_patterns,
            log_uni,
            log_trans,
            gamma=gamma,
            alpha=alpha_f,
            audio_nonzero=audio_nz,
            same_pattern_probs=chart_p_same,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
        )
        chart_probs = _sigmoid_np(blended_logits).astype(np.float32)
        chart_probs = np.where(audio_nz[:, None], chart_probs, pred_arr)
        blended_list.append(chart_probs)
    return blended_list
