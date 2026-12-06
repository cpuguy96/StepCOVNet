"""Unified evaluation, audio-grounding, and autoregressive decoding for selection."""

from __future__ import annotations

import contextlib
import dataclasses
import gc
import math
import queue
import threading
import warnings
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import metrics, runtime
from stepcovnet.selection import config, constants, datasets, hold_state, models, motif
from stepcovnet.selection import meta_stacker as meta_stacker_mod

_SEQ_ATTN_MODEL_TYPES = (
    constants.MODEL_TYPE_ITGPT,
    constants.MODEL_TYPE_GLA,
    constants.MODEL_TYPE_K4_GLA,
    constants.MODEL_TYPE_K4_ITGPT,
)

_FREERUN_CACHE_MODES = ("auto", "exact", "off")
_NOTE_KIND_CLASS_ARRAYS: tuple[np.ndarray, ...] = tuple(
    np.asarray(idx, dtype=np.int64) for idx in constants.NOTE_KIND_CLASS_INDICES
)
_NOTE_KIND_MASK_MAT: np.ndarray = np.zeros(
    (len(constants.NOTE_KIND_CLASS_INDICES), constants.N_ARROW_CLASSES),
    dtype=np.float64,
)
for _nk_row_i, _nk_cols in enumerate(_NOTE_KIND_CLASS_ARRAYS):
    _NOTE_KIND_MASK_MAT[_nk_row_i, _nk_cols] = 1.0


def _validate_freerun_cache_mode(freerun_cache_mode: str) -> str:
    """Validate free-run cache mode selector against supported values."""
    if freerun_cache_mode not in _FREERUN_CACHE_MODES:
        raise ValueError(
            f"freerun_cache_mode must be one of {_FREERUN_CACHE_MODES}, got {freerun_cache_mode!r}"
        )
    return freerun_cache_mode


def _supports_incremental_freerun_cache(model: torch.nn.Module) -> bool:
    """Return True when ``model`` supports ``freerun_cache_mode='auto'`` stepping."""
    return (
        hasattr(model, "forward_step")
        and hasattr(model, "init_freerun_cache")
        and bool(getattr(model, "supports_freerun_cache", True))
    )


def _apply_itgpt_repetition_penalty(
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
    ``base ** (l - 3)`` (dividing positive logits and multiplying negative
    logits, matching standard NLP repetition penalty).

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
            if penalized[token_id] > 0.0:
                penalized[token_id] /= scale
            else:
                penalized[token_id] *= scale
    return penalized


def _sample_from_logits(
    logits: np.ndarray,
    rng: np.random.Generator,
    *,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = False,
) -> int:
    """Select one arrow class from ``(256,)`` logits via argmax or nucleus sampling.

    Args:
        logits: Unnormalized class scores of shape ``(256,)``.
        rng: NumPy random generator used when sampling stochastically.
        greedy: When True, return ``argmax(logits)``.
        temperature: Softmax sampling temperature (``<= 0`` falls back to greedy).
        top_p: Cumulative probability mass kept for nucleus sampling.
        kind_preserving_top_p: When True and ``top_p > 0``, first sample
            note kind (``single_tap``, ``jump_or_hand``, ``hold_start``,
            ``hold_end``, ``empty``) from its unsharpened ``T=1.0`` marginal
            distribution, then apply ``temperature`` and ``top_p`` nucleus
            truncation within that note kind. Prevents ``temperature < 1`` and
            ``top_p`` from suppressing hold-start and jump tails under sharp
            single-tap peaks.

    Returns:
        Sampled arrow class integer in ``0..255``.
    """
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

    if kind_preserving_top_p and top_p > 0.0:
        kind_probs = _NOTE_KIND_MASK_MAT @ kind_src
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


def _resolve_eval_amp_dtype(
    device: torch.device,
    precision: str | None = None,
) -> torch.dtype | None:
    """Resolve autocast dtype for inference (``bf16`` on TPU, else ``fp32`` by default)."""
    if precision is None:
        return torch.bfloat16 if runtime.is_tpu_device(device) else None
    return runtime.resolve_amp_dtype(str(precision), device)


def _to_audio_tensor(
    arr: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Move an audio numpy array to ``device`` matching the target eval dtype."""
    arr_c = np.ascontiguousarray(arr)
    if not arr_c.flags.writeable:
        arr_c = arr_c.copy()
    cpu_t = torch.from_numpy(arr_c)
    if amp_dtype == torch.bfloat16 and runtime.is_tpu_device(device):
        cpu_t = cpu_t.to(dtype=torch.bfloat16)
    dev_t = cpu_t.to(device)
    if amp_dtype is None:
        dev_t = dev_t.float()
    return dev_t


def _should_pool_seq_mert(
    mc: config.SelectionModelConfig | None,
    ds: config.SelectionDatasetConfig,
) -> bool:
    """Return True when sequence MERT can use pre-pooled ``(N, 2, D)`` frames."""
    return bool(
        mc is not None
        and mc.model_type in _SEQ_ATTN_MODEL_TYPES
        and mc.use_mert_attack_sustain
        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
    )


def _gather_itgpt_step_audio(
    chart: datasets.SelectionChart,
    ds: config.SelectionDatasetConfig,
    *,
    mc: config.SelectionModelConfig | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
) -> np.ndarray | None:
    """Load and optionally corrupt ITGPT/GLA/K4-GLA per-step audio for one chart."""
    if ds.audio_feature_type == constants.AUDIO_TYPE_NONE:
        return None
    if _should_pool_seq_mert(mc, ds):
        return chart.get_step_mert_attack_sustain(
            radius=ds.audio_radius,
            audio_corruption=audio_corruption,
            corruption_seed=corruption_seed,
        )
    song_audio = chart.load_song_audio()
    assert song_audio is not None
    step_audio_full = datasets.gather_step_audio_windows(
        song_audio, chart.times_sec, radius=ds.audio_radius
    )
    return datasets.corrupt_step_audio(
        step_audio_full, audio_corruption, seed=corruption_seed
    )


def _pad_batch_axis(
    arr: np.ndarray,
    pad_rows: int,
    *,
    constant_values: int | float | bool = 0,
) -> np.ndarray:
    """Right-pad axis 0 of ``arr`` by ``pad_rows`` using ``constant_values``."""
    pad_spec = ((0, pad_rows),) + ((0, 0),) * (arr.ndim - 1)
    return np.pad(arr, pad_spec, constant_values=constant_values)


def _run_itgpt_windows_batched(
    model: nn.Module,
    prev_wins: np.ndarray,
    aux_wins: np.ndarray,
    aud_wins: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_wins: np.ndarray | None = None,
    cand_targets_wins: np.ndarray | None = None,
    cand_valid_wins: np.ndarray | None = None,
    batch_size: int = 16,
    tpu_window_batch_size: int = 8,
    valid_wins: np.ndarray | None = None,
) -> np.ndarray:
    """Run a batch of ITGPT forward windows ``(W, win_len, ...)``."""
    n_wins, win_len = int(prev_wins.shape[0]), int(prev_wins.shape[1])
    if n_wins == 0 or win_len == 0:
        return np.zeros((n_wins, win_len, constants.N_ARROW_CLASSES), dtype=np.float32)

    valid_np: np.ndarray | None = (
        np.asarray(valid_wins, dtype=bool) if valid_wins is not None else None
    )
    prev_arr = prev_wins
    aux_arr = aux_wins
    aud_arr = aud_wins
    cf_arr = cand_feats_wins
    ct_arr = cand_targets_wins
    cv_arr = cand_valid_wins
    if pad_to_ctx:
        if valid_np is None:
            mask_arr = np.zeros((n_wins, ctx), dtype=bool)
            mask_arr[:, :win_len] = True
            valid_np = mask_arr
        if win_len < ctx:
            pad = ctx - win_len
            prev_arr = np.pad(
                prev_wins,
                ((0, 0), (0, pad)),
                constant_values=constants.START_TOKEN_ID,
            )
            aux_arr = np.pad(aux_wins, ((0, 0), (0, pad), (0, 0)), constant_values=0.0)
            aud_arr = (
                np.pad(
                    aud_wins,
                    ((0, 0), (0, pad)) + ((0, 0),) * (aud_wins.ndim - 2),
                    constant_values=0.0,
                )
                if aud_wins is not None
                else None
            )
            if cf_arr is not None:
                cf_arr = np.pad(
                    cf_arr, ((0, 0), (0, pad), (0, 0), (0, 0)), constant_values=0.0
                )
            if ct_arr is not None:
                ct_arr = np.pad(
                    ct_arr, ((0, 0), (0, pad), (0, 0), (0, 0)), constant_values=0
                )
            if cv_arr is not None:
                cv_arr = np.pad(
                    cv_arr, ((0, 0), (0, pad), (0, 0)), constant_values=False
                )

    eff_bs = (
        max(1, int(tpu_window_batch_size)) if pad_to_ctx else max(1, int(batch_size))
    )
    out_logits = np.zeros(
        (n_wins, win_len, constants.N_ARROW_CLASSES), dtype=np.float32
    )
    for start in range(0, n_wins, eff_bs):
        end = min(n_wins, start + eff_bs)
        actual = end - start
        pad_b = (eff_bs - actual) if (pad_to_ctx and actual < eff_bs) else 0

        prev_chunk = prev_arr[start:end]
        aux_chunk = aux_arr[start:end]
        valid_chunk = valid_np[start:end] if valid_np is not None else None
        aud_chunk = aud_arr[start:end] if aud_arr is not None else None
        cf_chunk = cf_arr[start:end] if cf_arr is not None else None
        ct_chunk = ct_arr[start:end] if ct_arr is not None else None
        cv_chunk = cv_arr[start:end] if cv_arr is not None else None

        if pad_b > 0:
            prev_chunk = _pad_batch_axis(
                prev_chunk, pad_b, constant_values=constants.START_TOKEN_ID
            )
            aux_chunk = _pad_batch_axis(aux_chunk, pad_b, constant_values=0.0)
            if valid_chunk is not None:
                valid_chunk = _pad_batch_axis(valid_chunk, pad_b, constant_values=False)
            if aud_chunk is not None:
                aud_chunk = _pad_batch_axis(aud_chunk, pad_b, constant_values=0.0)
            if cf_chunk is not None:
                cf_chunk = _pad_batch_axis(cf_chunk, pad_b, constant_values=0.0)
            if ct_chunk is not None:
                ct_chunk = _pad_batch_axis(ct_chunk, pad_b, constant_values=0)
            if cv_chunk is not None:
                cv_chunk = _pad_batch_axis(cv_chunk, pad_b, constant_values=False)

        prev_t = torch.from_numpy(np.ascontiguousarray(prev_chunk)).to(device)
        aux_t = torch.from_numpy(np.ascontiguousarray(aux_chunk)).to(device)
        valid_t = (
            torch.from_numpy(np.ascontiguousarray(valid_chunk)).to(device)
            if valid_chunk is not None
            else None
        )
        aud_t = (
            _to_audio_tensor(aud_chunk, device, amp_dtype)
            if aud_chunk is not None
            else None
        )
        cand_kw: dict[str, torch.Tensor] = {}
        if cf_chunk is not None and ct_chunk is not None and cv_chunk is not None:
            cand_kw["motif_cand_feats"] = torch.from_numpy(
                np.ascontiguousarray(cf_chunk)
            ).to(device)
            cand_kw["motif_cand_targets"] = torch.from_numpy(
                np.ascontiguousarray(ct_chunk)
            ).to(device)
            cand_kw["motif_cand_valid"] = torch.from_numpy(
                np.ascontiguousarray(cv_chunk)
            ).to(device)
        with runtime.autocast_context(device, amp_dtype):
            out = model(
                prev_t,
                aux_t,
                step_audio=aud_t,
                valid_mask=valid_t,
                audio_valid_mask=valid_t,
                return_future=False,
                **cand_kw,
            )
        out_logits[start:end] = (
            out["logits"][:actual, :win_len].float().detach().cpu().numpy()
        )
    return out_logits


def _run_itgpt_window(
    model: nn.Module,
    prev_win: np.ndarray,
    aux_win: np.ndarray,
    aud_win: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_win: np.ndarray | None = None,
    cand_targets_win: np.ndarray | None = None,
    cand_valid_win: np.ndarray | None = None,
) -> np.ndarray:
    """Run one ITGPT forward window, optionally right-padding to static ``ctx``.

    Args:
        model: Selection ITGPT model in eval mode.
        prev_win: Token array ``(win_len,)``.
        aux_win: Auxiliary feature array ``(win_len, aux_dim)``.
        aud_win: Optional step audio array ``(win_len, ...)``.
        ctx: Static context window length for TPU compilation reuse.
        device: Target compute device.
        pad_to_ctx: Right-pad shorter windows to ``ctx`` with ``valid_mask``.
        amp_dtype: Optional autocast dtype for inference.
        cand_feats_win: Optional Motif v3 candidate features ``(win_len, K, D)``.
        cand_targets_win: Optional Motif v3 K4 targets ``(win_len, K, 4)``.
        cand_valid_win: Optional Motif v3 validity mask ``(win_len, K)``.

    Returns:
        Float32 array of logits ``(win_len, 256)``.
    """
    return _run_itgpt_windows_batched(
        model,
        prev_win[np.newaxis, :],
        aux_win[np.newaxis, :, :],
        aud_win[np.newaxis] if aud_win is not None else None,
        ctx=ctx,
        device=device,
        pad_to_ctx=pad_to_ctx,
        amp_dtype=amp_dtype,
        cand_feats_wins=(
            cand_feats_win[np.newaxis] if cand_feats_win is not None else None
        ),
        cand_targets_wins=(
            cand_targets_win[np.newaxis] if cand_targets_win is not None else None
        ),
        cand_valid_wins=(
            cand_valid_win[np.newaxis] if cand_valid_win is not None else None
        ),
        batch_size=1,
        tpu_window_batch_size=1,
    )[0]


def _predict_itgpt_chart_batch(
    model: nn.Module,
    prev_seqs: np.ndarray,
    aux_seqs: np.ndarray,
    step_audio_full: np.ndarray | None,
    *,
    ctx: int,
    device: torch.device,
    pad_to_ctx: bool,
    amp_dtype: torch.dtype | None,
    cand_feats_seqs: np.ndarray | None = None,
    cand_targets_seqs: np.ndarray | None = None,
    cand_valid_seqs: np.ndarray | None = None,
    window_batch_size: int = 16,
    tpu_window_batch_size: int = 8,
) -> np.ndarray:
    """Run teacher-forced ITGPT inference on ``B`` aligned chart views ``(B, N, ...)``."""
    b_cnt, n_steps = int(prev_seqs.shape[0]), int(prev_seqs.shape[1])
    aud_seqs = (
        np.broadcast_to(step_audio_full[np.newaxis], (b_cnt, *step_audio_full.shape))
        if step_audio_full is not None
        else None
    )
    if n_steps <= ctx:
        return _run_itgpt_windows_batched(
            model,
            prev_seqs,
            aux_seqs,
            aud_seqs,
            ctx=ctx,
            device=device,
            pad_to_ctx=pad_to_ctx,
            amp_dtype=amp_dtype,
            cand_feats_wins=cand_feats_seqs,
            cand_targets_wins=cand_targets_seqs,
            cand_valid_wins=cand_valid_seqs,
            batch_size=max(b_cnt, int(window_batch_size)),
            tpu_window_batch_size=tpu_window_batch_size,
        )

    windows = _compute_itgpt_sliding_windows(n_steps, ctx)
    prev_wins = np.concatenate([prev_seqs[:, s:e] for s, e, _ in windows], axis=0)
    aux_wins = np.concatenate([aux_seqs[:, s:e] for s, e, _ in windows], axis=0)
    aud_wins = (
        np.concatenate([aud_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if aud_seqs is not None
        else None
    )
    cf_wins = (
        np.concatenate([cand_feats_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_feats_seqs is not None
        else None
    )
    ct_wins = (
        np.concatenate([cand_targets_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_targets_seqs is not None
        else None
    )
    cv_wins = (
        np.concatenate([cand_valid_seqs[:, s:e] for s, e, _ in windows], axis=0)
        if cand_valid_seqs is not None
        else None
    )
    win_logits = _run_itgpt_windows_batched(
        model,
        prev_wins,
        aux_wins,
        aud_wins,
        ctx=ctx,
        device=device,
        pad_to_ctx=pad_to_ctx,
        amp_dtype=amp_dtype,
        cand_feats_wins=cf_wins,
        cand_targets_wins=ct_wins,
        cand_valid_wins=cv_wins,
        batch_size=window_batch_size,
        tpu_window_batch_size=tpu_window_batch_size,
    )
    all_logits = np.zeros((b_cnt, n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
    for w_idx, (start, end, write_from) in enumerate(windows):
        sl_start = w_idx * b_cnt
        sl_end = sl_start + b_cnt
        all_logits[:, start + write_from : end] = win_logits[
            sl_start:sl_end, write_from:
        ]
    return all_logits


def _compute_itgpt_sliding_windows(
    n_steps: int, ctx: int
) -> list[tuple[int, int, int]]:
    """Return overlapping ``(start, end, write_from)`` sliding windows for ``n_steps``."""
    if n_steps <= ctx:
        return [(0, n_steps, 0)] if n_steps > 0 else []
    windows: list[tuple[int, int, int]] = []
    stride = max(1, ctx // 2)
    pos = 0
    while pos < n_steps:
        end = min(n_steps, pos + ctx)
        start = max(0, end - ctx)
        write_from = 0 if pos == 0 else (pos - start)
        windows.append((start, end, write_from))
        if end == n_steps:
            break
        pos = start + stride
        if pos <= start:
            pos = end
    return windows


_DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE = 1024
_DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE = 128
_DUAL_EMA_CUDA_CACHE_BYTES = 384 * 1024 * 1024
_DUAL_EMA_MAX_CUDA_CACHE_BYTES = 2 * 1024 * 1024 * 1024
_DUAL_EMA_HOST_CACHE_BYTES = 128 * 1024 * 1024


def _resolve_dual_ema_cache_bytes(device: torch.device) -> int:
    """Scale the dual-EMA CUDA batch cache with available GPU VRAM."""
    if device.type != "cuda":
        return _DUAL_EMA_HOST_CACHE_BYTES
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except (RuntimeError, TypeError, AttributeError):
        return _DUAL_EMA_CUDA_CACHE_BYTES
    return int(
        min(
            _DUAL_EMA_MAX_CUDA_CACHE_BYTES,
            max(_DUAL_EMA_CUDA_CACHE_BYTES, total_mem // 16),
        )
    )


def _prefetch_iter[T](items: Iterable[T], *, maxsize: int = 2) -> Iterator[T]:
    """Overlap CPU batch construction with device consumption via a worker thread."""
    if maxsize <= 0:
        yield from items
        return
    q: queue.Queue[tuple[bool, Any]] = queue.Queue(maxsize=maxsize)
    stop_event = threading.Event()
    sentinel = object()

    def _put(item: tuple[bool, Any]) -> bool:
        while not stop_event.is_set():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def _producer() -> None:
        try:
            for item in items:
                if not _put((True, item)):
                    return
        except BaseException as exc:
            _put((False, exc))
        finally:
            _put((True, sentinel))

    worker = threading.Thread(target=_producer, name="ddcl_eval_prefetch", daemon=True)
    worker.start()
    try:
        while True:
            ok, payload = q.get()
            if not ok:
                raise payload
            if payload is sentinel:
                break
            yield payload
    finally:
        stop_event.set()
        worker.join(timeout=1.0)


_K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES = 10 * (1024**3)
_K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE = 64
_K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES = 20 * (1024**3)
_K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE = 256


def _resolve_ddcl_eval_batch_size(
    device: torch.device,
    ddcl_batch_size: int | None,
    *,
    model_config: config.SelectionModelConfig | None = None,
) -> int:
    """Resolve DDCL eval step-row batch size (1024 CUDA, <=256/64 low-VRAM K4-Attn, 128 host)."""
    if ddcl_batch_size is not None:
        return max(1, int(ddcl_batch_size))
    if device.type != "cuda":
        return _DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE
    eff = _DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE
    if (
        model_config is not None
        and model_config.model_type == constants.MODEL_TYPE_K4_DDCL
        and int(model_config.ddcl_attn_layers) > 0
        and torch.cuda.is_available()
    ):
        try:
            total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        except (RuntimeError, TypeError, AttributeError):
            total_mem = _K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES
        if total_mem < _K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES:
            eff = min(eff, _K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE)
        elif total_mem < _K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES:
            eff = min(eff, _K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE)
    return eff


def _foreach_copy_pairs(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
    """Copy ``srcs`` into ``dsts`` using multi-tensor ``_foreach_copy_`` when safe."""
    if not dsts:
        return
    foreach_copy = getattr(torch, "_foreach_copy_", None)
    if foreach_copy is not None and len(dsts) > 1:
        try:
            foreach_copy(dsts, srcs)
            return
        except RuntimeError:
            pass
    for dst, src in zip(dsts, srcs, strict=True):
        dst.copy_(src)


class _EmaParamSwapper:
    """Fast, bit-exact raw <-> EMA parameter swapper for shared evaluation batches."""

    def __init__(self, target_model: nn.Module, ema: runtime.ModelEMA) -> None:
        buckets: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        for name, param in target_model.named_parameters():
            sh = ema.shadow.get(name)
            if sh is None:
                continue
            p_det = param.detach()
            ema_src = (
                sh
                if (sh.device == p_det.device and sh.dtype == p_det.dtype)
                else sh.to(device=p_det.device, dtype=p_det.dtype)
            )
            key = (p_det.device, p_det.dtype)
            bucket = buckets.get(key)
            if bucket is None:
                bucket = ([], [], [])
                buckets[key] = bucket
            bucket[0].append(p_det)
            bucket[1].append(torch.empty_like(p_det))
            bucket[2].append(ema_src)
        self._buckets = list(buckets.values())
        self._is_ema = False

    def swap_to_ema(self) -> None:
        """Stash live weights into reusable buffers and load EMA shadow weights."""
        if self._is_ema:
            return
        for params, backups, emas in self._buckets:
            _foreach_copy_pairs(backups, params)
            _foreach_copy_pairs(params, emas)
        self._is_ema = True

    def restore_raw(self) -> None:
        """Restore live weights from stashed buffers."""
        if not self._is_ema:
            return
        for params, backups, _ in self._buckets:
            _foreach_copy_pairs(params, backups)
        self._is_ema = False

    def release(self) -> None:
        """Restore live weights if needed and free reusable backup buffers."""
        try:
            self.restore_raw()
        finally:
            self._buckets.clear()

    def __enter__(self) -> _EmaParamSwapper:
        self.swap_to_ema()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.restore_raw()


def _ddcl_batch_to_device(
    batch: dict[str, np.ndarray],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Move one DDCL NumPy evaluation batch onto ``device``."""
    prev_t = torch.from_numpy(batch["prev_tokens"]).to(device)
    aux_t = torch.from_numpy(batch["aux"]).to(device)
    kwargs: dict[str, Any] = {}
    if "past_audio" in batch:
        kwargs["past_audio"] = _to_audio_tensor(batch["past_audio"], device, eval_amp)
        kwargs["future_audio"] = _to_audio_tensor(
            batch["future_audio"], device, eval_amp
        )
    if "future_rhythm" in batch:
        kwargs["future_rhythm"] = torch.from_numpy(batch["future_rhythm"]).to(device)
    if "motif_cand_feats" in batch:
        kwargs["motif_cand_feats"] = torch.from_numpy(batch["motif_cand_feats"]).to(
            device
        )
        kwargs["motif_cand_targets"] = torch.from_numpy(batch["motif_cand_targets"]).to(
            device
        )
        kwargs["motif_cand_valid"] = torch.from_numpy(batch["motif_cand_valid"]).to(
            device
        )
    return prev_t, aux_t, kwargs


def _eval_ddcl_device_batch(
    model: nn.Module,
    prev_t: torch.Tensor,
    aux_t: torch.Tensor,
    kwargs: dict[str, Any],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> np.ndarray:
    """Execute one device-resident DDCL mini-batch forward returning float32 logits."""
    with runtime.autocast_context(device, eval_amp):
        out = model(prev_t, aux_t, **kwargs)
    return out["logits"].float().detach().cpu().numpy()


def _estimate_ddcl_device_batch_bytes(
    prev_t: torch.Tensor, aux_t: torch.Tensor, kwargs: dict[str, Any]
) -> int:
    """Estimate total device memory bytes of one device-resident DDCL batch."""
    total = (
        prev_t.numel() * prev_t.element_size() + aux_t.numel() * aux_t.element_size()
    )
    for val in kwargs.values():
        if isinstance(val, torch.Tensor):
            total += val.numel() * val.element_size()
    return total


def _run_ddcl_step_batch(
    model: nn.Module,
    batch: dict[str, np.ndarray],
    device: torch.device,
    eval_amp: torch.dtype | None,
) -> np.ndarray:
    """Execute one DDCL mini-batch forward pass returning float32 logits."""
    prev_t, aux_t, kwargs = _ddcl_batch_to_device(batch, device, eval_amp)
    return _eval_ddcl_device_batch(model, prev_t, aux_t, kwargs, device, eval_amp)


@torch.inference_mode()
def predict_chart_logits(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    mirror_mode: int = 0,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
) -> np.ndarray:
    """Run teacher-forced inference on one chart, returning ``(N, 256)`` float32 logits.

    Args:
        model: Selection model in eval mode.
        chart: Target chart.
        experiment: Matching experiment configuration.
        device: Compute device.
        mirror_mode: Optional Klein-4 mirror symmetry in ``0..3`` applied to
            chart arrows and panel-sensitive aux features before inference.
            Returned logits are aligned with the mirrored arrow classes.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic seed for ``"shuffle"`` corruption.
        ddcl_batch_size: Step batch size for DDCL per-step evaluation
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``). ``None`` defaults to ``bf16`` on TPU and
            ``fp32`` elsewhere.
        itgpt_window_batch_size: Maximum sliding windows batched per ITGPT pass.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size
            (default ``8``).

    Returns:
        Float32 array of shape ``(chart.n_steps, 256)``.

    Raises:
        ValueError: If ``mirror_mode`` is not in ``constants.MIRROR_MODES``.
    """
    mode_m = int(mirror_mode)
    if mode_m not in constants.MIRROR_MODES:
        raise ValueError(
            f"mirror_mode must be in {constants.MIRROR_MODES}, got {mirror_mode}"
        )
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    n = chart.n_steps
    if n == 0:
        return np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)

    use_tpu = runtime.is_tpu_device(device)
    eval_amp = _resolve_eval_amp_dtype(device, precision)
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)

    if mc.model_type in constants.DDCL_MODEL_TYPES:
        all_logits = np.zeros((n, constants.N_ARROW_CLASSES), dtype=np.float32)
        bs = _resolve_ddcl_eval_batch_size(device, ddcl_batch_size)
        for start in range(0, n, bs):
            end = min(n, start + bs)
            actual_len = end - start
            step_idx = np.arange(start, end, dtype=np.int64)
            if use_tpu and actual_len < bs:
                step_idx = np.pad(step_idx, (0, bs - actual_len), mode="edge")
            batch = datasets.build_ddcl_step_examples(
                chart,
                step_idx,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
                include_future_rhythm=mc.use_ddcl_future_rhythm,
                include_motif_v3=include_motif_v3,
                motif_v3_top_k=motif_v3_k,
            )
            all_logits[start:end] = _run_ddcl_step_batch(
                model, batch, device, eval_amp
            )[:actual_len]
        return all_logits

    codes_m = chart.get_mirrored_arrow_codes(mode_m)
    prev_seq = np.empty((n,), dtype=np.int64)
    prev_seq[0] = constants.START_TOKEN_ID
    if n > 1:
        prev_seq[1:] = codes_m[:-1]
    aux_seq = datasets.build_aux_features(
        chart,
        ds,
        mirror_mode=mode_m,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    cand_feats_full: np.ndarray | None = None
    cand_targets_full: np.ndarray | None = None
    cand_valid_full: np.ndarray | None = None
    if include_motif_v3:
        cand_feats_full, cand_targets_full, cand_valid_full = (
            chart.get_motif_v3_candidates(
                ds,
                mirror_mode=mode_m,
                top_k=motif_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
        )

    if mc.model_type == constants.MODEL_TYPE_DDC:
        prev_t = torch.from_numpy(prev_seq[np.newaxis, :]).to(device)
        aux_t = torch.from_numpy(aux_seq[np.newaxis, :, :]).to(device)
        ddc_kw: dict[str, torch.Tensor] = {}
        if mc.use_ddc_step_mert and ds.audio_feature_type == constants.AUDIO_TYPE_MERT:
            step_mert_full = chart.get_ddcl_mert_pooled(
                radius=ds.audio_radius,
                audio_corruption=audio_corruption,
                corruption_seed=corruption_seed,
            )
            ddc_kw["step_audio"] = _to_audio_tensor(
                step_mert_full[np.newaxis], device, eval_amp
            )
        if (
            cand_feats_full is not None
            and cand_targets_full is not None
            and cand_valid_full is not None
        ):
            ddc_kw["motif_cand_feats"] = torch.from_numpy(
                cand_feats_full[np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_targets"] = torch.from_numpy(
                cand_targets_full[np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_valid"] = torch.from_numpy(
                cand_valid_full[np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, eval_amp):
            out = model(prev_t, aux_t, **ddc_kw)
        return out["logits"][0].float().detach().cpu().numpy()

    step_audio_full = _gather_itgpt_step_audio(
        chart,
        ds,
        mc=mc,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
    )
    return _predict_itgpt_chart_batch(
        model,
        prev_seq[np.newaxis, :],
        aux_seq[np.newaxis, :, :],
        step_audio_full,
        ctx=int(ds.context_len),
        device=device,
        pad_to_ctx=use_tpu,
        amp_dtype=eval_amp,
        cand_feats_seqs=(
            cand_feats_full[np.newaxis] if cand_feats_full is not None else None
        ),
        cand_targets_seqs=(
            cand_targets_full[np.newaxis] if cand_targets_full is not None else None
        ),
        cand_valid_seqs=(
            cand_valid_full[np.newaxis] if cand_valid_full is not None else None
        ),
        window_batch_size=itgpt_window_batch_size,
        tpu_window_batch_size=tpu_itgpt_window_batch_size,
    )[0]


def _predict_chart_logits_k4_with_m0(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    mirror_modes: Sequence[int] = constants.MIRROR_MODES,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    keep_step0: bool = False,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Run K4-TTA on one chart and return ``(blended_logits, canonical_m0_logits)``."""
    modes = tuple(int(m) for m in mirror_modes)
    if not modes:
        raise ValueError("mirror_modes must be non-empty")
    for m in modes:
        if m not in constants.MIRROR_MODES:
            raise ValueError(
                f"mirror_mode must be in {constants.MIRROR_MODES}, got {m}"
            )
    if chart.n_steps == 0:
        empty = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        return empty, empty.copy()

    use_tpu = runtime.is_tpu_device(device)
    resolved_ddcl_bs = _resolve_ddcl_eval_batch_size(device, ddcl_batch_size)
    if len(modes) == 1 or (
        use_tpu and experiment.model.model_type not in _SEQ_ATTN_MODEL_TYPES
    ):
        unmirrored = [
            hold_state.mirror_class_distribution(
                predict_chart_logits(
                    model,
                    chart,
                    experiment,
                    device=device,
                    mirror_mode=m,
                    audio_corruption=audio_corruption,
                    corruption_seed=corruption_seed,
                    ddcl_batch_size=resolved_ddcl_bs,
                    precision=precision,
                    itgpt_window_batch_size=itgpt_window_batch_size,
                    tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                ),
                m,
            )
            for m in modes
        ]
    else:
        model.eval()
        ds = experiment.dataset
        mc = experiment.model
        n = chart.n_steps
        m_cnt = len(modes)
        eval_amp = _resolve_eval_amp_dtype(device, precision)
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)

        if mc.model_type in constants.DDCL_MODEL_TYPES:
            step_bs = max(1, resolved_ddcl_bs // m_cnt)
            mode_logits = np.zeros(
                (m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            for start in range(0, n, step_bs):
                end = min(n, start + step_bs)
                actual_len = end - start
                step_idx = np.arange(start, end, dtype=np.int64)
                per_mode = [
                    datasets.build_ddcl_step_examples(
                        chart,
                        step_idx,
                        ds,
                        mirror_mode=m,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                        include_future_rhythm=mc.use_ddcl_future_rhythm,
                        include_motif_v3=include_motif_v3,
                        motif_v3_top_k=motif_v3_k,
                    )
                    for m in modes
                ]
                merged_batch = {
                    k: np.concatenate([b[k] for b in per_mode], axis=0)
                    for k in per_mode[0]
                }
                chunk_out = _run_ddcl_step_batch(
                    model, merged_batch, device, eval_amp
                ).reshape(m_cnt, actual_len, constants.N_ARROW_CLASSES)
                mode_logits[:, start:end] = chunk_out
        else:
            prev_seqs = np.empty((m_cnt, n), dtype=np.int64)
            prev_seqs[:, 0] = constants.START_TOKEN_ID
            aux_list: list[np.ndarray] = []
            cf_list: list[np.ndarray] = []
            ct_list: list[np.ndarray] = []
            cv_list: list[np.ndarray] = []
            for i, m in enumerate(modes):
                codes_m = chart.get_mirrored_arrow_codes(m)
                if n > 1:
                    prev_seqs[i, 1:] = codes_m[:-1]
                aux_list.append(
                    datasets.build_aux_features(
                        chart,
                        ds,
                        mirror_mode=m,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                )
                if include_motif_v3:
                    cf, ct, cv = chart.get_motif_v3_candidates(
                        ds,
                        mirror_mode=m,
                        top_k=motif_v3_k,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                    cf_list.append(cf)
                    ct_list.append(ct)
                    cv_list.append(cv)
            aux_seqs = np.stack(aux_list, axis=0)
            cf_seqs = np.stack(cf_list, axis=0) if include_motif_v3 else None
            ct_seqs = np.stack(ct_list, axis=0) if include_motif_v3 else None
            cv_seqs = np.stack(cv_list, axis=0) if include_motif_v3 else None

            if mc.model_type == constants.MODEL_TYPE_DDC:
                ddc_kw: dict[str, torch.Tensor] = {}
                if (
                    mc.use_ddc_step_mert
                    and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
                ):
                    step_mert_full = chart.get_ddcl_mert_pooled(
                        radius=ds.audio_radius,
                        audio_corruption=audio_corruption,
                        corruption_seed=corruption_seed,
                    )
                    mert_b = np.broadcast_to(
                        step_mert_full[np.newaxis], (m_cnt, *step_mert_full.shape)
                    )
                    ddc_kw["step_audio"] = _to_audio_tensor(mert_b, device, eval_amp)
                if cf_seqs is not None and ct_seqs is not None and cv_seqs is not None:
                    ddc_kw["motif_cand_feats"] = torch.from_numpy(cf_seqs).to(device)
                    ddc_kw["motif_cand_targets"] = torch.from_numpy(ct_seqs).to(device)
                    ddc_kw["motif_cand_valid"] = torch.from_numpy(cv_seqs).to(device)
                with runtime.autocast_context(device, eval_amp):
                    out = model(
                        torch.from_numpy(prev_seqs).to(device),
                        torch.from_numpy(aux_seqs).to(device),
                        **ddc_kw,
                    )
                mode_logits = out["logits"].float().detach().cpu().numpy()
            else:
                step_audio_full = _gather_itgpt_step_audio(
                    chart,
                    ds,
                    mc=mc,
                    audio_corruption=audio_corruption,
                    corruption_seed=corruption_seed,
                )
                mode_logits = _predict_itgpt_chart_batch(
                    model,
                    prev_seqs,
                    aux_seqs,
                    step_audio_full,
                    ctx=int(ds.context_len),
                    device=device,
                    pad_to_ctx=use_tpu,
                    amp_dtype=eval_amp,
                    cand_feats_seqs=cf_seqs,
                    cand_targets_seqs=ct_seqs,
                    cand_valid_seqs=cv_seqs,
                    window_batch_size=itgpt_window_batch_size,
                    tpu_window_batch_size=tpu_itgpt_window_batch_size,
                )

        unmirrored = [
            hold_state.mirror_class_distribution(mode_logits[i], m)
            for i, m in enumerate(modes)
        ]

    id_idx = modes.index(0) if 0 in modes else 0
    m0_logits = unmirrored[id_idx]
    if len(unmirrored) == 1:
        return m0_logits, m0_logits
    weights = normalize_ensemble_weights(len(unmirrored), None)
    blended = blend_selection_logits(unmirrored, weights, mode=blend_mode)
    if keep_step0 and blended.shape[0] > 0:
        blended = blended.copy()
        blended[0] = m0_logits[0]
    return blended, m0_logits


@torch.inference_mode()
def predict_chart_logits_k4_tta(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    mirror_modes: Sequence[int] = constants.MIRROR_MODES,
    audio_corruption: str = constants.GROUNDING_NONE,
    corruption_seed: int = 0,
    ddcl_batch_size: int | None = None,
    keep_step0: bool = False,
    precision: str | None = None,
    itgpt_window_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
) -> np.ndarray:
    """Run 4-way Klein-4 equivariant TTA averaging on one chart.

    Evaluates ``predict_chart_logits`` across each mirror mode ``m``, maps the
    predicted class axis back to canonical orientation via
    :func:`hold_state.mirror_class_distribution`, and averages across modes via
    :func:`blend_selection_logits`.

    Args:
        model: Selection model in eval mode.
        chart: Target chart.
        experiment: Matching experiment configuration.
        device: Compute device.
        blend_mode: ``"probs"`` (default) or ``"logits"``.
        mirror_modes: Klein-4 symmetry modes averaged (default ``(0, 1, 2, 3)``).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        corruption_seed: Deterministic seed for ``"shuffle"`` corruption.
        ddcl_batch_size: Step batch size for DDCL per-step evaluation
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        keep_step0: When True, preserve the canonical ``m=0`` identity logits at
            step ``t=0`` instead of averaging across K4 symmetries (retains the
            unmirrored opening-arrow prior).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        itgpt_window_batch_size: Maximum sliding windows batched per ITGPT pass.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size
            (default ``8``).

    Returns:
        Canonical float32 array of shape ``(chart.n_steps, 256)``.

    Raises:
        ValueError: If ``mirror_modes`` is empty or contains invalid modes.
    """
    blended, _ = _predict_chart_logits_k4_with_m0(
        model,
        chart,
        experiment,
        device=device,
        blend_mode=blend_mode,
        mirror_modes=mirror_modes,
        audio_corruption=audio_corruption,
        corruption_seed=corruption_seed,
        ddcl_batch_size=ddcl_batch_size,
        keep_step0=keep_step0,
        precision=precision,
        itgpt_window_batch_size=itgpt_window_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
    )
    return blended


def score_chart_logits(
    logits: np.ndarray,
    targets: np.ndarray,
) -> dict[str, float]:
    """Compute teacher-forced selection metrics on one chart's ``(N, 256)`` logits.

    Args:
        logits: Predicted float32 logits ``(N, 256)``.
        targets: Ground-truth int64 arrow codes ``(N,)`` in ``0..255``.

    Returns:
        Dictionary with loss, top-1/2/3/5 accuracy, step/hold/hold-start/
        hold-end/single/jump accuracy, counts, and teacher-forced hard validity.
    """
    n = int(targets.shape[0])
    if n == 0:
        return {"n_steps": 0.0}

    logits_t = torch.from_numpy(np.asarray(logits, dtype=np.float32))
    targets_t = torch.from_numpy(np.asarray(targets, dtype=np.int64))
    per_step_ce = nn_func.cross_entropy(logits_t, targets_t, reduction="none").numpy()
    loss_sum = float(per_step_ce.sum())

    topk_vals = torch.topk(logits_t, k=5, dim=-1).indices.numpy()  # (N, 5)
    t_col = targets[:, np.newaxis]
    top1_hits = topk_vals[:, 0] == targets
    top2_hits = np.any(topk_vals[:, :2] == t_col, axis=-1)
    top3_hits = np.any(topk_vals[:, :3] == t_col, axis=-1)
    top5_hits = np.any(topk_vals[:, :5] == t_col, axis=-1)

    hold_mask = constants.IS_HOLD_CLASS[targets]
    step_mask = constants.IS_STEP_CLASS[targets]
    hold_start_mask = constants.IS_HOLD_START_CLASS[targets]
    hold_end_mask = constants.IS_HOLD_END_CLASS[targets]
    single_mask = constants.IS_SINGLE_TAP_CLASS[targets]
    jump_mask = constants.IS_JUMP_CLASS[targets]

    pred_codes = topk_vals[:, 0]
    violations, _hold_ends, _examples = metrics.compute_chart_validity_violations(
        pred_codes
    )

    return {
        "n_steps": float(n),
        "loss_sum": loss_sum,
        "loss": loss_sum / float(n),
        "top1_hits": float(top1_hits.sum()),
        "top2_hits": float(top2_hits.sum()),
        "top3_hits": float(top3_hits.sum()),
        "top5_hits": float(top5_hits.sum()),
        "top1_acc": float(top1_hits.mean()),
        "top2_acc": float(top2_hits.mean()),
        "top3_acc": float(top3_hits.mean()),
        "top5_acc": float(top5_hits.mean()),
        "n_hold": float(hold_mask.sum()),
        "hold_hits": float(top1_hits[hold_mask].sum()),
        "hold_acc": float(top1_hits[hold_mask].mean())
        if np.any(hold_mask)
        else float("nan"),
        "n_step": float(step_mask.sum()),
        "step_hits": float(top1_hits[step_mask].sum()),
        "step_acc": float(top1_hits[step_mask].mean())
        if np.any(step_mask)
        else float("nan"),
        "n_hold_start": float(hold_start_mask.sum()),
        "hold_start_hits": float(top1_hits[hold_start_mask].sum()),
        "n_hold_end": float(hold_end_mask.sum()),
        "hold_end_hits": float(top1_hits[hold_end_mask].sum()),
        "n_single": float(single_mask.sum()),
        "single_hits": float(top1_hits[single_mask].sum()),
        "n_jump": float(jump_mask.sum()),
        "jump_hits": float(top1_hits[jump_mask].sum()),
        "tf_violations": float(violations),
        "tf_hard_validity": float(
            np.clip(1.0 - violations / max(1.0, 4.0 * n), 0.0, 1.0)
        ),
    }


def _safe_ratio(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0.0 else 0.0


def _decode_chunk_chart_logits(
    all_logits: np.ndarray,
    chunk: Sequence[tuple[int, datasets.SelectionChart]],
    modes: tuple[int, ...],
    *,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
) -> list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]]:
    """Slice padded sequence batch logits back into per-chart finalized outputs."""
    m_cnt = len(modes)
    results: list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] = []
    for c_i, (orig_idx, chart) in enumerate(chunk):
        n = int(chart.n_steps)
        mode_arr = all_logits[c_i * m_cnt : (c_i + 1) * m_cnt, :n]
        final_logits = _finalize_mode_logits(
            mode_arr,
            modes,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
        )
        results.append((orig_idx, chart, final_logits, mode_arr[0]))
    return results


def _predict_selection_chart_batch(
    eval_model: nn.Module,
    chunk: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    ema_swapper: _EmaParamSwapper | None = None,
) -> tuple[
    list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]],
    list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] | None,
]:
    """Run right-padded batched teacher-forced inference on DDC or short ITGPT charts.

    Returns ``(raw_results, ema_results_or_none)`` where each item holds
    ``(orig_idx, chart, final_logits, canonical_m0_logits)``.
    """
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)
    ds = experiment.dataset
    mc = experiment.model
    is_ddc = mc.model_type == constants.MODEL_TYPE_DDC
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)

    max_n = max(int(chart.n_steps) for _, chart in chunk)
    b_tot = len(chunk) * m_cnt
    prev_pad = np.full((b_tot, max_n), constants.START_TOKEN_ID, dtype=np.int64)
    aux_pad = np.zeros((b_tot, max_n, ds.aux_dim), dtype=np.float32)
    valid_pad = np.zeros((b_tot, max_n), dtype=bool)
    aud_pad: np.ndarray | None = None
    cf_pad: np.ndarray | None = None
    ct_pad: np.ndarray | None = None
    cv_pad: np.ndarray | None = None

    for c_i, (orig_idx, chart) in enumerate(chunk):
        n = int(chart.n_steps)
        c_seed = int(seed) + int(orig_idx)
        aud_full = (
            chart.get_ddcl_mert_pooled(
                radius=ds.audio_radius,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            if (
                is_ddc
                and mc.use_ddc_step_mert
                and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            )
            else (
                None
                if is_ddc
                else _gather_itgpt_step_audio(
                    chart,
                    ds,
                    mc=mc,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
            )
        )
        if aud_full is not None and aud_pad is None:
            aud_pad = np.zeros(
                (b_tot, max_n, *aud_full.shape[1:]), dtype=aud_full.dtype
            )
        for m_i, mode_m in enumerate(modes):
            row = c_i * m_cnt + m_i
            valid_pad[row, :n] = True
            codes_m = chart.get_mirrored_arrow_codes(mode_m)
            if n > 1:
                prev_pad[row, 1:n] = codes_m[:-1]
            aux_pad[row, :n] = datasets.build_aux_features(
                chart,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            if aud_full is not None and aud_pad is not None:
                aud_pad[row, :n] = aud_full
            if include_motif_v3:
                cf, ct, cv = chart.get_motif_v3_candidates(
                    ds,
                    mirror_mode=mode_m,
                    top_k=motif_v3_k,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
                if cf_pad is None:
                    cf_pad = np.zeros((b_tot, max_n, *cf.shape[1:]), dtype=cf.dtype)
                    ct_pad = np.zeros((b_tot, max_n, *ct.shape[1:]), dtype=ct.dtype)
                    cv_pad = np.zeros((b_tot, max_n, *cv.shape[1:]), dtype=bool)
                assert cf_pad is not None and ct_pad is not None and cv_pad is not None
                cf_pad[row, :n] = cf
                ct_pad[row, :n] = ct
                cv_pad[row, :n] = cv

    prev_t = torch.from_numpy(prev_pad).to(device)
    aux_t = torch.from_numpy(aux_pad).to(device)
    valid_t = torch.from_numpy(valid_pad).to(device)
    extra_kw: dict[str, Any] = {"valid_mask": valid_t}
    if not is_ddc:
        extra_kw["audio_valid_mask"] = valid_t
        extra_kw["return_future"] = False
    if aud_pad is not None:
        extra_kw["step_audio"] = _to_audio_tensor(aud_pad, device, eval_amp)
    if cf_pad is not None and ct_pad is not None and cv_pad is not None:
        extra_kw["motif_cand_feats"] = torch.from_numpy(cf_pad).to(device)
        extra_kw["motif_cand_targets"] = torch.from_numpy(ct_pad).to(device)
        extra_kw["motif_cand_valid"] = torch.from_numpy(cv_pad).to(device)

    eval_model.eval()
    with runtime.autocast_context(device, eval_amp):
        out = eval_model(prev_t, aux_t, **extra_kw)
    all_logits = out["logits"].float().detach().cpu().numpy()
    raw_results = _decode_chunk_chart_logits(
        all_logits,
        chunk,
        modes,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
    )
    ema_results: (
        list[tuple[int, datasets.SelectionChart, np.ndarray, np.ndarray]] | None
    ) = None
    if ema_swapper is not None:
        with ema_swapper, runtime.autocast_context(device, eval_amp):
            ema_out = eval_model(prev_t, aux_t, **extra_kw)
        ema_logits = ema_out["logits"].float().detach().cpu().numpy()
        ema_results = _decode_chunk_chart_logits(
            ema_logits,
            chunk,
            modes,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
        )
    return raw_results, ema_results


def _record_ddcl_chunk_logits(
    flat_logits: np.ndarray,
    chunk_segs: Sequence[tuple[int, int, datasets.SelectionChart, int, int]],
    chunk_steps: int,
    modes: tuple[int, ...],
    active_logits: dict[int, np.ndarray],
    *,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
) -> None:
    """Scatter flat chunk logits into per-chart buffers and emit completed charts."""
    m_cnt = len(modes)
    logits_by_mode = flat_logits.reshape(m_cnt, chunk_steps, constants.N_ARROW_CLASSES)
    step_off = 0
    for chart_pos, c_idx, chart, s0, s1 in chunk_segs:
        seg_len = s1 - s0
        n = int(chart.n_steps)
        buf = active_logits.get(chart_pos)
        if buf is None:
            buf = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)
            active_logits[chart_pos] = buf
        buf[:, s0:s1] = logits_by_mode[:, step_off : step_off + seg_len]
        step_off += seg_len
        if s1 == n:
            mode_arr = active_logits.pop(chart_pos)
            final_logits = _finalize_mode_logits(
                mode_arr,
                modes,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
            )
            on_chart_logits(c_idx, chart, final_logits, mode_arr[0])


def _iter_ddcl_eval_chunks(
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    modes: tuple[int, ...],
    step_bs: int,
    target_rows: int,
    use_tpu: bool,
    audio_corruption: str,
    seed: int,
    include_motif_v3: bool,
    motif_v3_k: int,
) -> Iterator[
    tuple[
        list[tuple[int, int, datasets.SelectionChart, int, int]],
        int,
        int,
        dict[str, np.ndarray],
    ]
]:
    """Yield merged DDCL NumPy step-row chunks for sequential or prefetched eval."""
    ds = experiment.dataset
    mc = experiment.model
    m_cnt = len(modes)
    cur_pos = 0
    cur_step = 0
    while cur_pos < len(non_empty):
        rem = step_bs
        chunk_steps = 0
        chunk_segs: list[tuple[int, int, datasets.SelectionChart, int, int]] = []
        while rem > 0 and cur_pos < len(non_empty):
            c_idx, chart = non_empty[cur_pos]
            n = int(chart.n_steps)
            take = min(rem, n - cur_step)
            chunk_segs.append((cur_pos, c_idx, chart, cur_step, cur_step + take))
            cur_step += take
            chunk_steps += take
            rem -= take
            if cur_step >= n:
                cur_pos += 1
                cur_step = 0

        actual_rows = m_cnt * chunk_steps
        batch_rows = (
            target_rows if (use_tpu and actual_rows < target_rows) else actual_rows
        )
        zero_copy = m_cnt == 1 and len(chunk_segs) == 1 and batch_rows == actual_rows
        merged_batch: dict[str, np.ndarray] | None = None

        for m_i, mode_m in enumerate(modes):
            row_base = m_i * chunk_steps
            step_off = 0
            for _, c_idx, chart, s0, s1 in chunk_segs:
                seg_len = s1 - s0
                seg_dict = datasets.build_ddcl_step_examples(
                    chart,
                    np.arange(s0, s1, dtype=np.int64),
                    ds,
                    mirror_mode=mode_m,
                    audio_corruption=audio_corruption,
                    corruption_seed=int(seed) + c_idx,
                    include_future_rhythm=mc.use_ddcl_future_rhythm,
                    include_motif_v3=include_motif_v3,
                    motif_v3_top_k=motif_v3_k,
                )
                if zero_copy:
                    merged_batch = seg_dict
                    break
                if merged_batch is None:
                    merged_batch = {
                        k: np.empty((batch_rows, *v.shape[1:]), dtype=v.dtype)
                        for k, v in seg_dict.items()
                    }
                r0 = row_base + step_off
                r1 = r0 + seg_len
                for k, v in seg_dict.items():
                    merged_batch[k][r0:r1] = v
                step_off += seg_len

        assert merged_batch is not None
        if batch_rows > actual_rows:
            for arr in merged_batch.values():
                arr[actual_rows:batch_rows] = arr[actual_rows - 1 : actual_rows]
        yield chunk_segs, chunk_steps, actual_rows, merged_batch


def _estimate_ddcl_payload_bytes(payload: dict[str, Any]) -> int:
    """Estimate total device memory bytes of one compact O(N) DDCL GPU chart payload."""
    total = 0
    for key in ("pad_prev", "pad_aux", "cf", "ct", "cv"):
        vals = payload.get(key)
        if vals is not None:
            for t in vals:
                total += int(t.numel() * t.element_size())
    for key in ("pad_aud_left", "pad_aud_right", "pad_rhy_right"):
        t = payload.get(key)
        if t is not None:
            total += int(t.numel() * t.element_size())
    return total


def _build_ddcl_gpu_chart_payload(
    c_idx: int,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    modes: tuple[int, ...],
    device: torch.device,
    eval_amp: torch.dtype | None,
    audio_corruption: str,
    seed: int,
    include_motif_v3: bool,
    motif_v3_k: int,
) -> dict[str, Any] | None:
    """Prepare and move compact O(N) DDCL chart tensors onto ``device`` once."""
    ds = experiment.dataset
    mc = experiment.model
    n = int(chart.n_steps)
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)

    pad_aud_left: torch.Tensor | None = None
    pad_aud_right: torch.Tensor | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE:
        idx_all = np.arange(n, dtype=np.int64)
        all_step_audio, needed_sorted, gathered, _, _ = (
            datasets._prepare_ddcl_chart_audio(
                chart,
                idx_all,
                ds,
                k_steps,
                pool_ddcl_mert=True,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            )
        )
        if all_step_audio is None:
            if (
                gathered is not None
                and needed_sorted is not None
                and len(needed_sorted) == n
                and int(needed_sorted[0]) == 0
                and int(needed_sorted[-1]) == n - 1
            ):
                all_step_audio = gathered
            else:
                return None
        aud_t = _to_audio_tensor(all_step_audio, device, eval_amp)
        if k_steps > 1:
            pad_tail = (0, 0) * (aud_t.ndim - 1)
            pad_aud_left = nn_func.pad(aud_t, (*pad_tail, k_steps - 1, 0), value=0)
            pad_aud_right = nn_func.pad(aud_t, (*pad_tail, 0, k_steps - 1), value=0)
        else:
            pad_aud_left = aud_t
            pad_aud_right = aud_t

    pad_rhy_right: torch.Tensor | None = None
    if mc.use_ddcl_future_rhythm:
        rhy_np = np.stack(
            [chart.delta_beat_prev, chart.delta_beat_next, chart.beat_phase],
            axis=-1,
        ).astype(np.float32, copy=False)
        rhy_t = torch.from_numpy(np.ascontiguousarray(rhy_np)).to(device)
        pad_rhy_right = (
            nn_func.pad(rhy_t, (0, 0, 0, k_steps - 1), value=0.0)
            if k_steps > 1
            else rhy_t
        )

    pad_prev_list: list[torch.Tensor] = []
    pad_aux_list: list[torch.Tensor] = []
    cf_list: list[torch.Tensor] = []
    ct_list: list[torch.Tensor] = []
    cv_list: list[torch.Tensor] = []
    for mode_m in modes:
        prev_seq = np.array(
            chart.get_mirrored_prev_tokens(mode_m), dtype=np.int64, copy=True
        )
        prev_t = torch.from_numpy(prev_seq).to(device)
        pad_prev_list.append(
            nn_func.pad(prev_t, (ctx - 1, 0), value=constants.BLANK_TOKEN_ID)
            if ctx > 1
            else prev_t
        )
        aux_seq = np.ascontiguousarray(
            datasets.build_aux_features(
                chart,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            ),
            dtype=np.float32,
        )
        aux_t = torch.from_numpy(aux_seq).to(device)
        pad_aux_list.append(
            nn_func.pad(aux_t, (0, 0, ctx - 1, 0), value=0.0) if ctx > 1 else aux_t
        )
        if include_motif_v3:
            cf, ct, cv = chart.get_motif_v3_candidates(
                ds,
                mirror_mode=mode_m,
                top_k=motif_v3_k,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
            )
            cf_list.append(
                torch.from_numpy(np.ascontiguousarray(cf, dtype=np.float32)).to(device)
            )
            ct_list.append(
                torch.from_numpy(np.ascontiguousarray(ct, dtype=np.int64)).to(device)
            )
            cv_list.append(
                torch.from_numpy(np.ascontiguousarray(cv, dtype=np.bool_)).to(device)
            )

    return {
        "c_idx": c_idx,
        "chart": chart,
        "n_steps": n,
        "pad_prev": pad_prev_list,
        "pad_aux": pad_aux_list,
        "pad_aud_left": pad_aud_left,
        "pad_aud_right": pad_aud_right,
        "pad_rhy_right": pad_rhy_right,
        "cf": cf_list if include_motif_v3 else None,
        "ct": ct_list if include_motif_v3 else None,
        "cv": cv_list if include_motif_v3 else None,
    }


def _build_unfolded_chunk_kwargs(
    *,
    idx_sel: Any,
    batch_n: int,
    m_cnt: int,
    past_aud_all: torch.Tensor | None,
    fut_aud_all: torch.Tensor | None,
    fut_rhy_all: torch.Tensor | None,
    cf_list: list[torch.Tensor] | None,
    ct_list: list[torch.Tensor] | None,
    cv_list: list[torch.Tensor] | None,
    target_steps: int | None = None,
) -> dict[str, Any]:
    """Assemble device tensor kwargs for one contiguous or anchor-gathered chunk."""
    kwargs: dict[str, Any] = {}
    if target_steps is not None:
        kwargs["target_steps"] = int(target_steps)

    def _repeat_modes(tensor: torch.Tensor) -> torch.Tensor:
        if m_cnt == 1:
            return tensor
        return (
            tensor.unsqueeze(0)
            .expand(m_cnt, *tensor.shape)
            .reshape(m_cnt * batch_n, *tensor.shape[1:])
        )

    if past_aud_all is not None and fut_aud_all is not None:
        kwargs["past_audio"] = _repeat_modes(past_aud_all[idx_sel].contiguous())
        kwargs["future_audio"] = _repeat_modes(fut_aud_all[idx_sel].contiguous())
    if fut_rhy_all is not None:
        kwargs["future_rhythm"] = _repeat_modes(fut_rhy_all[idx_sel].contiguous())
    if cf_list is not None and ct_list is not None and cv_list is not None:
        kwargs["motif_cand_feats"] = (
            cf_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in cf_list], dim=0)
        )
        kwargs["motif_cand_targets"] = (
            ct_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in ct_list], dim=0)
        )
        kwargs["motif_cand_valid"] = (
            cv_list[0][idx_sel]
            if m_cnt == 1
            else torch.cat([t[idx_sel] for t in cv_list], dim=0)
        )
    return kwargs


def resolve_effective_ddcl_target_steps(
    requested: int,
    experiment: config.SelectionExperimentConfig,
    device: torch.device,
) -> int:
    """Return effective DDCL multi-target steps, auto-scaling pure-LSTM DDCL.

    Args:
        requested: Explicit target steps (``> 0`` wins; ``0`` enables auto).
        experiment: Experiment config matching the model.
        device: Target compute device (TPU always resolves to ``1``).
    """
    if int(requested) > 0:
        return int(requested)
    if (
        experiment.model.model_type not in constants.DDCL_MODEL_TYPES
        or runtime.is_tpu_device(device)
    ):
        return 1
    trained_t = max(1, int(experiment.dataset.ddcl_target_steps))
    if trained_t <= 1 or int(experiment.model.ddcl_attn_layers) > 0:
        return trained_t
    return min(64, max(trained_t, int(experiment.dataset.context_len) // 4))


def _resolve_ddcl_unfold_anchor_batch_size(
    device: torch.device,
    chunk_rows: int,
    m_cnt: int,
    *,
    model_config: config.SelectionModelConfig | None = None,
    k_eff: int = 8,
) -> int:
    """Resolve packed anchor-batch budget for unfolded multi-target DDCL eval."""
    target_total_rows = max(1, min(chunk_rows, max(256, chunk_rows // 2)))
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            total_mem = int(torch.cuda.get_device_properties(device).total_memory)
        except (RuntimeError, TypeError, AttributeError):
            total_mem = 12 * 1024**3
        has_attn = model_config is not None and int(model_config.ddcl_attn_layers) > 0
        if total_mem < 16 * 1024**3 or has_attn:
            target_total_rows = min(target_total_rows, 256)
        if total_mem < 10 * 1024**3:
            target_total_rows = min(target_total_rows, 128)
    if int(k_eff) > 8:
        target_total_rows = min(
            target_total_rows, max(16, (target_total_rows * 8) // int(k_eff))
        )
    return max(1, target_total_rows // max(1, m_cnt))


def _eval_ddcl_unfolded_packed_charts(
    eval_model: nn.Module,
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    modes: tuple[int, ...],
    chunk_rows: int,
    step_bs: int,
    include_motif_v3: bool,
    motif_v3_k: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ddcl_target_steps: int,
) -> list[tuple[int, datasets.SelectionChart]]:
    """Pack unfolded multi-target DDCL anchors across charts up to ``anchor_bs``."""
    ds = experiment.dataset
    mc = experiment.model
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)
    k_tgt = min(max(1, int(ddcl_target_steps)), ctx)
    if k_tgt <= 1:
        fallback: list[tuple[int, datasets.SelectionChart]] = []
        for c_idx, chart in non_empty:
            payload = _build_ddcl_gpu_chart_payload(
                c_idx,
                chart,
                experiment,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                audio_corruption=audio_corruption,
                seed=seed,
                include_motif_v3=include_motif_v3,
                motif_v3_k=motif_v3_k,
            )
            if payload is None:
                fallback.append((c_idx, chart))
                continue
            _eval_ddcl_unfolded_chart(
                eval_model,
                payload,
                ctx=ctx,
                k_steps=k_steps,
                step_bs=step_bs,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
        return fallback

    m_cnt = len(modes)
    anchor_bs = _resolve_ddcl_unfold_anchor_batch_size(
        device, chunk_rows, m_cnt, model_config=mc, k_eff=k_tgt
    )
    offsets = torch.arange(-k_tgt + 1, 1, device=device, dtype=torch.long)

    pending_fallback: list[tuple[int, datasets.SelectionChart]] = []
    active_charts: dict[
        int, tuple[int, datasets.SelectionChart, int, int, int, np.ndarray]
    ] = {}
    rem_anchors: dict[int, int] = {}

    prev_chunks: list[torch.Tensor] = []
    aux_chunks: list[torch.Tensor] = []
    past_aud_chunks: list[torch.Tensor] = []
    fut_aud_chunks: list[torch.Tensor] = []
    fut_rhy_chunks: list[torch.Tensor] = []
    cf_chunks: list[torch.Tensor] = []
    ct_chunks: list[torch.Tensor] = []
    cv_chunks: list[torch.Tensor] = []
    slice_meta: list[tuple[int, int, int]] = []
    pending_anchors = 0

    def _repeat_modes_cat(chunks: list[torch.Tensor], total_b: int) -> torch.Tensor:
        cat = torch.cat(chunks, dim=0).contiguous()
        if m_cnt == 1:
            return cat
        return (
            cat.unsqueeze(0)
            .expand(m_cnt, *cat.shape)
            .reshape(m_cnt * total_b, *cat.shape[1:])
        )

    def _flush() -> None:
        nonlocal pending_anchors
        total_b = pending_anchors
        if total_b == 0:
            return
        prev_cat = torch.cat(prev_chunks, dim=1)
        prev_t = prev_cat.reshape(m_cnt * total_b, *prev_cat.shape[2:]).contiguous()
        aux_cat = torch.cat(aux_chunks, dim=1)
        aux_t = aux_cat.reshape(m_cnt * total_b, *aux_cat.shape[2:]).contiguous()

        kwargs: dict[str, Any] = {"target_steps": k_tgt}
        if past_aud_chunks and fut_aud_chunks:
            kwargs["past_audio"] = _repeat_modes_cat(past_aud_chunks, total_b)
            kwargs["future_audio"] = _repeat_modes_cat(fut_aud_chunks, total_b)
        if fut_rhy_chunks:
            kwargs["future_rhythm"] = _repeat_modes_cat(fut_rhy_chunks, total_b)
        if cf_chunks and ct_chunks and cv_chunks:
            cf_cat = torch.cat(cf_chunks, dim=1)
            ct_cat = torch.cat(ct_chunks, dim=1)
            cv_cat = torch.cat(cv_chunks, dim=1)
            kwargs["motif_cand_feats"] = cf_cat.reshape(
                m_cnt * total_b, *cf_cat.shape[2:]
            ).contiguous()
            kwargs["motif_cand_targets"] = ct_cat.reshape(
                m_cnt * total_b, *ct_cat.shape[2:]
            ).contiguous()
            kwargs["motif_cand_valid"] = cv_cat.reshape(
                m_cnt * total_b, *cv_cat.shape[2:]
            ).contiguous()

        chunk_logits = _eval_ddcl_device_batch(
            eval_model, prev_t, aux_t, kwargs, device, eval_amp
        ).reshape(m_cnt, total_b, k_tgt, constants.N_ARROW_CLASSES)

        col0 = 0
        for c_pos, local_a0, local_a1 in slice_meta:
            orig_idx, chart_fin, n, full_blocks, rem, mode_arr = active_charts[c_pos]
            s_len = local_a1 - local_a0
            for loc_i in range(s_len):
                global_a = local_a0 + loc_i
                col = col0 + loc_i
                if global_a < full_blocks:
                    dst0 = global_a * k_tgt
                    mode_arr[:, dst0 : dst0 + k_tgt] = chunk_logits[:, col]
                else:
                    mode_arr[:, n - rem : n] = chunk_logits[:, col, -rem:]
            col0 += s_len
            rem_anchors[c_pos] -= s_len
            if rem_anchors[c_pos] == 0:
                active_charts.pop(c_pos)
                rem_anchors.pop(c_pos)
                final_logits = _finalize_mode_logits(
                    mode_arr,
                    modes,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                )
                on_chart_logits(orig_idx, chart_fin, final_logits, mode_arr[0])

        prev_chunks.clear()
        aux_chunks.clear()
        past_aud_chunks.clear()
        fut_aud_chunks.clear()
        fut_rhy_chunks.clear()
        cf_chunks.clear()
        ct_chunks.clear()
        cv_chunks.clear()
        slice_meta.clear()
        pending_anchors = 0

    for c_pos, (c_idx, chart) in enumerate(non_empty):
        payload = _build_ddcl_gpu_chart_payload(
            c_idx,
            chart,
            experiment,
            modes=modes,
            device=device,
            eval_amp=eval_amp,
            audio_corruption=audio_corruption,
            seed=seed,
            include_motif_v3=include_motif_v3,
            motif_v3_k=motif_v3_k,
        )
        if payload is None:
            pending_fallback.append((c_idx, chart))
            continue
        n = int(payload["n_steps"])
        if n < k_tgt or n <= 1:
            _eval_ddcl_unfolded_chart(
                eval_model,
                payload,
                ctx=ctx,
                k_steps=k_steps,
                step_bs=step_bs,
                modes=modes,
                device=device,
                eval_amp=eval_amp,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
            del payload
            continue

        prev_wins_m = [p.unfold(0, ctx, 1) for p in payload["pad_prev"]]
        aux_wins_m = [a.unfold(0, ctx, 1).movedim(-1, 1) for a in payload["pad_aux"]]
        pad_aud_left = payload["pad_aud_left"]
        pad_aud_right = payload["pad_aud_right"]
        past_aud_all = (
            pad_aud_left.unfold(0, k_steps, 1).movedim(-1, 1)
            if pad_aud_left is not None
            else None
        )
        fut_aud_all = (
            torch.flip(pad_aud_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
            if pad_aud_right is not None
            else None
        )
        pad_rhy_right = payload["pad_rhy_right"]
        fut_rhy_all = (
            torch.flip(pad_rhy_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
            if pad_rhy_right is not None
            else None
        )
        cf_list = payload["cf"]
        ct_list = payload["ct"]
        cv_list = payload["cv"]

        full_blocks = n // k_tgt
        rem = n % k_tgt
        anchors = [(j + 1) * k_tgt - 1 for j in range(full_blocks)] + (
            [n - 1] if rem > 0 else []
        )
        mode_arr = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)
        active_charts[c_pos] = (c_idx, chart, n, full_blocks, rem, mode_arr)
        rem_anchors[c_pos] = len(anchors)

        s0 = 0
        total_anchors = len(anchors)
        while s0 < total_anchors:
            take = min(total_anchors - s0, anchor_bs - pending_anchors)
            s1 = s0 + take
            a_chunk = anchors[s0:s1]
            a_idx = torch.tensor(a_chunk, device=device, dtype=torch.long)
            t_grid = a_idx.unsqueeze(1) + offsets.unsqueeze(0)

            prev_chunks.append(torch.stack([pw[a_idx] for pw in prev_wins_m], dim=0))
            aux_chunks.append(torch.stack([aw[a_idx] for aw in aux_wins_m], dim=0))
            if past_aud_all is not None and fut_aud_all is not None:
                past_aud_chunks.append(past_aud_all[t_grid])
                fut_aud_chunks.append(fut_aud_all[t_grid])
            if fut_rhy_all is not None:
                fut_rhy_chunks.append(fut_rhy_all[t_grid])
            if cf_list is not None and ct_list is not None and cv_list is not None:
                cf_chunks.append(torch.stack([t[t_grid] for t in cf_list], dim=0))
                ct_chunks.append(torch.stack([t[t_grid] for t in ct_list], dim=0))
                cv_chunks.append(torch.stack([t[t_grid] for t in cv_list], dim=0))

            slice_meta.append((c_pos, s0, s1))
            pending_anchors += take
            s0 = s1
            if pending_anchors >= anchor_bs:
                _flush()

        del prev_wins_m, aux_wins_m, past_aud_all, fut_aud_all, fut_rhy_all, payload

    _flush()
    return pending_fallback


def _eval_ddcl_unfolded_chart(
    eval_model: nn.Module,
    payload: dict[str, Any],
    *,
    ctx: int,
    k_steps: int,
    step_bs: int,
    modes: tuple[int, ...],
    device: torch.device,
    eval_amp: torch.dtype | None,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ddcl_target_steps: int = 1,
) -> None:
    """Evaluate one device-resident O(N) DDCL chart payload via chunked ``unfold``."""
    n = int(payload["n_steps"])
    m_cnt = len(modes)
    mode_arr = np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32)

    prev_wins_m = [p.unfold(0, ctx, 1) for p in payload["pad_prev"]]
    aux_wins_m = [a.unfold(0, ctx, 1).movedim(-1, 1) for a in payload["pad_aux"]]
    pad_aud_left = payload["pad_aud_left"]
    pad_aud_right = payload["pad_aud_right"]
    past_aud_all = (
        pad_aud_left.unfold(0, k_steps, 1).movedim(-1, 1)
        if pad_aud_left is not None
        else None
    )
    fut_aud_all = (
        torch.flip(pad_aud_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
        if pad_aud_right is not None
        else None
    )
    pad_rhy_right = payload["pad_rhy_right"]
    fut_rhy_all = (
        torch.flip(pad_rhy_right.unfold(0, k_steps, 1).movedim(-1, 1), dims=(1,))
        if pad_rhy_right is not None
        else None
    )
    cf_list = payload["cf"]
    ct_list = payload["ct"]
    cv_list = payload["cv"]

    k_tgt = max(1, int(ddcl_target_steps))
    k_eff = min(k_tgt, n, ctx)
    if k_eff > 1 and n > 1:
        full_blocks = n // k_eff
        rem = n % k_eff
        anchors = [(j + 1) * k_eff - 1 for j in range(full_blocks)] + (
            [n - 1] if rem > 0 else []
        )
        anchor_bs = max(1, min(step_bs, max(32, step_bs // k_eff)))
        offsets = torch.arange(-k_eff + 1, 1, device=device, dtype=torch.long)
        for a0 in range(0, len(anchors), anchor_bs):
            a1 = min(len(anchors), a0 + anchor_bs)
            a_chunk = anchors[a0:a1]
            b_a = len(a_chunk)
            a_idx = torch.tensor(a_chunk, device=device, dtype=torch.long)
            t_grid = a_idx.unsqueeze(1) + offsets.unsqueeze(0)  # (b_a, k_eff)

            prev_t = (
                prev_wins_m[0][a_idx].contiguous()
                if m_cnt == 1
                else torch.cat([pw[a_idx] for pw in prev_wins_m], dim=0).contiguous()
            )
            aux_t = (
                aux_wins_m[0][a_idx].contiguous()
                if m_cnt == 1
                else torch.cat([aw[a_idx] for aw in aux_wins_m], dim=0).contiguous()
            )
            kwargs = _build_unfolded_chunk_kwargs(
                idx_sel=t_grid,
                batch_n=b_a,
                m_cnt=m_cnt,
                past_aud_all=past_aud_all,
                fut_aud_all=fut_aud_all,
                fut_rhy_all=fut_rhy_all,
                cf_list=cf_list,
                ct_list=ct_list,
                cv_list=cv_list,
                target_steps=k_eff,
            )
            chunk_logits = _eval_ddcl_device_batch(
                eval_model, prev_t, aux_t, kwargs, device, eval_amp
            ).reshape(m_cnt, b_a, k_eff, constants.N_ARROW_CLASSES)
            for loc_i in range(b_a):
                global_a = a0 + loc_i
                if global_a < full_blocks:
                    dst0 = global_a * k_eff
                    mode_arr[:, dst0 : dst0 + k_eff] = chunk_logits[:, loc_i]
                else:
                    mode_arr[:, n - rem : n] = chunk_logits[:, loc_i, -rem:]
    else:
        for s0 in range(0, n, step_bs):
            s1 = min(n, s0 + step_bs)
            seg_len = s1 - s0
            prev_t = (
                prev_wins_m[0][s0:s1].contiguous()
                if m_cnt == 1
                else torch.cat([pw[s0:s1] for pw in prev_wins_m], dim=0).contiguous()
            )
            aux_t = (
                aux_wins_m[0][s0:s1].contiguous()
                if m_cnt == 1
                else torch.cat([aw[s0:s1] for aw in aux_wins_m], dim=0).contiguous()
            )
            kwargs = _build_unfolded_chunk_kwargs(
                idx_sel=slice(s0, s1),
                batch_n=seg_len,
                m_cnt=m_cnt,
                past_aud_all=past_aud_all,
                fut_aud_all=fut_aud_all,
                fut_rhy_all=fut_rhy_all,
                cf_list=cf_list,
                ct_list=ct_list,
                cv_list=cv_list,
                target_steps=None,
            )
            chunk_logits = _eval_ddcl_device_batch(
                eval_model, prev_t, aux_t, kwargs, device, eval_amp
            )
            mode_arr[:, s0:s1] = chunk_logits.reshape(
                m_cnt, seg_len, constants.N_ARROW_CLASSES
            )

    final_logits = _finalize_mode_logits(
        mode_arr,
        modes,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
    )
    on_chart_logits(int(payload["c_idx"]), payload["chart"], final_logits, mode_arr[0])


def _dispatch_ddcl_charts_flattened(
    eval_model: nn.Module,
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    use_tpu: bool,
    ddcl_batch_size: int | None,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ema_swapper: _EmaParamSwapper | None = None,
    on_ema_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ]
    | None = None,
    ddcl_target_steps: int = 1,
    _use_unfold_path: bool | None = None,
) -> None:
    """Pack DDCL steps across charts into flat step-row batches and emit logits.

    When ``ema_swapper`` and ``on_ema_chart_logits`` are provided, each
    step-row chunk (or compact O(N) chart payload on the CUDA ``unfold`` path)
    is built and copied onto ``device`` once and evaluated under both live and
    EMA parameters via bounded-memory super-chunks.
    """
    if not non_empty:
        return

    ds = experiment.dataset
    mc = experiment.model
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)
    chunk_rows = _resolve_ddcl_eval_batch_size(device, ddcl_batch_size, model_config=mc)
    step_bs = max(1, chunk_rows // m_cnt)
    target_rows = m_cnt * step_bs
    has_dual_ema = ema_swapper is not None and on_ema_chart_logits is not None
    max_cache_bytes = _resolve_dual_ema_cache_bytes(device)
    use_unfold = (
        (device.type == "cuda" and not use_tpu)
        if _use_unfold_path is None
        else bool(_use_unfold_path)
    )

    eval_model.eval()
    if use_unfold:
        ctx = int(ds.context_len)
        k_steps = int(ds.ddcl_audio_steps)
        if not has_dual_ema and min(max(1, int(ddcl_target_steps)), ctx) > 1:
            pending_fallback = _eval_ddcl_unfolded_packed_charts(
                eval_model,
                non_empty,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                modes=modes,
                chunk_rows=chunk_rows,
                step_bs=step_bs,
                include_motif_v3=include_motif_v3,
                motif_v3_k=motif_v3_k,
                on_chart_logits=on_chart_logits,
                ddcl_target_steps=ddcl_target_steps,
            )
            if not pending_fallback:
                return
            non_empty = pending_fallback
        else:
            pending_gpu_charts: list[dict[str, Any]] = []
            pending_fallback = []
            pending_bytes = 0

            def _flush_pending_gpu_ema() -> None:
                nonlocal pending_bytes
                if not pending_gpu_charts:
                    return
                assert ema_swapper is not None and on_ema_chart_logits is not None
                with ema_swapper:
                    for p_payload in pending_gpu_charts:
                        _eval_ddcl_unfolded_chart(
                            eval_model,
                            p_payload,
                            ctx=ctx,
                            k_steps=k_steps,
                            step_bs=step_bs,
                            modes=modes,
                            device=device,
                            eval_amp=eval_amp,
                            k4_tta=k4_tta,
                            k4_tta_blend_mode=k4_tta_blend_mode,
                            k4_tta_keep_step0=k4_tta_keep_step0,
                            on_chart_logits=on_ema_chart_logits,
                            ddcl_target_steps=ddcl_target_steps,
                        )
                pending_gpu_charts.clear()
                pending_bytes = 0

            for c_idx, chart in non_empty:
                payload = _build_ddcl_gpu_chart_payload(
                    c_idx,
                    chart,
                    experiment,
                    modes=modes,
                    device=device,
                    eval_amp=eval_amp,
                    audio_corruption=audio_corruption,
                    seed=seed,
                    include_motif_v3=include_motif_v3,
                    motif_v3_k=motif_v3_k,
                )
                if payload is None:
                    pending_fallback.append((c_idx, chart))
                    continue
                _eval_ddcl_unfolded_chart(
                    eval_model,
                    payload,
                    ctx=ctx,
                    k_steps=k_steps,
                    step_bs=step_bs,
                    modes=modes,
                    device=device,
                    eval_amp=eval_amp,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    on_chart_logits=on_chart_logits,
                    ddcl_target_steps=ddcl_target_steps,
                )
                if has_dual_ema:
                    pending_bytes += _estimate_ddcl_payload_bytes(payload)
                    pending_gpu_charts.append(payload)
                    if pending_bytes >= max_cache_bytes:
                        _flush_pending_gpu_ema()

            if has_dual_ema:
                _flush_pending_gpu_ema()
            if not pending_fallback:
                return
            non_empty = pending_fallback

    active_logits: dict[int, np.ndarray] = {}
    ema_active_logits: dict[int, np.ndarray] = {}
    pending_ema: list[
        tuple[
            list[tuple[int, int, datasets.SelectionChart, int, int]],
            int,
            int,
            torch.Tensor,
            torch.Tensor,
            dict[str, Any],
        ]
    ] = []
    pending_bytes = 0

    def _flush_pending_ema() -> None:
        nonlocal pending_bytes
        if not pending_ema:
            return
        assert ema_swapper is not None and on_ema_chart_logits is not None
        with ema_swapper:
            for (
                p_segs,
                p_actual_rows,
                p_chunk_steps,
                p_prev_t,
                p_aux_t,
                p_kw,
            ) in pending_ema:
                ema_flat = _eval_ddcl_device_batch(
                    eval_model, p_prev_t, p_aux_t, p_kw, device, eval_amp
                )[:p_actual_rows]
                _record_ddcl_chunk_logits(
                    ema_flat,
                    p_segs,
                    p_chunk_steps,
                    modes,
                    ema_active_logits,
                    k4_tta=k4_tta,
                    k4_tta_blend_mode=k4_tta_blend_mode,
                    k4_tta_keep_step0=k4_tta_keep_step0,
                    on_chart_logits=on_ema_chart_logits,
                )
        pending_ema.clear()
        pending_bytes = 0

    chunk_iter = _iter_ddcl_eval_chunks(
        non_empty,
        experiment,
        modes=modes,
        step_bs=step_bs,
        target_rows=target_rows,
        use_tpu=use_tpu,
        audio_corruption=audio_corruption,
        seed=seed,
        include_motif_v3=include_motif_v3,
        motif_v3_k=motif_v3_k,
    )
    chunk_stream = (
        _prefetch_iter(chunk_iter, maxsize=2) if device.type == "cuda" else chunk_iter
    )
    for chunk_segs, chunk_steps, actual_rows, merged_batch in chunk_stream:
        prev_t, aux_t, model_kw = _ddcl_batch_to_device(merged_batch, device, eval_amp)
        flat_logits = _eval_ddcl_device_batch(
            eval_model, prev_t, aux_t, model_kw, device, eval_amp
        )[:actual_rows]
        _record_ddcl_chunk_logits(
            flat_logits,
            chunk_segs,
            chunk_steps,
            modes,
            active_logits,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            on_chart_logits=on_chart_logits,
        )
        if has_dual_ema:
            pending_bytes += _estimate_ddcl_device_batch_bytes(prev_t, aux_t, model_kw)
            pending_ema.append(
                (chunk_segs, actual_rows, chunk_steps, prev_t, aux_t, model_kw)
            )
            if pending_bytes >= max_cache_bytes:
                _flush_pending_ema()

    if has_dual_ema:
        _flush_pending_ema()


def _finalize_mode_logits(
    mode_arr: np.ndarray,
    modes: tuple[int, ...],
    *,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
) -> np.ndarray:
    """Unmirror and blend ``(M, N, 256)`` logits back into canonical orientation."""
    if not k4_tta:
        return mode_arr[0]
    unmirrored = [
        hold_state.mirror_class_distribution(mode_arr[m_i], mode_m)
        for m_i, mode_m in enumerate(modes)
    ]
    weights = normalize_ensemble_weights(len(unmirrored), None)
    final_logits = blend_selection_logits(unmirrored, weights, mode=k4_tta_blend_mode)
    if k4_tta_keep_step0 and final_logits.shape[0] > 0:
        id_idx = modes.index(0) if 0 in modes else 0
        final_logits = final_logits.copy()
        final_logits[0] = unmirrored[id_idx][0]
    return final_logits


def _dispatch_itgpt_charts_window_batched(
    eval_model: nn.Module,
    non_empty: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    eval_amp: torch.dtype | None,
    window_batch_size: int,
    pad_to_ctx: bool,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
) -> None:
    """Pack ITGPT sliding windows across charts into ``(win_bs, ctx)`` batches."""
    if not non_empty:
        return

    ds = experiment.dataset
    mc = experiment.model
    ctx = int(ds.context_len)
    win_bs = max(1, int(window_batch_size))
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    modes: tuple[int, ...] = constants.MIRROR_MODES if k4_tta else (0,)
    m_cnt = len(modes)

    prev_buf = np.empty((win_bs, ctx), dtype=np.int64)
    aux_buf = np.empty((win_bs, ctx, ds.aux_dim), dtype=np.float32)
    valid_buf = np.empty((win_bs, ctx), dtype=bool)
    aud_buf: np.ndarray | None = None
    cf_buf: np.ndarray | None = None
    ct_buf: np.ndarray | None = None
    cv_buf: np.ndarray | None = None

    pending_meta: list[tuple[int, int, int, int, int, int]] = []
    active_logits: dict[int, tuple[int, datasets.SelectionChart, np.ndarray]] = {}
    rem_windows: dict[int, int] = {}
    next_finalize_pos = 0

    def _flush_pending() -> None:
        nonlocal next_finalize_pos
        cnt = len(pending_meta)
        if cnt == 0:
            return
        if pad_to_ctx and cnt < win_bs:
            prev_buf[cnt:] = constants.START_TOKEN_ID
            aux_buf[cnt:] = 0.0
            valid_buf[cnt:] = False
            if aud_buf is not None:
                aud_buf[cnt:] = 0.0
            if cf_buf is not None and ct_buf is not None and cv_buf is not None:
                cf_buf[cnt:] = 0.0
                ct_buf[cnt:] = 0
                cv_buf[cnt:] = False
        batch_slice = slice(None) if pad_to_ctx else slice(0, cnt)
        eff_pass_bs = win_bs if pad_to_ctx else cnt
        pass_valid = (
            None
            if (not pad_to_ctx and bool(np.all(valid_buf[:cnt])))
            else valid_buf[batch_slice]
        )
        win_logits = _run_itgpt_windows_batched(
            eval_model,
            prev_buf[batch_slice],
            aux_buf[batch_slice],
            aud_buf[batch_slice] if aud_buf is not None else None,
            ctx=ctx,
            device=device,
            pad_to_ctx=pad_to_ctx,
            amp_dtype=eval_amp,
            cand_feats_wins=cf_buf[batch_slice] if cf_buf is not None else None,
            cand_targets_wins=ct_buf[batch_slice] if ct_buf is not None else None,
            cand_valid_wins=cv_buf[batch_slice] if cv_buf is not None else None,
            batch_size=eff_pass_bs,
            tpu_window_batch_size=eff_pass_bs,
            valid_wins=pass_valid,
        )
        for slot, (c_pos, m_i, s0, s1, write_from, win_len) in enumerate(pending_meta):
            _, _, mode_arr = active_logits[c_pos]
            mode_arr[m_i, s0 + write_from : s1] = win_logits[slot, write_from:win_len]
            rem_windows[c_pos] -= 1
        pending_meta.clear()

        while (
            next_finalize_pos in active_logits and rem_windows[next_finalize_pos] == 0
        ):
            orig_idx_fin, chart_fin, mode_arr = active_logits.pop(next_finalize_pos)
            rem_windows.pop(next_finalize_pos)
            final_logits = _finalize_mode_logits(
                mode_arr,
                modes,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
            )
            on_chart_logits(orig_idx_fin, chart_fin, final_logits, mode_arr[0])
            next_finalize_pos += 1

    eval_model.eval()
    for c_pos, (c_idx, chart) in enumerate(non_empty):
        n = int(chart.n_steps)
        c_seed = int(seed) + int(c_idx)
        windows = _compute_itgpt_sliding_windows(n, ctx)
        active_logits[c_pos] = (
            c_idx,
            chart,
            np.empty((m_cnt, n, constants.N_ARROW_CLASSES), dtype=np.float32),
        )
        rem_windows[c_pos] = m_cnt * len(windows)
        step_audio_full = _gather_itgpt_step_audio(
            chart,
            ds,
            mc=mc,
            audio_corruption=audio_corruption,
            corruption_seed=c_seed,
        )
        if step_audio_full is not None and aud_buf is None:
            aud_buf = np.empty(
                (win_bs, ctx, *step_audio_full.shape[1:]), dtype=step_audio_full.dtype
            )
        for m_i, mode_m in enumerate(modes):
            codes_m = chart.get_mirrored_arrow_codes(mode_m)
            prev_seq = np.empty((n,), dtype=np.int64)
            prev_seq[0] = constants.START_TOKEN_ID
            if n > 1:
                prev_seq[1:] = codes_m[:-1]
            aux_seq = datasets.build_aux_features(
                chart,
                ds,
                mirror_mode=mode_m,
                audio_corruption=audio_corruption,
                corruption_seed=c_seed,
            )
            cf_full: np.ndarray | None = None
            ct_full: np.ndarray | None = None
            cv_full: np.ndarray | None = None
            if include_motif_v3:
                cf_full, ct_full, cv_full = chart.get_motif_v3_candidates(
                    ds,
                    mirror_mode=mode_m,
                    top_k=motif_v3_k,
                    audio_corruption=audio_corruption,
                    corruption_seed=c_seed,
                )
                assert (
                    cf_full is not None and ct_full is not None and cv_full is not None
                )
                if cf_buf is None:
                    cf_buf = np.empty(
                        (win_bs, ctx, *cf_full.shape[1:]), dtype=cf_full.dtype
                    )
                    ct_buf = np.empty(
                        (win_bs, ctx, *ct_full.shape[1:]), dtype=ct_full.dtype
                    )
                    cv_buf = np.empty((win_bs, ctx, *cv_full.shape[1:]), dtype=bool)

            for s0, s1, write_from in windows:
                slot = len(pending_meta)
                win_len = s1 - s0
                prev_buf[slot, :win_len] = prev_seq[s0:s1]
                aux_buf[slot, :win_len] = aux_seq[s0:s1]
                valid_buf[slot, :win_len] = True
                if win_len < ctx:
                    prev_buf[slot, win_len:] = constants.START_TOKEN_ID
                    aux_buf[slot, win_len:] = 0.0
                    valid_buf[slot, win_len:] = False
                if step_audio_full is not None and aud_buf is not None:
                    aud_buf[slot, :win_len] = step_audio_full[s0:s1]
                    if win_len < ctx:
                        aud_buf[slot, win_len:] = 0.0
                if (
                    cf_full is not None
                    and ct_full is not None
                    and cv_full is not None
                    and cf_buf is not None
                    and ct_buf is not None
                    and cv_buf is not None
                ):
                    cf_buf[slot, :win_len] = cf_full[s0:s1]
                    ct_buf[slot, :win_len] = ct_full[s0:s1]
                    cv_buf[slot, :win_len] = cv_full[s0:s1]
                    if win_len < ctx:
                        cf_buf[slot, win_len:] = 0.0
                        ct_buf[slot, win_len:] = 0
                        cv_buf[slot, win_len:] = False
                pending_meta.append((c_pos, m_i, s0, s1, write_from, win_len))
                if len(pending_meta) == win_bs:
                    _flush_pending()

    _flush_pending()


def _accumulate_chart_eval_metrics(
    chart: datasets.SelectionChart,
    logits: np.ndarray,
    totals: dict[str, float],
    macro_lists: dict[str, list[float]],
    by_diff: dict[str, dict[str, float]],
    dist_metric: metrics.ArrowDistributionMatchMetric,
    kind_metric: metrics.ArrowNoteKindDistributionMetric,
) -> None:
    """Update micro/macro/difficulty/distribution accumulators for one chart."""
    scores = score_chart_logits(logits, chart.arrow_codes)
    if scores["n_steps"] <= 0.0:
        return
    for k in totals:
        totals[k] += scores[k]
    for k in macro_lists:
        val = scores[k]
        if not math.isnan(val):
            macro_lists[k].append(val)

    d_acc = by_diff.setdefault(
        chart.difficulty,
        {
            "n_charts": 0.0,
            "n_steps": 0.0,
            "loss_sum": 0.0,
            "top1_hits": 0.0,
            "n_hold": 0.0,
            "hold_hits": 0.0,
        },
    )
    d_acc["n_charts"] += 1.0
    d_acc["n_steps"] += scores["n_steps"]
    d_acc["loss_sum"] += scores["loss_sum"]
    d_acc["top1_hits"] += scores["top1_hits"]
    d_acc["n_hold"] += scores["n_hold"]
    d_acc["hold_hits"] += scores["hold_hits"]

    yt = chart.arrow_codes[np.newaxis, :]
    yp = logits[np.newaxis, :, :]
    dist_metric.update_state(yt, yp)
    kind_metric.update_state(yt, yp)


def _emit_single_pair_logits(
    eval_model: nn.Module,
    single_pairs: Sequence[tuple[int, datasets.SelectionChart]],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    precision: str | None,
    ddcl_batch_size: int | None,
    tpu_itgpt_window_batch_size: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
) -> None:
    """Evaluate single-chart fallback pairs and emit logits via callback."""
    for c_idx, chart in single_pairs:
        if k4_tta:
            final_logits, m0_logits = _predict_chart_logits_k4_with_m0(
                eval_model,
                chart,
                experiment,
                device=device,
                blend_mode=k4_tta_blend_mode,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
                ddcl_batch_size=ddcl_batch_size,
                keep_step0=k4_tta_keep_step0,
                precision=precision,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            )
            on_chart_logits(c_idx, chart, final_logits, m0_logits)
        else:
            logits = predict_chart_logits(
                eval_model,
                chart,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                corruption_seed=int(seed) + c_idx,
                ddcl_batch_size=ddcl_batch_size,
                precision=precision,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            )
            on_chart_logits(c_idx, chart, logits, logits)


def _dispatch_charts_logits_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str,
    seed: int,
    k4_tta: bool,
    k4_tta_blend_mode: str,
    k4_tta_keep_step0: bool,
    precision: str | None,
    eval_chart_batch_size: int,
    ddcl_batch_size: int | None,
    tpu_itgpt_window_batch_size: int,
    on_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ],
    ema_swapper: _EmaParamSwapper | None = None,
    on_ema_chart_logits: Callable[
        [int, datasets.SelectionChart, np.ndarray, np.ndarray], None
    ]
    | None = None,
    ddcl_target_steps: int = 1,
) -> None:
    """Evaluate ``charts`` in batches and stream ``(idx, chart, final, m0)`` logits."""
    if not charts:
        return
    if k4_tta and k4_tta_blend_mode not in VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {VALID_ENSEMBLE_BLEND_MODES}, "
            f"got {k4_tta_blend_mode!r}"
        )

    eval_model = model
    use_tpu = runtime.is_tpu_device(device)
    if (
        use_tpu
        and experiment.model.model_type
        in (*_SEQ_ATTN_MODEL_TYPES, *constants.DDCL_MODEL_TYPES)
        and not hasattr(model, "_orig_mod")
    ):
        eval_model = runtime.compile_for_device(model, device)
    has_dual_ema = ema_swapper is not None and on_ema_chart_logits is not None
    if use_tpu and has_dual_ema:
        raise ValueError("Shared dual-EMA batching is not supported on TPU devices")

    mc = experiment.model
    ds = experiment.dataset
    ctx = int(ds.context_len)
    eff_bs = max(1, int(eval_chart_batch_size))
    exact_k4_dedup = bool(k4_tta) and (mc.model_type in constants.EXACT_K4_MODEL_TYPES)
    eff_k4_tta = bool(k4_tta) and not exact_k4_dedup
    eval_amp = _resolve_eval_amp_dtype(device, precision)

    non_empty: list[tuple[int, datasets.SelectionChart]] = []
    for c_idx, chart in enumerate(charts):
        if int(chart.n_steps) == 0:
            empty = np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            on_chart_logits(c_idx, chart, empty, empty.copy())
            if on_ema_chart_logits is not None:
                on_ema_chart_logits(c_idx, chart, empty.copy(), empty.copy())
        else:
            non_empty.append((c_idx, chart))
    if not non_empty:
        return

    emit_live_logits = on_chart_logits
    emit_ema_logits = on_ema_chart_logits
    if exact_k4_dedup:

        def _wrap_exact_k4_cb(
            cb: Callable[[int, datasets.SelectionChart, np.ndarray, np.ndarray], None],
        ) -> Callable[[int, datasets.SelectionChart, np.ndarray, np.ndarray], None]:
            def _wrapped(
                c_idx: int,
                chart: datasets.SelectionChart,
                final_lg: np.ndarray,
                m0_lg: np.ndarray,
            ) -> None:
                norm_lg = blend_selection_logits(
                    [final_lg],
                    normalize_ensemble_weights(1, None),
                    mode=k4_tta_blend_mode,
                )
                if k4_tta_keep_step0 and norm_lg.shape[0] > 0:
                    norm_lg = norm_lg.copy()
                    norm_lg[0] = m0_lg[0]
                cb(c_idx, chart, norm_lg, m0_lg)

            return _wrapped

        emit_live_logits = _wrap_exact_k4_cb(on_chart_logits)
        if on_ema_chart_logits is not None:
            emit_ema_logits = _wrap_exact_k4_cb(on_ema_chart_logits)

    if mc.model_type in constants.DDCL_MODEL_TYPES and eff_bs > 1:
        _dispatch_ddcl_charts_flattened(
            eval_model,
            non_empty,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=eff_k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            eval_amp=eval_amp,
            use_tpu=use_tpu,
            ddcl_batch_size=ddcl_batch_size,
            on_chart_logits=emit_live_logits,
            ema_swapper=ema_swapper if has_dual_ema else None,
            on_ema_chart_logits=emit_ema_logits if has_dual_ema else None,
            ddcl_target_steps=ddcl_target_steps,
        )
        return

    if use_tpu and mc.model_type in _SEQ_ATTN_MODEL_TYPES and eff_bs > 1:
        _dispatch_itgpt_charts_window_batched(
            eval_model,
            non_empty,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=eff_k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            eval_amp=eval_amp,
            window_batch_size=tpu_itgpt_window_batch_size,
            pad_to_ctx=True,
            on_chart_logits=emit_live_logits,
        )
        return

    can_batch = (
        (not use_tpu)
        and eff_bs > 1
        and mc.model_type in (constants.MODEL_TYPE_DDC, *_SEQ_ATTN_MODEL_TYPES)
    )
    batched_pairs: list[tuple[int, datasets.SelectionChart]] = []
    single_pairs: list[tuple[int, datasets.SelectionChart]] = []
    for c_idx, chart in non_empty:
        n = int(chart.n_steps)
        if can_batch and (mc.model_type == constants.MODEL_TYPE_DDC or n <= ctx):
            batched_pairs.append((c_idx, chart))
        else:
            single_pairs.append((c_idx, chart))

    if batched_pairs:
        m_cnt = len(constants.MIRROR_MODES) if eff_k4_tta else 1
        chunk_bs = max(1, eff_bs // m_cnt)
        batched_pairs.sort(key=lambda item: (int(item[1].n_steps), item[0]))
        for start in range(0, len(batched_pairs), chunk_bs):
            chunk = batched_pairs[start : start + chunk_bs]
            raw_res, ema_res = _predict_selection_chart_batch(
                eval_model,
                chunk,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                ema_swapper=ema_swapper if has_dual_ema else None,
            )
            for orig_idx, chart, final_logits, m0_logits in raw_res:
                emit_live_logits(orig_idx, chart, final_logits, m0_logits)
            if ema_res is not None and emit_ema_logits is not None:
                for orig_idx, chart, final_logits, m0_logits in ema_res:
                    emit_ema_logits(orig_idx, chart, final_logits, m0_logits)

    if single_pairs:
        if can_batch and mc.model_type in _SEQ_ATTN_MODEL_TYPES:
            _dispatch_itgpt_charts_window_batched(
                eval_model,
                single_pairs,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                eval_amp=eval_amp,
                window_batch_size=eff_bs,
                pad_to_ctx=False,
                on_chart_logits=emit_live_logits,
            )
            if has_dual_ema:
                assert ema_swapper is not None and emit_ema_logits is not None
                with ema_swapper:
                    _dispatch_itgpt_charts_window_batched(
                        eval_model,
                        single_pairs,
                        experiment,
                        device=device,
                        audio_corruption=audio_corruption,
                        seed=seed,
                        k4_tta=eff_k4_tta,
                        k4_tta_blend_mode=k4_tta_blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        eval_amp=eval_amp,
                        window_batch_size=eff_bs,
                        pad_to_ctx=False,
                        on_chart_logits=emit_ema_logits,
                    )
        else:
            _emit_single_pair_logits(
                eval_model,
                single_pairs,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=eff_k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                ddcl_batch_size=ddcl_batch_size,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                on_chart_logits=emit_live_logits,
            )
            if has_dual_ema:
                assert ema_swapper is not None and emit_ema_logits is not None
                with ema_swapper:
                    _emit_single_pair_logits(
                        eval_model,
                        single_pairs,
                        experiment,
                        device=device,
                        audio_corruption=audio_corruption,
                        seed=seed,
                        k4_tta=eff_k4_tta,
                        k4_tta_blend_mode=k4_tta_blend_mode,
                        k4_tta_keep_step0=k4_tta_keep_step0,
                        precision=precision,
                        ddcl_batch_size=ddcl_batch_size,
                        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
                        on_chart_logits=emit_ema_logits,
                    )


@torch.inference_mode()
def predict_charts_logits_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    k4_tta: bool = False,
    blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    tpu_itgpt_window_batch_size: int = 8,
    ddcl_target_steps: int = 1,
) -> list[np.ndarray]:
    """Run batched teacher-forced inference across ``charts`` returning ordered logits.

    Uses the unified batched engines: right-padded multi-chart batches for
    ``DDC`` and short ``ITGPT`` charts, flattened step-row batches for
    ``DDCL``, and multi-chart sliding-window batches for long ``ITGPT`` charts
    (and static TPU windows). Restores exact original ``charts`` ordering.

    Args:
        model: Selection model in eval mode.
        charts: Sequence of charts to score.
        experiment: Matching experiment configuration.
        device: Compute device.
        k4_tta: Enable 4-way Klein-4 equivariant TTA averaging per chart.
        blend_mode: ``"probs"`` (default) or ``"logits"`` for K4-TTA blending.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at step ``t=0``.
        eval_chart_batch_size: Chart/view batch budget for DDC/ITGPT
            (``1`` disables multi-chart batching).
        ddcl_batch_size: Step-row batch budget for flattened DDCL inference
            (``None`` resolves to ``1024`` on CUDA, ``128`` on TPU/CPU).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.
        ddcl_target_steps: Number of trailing steps scored per DDCL window
            (default ``1``; set ``> 1`` on non-TPU for multi-target speedup).

    Returns:
        List of float32 arrays, one ``(chart.n_steps, 256)`` array per chart
        in ``charts``.
    """
    outputs: list[np.ndarray | None] = [None] * len(charts)

    def _collect(
        c_idx: int,
        _chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        _m0_logits: np.ndarray,
    ) -> None:
        outputs[c_idx] = final_logits

    _dispatch_charts_logits_batched(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=k4_tta,
        k4_tta_blend_mode=blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_collect,
        ddcl_target_steps=ddcl_target_steps,
    )
    resolved: list[np.ndarray] = []
    for arr in outputs:
        assert arr is not None
        resolved.append(arr)
    return resolved


@torch.inference_mode()
def predict_charts_logits_single_and_k4_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
    precision: str | None = None,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    tpu_itgpt_window_batch_size: int = 8,
    ddcl_target_steps: int = 1,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return both canonical ``m=0`` and K4-TTA logits in one batched pass.

    Reuses the ``m=0`` view evaluated during K4-TTA inference so callers needing
    both single-view and K4-TTA logits avoid running ``m=0`` twice.
    """
    single_out: list[np.ndarray | None] = [None] * len(charts)
    k4_out: list[np.ndarray | None] = [None] * len(charts)

    def _collect(
        c_idx: int,
        _chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        m0_logits: np.ndarray,
    ) -> None:
        k4_out[c_idx] = final_logits
        single_out[c_idx] = m0_logits

    _dispatch_charts_logits_batched(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=True,
        k4_tta_blend_mode=blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_collect,
        ddcl_target_steps=ddcl_target_steps,
    )
    resolved_single: list[np.ndarray] = []
    resolved_k4: list[np.ndarray] = []
    for s_arr, k_arr in zip(single_out, k4_out, strict=True):
        assert s_arr is not None and k_arr is not None
        resolved_single.append(s_arr)
        resolved_k4.append(k_arr)
    return resolved_single, resolved_k4


class _SelectionEvalAccumulator:
    """Accumulator for per-chart micro, macro, difficulty, and distribution stats."""

    def __init__(self, n_charts: int, audio_corruption: str) -> None:
        self.n_charts = int(n_charts)
        self.audio_corruption = audio_corruption
        self.totals: dict[str, float] = {
            "n_steps": 0.0,
            "loss_sum": 0.0,
            "top1_hits": 0.0,
            "top2_hits": 0.0,
            "top3_hits": 0.0,
            "top5_hits": 0.0,
            "n_hold": 0.0,
            "hold_hits": 0.0,
            "n_step": 0.0,
            "step_hits": 0.0,
            "n_hold_start": 0.0,
            "hold_start_hits": 0.0,
            "n_hold_end": 0.0,
            "hold_end_hits": 0.0,
            "n_single": 0.0,
            "single_hits": 0.0,
            "n_jump": 0.0,
            "jump_hits": 0.0,
            "tf_violations": 0.0,
        }
        self.macro_lists: dict[str, list[float]] = {
            "loss": [],
            "top1_acc": [],
            "top2_acc": [],
            "top3_acc": [],
            "top5_acc": [],
            "hold_acc": [],
            "step_acc": [],
            "tf_hard_validity": [],
        }
        self.by_diff: dict[str, dict[str, float]] = {}
        self.dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
        self.kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)

    def add_chart(
        self,
        _c_idx: int,
        chart: datasets.SelectionChart,
        final_logits: np.ndarray,
        _m0_logits: np.ndarray,
    ) -> None:
        """Record metrics for one evaluated chart."""
        _accumulate_chart_eval_metrics(
            chart,
            final_logits,
            self.totals,
            self.macro_lists,
            self.by_diff,
            self.dist_metric,
            self.kind_metric,
        )

    def finalize(self) -> dict[str, Any]:
        """Return nested evaluation report dictionary."""
        totals = self.totals
        macro_lists = self.macro_lists
        micro_loss = _safe_ratio(totals["loss_sum"], totals["n_steps"])
        macro_loss = float(np.mean(macro_lists["loss"])) if macro_lists["loss"] else 0.0
        micro = {
            "n_charts": self.n_charts,
            "n_steps": int(totals["n_steps"]),
            "loss": micro_loss,
            "ppl": float(math.exp(min(micro_loss, 20.0))),
            "top1_acc": _safe_ratio(totals["top1_hits"], totals["n_steps"]),
            "top2_acc": _safe_ratio(totals["top2_hits"], totals["n_steps"]),
            "top3_acc": _safe_ratio(totals["top3_hits"], totals["n_steps"]),
            "top5_acc": _safe_ratio(totals["top5_hits"], totals["n_steps"]),
            "step_acc": _safe_ratio(totals["step_hits"], totals["n_step"]),
            "hold_acc": _safe_ratio(totals["hold_hits"], totals["n_hold"]),
            "hold_start_acc": _safe_ratio(
                totals["hold_start_hits"], totals["n_hold_start"]
            ),
            "hold_end_acc": _safe_ratio(totals["hold_end_hits"], totals["n_hold_end"]),
            "single_acc": _safe_ratio(totals["single_hits"], totals["n_single"]),
            "jump_acc": _safe_ratio(totals["jump_hits"], totals["n_jump"]),
            "n_hold": int(totals["n_hold"]),
            "n_hold_start": int(totals["n_hold_start"]),
            "n_hold_end": int(totals["n_hold_end"]),
            "n_step": int(totals["n_step"]),
            "n_jump": int(totals["n_jump"]),
            "tf_violations": int(totals["tf_violations"]),
            "tf_hard_validity": float(
                np.clip(
                    1.0 - totals["tf_violations"] / max(1.0, 4.0 * totals["n_steps"]),
                    0.0,
                    1.0,
                )
            ),
            "arrow_dist_match": self.dist_metric.result(),
            "note_kind_dist_match": self.kind_metric.result(),
        }
        macro = {
            "loss": macro_loss,
            "ppl": float(math.exp(min(macro_loss, 20.0))),
            "top1_acc": float(np.mean(macro_lists["top1_acc"]))
            if macro_lists["top1_acc"]
            else 0.0,
            "top2_acc": float(np.mean(macro_lists["top2_acc"]))
            if macro_lists["top2_acc"]
            else 0.0,
            "top3_acc": float(np.mean(macro_lists["top3_acc"]))
            if macro_lists["top3_acc"]
            else 0.0,
            "top5_acc": float(np.mean(macro_lists["top5_acc"]))
            if macro_lists["top5_acc"]
            else 0.0,
            "step_acc": float(np.mean(macro_lists["step_acc"]))
            if macro_lists["step_acc"]
            else 0.0,
            "hold_acc": float(np.mean(macro_lists["hold_acc"]))
            if macro_lists["hold_acc"]
            else 0.0,
            "tf_hard_validity": float(np.mean(macro_lists["tf_hard_validity"]))
            if macro_lists["tf_hard_validity"]
            else 1.0,
        }
        diff_summary: dict[str, dict[str, float]] = {}
        for diff_name, vals in sorted(self.by_diff.items()):
            diff_summary[diff_name] = {
                "n_charts": int(vals["n_charts"]),
                "n_steps": int(vals["n_steps"]),
                "loss": _safe_ratio(vals["loss_sum"], vals["n_steps"]),
                "top1_acc": _safe_ratio(vals["top1_hits"], vals["n_steps"]),
                "hold_acc": _safe_ratio(vals["hold_hits"], vals["n_hold"]),
            }
        return {
            "audio_corruption": self.audio_corruption,
            "micro": micro,
            "macro": macro,
            "by_difficulty": diff_summary,
        }


@torch.inference_mode()
def evaluate_selection_charts(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta: bool = False,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
    ddcl_target_steps: int = 1,
) -> dict[str, Any]:
    """Evaluate a step selection model across ``charts`` on ``M-sel-acc`` + validity.

    Reports both **micro** (step-pooled) and **macro** (chart-averaged) metrics
    matching DDCL Table 2 and ITGPT Table 4, plus hold-start/hold-end splits,
    per-difficulty breakdowns, distribution JSD match, and teacher-forced hard
    validity.

    Args:
        model: Selection model to evaluate.
        charts: Validation charts.
        experiment: Experiment config matching ``model``.
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta: When True, average predictions across all 4 Klein-4 mirror
            symmetries via :func:`predict_chart_logits_k4_tta`.
        k4_tta_blend_mode: Blend mode (``"probs"`` or ``"logits"``) used when
            ``k4_tta=True``.
        k4_tta_keep_step0: When True, keep canonical ``m=0`` logits at ``t=0``
            when ``k4_tta=True``.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        eval_chart_batch_size: Maximum chart/view sequences batched per forward
            pass on CUDA/CPU for ``DDC`` and short ``ITGPT`` (``<= context_len``)
            charts (``1`` disables multi-chart batching). On TPU for ``ITGPT``,
            values ``> 1`` pack sliding windows across charts into static
            ``(tpu_itgpt_window_batch_size, context_len)`` passes; for ``DDCL``,
            values ``> 1`` pack steps into flat ``1024``-step chunks on CUDA
            (``128`` on TPU/CPU).
        tpu_itgpt_window_batch_size: Static TPU batch size for batched ITGPT
            sliding-window evaluation (default ``8``).

    Returns:
        Nested evaluation report dictionary.
    """
    acc = _SelectionEvalAccumulator(len(charts), audio_corruption)
    _dispatch_charts_logits_batched(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=k4_tta,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=None,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=acc.add_chart,
        ddcl_target_steps=ddcl_target_steps,
    )
    return acc.finalize()


@torch.inference_mode()
def evaluate_selection_charts_k4_and_m0(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
    capture_logits: bool = False,
    ddcl_target_steps: int = 1,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    list[np.ndarray] | None,
    list[np.ndarray] | None,
]:
    """Evaluate 4-way K4-TTA and canonical ``m=0`` metrics in a single batched pass.

    Reuses the ``m=0`` logits computed inside K4-TTA rather than running a
    separate ``k4_tta=False`` pass over ``charts``.

    Args:
        model: Selection model to evaluate.
        charts: Validation charts.
        experiment: Experiment config matching ``model``.
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta_blend_mode: Blend mode (``"probs"`` or ``"logits"``).
        k4_tta_keep_step0: When True, keep canonical ``m=0`` logits at ``t=0``.
        precision: Optional inference precision.
        eval_chart_batch_size: Chart/view batch size budget.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.
        capture_logits: When True, also return aligned per-chart ``(k4, m0)``
            logit arrays for corpus breakdown slicing.
        ddcl_target_steps: Number of trailing steps scored per DDCL window.

    Returns:
        Tuple ``(k4_report, m0_report, k4_logits, m0_logits)``.
    """
    k4_acc = _SelectionEvalAccumulator(len(charts), audio_corruption)
    m0_acc = _SelectionEvalAccumulator(len(charts), audio_corruption)
    k4_logits: list[np.ndarray] | None = (
        [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)] * len(charts)
        if capture_logits
        else None
    )
    m0_logits: list[np.ndarray] | None = (
        [np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)] * len(charts)
        if capture_logits
        else None
    )

    def _on_chart(
        c_idx: int,
        chart: datasets.SelectionChart,
        final_lg: np.ndarray,
        m0_lg: np.ndarray,
    ) -> None:
        k4_acc.add_chart(c_idx, chart, final_lg, m0_lg)
        m0_acc.add_chart(c_idx, chart, m0_lg, m0_lg)
        if k4_logits is not None and m0_logits is not None:
            k4_logits[c_idx] = final_lg
            m0_logits[c_idx] = m0_lg

    _dispatch_charts_logits_batched(
        model,
        charts,
        experiment,
        device=device,
        audio_corruption=audio_corruption,
        seed=seed,
        k4_tta=True,
        k4_tta_blend_mode=k4_tta_blend_mode,
        k4_tta_keep_step0=k4_tta_keep_step0,
        precision=precision,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=None,
        tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        on_chart_logits=_on_chart,
        ddcl_target_steps=ddcl_target_steps,
    )
    return k4_acc.finalize(), m0_acc.finalize(), k4_logits, m0_logits


@torch.inference_mode()
def evaluate_selection_charts_with_ema(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    ema: runtime.ModelEMA,
    ema_target_model: nn.Module | None = None,
    device: torch.device,
    audio_corruption: str = constants.GROUNDING_NONE,
    seed: int = 42,
    k4_tta: bool = False,
    k4_tta_blend_mode: str = "probs",
    k4_tta_keep_step0: bool = False,
    precision: str | None = None,
    eval_chart_batch_size: int = 16,
    tpu_itgpt_window_batch_size: int = 8,
    ddcl_target_steps: int = 1,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Evaluate both live and EMA weights while sharing device-resident batches.

    Eliminates duplicate ``datasets.build_ddcl_step_examples`` CPU gathers and
    H2D copies on CUDA/CPU dual-EMA validation epochs while guaranteeing
    bit-exact parity against separate :func:`evaluate_selection_charts` calls.
    On TPU devices, runs sequential compiled passes with explicit device sync.

    Args:
        model: Evaluation model (raw ``nn.Module`` or compiled wrapper).
        charts: Validation charts.
        experiment: Matching experiment config.
        ema: Exponential moving average tracker containing ``shadow`` tensors.
        ema_target_model: Underlying uncompiled ``nn.Module`` owning parameters
            tracked by ``ema`` (defaults to ``model._orig_mod`` or ``model``).
        device: Compute device.
        audio_corruption: ``"none"``, ``"shuffle"``, or ``"zeros"``.
        seed: Base seed for deterministic per-chart ``"shuffle"``.
        k4_tta: Enable 4-way Klein-4 TTA averaging.
        k4_tta_blend_mode: Blend mode when ``k4_tta=True``.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0``.
        precision: Optional inference precision.
        eval_chart_batch_size: Chart/view batch size budget.
        tpu_itgpt_window_batch_size: Static TPU ITGPT window batch size.

    Returns:
        Tuple ``(raw_report, ema_report)`` identical in structure to
        :func:`evaluate_selection_charts`.
    """
    target_mod = (
        ema_target_model
        if ema_target_model is not None
        else getattr(model, "_orig_mod", model)
    )
    if runtime.is_tpu_device(device):
        raw_report = evaluate_selection_charts(
            model,
            charts,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            precision=precision,
            eval_chart_batch_size=eval_chart_batch_size,
            tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
        )
        with ema.average_parameters(target_mod):
            runtime.synchronize(device)
            ema_report = evaluate_selection_charts(
                model,
                charts,
                experiment,
                device=device,
                audio_corruption=audio_corruption,
                seed=seed,
                k4_tta=k4_tta,
                k4_tta_blend_mode=k4_tta_blend_mode,
                k4_tta_keep_step0=k4_tta_keep_step0,
                precision=precision,
                eval_chart_batch_size=eval_chart_batch_size,
                tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            )
        return raw_report, ema_report

    raw_acc = _SelectionEvalAccumulator(len(charts), audio_corruption)
    ema_acc = _SelectionEvalAccumulator(len(charts), audio_corruption)
    swapper = _EmaParamSwapper(target_mod, ema)
    try:
        _dispatch_charts_logits_batched(
            model,
            charts,
            experiment,
            device=device,
            audio_corruption=audio_corruption,
            seed=seed,
            k4_tta=k4_tta,
            k4_tta_blend_mode=k4_tta_blend_mode,
            k4_tta_keep_step0=k4_tta_keep_step0,
            precision=precision,
            eval_chart_batch_size=eval_chart_batch_size,
            ddcl_batch_size=None,
            tpu_itgpt_window_batch_size=tpu_itgpt_window_batch_size,
            on_chart_logits=raw_acc.add_chart,
            ema_swapper=swapper,
            on_ema_chart_logits=ema_acc.add_chart,
            ddcl_target_steps=ddcl_target_steps,
        )
    finally:
        swapper.release()
    return raw_acc.finalize(), ema_acc.finalize()


def diagnose_selection_grounding(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    seed: int = 42,
    precision: str | None = None,
    precomputed_none: dict[str, Any] | None = None,
    ddcl_target_steps: int = 1,
) -> dict[str, Any]:
    """Run ``M-grounding`` (``none``, ``shuffle``, ``zeros``) on step selection.

    Args:
        model: Selection model to diagnose.
        charts: Evaluation charts.
        experiment: Matching experiment config.
        device: Compute device.
        seed: Deterministic seed for ``"shuffle"``.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        precomputed_none: Optional precomputed uncorrupted ``"none"`` report to
            reuse instead of re-evaluating clean validation logits.
        ddcl_target_steps: Number of trailing steps scored per DDCL window.

    Returns:
        Dictionary containing full reports for each mode plus ``none - corrupt``
        accuracy drops and loss increases.
    """
    reports = {
        mode: (
            precomputed_none
            if (mode == constants.GROUNDING_NONE and precomputed_none is not None)
            else evaluate_selection_charts(
                model,
                charts,
                experiment,
                device=device,
                audio_corruption=mode,
                seed=seed,
                precision=precision,
                ddcl_target_steps=ddcl_target_steps,
            )
        )
        for mode in constants.VALID_GROUNDING_MODES
    }
    base = reports[constants.GROUNDING_NONE]["micro"]
    shuf = reports[constants.GROUNDING_SHUFFLE]["micro"]
    zeros = reports[constants.GROUNDING_ZEROS]["micro"]
    return {
        "modes": reports,
        "deltas": {
            "top1_drop_shuffle": shuf["top1_acc"] - base["top1_acc"],
            "hold_acc_drop_shuffle": shuf["hold_acc"] - base["hold_acc"],
            "step_acc_drop_shuffle": shuf["step_acc"] - base["step_acc"],
            "loss_delta_shuffle": shuf["loss"] - base["loss"],
            "top1_drop_zeros": zeros["top1_acc"] - base["top1_acc"],
            "hold_acc_drop_zeros": zeros["hold_acc"] - base["hold_acc"],
            "step_acc_drop_zeros": zeros["step_acc"] - base["step_acc"],
            "loss_delta_zeros": zeros["loss"] - base["loss"],
        },
    }


VALID_ENSEMBLE_BLEND_MODES: tuple[str, ...] = ("probs", "logits")


_SHORT_HOLD_MAX_BEATS = 0.5 + 1e-6
_SHORT_HOLD_CHAIN_WINDOW_BEATS = 1.0 + 1e-6
DEFAULT_HOLD_CHAIN_PENALTY = 3.0
_HOLD_CHAIN_LOOKBACK_STEPS = 16
_IS_HOLD_END_AND_START_CLASS: np.ndarray = (
    constants.IS_HOLD_END_CLASS & constants.IS_HOLD_START_CLASS
)


def _apply_short_hold_chain_guard(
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
    completely untouched. If one or more ``<= 0.5``-beat holds just ended within
    ``1.0`` beat, subsequent hold-starts are damped proportionally to the chain
    length.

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

    if not has_active_short_hold and n_short_recent == 0:
        return logits

    out = logits.copy()
    if has_active_short_hold:
        out[_IS_HOLD_END_AND_START_CLASS] -= float(penalty) * float(1 + n_short_recent)
    if n_short_recent >= 1:
        out[constants.IS_HOLD_START_CLASS] -= float(penalty) * float(n_short_recent)
    return out


DEFAULT_PAD_NOTE_KIND_BANDS: dict[
    str, tuple[tuple[float, float], tuple[float, float]]
] = {
    "beginner": ((0.0, 0.010), (0.010, 0.040)),
    "easy": ((0.015, 0.045), (0.015, 0.050)),
    "medium": ((0.035, 0.080), (0.030, 0.065)),
    "hard": ((0.045, 0.095), (0.035, 0.075)),
    "challenge": ((0.025, 0.085), (0.040, 0.085)),
}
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
_PRESS_DIGITS_MASK: np.ndarray = (constants.ARROW_TO_DIGITS == 1) | (
    constants.ARROW_TO_DIGITS == 2
)
_SINGLE_PRESS_MASK: np.ndarray = np.sum(_PRESS_DIGITS_MASK, axis=-1) == 1
_SINGLE_PRESS_CODES: np.ndarray = np.flatnonzero(_SINGLE_PRESS_MASK)
_SINGLE_PRESS_CODES_BY_PANEL: tuple[np.ndarray, ...] = tuple(
    np.flatnonzero(_SINGLE_PRESS_MASK & _PRESS_DIGITS_MASK[:, p])
    for p in range(constants.N_PANELS)
)
_SINGLE_TAP_CODE_BY_PANEL: tuple[int, ...] = (64, 16, 4, 1)
_PIN_ALIVE_MASK: np.ndarray = (constants.ARROW_TO_DIGITS != 3) & (~_PRESS_DIGITS_MASK)


def _apply_crossover_penalty(
    logits: np.ndarray,
    foot_state: hold_state.FootStanceState,
    *,
    penalty: float = 0.0,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
) -> np.ndarray:
    """Subtract ``penalty`` from single-panel presses resulting in a crossed stance.

    Evaluates causal next-foot placement via
    :func:`stepcovnet.selection.hold_state.update_foot_stance_state` and
    penalizes single-panel actions (taps or hold-starts, including simultaneous
    hold releases) where ``x(L) > x(R)`` after the step.

    Args:
        logits: 1D float32 logit array of shape ``(256,)``.
        foot_state: Causal 2-foot stance prior to the current step.
        penalty: Non-negative additive logit penalty (``<= 0`` disables).
        step_beat: Optional beat position of the current step for jack checks.
        step_time_sec: Optional timestamp in seconds of the current step.

    Returns:
        Penalized copy of ``logits``, or ``logits`` unchanged when inactive or
        when no single-panel action induces a crossed stance.
    """
    if penalty <= 0.0:
        return logits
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
    out[penalized_codes] -= float(penalty)
    return out


def _apply_doublestep_penalty(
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
    if (
        penalty <= 0.0
        or foot_state.last_foot not in ("L", "R")
        or foot_state.prev_panel is None
        or not foot_state.held_owner
    ):
        return logits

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
        return logits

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
    if not np.any(doublestep_mask):
        return logits
    out = logits.copy()
    out[doublestep_mask] -= float(penalty)
    return out


def resolve_pad_rate_control_spec(
    difficulty: str,
) -> tuple[tuple[float, float], tuple[float, float], int]:
    """Return ``((hold_min, hold_max), (jump_min, jump_max), tap_cap)``."""
    key = str(difficulty).strip().lower()
    hold_band, jump_band = DEFAULT_PAD_NOTE_KIND_BANDS.get(
        key, ((0.030, 0.085), (0.035, 0.075))
    )
    tap_cap = DEFAULT_PAD_HOLD_TAP_CAPS.get(key, 3)
    return hold_band, jump_band, tap_cap


@dataclasses.dataclass
class _NoteKindRateController:
    """Deadband note-kind rate controller and active-hold tap-cap release guard."""

    hold_min: float
    hold_max: float
    jump_min: float
    jump_max: float
    max_taps_while_held: int = 2
    gain: float = 80.0
    prior_steps: float = 25.0
    min_bias: float = -1.5
    max_bias: float = 2.5
    min_hold_gap_beats: float = 0.75
    min_raw_hold_prob: float = 0.005
    min_raw_jump_prob: float = 0.005
    steps: int = 0
    n_holds: int = 0
    n_jumps: int = 0
    active_holds: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=bool)
    )
    taps_while_held: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=np.int32)
    )

    @classmethod
    def for_difficulty(cls, difficulty: str) -> _NoteKindRateController:
        """Construct a controller configured for ``difficulty``."""
        (h_min, h_max), (j_min, j_max), tap_cap = resolve_pad_rate_control_spec(
            difficulty
        )
        return cls(
            hold_min=h_min,
            hold_max=h_max,
            jump_min=j_min,
            jump_max=j_max,
            max_taps_while_held=tap_cap,
        )

    def _deadband_delta(self, rate: float, lo: float, hi: float) -> float:
        if lo > 0.0 and rate < lo:
            return float(np.clip((lo - rate) * self.gain, 0.0, self.max_bias))
        if rate > hi:
            return float(np.clip((hi - rate) * self.gain, self.min_bias, 0.0))
        return 0.0

    def apply(
        self,
        logits: np.ndarray,
        *,
        holding: np.ndarray,
        delta_beat_next: float,
    ) -> np.ndarray:
        """Apply deadband hold/jump logit adjustments and active-hold release pressure."""
        denom = float(self.steps) + self.prior_steps
        h_rate = (float(self.n_holds) + self.prior_steps * self.hold_min * 0.5) / denom
        j_rate = (float(self.n_jumps) + self.prior_steps * self.jump_min * 0.5) / denom
        h_delta = self._deadband_delta(h_rate, self.hold_min, self.hold_max)
        j_delta = self._deadband_delta(j_rate, self.jump_min, self.jump_max)

        if h_delta > 0.0 and (
            float(np.sum(holding)) > 0.5
            or float(delta_beat_next) < self.min_hold_gap_beats
        ):
            h_delta = 0.0

        if h_delta > 0.0 or j_delta > 0.0:
            finite = logits > -1e8
            if np.any(finite):
                scaled = np.where(finite, logits.astype(np.float64), -np.inf)
                scaled -= float(np.max(scaled[finite]))
                raw_probs = np.exp(scaled)
                raw_total = float(raw_probs.sum())
                if np.isfinite(raw_total) and raw_total > 0.0:
                    raw_probs /= raw_total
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
        if h_delta == 0.0 and j_delta == 0.0 and not overheld_panels:
            return logits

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
                20.0 if int(self.taps_while_held[p]) > self.max_taps_while_held else 4.0
            )
            out[not_release] -= pen
        return out

    def update(self, code: int) -> None:
        """Advance step, note-kind, and taps-while-held counters from ``code``."""
        self.steps += 1
        if constants.IS_HOLD_START_CLASS[code]:
            self.n_holds += 1
        if constants.IS_JUMP_CLASS[code]:
            self.n_jumps += 1
        digits = constants.ARROW_TO_DIGITS[int(code)]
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


def _finalize_step_choice(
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
) -> int:
    """Apply repetition penalty, hold/playability penalties, legality mask, and sample one token."""
    logits_v = _apply_itgpt_repetition_penalty(
        raw_logits, generated, base=repetition_penalty_base
    )
    if hold_start_bias != 0.0:
        logits_v = logits_v.copy()
        logits_v[constants.IS_HOLD_START_CLASS] += float(hold_start_bias)
    logits_v = _apply_short_hold_chain_guard(
        logits_v,
        generated,
        beats,
        t_idx,
        holding,
        penalty=hold_chain_penalty,
    )
    if crossover_penalty > 0.0 and foot_state is not None:
        if precomputed_crossed_mask is not None:
            if np.any(precomputed_crossed_mask > 0.0):
                logits_v = logits_v.copy()
                logits_v[precomputed_crossed_mask > 0.0] -= float(crossover_penalty)
        else:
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
            logits_v = _apply_crossover_penalty(
                logits_v,
                foot_state,
                penalty=crossover_penalty,
                step_beat=step_beat,
                step_time_sec=step_time,
            )
    if doublestep_penalty > 0.0 and foot_state is not None:
        logits_v = _apply_doublestep_penalty(
            logits_v,
            foot_state,
            penalty=doublestep_penalty,
        )
    if enforce_validity:
        legal = (
            precomputed_legal_mask
            if precomputed_legal_mask is not None
            else hold_state.valid_action_mask(holding, is_last_step=is_last_step)
        )
        logits_v = np.where(legal, logits_v, -1e9)
    return _sample_from_logits(
        logits_v,
        rng,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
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


@dataclasses.dataclass
class _EnsembleMemberState:
    """Per-model decoding state during step-by-step autoregressive ensemble gen.

    Attributes:
        model: Loaded selection model.
        experiment: Matching experiment configuration.
        chart: Target selection chart.
        aux_base: Precomputed non-autoregressive base aux features ``(N, A)``.
        aux_hist: Running causal aux buffer ``(N, A)``.
        step_audio_full: Pre-gathered step audio windows, or ``None``.
        pre_audio_ctx: Pre-encoded ITGPT audio context, or ``None``.
        pre_biaudio_ctx: Pre-encoded bidirectional audio-rhythm context, or ``None``.
        motif_idx: Precomputed causal motif index, or ``None``.
        ddc_hidden: Running DDC LSTM ``(h, c)`` hidden state, or ``None``.
        ddc_memory_state: Running DDC full-song causal memory KV state, or ``None``.
        include_motif_v3: Whether Motif v3 candidate tensors are active.
        cand_feats_hist: Running Motif v3 candidate features ``(N, K, 55)``.
        cand_targets_hist: Running Motif v3 K4 targets ``(N, K, 4)``.
        cand_valid_hist: Running Motif v3 validity mask ``(N, K)``.
        freerun_cache: Optional incremental step-decode cache (KV/GLA/RNN state).
        use_freerun_cache: Whether ``_step_ensemble_member_logits`` uses
            ``model.forward_step`` with ``freerun_cache``.
        ddcl_pre_audio_feats: Optional precomputed DDCL audio/rhythm branch tensors.
        ddcl_future_rhythm: Optional precomputed DDCL future rhythm array ``(N, 3)``.
        ddc_pre_step_mert: Optional pre-encoded DDC step MERT embeddings ``(1, N, D)``.
        amp_dtype: Resolved autocast dtype for this ensemble member.
    """

    model: nn.Module
    experiment: config.SelectionExperimentConfig
    chart: datasets.SelectionChart
    aux_base: np.ndarray
    aux_hist: np.ndarray
    step_audio_full: np.ndarray | None
    pre_audio_ctx: torch.Tensor | None
    pre_biaudio_ctx: torch.Tensor | None = None
    motif_idx: motif.CausalMotifIndex | None = None
    ddc_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ddc_memory_state: tuple[torch.Tensor, ...] | None = None
    include_motif_v3: bool = False
    cand_feats_hist: np.ndarray | None = None
    cand_targets_hist: np.ndarray | None = None
    cand_valid_hist: np.ndarray | None = None
    freerun_cache: Any = None
    use_freerun_cache: bool = False
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    ddcl_future_rhythm: np.ndarray | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    amp_dtype: torch.dtype | None = None


def _make_single_freerun_proxy(
    chart: datasets.SelectionChart,
    aux_base: np.ndarray,
    step_audio_full: np.ndarray | None,
    *,
    ddcl_future_rhythm: np.ndarray | None = None,
) -> _FreeRunChartState:
    """Wrap one ensemble member's non-AR arrays for shared precompute helpers."""
    return _FreeRunChartState(
        orig_idx=0,
        chart=chart,
        n_steps=chart.n_steps,
        aux_base=aux_base,
        step_audio_full=step_audio_full,
        motif_idx=None,
        holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
        last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
        has_active=np.zeros((constants.N_PANELS,), dtype=bool),
        foot_state=hold_state.FootStanceState(),
        generated=[],
        rng=np.random.default_rng(0),
        aux_hist=np.zeros((0, 0), dtype=np.float32),
        cand_feats_hist=None,
        cand_targets_hist=None,
        cand_valid_hist=None,
        ddcl_future_rhythm=ddcl_future_rhythm,
    )


def _precompute_biaudio_context(
    model: nn.Module,
    mc: config.SelectionModelConfig,
    ds: config.SelectionDatasetConfig,
    aux_base: np.ndarray,
    pre_audio_ctx: torch.Tensor | None,
    *,
    step_audio: torch.Tensor | None = None,
    n_steps: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Pre-encode bidirectional audio-rhythm context once when safe for full chart.

    Args:
        model: Selection model in eval mode.
        mc: Model configuration.
        ds: Dataset configuration.
        aux_base: Base auxiliary feature matrix ``(N, aux_dim)``.
        pre_audio_ctx: Optional pre-encoded ITGPT audio context.
        step_audio: Optional pre-gathered DDC step MERT tensor ``(1, N, 2, D)``.
        n_steps: Number of steps ``N`` in the chart.
        device: Compute device.

    Returns:
        Pre-encoded context tensor or ``None``.
    """
    if not mc.use_biaudio_encoder or n_steps == 0:
        return None
    if mc.model_type in _SEQ_ATTN_MODEL_TYPES:
        if n_steps <= int(ds.context_len) and models.is_attention_seq_model(model):
            with torch.no_grad():
                return cast(Any, model).encode_biaudio_context(
                    torch.from_numpy(aux_base[np.newaxis]).to(device),
                    audio_ctx=pre_audio_ctx,
                )
        return None
    if mc.model_type == constants.MODEL_TYPE_DDC and isinstance(
        model, models.DdcSelectionModel
    ):
        with torch.no_grad():
            return model.encode_biaudio_context(
                torch.from_numpy(aux_base[np.newaxis]).to(device),
                step_audio=step_audio,
            )
    return None


def _init_ensemble_member_state(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    chart: datasets.SelectionChart,
    *,
    device: torch.device,
    precision: str | None = None,
    freerun_cache_mode: str = "exact",
) -> _EnsembleMemberState:
    """Prepare precomputed audio/aux buffers and caches for one ensemble member.

    Args:
        model: Selection model to decode with.
        experiment: Experiment config matching ``model``.
        chart: Target selection chart.
        device: Compute device.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``). Defaults to ``"exact"`` for step-level logit parity;
            :func:`generate_chart_ensemble_autoregressive` passes ``"auto"``.

    Returns:
        Initialized :class:`_EnsembleMemberState`.
    """
    cache_mode = _validate_freerun_cache_mode(freerun_cache_mode)
    amp_dtype = _resolve_eval_amp_dtype(device, precision)
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    n = chart.n_steps
    aux_base = datasets.build_aux_features(chart, ds, mirror_mode=0)
    use_ddc_step_mert = bool(
        mc.model_type == constants.MODEL_TYPE_DDC
        and mc.use_ddc_step_mert
        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    step_audio_full: np.ndarray | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
        mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
    ):
        if (
            (
                mc.model_type in constants.DDCL_MODEL_TYPES
                and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            )
            or use_ddc_step_mert
            or _should_pool_seq_mert(mc, ds)
        ):
            step_audio_full = chart.get_ddcl_mert_pooled(radius=ds.audio_radius)
        else:
            song_audio = chart.load_song_audio()
            assert song_audio is not None
            step_audio_full = datasets.gather_step_audio_windows(
                song_audio, chart.times_sec, radius=ds.audio_radius
            )

    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    freerun_cache: Any = None
    use_freerun_cache = False
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    ddcl_future_rhythm: np.ndarray | None = None
    ddc_pre_step_mert: torch.Tensor | None = None

    if n > 0:
        if mc.model_type == constants.MODEL_TYPE_DDC:
            ddc_step_mert_t = (
                _to_audio_tensor(step_audio_full[np.newaxis], device, amp_dtype)
                if (use_ddc_step_mert and step_audio_full is not None)
                else None
            )
            if (
                cache_mode != "off"
                and ddc_step_mert_t is not None
                and hasattr(model, "encode_step_mert")
            ):
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    ddc_pre_step_mert = cast(Any, model).encode_step_mert(
                        ddc_step_mert_t, torch.float32
                    )
            if mc.use_biaudio_encoder and isinstance(model, models.DdcSelectionModel):
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    if ddc_pre_step_mert is not None:
                        pre_biaudio_ctx = model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                            step_mert_emb=ddc_pre_step_mert,
                        )
                    else:
                        pre_biaudio_ctx = model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                            step_audio=ddc_step_mert_t,
                        )
        elif mc.model_type in constants.DDCL_MODEL_TYPES:
            if mc.use_ddcl_future_rhythm:
                ddcl_future_rhythm = datasets.build_ddcl_future_rhythm(
                    chart,
                    np.arange(n, dtype=np.int64),
                    int(ds.ddcl_audio_steps),
                )
            has_audio = step_audio_full is not None
            if (
                cache_mode != "off"
                and hasattr(model, "precompute_freerun_audio_features")
                and (has_audio or mc.use_ddcl_future_rhythm)
            ):
                proxy = _make_single_freerun_proxy(
                    chart,
                    aux_base,
                    step_audio_full,
                    ddcl_future_rhythm=ddcl_future_rhythm,
                )
                tail_shape = (
                    step_audio_full.shape[1:] if step_audio_full is not None else ()
                )
                aud_dtype = (
                    step_audio_full.dtype if step_audio_full is not None else np.float32
                )
                with torch.no_grad():
                    ddcl_pre_audio_feats = _precompute_ddcl_chunked_audio(
                        model,
                        [proxy],
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=int(ds.ddcl_audio_steps),
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=128,
                    )
            if cache_mode == "auto" and _supports_incremental_freerun_cache(model):
                cache_model: Any = model
                if mc.use_biaudio_encoder and hasattr(model, "encode_biaudio_context"):
                    with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                        pre_biaudio_ctx = cache_model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device)
                        )
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    freerun_cache = cache_model.init_freerun_cache(
                        1,
                        precomputed_audio_feats=ddcl_pre_audio_feats,
                        biaudio_ctx=pre_biaudio_ctx,
                        max_cache_len=int(ds.context_len),
                    )
                use_freerun_cache = True
        elif mc.model_type in _SEQ_ATTN_MODEL_TYPES:
            if cache_mode == "auto" and _supports_incremental_freerun_cache(model):
                proxy = _make_single_freerun_proxy(chart, aux_base, step_audio_full)
                with torch.no_grad():
                    pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t = (
                        _precompute_seq_audio_and_biaudio(
                            model,
                            [proxy],
                            ds,
                            mc,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_step_audio=(step_audio_full is not None),
                            chunk_steps=512,
                        )
                    )
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    if isinstance(model, models.ItgptSelectionModel):
                        freerun_cache = model.init_freerun_cache(
                            1,
                            audio_ctx=pre_audio_ctx,
                            audio_valid_mask=valid_pad_t,
                            biaudio_ctx=pre_biaudio_ctx,
                            max_cache_len=int(ds.context_len),
                        )
                    else:
                        freerun_cache = cast(Any, model).init_freerun_cache(
                            aux_pad_t,
                            audio_ctx=pre_audio_ctx,
                            biaudio_ctx=pre_biaudio_ctx,
                            valid_mask=valid_pad_t,
                            audio_valid_mask=valid_pad_t,
                            max_cache_len=int(ds.context_len),
                        )
                use_freerun_cache = True
            else:
                if (
                    step_audio_full is not None
                    and n <= int(ds.context_len)
                    and models.is_attention_seq_model(model)
                ):
                    with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                        pre_audio_ctx, _ = cast(Any, model).encode_audio_context(
                            _to_audio_tensor(
                                step_audio_full[np.newaxis], device, amp_dtype
                            ),
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                        )
                pre_biaudio_ctx = _precompute_biaudio_context(
                    model,
                    mc,
                    ds,
                    aux_base,
                    pre_audio_ctx,
                    n_steps=n,
                    device=device,
                )

    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
    motif_idx = (
        chart.get_motif_index(
            min_lag_beats=ds.motif_min_lag_beats,
            min_sim=ds.motif_min_sim,
            top_k=motif_v3_k if include_motif_v3 else ds.active_motif_top_k,
            fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
        )
        if ds.use_motif_input
        else None
    )
    cand_dim = config.effective_motif_v3_cand_dim(ds, mc)
    cand_feats_hist = (
        np.zeros((n, cand_slots, cand_dim), dtype=np.float32)
        if include_motif_v3
        else None
    )
    cand_targets_hist = (
        np.zeros((n, cand_slots, 4), dtype=np.int64) if include_motif_v3 else None
    )
    cand_valid_hist = (
        np.zeros((n, cand_slots), dtype=bool) if include_motif_v3 else None
    )
    return _EnsembleMemberState(
        model=model,
        experiment=experiment,
        chart=chart,
        aux_base=aux_base,
        aux_hist=np.zeros((n, ds.aux_dim), dtype=np.float32),
        step_audio_full=step_audio_full,
        pre_audio_ctx=pre_audio_ctx,
        pre_biaudio_ctx=pre_biaudio_ctx,
        motif_idx=motif_idx,
        include_motif_v3=include_motif_v3,
        cand_feats_hist=cand_feats_hist,
        cand_targets_hist=cand_targets_hist,
        cand_valid_hist=cand_valid_hist,
        freerun_cache=freerun_cache,
        use_freerun_cache=use_freerun_cache,
        ddcl_pre_audio_feats=ddcl_pre_audio_feats,
        ddcl_future_rhythm=ddcl_future_rhythm,
        ddc_pre_step_mert=ddc_pre_step_mert,
        amp_dtype=amp_dtype,
    )


@torch.no_grad()
def _step_ensemble_member_logits(
    state: _EnsembleMemberState,
    t_idx: int,
    *,
    generated: Sequence[int],
    holding: np.ndarray,
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    device: torch.device,
    foot_state: hold_state.FootStanceState | None = None,
) -> np.ndarray:
    """Run one causal step for an ensemble member and return ``(256,)`` logits.

    Args:
        state: Member decoding state.
        t_idx: Current step index.
        generated: Previously generated arrow codes ``[0 .. t_idx - 1]``.
        holding: Current 4-panel hold state prior to ``t_idx``.
        last_active_beat: Beat positions of last press per panel.
        has_active: Boolean mask of panels pressed at least once.
        device: Compute device.
        foot_state: Optional causal 2-foot stance state prior to ``t_idx``.

    Returns:
        Float32 logit array of shape ``(256,)``.
    """
    ds = state.experiment.dataset
    mc = state.experiment.model
    n = state.chart.n_steps

    row = state.aux_base[t_idx].copy()
    if ds.hold_state_slice is not None:
        h_lo, h_hi = ds.hold_state_slice
        row[h_lo:h_hi] = holding
    if ds.panel_recency_slice is not None:
        r_lo, r_hi = ds.panel_recency_slice
        row[r_lo:r_hi] = hold_state.panel_recency_features(
            last_active_beat, has_active, float(state.chart.beats[t_idx])
        )
    if ds.motif_slice is not None and state.motif_idx is not None:
        m_lo, m_hi = ds.motif_slice
        row[m_lo:m_hi] = motif.motif_features_for_step(
            t_idx,
            generated,
            state.motif_idx,
            min_sim=ds.motif_min_sim,
            version=ds.motif_version,
        )
    if ds.foot_stance_slice is not None:
        f_lo, f_hi = ds.foot_stance_slice
        fs_obj = foot_state if foot_state is not None else hold_state.FootStanceState()
        row[f_lo:f_hi] = hold_state.foot_stance_features(fs_obj)
    state.aux_hist[t_idx] = row

    if (
        state.include_motif_v3
        and state.motif_idx is not None
        and state.cand_feats_hist is not None
        and state.cand_targets_hist is not None
        and state.cand_valid_hist is not None
    ):
        cf_step, ct_step, cv_step = motif.motif_v3_candidates_for_step(
            t_idx,
            generated,
            state.motif_idx,
            min_sim=ds.motif_min_sim,
            include_prev_cont=ds.use_motif_v3_prev_cont,
            include_rhythm_context=ds.use_motif_v3_rhythm_context,
            beats=state.chart.beats,
        )
        state.cand_feats_hist[t_idx] = cf_step
        state.cand_targets_hist[t_idx] = ct_step
        state.cand_valid_hist[t_idx] = cv_step

    if mc.model_type == constants.MODEL_TYPE_DDC:
        prev_tok = constants.START_TOKEN_ID if t_idx == 0 else int(generated[-1])
        prev_t = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
        aux_t = torch.from_numpy(row[np.newaxis, np.newaxis, :]).to(device)
        ddc_kw: dict[str, Any] = {
            "hidden": state.ddc_hidden,
            "memory_state": state.ddc_memory_state,
        }
        if state.ddc_pre_step_mert is not None:
            ddc_kw["step_mert_emb"] = state.ddc_pre_step_mert[:, t_idx : t_idx + 1]
        elif mc.use_ddc_step_mert and state.step_audio_full is not None:
            ddc_kw["step_audio"] = _to_audio_tensor(
                state.step_audio_full[t_idx : t_idx + 1][np.newaxis],
                device,
                state.amp_dtype,
            )
        if state.pre_biaudio_ctx is not None:
            ddc_kw["biaudio_ctx"] = state.pre_biaudio_ctx[:, t_idx : t_idx + 1, :]
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            ddc_kw["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out = state.model(prev_t, aux_t, **ddc_kw)
        state.ddc_hidden = out["hidden"]
        state.ddc_memory_state = out.get("memory_state")
        return out["logits"][0, 0].float().detach().cpu().numpy()

    if state.use_freerun_cache and state.freerun_cache is not None:
        prev_tok = constants.START_TOKEN_ID if t_idx == 0 else int(generated[-1])
        prev_step_t = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
        aux_step_t = torch.from_numpy(row[np.newaxis, np.newaxis, :]).to(device)
        step_kw: dict[str, Any] = {}
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            step_kw["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            step_kw["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            step_kw["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out, state.freerun_cache = cast(Any, state.model).forward_step(
                prev_step_t,
                aux_step_t,
                state.freerun_cache,
                step_idx=t_idx,
                **step_kw,
            )
        logits = out["logits"]
        step_logits = logits[0, -1] if logits.ndim == 3 else logits[0]
        return step_logits.float().detach().cpu().numpy()

    ctx = int(ds.context_len)
    seq_in = [constants.START_TOKEN_ID, *generated]
    if mc.model_type in constants.DDCL_MODEL_TYPES:
        k_steps = int(ds.ddcl_audio_steps)
        prev_win = np.full((1, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
        aux_win = np.zeros((1, ctx, ds.aux_dim), dtype=np.float32)
        src_start = max(0, t_idx - ctx + 1)
        length = t_idx - src_start + 1
        prev_win[0, ctx - length :] = seq_in[src_start : t_idx + 1]
        aux_win[0, ctx - length :] = state.aux_hist[src_start : t_idx + 1]
        kwargs: dict[str, Any] = {}
        if state.ddcl_pre_audio_feats is not None:
            kwargs["precomputed_audio_feats"] = {
                key: val[:, t_idx] for key, val in state.ddcl_pre_audio_feats.items()
            }
        else:
            if state.step_audio_full is not None:
                tail_shape = state.step_audio_full.shape[1:]
                past_a = np.zeros(
                    (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
                )
                fut_a = np.zeros(
                    (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
                )
                p_start = max(0, t_idx - k_steps + 1)
                p_len = t_idx - p_start + 1
                past_a[0, k_steps - p_len :] = state.step_audio_full[
                    p_start : t_idx + 1
                ]
                f_end = min(n - 1, t_idx + k_steps - 1)
                f_len = f_end - t_idx + 1
                fut_a[0, k_steps - f_len :] = state.step_audio_full[t_idx : f_end + 1][
                    ::-1
                ]
                kwargs["past_audio"] = _to_audio_tensor(past_a, device, state.amp_dtype)
                kwargs["future_audio"] = _to_audio_tensor(
                    fut_a, device, state.amp_dtype
                )
            if mc.use_ddcl_future_rhythm:
                fut_r = (
                    state.ddcl_future_rhythm[t_idx : t_idx + 1]
                    if state.ddcl_future_rhythm is not None
                    else datasets.build_ddcl_future_rhythm(
                        state.chart, np.array([t_idx], dtype=np.int64), k_steps
                    )
                )
                kwargs["future_rhythm"] = torch.from_numpy(fut_r).to(device)
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            kwargs["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1]
            ).to(device)
            kwargs["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1]
            ).to(device)
            kwargs["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out = state.model(
                torch.from_numpy(prev_win).to(device),
                torch.from_numpy(aux_win).to(device),
                **kwargs,
            )
        return out["logits"][0].float().detach().cpu().numpy()

    start = max(0, t_idx - ctx + 1)
    prev_slice = np.asarray(seq_in[start : t_idx + 1], dtype=np.int64)[np.newaxis, :]
    aux_slice = state.aux_hist[start : t_idx + 1][np.newaxis, :, :]
    prev_t = torch.from_numpy(prev_slice).to(device)
    aux_t = torch.from_numpy(aux_slice).to(device)
    itgpt_kw: dict[str, Any] = {"return_future": False}
    if state.pre_biaudio_ctx is not None:
        itgpt_kw["biaudio_ctx"] = state.pre_biaudio_ctx
    if (
        state.include_motif_v3
        and state.cand_feats_hist is not None
        and state.cand_targets_hist is not None
        and state.cand_valid_hist is not None
    ):
        itgpt_kw["motif_cand_feats"] = torch.from_numpy(
            state.cand_feats_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
        itgpt_kw["motif_cand_targets"] = torch.from_numpy(
            state.cand_targets_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
        itgpt_kw["motif_cand_valid"] = torch.from_numpy(
            state.cand_valid_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
    with runtime.autocast_context(device, state.amp_dtype):
        if state.pre_audio_ctx is not None:
            out = state.model(
                prev_t,
                aux_t,
                audio_ctx=state.pre_audio_ctx,
                **itgpt_kw,
            )
        else:
            aud_t = (
                _to_audio_tensor(
                    state.step_audio_full[start : t_idx + 1][np.newaxis],
                    device,
                    state.amp_dtype,
                )
                if state.step_audio_full is not None
                else None
            )
            out = state.model(prev_t, aux_t, step_audio=aud_t, **itgpt_kw)
    return out["logits"][0, -1].float().detach().cpu().numpy()


@contextlib.contextmanager
def _inductor_freezing_context() -> Iterator[None]:
    """Raise Dynamo cache caps and enable FXGraphCache without pointer freezing."""
    try:
        import torch._dynamo as dynamo_cfg  # noqa: PLC0415
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        dynamo_cfg.config.cache_size_limit = max(
            64, int(dynamo_cfg.config.cache_size_limit)
        )
        dynamo_cfg.config.accumulated_cache_size_limit = max(
            256, int(dynamo_cfg.config.accumulated_cache_size_limit)
        )
        with inductor_config.patch(freezing=False, fx_graph_cache=True):
            yield
    except Exception:  # noqa: BLE001
        yield


def _pad_time_tensor(
    tensor: torch.Tensor | None, target_len: int
) -> torch.Tensor | None:
    """Right-zero-pad ``(B, L, ...)`` along dim 1 up to ``target_len``."""
    if tensor is None:
        return None
    cur_len = int(tensor.shape[1])
    if cur_len == target_len:
        return tensor.contiguous()
    if cur_len > target_len:
        return tensor[:, :target_len].contiguous()
    out_shape = (int(tensor.shape[0]), target_len, *tensor.shape[2:])
    out = torch.zeros(out_shape, device=tensor.device, dtype=tensor.dtype)
    if cur_len > 0:
        out[:, :cur_len].copy_(tensor)
    return out


def _copy_padded_time_tensor(dst: torch.Tensor, src: torch.Tensor | None) -> None:
    """Copy ``src`` ``(B, L, ...)`` into pre-allocated ``dst`` ``(B, bucket_len, ...)``."""
    dst.zero_()
    if src is None:
        return
    copy_len = min(int(dst.shape[1]), int(src.shape[1]))
    if copy_len > 0:
        dst[:, :copy_len].copy_(src[:, :copy_len].to(dst.dtype))


def _reset_static_mutable_state(dst_cache: dict[str, Any], *, batch_size: int) -> None:
    """Reset mutable recurrent, KV, and memory buffers in ``dst_cache`` to step-0."""
    prefill_snap = dst_cache.get("prefill_snapshot")
    lstm_h = dst_cache.get("lstm_hidden")
    if lstm_h is not None:
        h_buf, c_buf = lstm_h
        if isinstance(prefill_snap, dict) and prefill_snap.get("lstm") is not None:
            ph, pc = prefill_snap["lstm"]
            b4 = batch_size * 4
            if int(h_buf.shape[1]) == b4:
                h_buf.copy_(ph.repeat(1, batch_size, 1).to(h_buf.dtype))
                c_buf.copy_(pc.repeat(1, batch_size, 1).to(c_buf.dtype))
            else:
                h_buf.zero_()
                c_buf.zero_()
        else:
            h_buf.zero_()
            c_buf.zero_()

    kv_list_keys = (
        "pre_states",
        "cross_interleaved_states",
        "post_states",
        "pre_cross_kv",
        "cross_self_kv",
        "post_cross_kv",
        "attn_kv_caches",
        "layer_states",
    )
    for list_key in kv_list_keys:
        entries = dst_cache.get(list_key)
        if not isinstance(entries, list):
            continue
        for idx, entry in enumerate(entries):
            if entry is None or not isinstance(entry, dict):
                continue
            if "state" in entry:
                entry["state"].zero_()
                continue
            if "step_of_slot" in entry and (
                ("k" in entry and "v" in entry)
                or ("k_buf" in entry and "v_buf" in entry)
            ):
                k_key = "k" if "k" in entry else "k_buf"
                v_key = "v" if "v" in entry else "v_buf"
                entry[k_key].zero_()
                entry[v_key].zero_()
                entry["step_of_slot"].fill_(-1)
                if (
                    list_key == "attn_kv_caches"
                    and isinstance(prefill_snap, dict)
                    and prefill_snap.get("attn_kv") is not None
                ):
                    p_len = int(prefill_snap.get("prefix_len", 0))
                    kv1 = prefill_snap["attn_kv"][idx]
                    if kv1 is not None and p_len > 0:
                        k_buf = entry[k_key]
                        v_buf = entry[v_key]
                        k_buf[:, :, :p_len, :].copy_(
                            kv1[0].repeat(batch_size, 1, 1, 1).to(k_buf.dtype)
                        )
                        v_buf[:, :, :p_len, :].copy_(
                            kv1[1].repeat(batch_size, 1, 1, 1).to(v_buf.dtype)
                        )
                        entry["step_of_slot"][:p_len] = torch.arange(
                            p_len, device=k_buf.device, dtype=torch.long
                        )

    for mem_key in ("memory_state", "mem_state"):
        mem_s = dst_cache.get(mem_key)
        if isinstance(mem_s, dict):
            for mk in ("prev_h", "prev_aud", "k_buf", "v_buf", "arrow_buf"):
                if mk in mem_s and isinstance(mem_s[mk], torch.Tensor):
                    mem_s[mk].zero_()


def _copy_static_song_cache_inputs(
    dst_cache: dict[str, Any],
    fresh_cache: dict[str, Any],
    *,
    batch_size: int,
) -> bool:
    """Update static buffers in ``dst_cache`` for a new song and reset mutable state.

    Returns False if any static shape mismatch prevents safe in-place graph reuse.
    """
    static_tensor_keys = (
        "audio_ctx",
        "audio_ctx_mem",
        "aligned_audio_delta",
        "biaudio_delta",
        "b_ctx_mem",
        "step_mert_emb",
        "biaudio_ctx",
        "mem_mask",
        "mem_mask_streams",
        "step_pos",
    )
    for key in static_tensor_keys:
        dst_v = dst_cache.get(key)
        src_v = fresh_cache.get(key)
        if dst_v is None and src_v is None:
            continue
        if (dst_v is None) != (src_v is None):
            return False
        assert isinstance(dst_v, torch.Tensor) and isinstance(src_v, torch.Tensor)
        if tuple(dst_v.shape) != tuple(src_v.shape):
            return False
        dst_v.copy_(src_v.to(dst_v.dtype))

    dst_paf = dst_cache.get("precomputed_audio_feats")
    src_paf = fresh_cache.get("precomputed_audio_feats")
    if (dst_paf is None) != (src_paf is None):
        return False
    if isinstance(dst_paf, dict) and isinstance(src_paf, dict):
        if set(dst_paf.keys()) != set(src_paf.keys()):
            return False
        for pk, dst_pv in dst_paf.items():
            src_pv = src_paf[pk]
            if tuple(dst_pv.shape) != tuple(src_pv.shape):
                return False
            dst_pv.copy_(src_pv.to(dst_pv.dtype))

    dst_ckv = dst_cache.get("cross_kv")
    src_ckv = fresh_cache.get("cross_kv")
    if dst_ckv is not None and src_ckv is not None:
        if len(dst_ckv) != len(src_ckv):
            return False
        for (dk, dv), (fk, fv) in zip(dst_ckv, src_ckv, strict=True):
            if tuple(dk.shape) != tuple(fk.shape) or tuple(dv.shape) != tuple(fv.shape):
                return False
            dk.copy_(fk.to(dk.dtype))
            dv.copy_(fv.to(dv.dtype))

    _reset_static_mutable_state(dst_cache, batch_size=batch_size)
    return True


class _StaticMemberStepRunner:
    """Reusable static-shape CUDAGraph step runner for one Stage-2 member."""

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        bucket_len: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        act_dtype: torch.dtype,
        aux_dim: int,
        include_motif_v3: bool,
        cand_slots: int,
        cand_dim: int,
        init_cache: dict[str, Any],
        use_compile: bool,
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.bucket_len = int(bucket_len)
        self.device = device
        self.amp_dtype = amp_dtype
        self.act_dtype = act_dtype
        self.include_motif_v3 = bool(include_motif_v3)
        self.cache = init_cache

        self.prev_tok_buf = torch.full(
            (self.batch_size, 1),
            constants.BLANK_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        self.aux_step_buf = torch.zeros(
            (self.batch_size, 1, aux_dim), device=device, dtype=act_dtype
        )
        self.step_idx_t = torch.zeros((), device=device, dtype=torch.long)
        self.cf_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots, cand_dim),
                device=device,
                dtype=act_dtype,
            )
            if self.include_motif_v3
            else None
        )
        self.ct_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots, 4),
                device=device,
                dtype=torch.long,
            )
            if self.include_motif_v3
            else None
        )
        self.cv_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots),
                device=device,
                dtype=torch.bool,
            )
            if self.include_motif_v3
            else None
        )
        self.logits_out = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )

        m_ref = model
        cache_ref = self.cache
        tok_ref = self.prev_tok_buf
        aux_ref = self.aux_step_buf
        step_ref = self.step_idx_t
        cf_ref = self.cf_buf
        ct_ref = self.ct_buf
        cv_ref = self.cv_buf
        amp_ref = amp_dtype

        def _raw_step() -> torch.Tensor:
            kw: dict[str, Any] = {"step_idx": step_ref}
            if cf_ref is not None:
                kw["motif_cand_feats"] = cf_ref
                kw["motif_cand_targets"] = ct_ref
                kw["motif_cand_valid"] = cv_ref
            with runtime.autocast_context(device, amp_ref):
                out, _ = cast(Any, m_ref).forward_step(
                    tok_ref, aux_ref, cache_ref, **kw
                )
            logits_t = out["logits"]
            return logits_t[:, -1] if logits_t.ndim == 3 else logits_t

        self._step_fn: Callable[[], torch.Tensor] = _raw_step
        self._graph: torch.cuda.CUDAGraph | None = None
        self.use_compile = bool(use_compile)
        self._capture_graph()

    def _capture_graph(self) -> None:
        raw_step = self._step_fn
        step_fn = raw_step
        if self.use_compile:
            try:
                step_fn = torch.compile(raw_step, mode="default", fullgraph=False)
            except Exception:  # noqa: BLE001
                step_fn = raw_step
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        cm = (
            _inductor_freezing_context()
            if self.use_compile
            else contextlib.nullcontext()
        )
        with torch.no_grad(), cm:
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.step_idx_t.fill_(0)
                    self.logits_out.copy_(step_fn())
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.logits_out.copy_(step_fn())
            side.synchronize()
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.current_stream(self.device).synchronize()
        # Scrub any dirty step-0 warmup/capture writes before running step t=0.
        _reset_static_mutable_state(self.cache, batch_size=self.batch_size)
        self._step_fn = step_fn
        self._graph = graph

    def reset_for_song(self, fresh_cache: dict[str, Any]) -> bool:
        """Copy new song static tensors into buffers and reset recurrent/KV states."""
        return _copy_static_song_cache_inputs(
            self.cache, fresh_cache, batch_size=self.batch_size
        )

    def run_step(
        self,
        t_idx: int,
        prev_tok_t: torch.Tensor,
        aux_step_t: torch.Tensor,
        *,
        cf_t: torch.Tensor | None = None,
        ct_t: torch.Tensor | None = None,
        cv_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Copy per-step inputs and replay the captured CUDAGraph."""
        self.step_idx_t.fill_(t_idx)
        self.prev_tok_buf.copy_(prev_tok_t, non_blocking=True)
        aux_src = (
            aux_step_t
            if aux_step_t.dtype == self.act_dtype
            else aux_step_t.to(self.act_dtype)
        )
        self.aux_step_buf.copy_(aux_src, non_blocking=True)
        if self.cf_buf is not None and cf_t is not None:
            cf_src = cf_t if cf_t.dtype == self.act_dtype else cf_t.to(self.act_dtype)
            self.cf_buf.copy_(cf_src, non_blocking=True)
        if self.ct_buf is not None and ct_t is not None:
            self.ct_buf.copy_(ct_t, non_blocking=True)
        if self.cv_buf is not None and cv_t is not None:
            self.cv_buf.copy_(cv_t, non_blocking=True)
        if self._graph is not None:
            self._graph.replay()
            return self.logits_out
        return self._step_fn()


_STATIC_STEP_RUNNER_CACHE: weakref.WeakKeyDictionary[
    nn.Module, dict[tuple[Any, ...], _StaticMemberStepRunner]
] = weakref.WeakKeyDictionary()

_FUSED_ENSEMBLE_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}

_STATIC_STEP_RUNNER_STATS: dict[str, int] = {
    "hits": 0,
    "captures": 0,
    "evictions": 0,
    "vram_guard_flushes": 0,
    "nonfinite_events": 0,
}


def get_static_step_runner_stats() -> dict[str, int]:
    """Return cumulative CUDA Graph step runner telemetry counters."""
    return dict(_STATIC_STEP_RUNNER_STATS)


def _cuda_vram_snapshot(
    device: torch.device,
) -> tuple[float, float, float, float] | None:
    """Return ``(alloc_gb, reserved_gb, free_gb, total_gb)`` or ``None`` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        gib = float(1024**3)
        alloc_gb = torch.cuda.memory_allocated(device) / gib
        reserved_gb = torch.cuda.memory_reserved(device) / gib
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return (alloc_gb, reserved_gb, free_bytes / gib, total_bytes / gib)
    except RuntimeError:
        return None


def _evict_stale_static_runners(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    b_cnt: int,
    bucket_len: int,
    device: torch.device,
) -> int:
    """Evict cached CUDAGraph step runners whose `(batch_size, bucket_len)` differs."""
    evicted = 0
    for mdl, _ in loaded_models:
        per_model_cache = _STATIC_STEP_RUNNER_CACHE.get(mdl)
        if not per_model_cache:
            continue
        stale_keys = [
            k for k in per_model_cache if (int(k[0]), int(k[1])) != (b_cnt, bucket_len)
        ]
        for k in stale_keys:
            per_model_cache.pop(k, None)
            evicted += 1
    if evicted > 0:
        _STATIC_STEP_RUNNER_STATS["evictions"] += evicted
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return evicted


def _evict_stale_fused_runners(
    active_key: tuple[Any, ...] | None,
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    device: torch.device,
) -> int:
    """Keep LRU-1 fused ensemble graph runner and clear any per-member runners."""
    evicted = 0
    evicted_compiled = False
    for k in list(_FUSED_ENSEMBLE_RUNNER_CACHE.keys()):
        if active_key is None or k != active_key:
            runner = _FUSED_ENSEMBLE_RUNNER_CACHE.pop(k, None)
            if runner is not None and bool(getattr(runner, "use_compile", False)):
                evicted_compiled = True
            evicted += 1
    evicted += _evict_stale_static_runners(
        loaded_models, b_cnt=-1, bucket_len=-1, device=device
    )
    if evicted > 0:
        _STATIC_STEP_RUNNER_STATS["evictions"] += evicted
        if evicted_compiled:
            with contextlib.suppress(Exception):
                torch.compiler.reset()
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return evicted


def _alloc_pinned_host_pair(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, np.ndarray]:
    """Allocate a pinned CPU tensor and zero-copy NumPy view for fast H2D copies."""
    t_cpu = torch.empty(shape, dtype=dtype, device="cpu")
    with contextlib.suppress(RuntimeError):
        t_cpu = t_cpu.pin_memory()
    return t_cpu, t_cpu.numpy()


class _FusedEnsembleStepRunner:
    """Single fused CUDAGraph runner executing all M ensemble members + combiner."""

    def __init__(
        self,
        *,
        models_list: Sequence[nn.Module],
        member_caches: list[dict[str, Any]],
        member_aux_gidx: Sequence[int],
        member_v3_gidx: Sequence[int | None],
        aux_dims_by_grp: Sequence[int],
        v3_specs_by_grp: Sequence[tuple[int, int]],
        weights: Sequence[float],
        blend_mode: str,
        meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
        tail_dim: int,
        batch_size: int,
        bucket_len: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        act_dtype: torch.dtype,
        use_compile: bool = False,
        compile_member_mask: Sequence[bool] | None = None,
    ) -> None:
        self.models_list = list(models_list)
        self.member_caches = list(member_caches)
        self.member_aux_gidx = list(member_aux_gidx)
        self.member_v3_gidx = list(member_v3_gidx)
        self.batch_size = int(batch_size)
        self.bucket_len = int(bucket_len)
        self.device = device
        self.amp_dtype = amp_dtype
        self.act_dtype = act_dtype
        self.use_compile = bool(use_compile)
        self.compile_member_mask = (
            [bool(v) for v in compile_member_mask]
            if compile_member_mask is not None
            else None
        )
        self.meta_stacker = meta_stacker

        m_cnt = len(self.models_list)
        self.step_idx_t = torch.zeros((), device=device, dtype=torch.long)
        self.prev_tok_buf = torch.full(
            (self.batch_size, 1),
            constants.BLANK_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        self.aux_step_bufs = [
            torch.zeros((self.batch_size, 1, int(adim)), device=device, dtype=act_dtype)
            for adim in aux_dims_by_grp
        ]
        self.cf_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots), int(cdim)),
                device=device,
                dtype=act_dtype,
            )
            for slots, cdim in v3_specs_by_grp
        ]
        self.ct_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots), 4),
                device=device,
                dtype=torch.long,
            )
            for slots, _cdim in v3_specs_by_grp
        ]
        self.cv_bufs = [
            torch.zeros(
                (self.batch_size, 1, int(slots)),
                device=device,
                dtype=torch.bool,
            )
            for slots, _cdim in v3_specs_by_grp
        ]
        self.logits_stack = torch.zeros(
            (self.batch_size, m_cnt, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.ens_logits_out = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.weights_t = torch.tensor(weights, device=device, dtype=torch.float32).view(
            1, m_cnt, 1
        )
        self._host_prev_tok = _alloc_pinned_host_pair((self.batch_size, 1), torch.long)
        self._host_aux = [
            _alloc_pinned_host_pair((self.batch_size, 1, int(adim)), torch.float32)
            for adim in aux_dims_by_grp
        ]
        self._host_cf = [
            _alloc_pinned_host_pair(
                (self.batch_size, 1, int(slots), int(cdim)), torch.float32
            )
            for slots, cdim in v3_specs_by_grp
        ]
        self._host_ct = [
            _alloc_pinned_host_pair((self.batch_size, 1, int(slots), 4), torch.long)
            for slots, _cdim in v3_specs_by_grp
        ]
        self._host_cv = [
            _alloc_pinned_host_pair((self.batch_size, 1, int(slots)), torch.bool)
            for slots, _cdim in v3_specs_by_grp
        ]

        self.legal_buf: torch.Tensor | None = None
        self.crossed_buf: torch.Tensor | None = None
        self.tail_buf: torch.Tensor | None = None
        self.meta_hidden_buf: torch.Tensor | None = None
        self._host_legal: tuple[torch.Tensor, np.ndarray] | None = None
        self._host_crossed: tuple[torch.Tensor, np.ndarray] | None = None
        self._host_tail: tuple[torch.Tensor, np.ndarray] | None = None
        w_t: torch.Tensor | None = None
        nk_onehot: torch.Tensor | None = None
        act_frac: torch.Tensor | None = None
        rank_norm: torch.Tensor | None = None
        if meta_stacker is not None:
            meta_stacker = meta_stacker.to(device)
            meta_stacker.eval()
            self.meta_stacker = meta_stacker
            w_t, nk_onehot, act_frac, rank_norm = meta_stacker._ensure_gpu_meta_buffers(
                device, weights
            )
            self.legal_buf = torch.ones(
                (self.batch_size, constants.N_ARROW_CLASSES),
                device=device,
                dtype=torch.bool,
            )
            self.crossed_buf = torch.zeros(
                (self.batch_size, constants.N_ARROW_CLASSES),
                device=device,
                dtype=torch.float32,
            )
            self.tail_buf = torch.zeros(
                (self.batch_size, int(tail_dim)),
                device=device,
                dtype=torch.float32,
            )
            self._host_legal = _alloc_pinned_host_pair(
                (self.batch_size, constants.N_ARROW_CLASSES), torch.bool
            )
            self._host_crossed = _alloc_pinned_host_pair(
                (self.batch_size, constants.N_ARROW_CLASSES), torch.float32
            )
            self._host_tail = _alloc_pinned_host_pair(
                (self.batch_size, int(tail_dim)), torch.float32
            )
            gru_layers = int(meta_stacker.seq_gru.num_layers)
            gru_hidden = int(meta_stacker.seq_gru.hidden_size)
            self.meta_hidden_buf = torch.zeros(
                (gru_layers, self.batch_size, gru_hidden),
                device=device,
                dtype=torch.float32,
            )

        compiled_member_fns: list[Callable[[], torch.Tensor]] = []
        cm = (
            _inductor_freezing_context()
            if self.use_compile
            else contextlib.nullcontext()
        )
        with torch.no_grad(), cm:
            for mi in range(m_cnt):
                m_ref = self.models_list[mi]
                c_ref = self.member_caches[mi]
                aux_ref = self.aux_step_bufs[self.member_aux_gidx[mi]]
                vg = self.member_v3_gidx[mi]
                cf_ref = self.cf_bufs[vg] if vg is not None else None
                ct_ref = self.ct_bufs[vg] if vg is not None else None
                cv_ref = self.cv_bufs[vg] if vg is not None else None
                tok_ref = self.prev_tok_buf
                step_ref = self.step_idx_t

                def _make_member_fn(
                    m_obj: nn.Module = m_ref,
                    c_obj: dict[str, Any] = c_ref,
                    t_buf: torch.Tensor = tok_ref,
                    a_buf: torch.Tensor = aux_ref,
                    s_buf: torch.Tensor = step_ref,
                    cf_b: torch.Tensor | None = cf_ref,
                    ct_b: torch.Tensor | None = ct_ref,
                    cv_b: torch.Tensor | None = cv_ref,
                ) -> Callable[[], torch.Tensor]:
                    def _step() -> torch.Tensor:
                        kw: dict[str, Any] = {"step_idx": s_buf}
                        if cf_b is not None:
                            kw["motif_cand_feats"] = cf_b
                            kw["motif_cand_targets"] = ct_b
                            kw["motif_cand_valid"] = cv_b
                        with runtime.autocast_context(device, amp_dtype):
                            out, _ = cast(Any, m_obj).forward_step(
                                t_buf, a_buf, c_obj, **kw
                            )
                        lt = out["logits"]
                        return lt[:, -1] if lt.ndim == 3 else lt

                    return _step

                raw_m_fn = _make_member_fn()
                compile_mi = self.use_compile and (
                    self.compile_member_mask is None
                    or bool(self.compile_member_mask[mi])
                )
                if compile_mi:
                    try:
                        c_m_fn = torch.compile(
                            raw_m_fn, mode="default", fullgraph=False
                        )
                    except Exception:  # noqa: BLE001
                        c_m_fn = raw_m_fn
                else:
                    c_m_fn = raw_m_fn
                compiled_member_fns.append(c_m_fn)

            logits_stack_ref = self.logits_stack
            weights_t_ref = self.weights_t
            ms_ref = self.meta_stacker
            legal_ref = self.legal_buf
            crossed_ref = self.crossed_buf
            tail_ref = self.tail_buf
            hid_ref = self.meta_hidden_buf

            def _raw_tail() -> torch.Tensor:
                if ms_ref is not None:
                    assert (
                        w_t is not None
                        and nk_onehot is not None
                        and act_frac is not None
                        and rank_norm is not None
                        and legal_ref is not None
                        and crossed_ref is not None
                        and tail_ref is not None
                        and hid_ref is not None
                    )
                    out_l, next_h = ms_ref._refine_step_logits_from_gpu_inputs(
                        logits_stack_ref,
                        w_t=w_t,
                        nk_onehot=nk_onehot,
                        act_frac=act_frac,
                        rank_norm=rank_norm,
                        legal_t=legal_ref,
                        crossed_full=crossed_ref,
                        cpu_tail_t=tail_ref,
                        hidden_t=hid_ref,
                    )
                    hid_ref.copy_(next_h)
                    return out_l
                if blend_mode == "logits":
                    return torch.sum(logits_stack_ref * weights_t_ref, dim=1)
                probs_m = torch.softmax(logits_stack_ref, dim=-1)
                blended_p = torch.sum(probs_m * weights_t_ref, dim=1).clamp(min=1e-12)
                return torch.log(blended_p)

            if self.use_compile:
                try:
                    compiled_tail_fn = torch.compile(
                        _raw_tail, mode="default", fullgraph=False
                    )
                except Exception:  # noqa: BLE001
                    compiled_tail_fn = _raw_tail
            else:
                compiled_tail_fn = _raw_tail

            self._tail_fn = compiled_tail_fn
            self._fuse_tail_in_graph = bool(
                self.use_compile or self.meta_stacker is None
            )

            side = torch.cuda.Stream(device=device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.step_idx_t.fill_(0)
                    for mi_g, cfn in enumerate(compiled_member_fns):
                        step_l = cfn()
                        self.logits_stack[:, mi_g, :].copy_(
                            step_l if step_l.dtype == torch.float32 else step_l.float()
                        )
                    if self._fuse_tail_in_graph:
                        self.ens_logits_out.copy_(compiled_tail_fn())
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                for mi_g, cfn in enumerate(compiled_member_fns):
                    step_l = cfn()
                    self.logits_stack[:, mi_g, :].copy_(
                        step_l if step_l.dtype == torch.float32 else step_l.float()
                    )
                if self._fuse_tail_in_graph:
                    self.ens_logits_out.copy_(compiled_tail_fn())
            side.synchronize()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.current_stream(device).synchronize()

        for mc_cache in self.member_caches:
            _reset_static_mutable_state(mc_cache, batch_size=self.batch_size)
        if self.meta_hidden_buf is not None:
            self.meta_hidden_buf.zero_()
        self._graph = graph

    def reset_for_song(self, fresh_caches: Sequence[dict[str, Any]]) -> bool:
        """Update static member buffers and reset mutable recurrent/KV/meta states."""
        if len(fresh_caches) != len(self.member_caches):
            return False
        for dst_c, fresh_c in zip(self.member_caches, fresh_caches, strict=True):
            if not _copy_static_song_cache_inputs(
                dst_c, fresh_c, batch_size=self.batch_size
            ):
                return False
        if self.meta_hidden_buf is not None:
            self.meta_hidden_buf.zero_()
        return True

    def run_step(
        self,
        t_idx: int,
        prev_tok_step_np: np.ndarray,
        aux_np_by_grp: Sequence[np.ndarray],
        v3_np_by_grp: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
        *,
        legal_np: np.ndarray,
        crossed_np: np.ndarray,
        tail_np: np.ndarray,
    ) -> torch.Tensor:
        """Copy per-step inputs via pinned host buffers and replay fused graph."""
        self.step_idx_t.fill_(t_idx)
        pt_t, pt_np = self._host_prev_tok
        np.copyto(pt_np, prev_tok_step_np)
        self.prev_tok_buf.copy_(pt_t, non_blocking=True)
        for gi, aux_np in enumerate(aux_np_by_grp):
            a_t, a_np = self._host_aux[gi]
            np.copyto(a_np, aux_np)
            self.aux_step_bufs[gi].copy_(a_t, non_blocking=True)
        for gi, (cf_np, ct_np, cv_np) in enumerate(v3_np_by_grp):
            cf_t, cf_dst = self._host_cf[gi]
            ct_t, ct_dst = self._host_ct[gi]
            cv_t, cv_dst = self._host_cv[gi]
            np.copyto(cf_dst, cf_np)
            np.copyto(ct_dst, ct_np)
            np.copyto(cv_dst, cv_np)
            self.cf_bufs[gi].copy_(cf_t, non_blocking=True)
            self.ct_bufs[gi].copy_(ct_t, non_blocking=True)
            self.cv_bufs[gi].copy_(cv_t, non_blocking=True)
        if self.meta_stacker is not None:
            assert (
                self.legal_buf is not None
                and self.crossed_buf is not None
                and self.tail_buf is not None
                and self._host_legal is not None
                and self._host_crossed is not None
                and self._host_tail is not None
            )
            leg_t, leg_dst = self._host_legal
            cr_t, cr_dst = self._host_crossed
            tl_t, tl_dst = self._host_tail
            np.copyto(leg_dst, legal_np)
            np.copyto(cr_dst, crossed_np)
            np.copyto(tl_dst, tail_np)
            self.legal_buf.copy_(leg_t, non_blocking=True)
            self.crossed_buf.copy_(cr_t, non_blocking=True)
            self.tail_buf.copy_(tl_t, non_blocking=True)
        self._graph.replay()
        if not self._fuse_tail_in_graph:
            with torch.no_grad():
                self.ens_logits_out.copy_(self._tail_fn())
        return self.ens_logits_out


def _guard_cuda_vram_headroom(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    b_cnt: int,
    bucket_len: int,
    device: torch.device,
    min_free_gb: float = 1.0,
    max_reserved_frac: float = 0.85,
) -> bool:
    """Flush stale runners and inactive CUDA pools before WDDM shared-RAM spillover."""
    snap = _cuda_vram_snapshot(device)
    if snap is None:
        return False
    _alloc_gb, reserved_gb, free_gb, total_gb = snap
    over_reserved = total_gb > 0.0 and (reserved_gb / total_gb) > max_reserved_frac
    if free_gb >= min_free_gb and not over_reserved:
        return False

    _evict_stale_static_runners(
        loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    _STATIC_STEP_RUNNER_STATS["vram_guard_flushes"] += 1
    snap_after = _cuda_vram_snapshot(device)
    free_after = snap_after[2] if snap_after is not None else free_gb
    print(
        f"[VRAM GUARD] low VRAM before (B={b_cnt}, L={bucket_len}): "
        f"free {free_gb:.2f}G -> {free_after:.2f}G / {total_gb:.2f}G "
        f"(reserved={reserved_gb:.2f}G)",
        flush=True,
    )
    if free_after < min_free_gb * 0.5:
        print(
            f"[PERF WARNING] WDDM VRAM spillover risk: "
            f"free={free_after:.2f}G/{total_gb:.2f}G after cache flush",
            flush=True,
        )
    return True


def _init_member_cache_padded(
    model: nn.Module,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    batch_size: int,
    bucket_len: int,
    valid_pad_t: torch.Tensor,
    aux_pad_t: torch.Tensor,
    pre_audio_ctx: torch.Tensor | None,
    pre_biaudio_ctx: torch.Tensor | None,
    ddc_pre_step_mert: torch.Tensor | None,
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    static_cache: bool,
) -> dict[str, Any]:
    """Initialize member free-run cache padded to ``bucket_len``."""
    cache_model: Any = model
    with runtime.autocast_context(device, amp_dtype):
        if mc.model_type in constants.DDCL_MODEL_TYPES:
            paf_pad = (
                {
                    pk: cast(torch.Tensor, _pad_time_tensor(pv, bucket_len)).to(
                        act_dtype
                    )
                    for pk, pv in ddcl_pre_audio_feats.items()
                }
                if ddcl_pre_audio_feats is not None
                else None
            )
            bi_pad = _pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddcl: dict[str, Any] = {
                "precomputed_audio_feats": paf_pad,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddcl["static_cache"] = True
                kw_ddcl["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddcl)

        if mc.model_type == constants.MODEL_TYPE_DDC:
            sme_pad = _pad_time_tensor(ddc_pre_step_mert, bucket_len)
            if sme_pad is not None:
                sme_pad = sme_pad.to(act_dtype)
            bi_pad = _pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddc: dict[str, Any] = {
                "step_mert_emb": sme_pad,
                "biaudio_ctx": bi_pad,
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddc["static_cache"] = True
                kw_ddc["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddc)

        actx_pad = _pad_time_tensor(pre_audio_ctx, bucket_len)
        bi_pad = _pad_time_tensor(pre_biaudio_ctx, bucket_len)
        if isinstance(model, models.ItgptSelectionModel):
            kw_it: dict[str, Any] = {
                "audio_ctx": actx_pad,
                "audio_valid_mask": valid_pad_t,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_it["static_cache"] = True
                kw_it["max_steps"] = bucket_len
            return model.init_freerun_cache(batch_size, **kw_it)

        aux_padded = cast(torch.Tensor, _pad_time_tensor(aux_pad_t, bucket_len))
        kw_k4: dict[str, Any] = {
            "audio_ctx": actx_pad,
            "biaudio_ctx": bi_pad,
            "valid_mask": valid_pad_t,
            "audio_valid_mask": valid_pad_t,
            "max_cache_len": int(ds.context_len),
            "dtype": act_dtype,
        }
        if static_cache:
            kw_k4["static_cache"] = True
            kw_k4["max_steps"] = bucket_len
        return cache_model.init_freerun_cache(aux_padded, **kw_k4)


def _max_identical_run(codes: np.ndarray) -> int:
    """Return longest contiguous run of identical arrow codes in ``codes``."""
    if codes.size == 0:
        return 0
    best = 1
    cur = 1
    prev = int(codes[0])
    for val in codes[1:].tolist():
        if val == prev:
            cur += 1
            if cur > best:
                best = cur
        else:
            prev = val
            cur = 1
    return best


def _log_ensemble_collapse_diagnostic(
    *,
    codes: np.ndarray,
    max_run: int,
    ens_nonfinite: bool,
    member_prepared: Sequence[dict[str, Any]],
    diag_member_tops: Sequence[Sequence[int]],
    diag_member_stds: Sequence[Sequence[float]],
    fused: bool = False,
) -> None:
    """Emit per-member logit collapse summary when an ensemble chart degenerates."""
    uniq_vals, uniq_cnts = np.unique(codes, return_counts=True)
    top_idx = int(np.argmax(uniq_cnts))
    top_code = int(uniq_vals[top_idx])
    top_cnt = int(uniq_cnts[top_idx])
    member_parts: list[str] = []
    for mi, mp in enumerate(member_prepared):
        mode_tag = (
            "fused" if fused else ("graph" if mp["runner"] is not None else "dyn")
        )
        tops = diag_member_tops[mi]
        stds = diag_member_stds[mi]
        uniq_a = len(set(tops)) if tops else 0
        top_a = max(set(tops), key=tops.count) if tops else -1
        mean_s = (sum(stds) / float(len(stds))) if stds else 0.0
        member_parts.append(
            f"{mi}:{type(mp['model']).__name__}[{mode_tag}]"
            f"(uniq_argmax={uniq_a},top_argmax={top_a},mean_std={mean_s:.3f})"
        )
    print(
        f"[COLLAPSE DIAGNOSTIC] song_steps={int(codes.size)} uniq={int(uniq_vals.size)} "
        f"top_code={top_code}({top_cnt}) max_run={max_run} ens_nonfinite={ens_nonfinite} "
        f"members=[{', '.join(member_parts)}]",
        flush=True,
    )


def _prefill_member_gpu_inputs(
    mp: dict[str, Any],
    *,
    b_cnt: int,
    max_n: int,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
) -> dict[str, Any]:
    """Prefill one ensemble member's padded GPU inputs with no grad or dangling temps."""
    mdl: nn.Module = mp["model"]
    ds: config.SelectionDatasetConfig = mp["ds"]
    mc: config.SelectionModelConfig = mp["mc"]
    proxies: list[_FreeRunChartState] = mp["proxies"]
    can_fast = bool(mp["can_fast"])
    use_ddc_step_mert = bool(mp["use_ddc_step_mert"])
    use_step_audio = bool(mp["use_step_audio"])

    valid_np = np.zeros((b_cnt, bucket_len), dtype=bool)
    aux_pad_np = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
    for b, px in enumerate(proxies):
        valid_np[b, : px.n_steps] = True
        aux_pad_np[b, : px.n_steps] = px.aux_base
    valid_pad_t = torch.from_numpy(valid_np).to(device)
    aux_pad_t = torch.from_numpy(aux_pad_np).to(device)

    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    valid_mask_max: torch.Tensor | None = (
        valid_pad_t[:, :max_n] if any(px.n_steps < max_n for px in proxies) else None
    )

    if can_fast:
        with torch.no_grad():
            if mc.model_type == constants.MODEL_TYPE_DDC:
                if (
                    use_ddc_step_mert
                    and proxies[0].step_audio_full is not None
                    and hasattr(mdl, "encode_step_mert")
                ):
                    a_sh = proxies[0].step_audio_full.shape[1:]
                    sm_np = np.zeros(
                        (b_cnt, max_n, *a_sh), dtype=proxies[0].step_audio_full.dtype
                    )
                    for b, px in enumerate(proxies):
                        assert px.step_audio_full is not None
                        sm_np[b, : px.n_steps] = px.step_audio_full
                    with runtime.autocast_context(device, amp_dtype):
                        aud_t_tmp = _to_audio_tensor(sm_np, device, amp_dtype)
                        ddc_pre_step_mert = cast(Any, mdl).encode_step_mert(
                            aud_t_tmp, act_dtype
                        )
                        del aud_t_tmp
                    del sm_np
                if mc.use_biaudio_encoder and isinstance(mdl, models.DdcSelectionModel):
                    with runtime.autocast_context(device, amp_dtype):
                        if ddc_pre_step_mert is not None:
                            pre_biaudio_ctx = mdl.encode_biaudio_context(
                                aux_pad_t,
                                step_mert_emb=ddc_pre_step_mert,
                                valid_mask=valid_mask_max,
                            )
                        else:
                            pre_biaudio_ctx = mdl.encode_biaudio_context(
                                aux_pad_t, valid_mask=valid_mask_max
                            )
            elif mc.model_type in constants.DDCL_MODEL_TYPES:
                has_audio = proxies[0].step_audio_full is not None
                if hasattr(mdl, "precompute_freerun_audio_features") and (
                    has_audio or mc.use_ddcl_future_rhythm
                ):
                    tail_shape = (
                        proxies[0].step_audio_full.shape[1:]
                        if proxies[0].step_audio_full is not None
                        else ()
                    )
                    aud_dtype = (
                        proxies[0].step_audio_full.dtype
                        if proxies[0].step_audio_full is not None
                        else np.float32
                    )
                    px_for_ddcl = sorted(proxies, key=lambda p: p.n_steps, reverse=True)
                    paf_sorted = _precompute_ddcl_chunked_audio(
                        mdl,
                        px_for_ddcl,
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=int(ds.ddcl_audio_steps),
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=128,
                    )
                    inv_perm = torch.empty((b_cnt,), device=device, dtype=torch.long)
                    for sorted_i, px in enumerate(px_for_ddcl):
                        inv_perm[px.orig_idx] = sorted_i
                    ddcl_pre_audio_feats = {
                        pk: pv[inv_perm] for pk, pv in paf_sorted.items()
                    }
                    del paf_sorted, inv_perm
                if mc.use_biaudio_encoder and hasattr(mdl, "encode_biaudio_context"):
                    with runtime.autocast_context(device, amp_dtype):
                        pre_biaudio_ctx = cast(Any, mdl).encode_biaudio_context(
                            aux_pad_t, valid_mask=valid_mask_max
                        )
            else:
                px_sorted = sorted(proxies, key=lambda p: p.n_steps, reverse=True)
                pa_s, pbi_s, _, _ = _precompute_seq_audio_and_biaudio(
                    mdl,
                    px_sorted,
                    ds,
                    mc,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_step_audio=use_step_audio,
                    chunk_steps=512,
                )
                inv_perm = torch.empty((b_cnt,), device=device, dtype=torch.long)
                for sorted_i, px in enumerate(px_sorted):
                    inv_perm[px.orig_idx] = sorted_i
                pre_audio_ctx = pa_s[inv_perm] if pa_s is not None else None
                pre_biaudio_ctx = pbi_s[inv_perm] if pbi_s is not None else None
                del pa_s, pbi_s, inv_perm

    return {
        "model": mdl,
        "ds": ds,
        "mc": mc,
        "can_fast": can_fast,
        "include_motif_v3": bool(mp["include_motif_v3"]),
        "cand_slots": int(mp["cand_slots"]),
        "cand_dim": int(mp["cand_dim"]),
        "valid_pad_t": valid_pad_t,
        "aux_pad_t": aux_pad_t,
        "pre_audio_ctx": pre_audio_ctx,
        "pre_biaudio_ctx": pre_biaudio_ctx,
        "ddc_pre_step_mert": ddc_pre_step_mert,
        "ddcl_pre_audio_feats": ddcl_pre_audio_feats,
    }


def _trim_cuda_prefill_pool_if_high(
    device: torch.device, max_frac: float = 0.65
) -> None:
    """Release inactive PyTorch caching-allocator blocks during multi-model prefill."""
    snap = _cuda_vram_snapshot(device)
    if snap is not None and snap[3] > 0.0 and snap[1] > max_frac * snap[3]:
        torch.cuda.empty_cache()


@torch.inference_mode()
def generate_charts_ensemble_autoregressive_batched(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants_per_chart: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seeds: Sequence[int] | None = None,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = True,
    compile_step_inductor: bool = False,
) -> list[np.ndarray]:
    """Autoregressively decode multiple charts simultaneously with a weighted ensemble.

    Reuses precomputed per-chart auxiliary features, motif indices, audio pooling,
    and GPU forward passes across ensemble members sharing configs, using static-
    bucketed CUDA Graph step runners on CUDA for minimal dispatch overhead.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants_per_chart: Outer sequence of length ``B`` (charts), inner
            sequence of length ``M`` (aligned variants matching ``loaded_models``).
        weights: Normalized positive model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"`` (used when ``meta_stacker`` is None).
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            within-kind ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seeds: Optional per-chart sampling RNG seeds (defaults to ``seed + i``).
        seed: Base sampling RNG seed used when ``seeds`` is None.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates.
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker`.
        compile_step: When True on CUDA, capture static-bucket CUDA Graphs
            (with ``torch.compile`` where beneficial) per member.
        compile_step_inductor: When True alongside ``compile_step=True``,
            Inductor-compile ensemble members and combiner inside the fused
            CUDAGraph (amortized for buckets with ``>= 8`` super-batches).

    Returns:
        List of generated int64 arrow code arrays aligned with
        ``chart_variants_per_chart``.
    """
    cache_mode = _validate_freerun_cache_mode(freerun_cache_mode)
    if blend_mode not in VALID_ENSEMBLE_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be in {VALID_ENSEMBLE_BLEND_MODES}, got {blend_mode!r}"
        )
    m_cnt = len(loaded_models)
    if m_cnt == 0 or len(weights) != m_cnt:
        raise ValueError("loaded_models and weights must be non-empty of equal length")
    if meta_stacker is not None and meta_stacker.n_models != m_cnt:
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, got {m_cnt}"
        )
    n_total = len(chart_variants_per_chart)
    if n_total == 0:
        return []
    for cv in chart_variants_per_chart:
        if len(cv) != m_cnt:
            raise ValueError(
                f"Expected {m_cnt} chart variants per chart, got {len(cv)}"
            )
    resolved_seeds = (
        [int(s) for s in seeds]
        if seeds is not None
        else [int(seed) + i for i in range(n_total)]
    )
    if len(resolved_seeds) != n_total:
        raise ValueError(
            f"seeds length ({len(resolved_seeds)}) must match charts ({n_total})"
        )

    results: list[np.ndarray | None] = [None] * n_total
    nonempty_orig: list[int] = []
    for idx, variants in enumerate(chart_variants_per_chart):
        if variants[0].n_steps <= 0:
            results[idx] = np.zeros(0, dtype=np.int64)
        else:
            nonempty_orig.append(idx)
    if not nonempty_orig:
        return [np.zeros(0, dtype=np.int64) for _ in range(n_total)]

    real_n_total = n_total
    real_nonempty = list(nonempty_orig)
    shortest_orig = real_nonempty[0]
    amp_dtype = _resolve_eval_amp_dtype(device, precision)
    act_dtype = amp_dtype if amp_dtype is not None else torch.float32
    max_n = max(chart_variants_per_chart[i][0].n_steps for i in real_nonempty)
    b_raw = len(real_nonempty)
    batch_bucket = (
        16 if b_raw <= 16 else (32 if b_raw <= 32 else ((b_raw + 15) // 16) * 16)
    )
    bucket_len = 1024 if max_n <= 1024 else max(2048, ((max_n + 511) // 512) * 512)
    if compile_step and device.type == "cuda":
        max_warm_len = max(2048, 2 * bucket_len)
        max_warm_b = max(32, 2 * batch_bucket)
        model_ids_t = tuple(id(m) for m, _ in loaded_models)
        fused_warm = [
            (int(k[1]), int(k[0]))
            for k in _FUSED_ENSEMBLE_RUNNER_CACHE
            if b_raw <= int(k[0]) <= max_warm_b
            and max_n <= int(k[1]) <= max_warm_len
            and k[2] == model_ids_t
            and len(k) >= 12
            and bool(k[-1]) == bool(compile_step_inductor)
        ]
        if fused_warm:
            bucket_len, batch_bucket = min(fused_warm)
        else:
            first_cache = _STATIC_STEP_RUNNER_CACHE.get(loaded_models[0][0])
            if first_cache:
                warm_candidates = [
                    (int(k[1]), int(k[0]))
                    for k in first_cache
                    if b_raw <= int(k[0]) <= max_warm_b
                    and max_n <= int(k[1]) <= max_warm_len
                ]
                if warm_candidates:
                    warm_len, warm_b = min(warm_candidates)
                    if all(
                        (not (m_cache := _STATIC_STEP_RUNNER_CACHE.get(mdl_chk)))
                        or any(
                            int(k[0]) == warm_b and int(k[1]) == warm_len
                            for k in m_cache
                        )
                        for mdl_chk, _ in loaded_models
                    ):
                        bucket_len, batch_bucket = warm_len, warm_b
        if b_raw < batch_bucket:
            shortest_orig = min(
                real_nonempty,
                key=lambda idx: chart_variants_per_chart[idx][0].n_steps,
            )
            pad_cnt = batch_bucket - b_raw
            chart_variants_per_chart = [
                *chart_variants_per_chart,
                *([chart_variants_per_chart[shortest_orig]] * pad_cnt),
            ]
            resolved_seeds = [*resolved_seeds, *([0] * pad_cnt)]
            nonempty_orig = [
                *nonempty_orig,
                *range(real_n_total, real_n_total + pad_cnt),
            ]
            results.extend([None] * pad_cnt)

    b_cnt = len(nonempty_orig)

    # Deduplicate heavy CPU preprocessing across ensemble members and identical charts.
    chart_content_keys: dict[int, tuple[Any, ...]] = {}
    for orig_i in real_nonempty:
        ch0 = chart_variants_per_chart[orig_i][0]
        chart_content_keys[orig_i] = (
            ch0.audio_path,
            ch0.n_steps,
            ch0.difficulty,
            int(ch0.meter),
            round(float(ch0.bpm), 4),
            ch0.times_sec.tobytes(),
            ch0.beats.tobytes(),
        )
    aux_base_cache: dict[tuple[Any, ...], np.ndarray] = {}
    motif_idx_cache: dict[tuple[Any, ...], motif.CausalMotifIndex] = {}
    step_audio_cache: dict[tuple[Any, ...], np.ndarray] = {}
    rhythm_cache: dict[tuple[Any, ...], np.ndarray] = {}

    def _aux_spec_key(
        ds: config.SelectionDatasetConfig, chart_obj: datasets.SelectionChart
    ) -> tuple[Any, ...]:
        audio_arr = (
            chart_obj.load_song_audio()
            if ds.audio_feature_type != constants.AUDIO_TYPE_NONE
            else None
        )
        audio_id = id(audio_arr) if audio_arr is not None else 0
        return (
            datasets._aux_cache_key(ds, 0),
            str(ds.audio_feature_type),
            audio_id if str(ds.audio_feature_type) != constants.AUDIO_TYPE_NONE else 0,
        )

    member_prepared: list[dict[str, Any]] = []
    all_use_fast_step = True

    for mi, (mdl, exp) in enumerate(loaded_models):
        mdl.eval()
        ds = exp.dataset
        mc = exp.model
        use_ddc_step_mert = bool(
            mc.model_type == constants.MODEL_TYPE_DDC
            and mc.use_ddc_step_mert
            and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
        )
        use_step_audio = ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
            mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
        )
        include_motif_v3 = config.uses_motif_v3(ds, mc)
        motif_v3_k = config.effective_motif_top_k(ds, mc)
        cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
        cand_dim = config.effective_motif_v3_cand_dim(ds, mc)

        proxies: list[_FreeRunChartState] = []
        aux_key_per_b: list[tuple[Any, ...]] = []
        motif_idxs: list[motif.CausalMotifIndex | None] = []
        for b, orig_i in enumerate(nonempty_orig):
            cache_orig_i = shortest_orig if orig_i >= real_n_total else orig_i
            ck = chart_content_keys[cache_orig_i]
            ch = chart_variants_per_chart[orig_i][mi]
            n_s = ch.n_steps
            ax_key = (ck, _aux_spec_key(ds, ch))
            aux_key_per_b.append(ax_key)
            if ax_key not in aux_base_cache:
                aux_base_cache[ax_key] = datasets.build_aux_features(
                    ch, ds, mirror_mode=0
                )
            aux_b = aux_base_cache[ax_key]

            step_aud: np.ndarray | None = None
            if use_step_audio:
                is_pooled = (
                    (
                        mc.model_type in constants.DDCL_MODEL_TYPES
                        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
                    )
                    or use_ddc_step_mert
                    or _should_pool_seq_mert(mc, ds)
                )
                song_arr = ch.load_song_audio()
                assert song_arr is not None
                sa_key = (
                    ck,
                    id(song_arr),
                    "pooled" if is_pooled else "raw",
                    int(ds.audio_radius),
                )
                if sa_key not in step_audio_cache:
                    if is_pooled:
                        step_audio_cache[sa_key] = ch.get_ddcl_mert_pooled(
                            radius=ds.audio_radius
                        )
                    else:
                        step_audio_cache[sa_key] = datasets.gather_step_audio_windows(
                            song_arr, ch.times_sec, radius=ds.audio_radius
                        )
                step_aud = step_audio_cache[sa_key]

            fut_r: np.ndarray | None = None
            if (
                mc.model_type in constants.DDCL_MODEL_TYPES
                and mc.use_ddcl_future_rhythm
            ):
                rk = (ck, int(ds.ddcl_audio_steps))
                if rk not in rhythm_cache:
                    rhythm_cache[rk] = datasets.build_ddcl_future_rhythm(
                        ch, np.arange(n_s, dtype=np.int64), int(ds.ddcl_audio_steps)
                    )
                fut_r = rhythm_cache[rk]

            if ds.use_motif_input or ds.motif_slice is not None or include_motif_v3:
                m_top = motif_v3_k if include_motif_v3 else ds.active_motif_top_k
                song_arr_m = ch.load_song_audio()
                audio_id_m = id(song_arr_m) if song_arr_m is not None else 0
                mk = (
                    ck,
                    audio_id_m,
                    float(ds.motif_min_lag_beats),
                    float(ds.motif_min_sim),
                    int(m_top),
                    float(ds.active_motif_fallback_min_lag_beats or 0.0),
                )
                if mk not in motif_idx_cache:
                    motif_idx_cache[mk] = ch.get_motif_index(
                        min_lag_beats=ds.motif_min_lag_beats,
                        min_sim=ds.motif_min_sim,
                        top_k=m_top,
                        fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
                    )
                m_idx_obj: motif.CausalMotifIndex | None = motif_idx_cache[mk]
            else:
                m_idx_obj = None
            motif_idxs.append(m_idx_obj)
            px = _make_single_freerun_proxy(
                ch, aux_b, step_aud, ddcl_future_rhythm=fut_r
            )
            px.orig_idx = b
            proxies.append(px)

        can_fast = cache_mode == "auto" and (
            (
                mc.model_type == constants.MODEL_TYPE_DDC
                and isinstance(mdl, models.DdcSelectionModel)
            )
            or _supports_incremental_freerun_cache(mdl)
        )
        if not can_fast:
            all_use_fast_step = False

        member_prepared.append(
            {
                "model": mdl,
                "exp": exp,
                "ds": ds,
                "mc": mc,
                "can_fast": can_fast,
                "use_ddc_step_mert": use_ddc_step_mert,
                "use_step_audio": use_step_audio,
                "proxies": proxies,
                "aux_key_per_b": aux_key_per_b,
                "motif_idxs": motif_idxs,
                "runner": None,
                "dyn_cache": None,
                "include_motif_v3": include_motif_v3,
                "motif_v3_k": motif_v3_k,
                "cand_slots": cand_slots,
                "cand_dim": cand_dim,
                "aux_step_np": np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32),
                "cf_np": np.zeros((b_cnt, 1, cand_slots, cand_dim), dtype=np.float32)
                if include_motif_v3
                else None,
                "ct_np": np.zeros((b_cnt, 1, cand_slots, 4), dtype=np.int64)
                if include_motif_v3
                else None,
                "cv_np": np.zeros((b_cnt, 1, cand_slots), dtype=bool)
                if include_motif_v3
                else None,
            }
        )

    # Fallback path when any member cannot use incremental freerun caching.
    if not all_use_fast_step:
        for orig_i in real_nonempty:
            results[orig_i] = generate_chart_ensemble_autoregressive(
                loaded_models,
                chart_variants_per_chart[orig_i],
                weights,
                blend_mode=blend_mode,
                device=device,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                seed=resolved_seeds[orig_i],
                precision=precision,
                freerun_cache_mode=cache_mode,
                note_kind_rate_control=note_kind_rate_control,
                meta_stacker=meta_stacker,
                compile_step=False,
            )
        return [
            r if r is not None else np.zeros(0, dtype=np.int64)
            for r in results[:real_n_total]
        ]

    reported_nonfinite_members: set[int] = set()
    reported_ens_nonfinite = False
    ref_charts = [chart_variants_per_chart[i][0] for i in nonempty_orig]
    real_b_cnt = len(real_nonempty)
    diag_b_idx = max(range(real_b_cnt), key=lambda bi: ref_charts[bi].n_steps)
    diag_n_steps = int(ref_charts[diag_b_idx].n_steps)
    diag_member_tops: list[list[int]] = [[] for _ in member_prepared]
    diag_member_stds: list[list[float]] = [[] for _ in member_prepared]
    n_steps_arr = np.asarray(
        [ref_charts[b].n_steps if b < real_b_cnt else 0 for b in range(b_cnt)],
        dtype=np.int64,
    )
    generated_lists: list[list[int]] = [[] for _ in range(real_b_cnt)]
    consec_du_hists: list[list[int]] = [[0] for _ in range(real_b_cnt)]
    rngs = [
        np.random.default_rng(resolved_seeds[nonempty_orig[b]])
        for b in range(real_b_cnt)
    ]
    rate_ctrls = [
        _NoteKindRateController.for_difficulty(ch.difficulty)
        if (note_kind_rate_control and not greedy)
        else None
        for ch in ref_charts[:real_b_cnt]
    ]
    holding_mat = np.zeros((b_cnt, constants.N_PANELS), dtype=np.float32)
    last_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=np.float64)
    has_active_mat = np.zeros((real_b_cnt, constants.N_PANELS), dtype=bool)
    foot_states = [hold_state.FootStanceState() for _ in range(real_b_cnt)]
    prev_tok_np = np.full((b_cnt, 1), constants.START_TOKEN_ID, dtype=np.int64)
    prev_tok_np[real_b_cnt:, 0] = constants.BLANK_TOKEN_ID

    # Pre-extract padded per-step metadata arrays for meta_stacker / rate_ctrl.
    db_prev_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    db_next_pad = np.zeros((b_cnt, max_n), dtype=np.float32)
    beats_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    times_pad = np.zeros((b_cnt, max_n), dtype=np.float64)
    diff_onehot = np.zeros((b_cnt, len(constants.DIFFICULTY_LABELS)), dtype=np.float32)
    for b in range(real_b_cnt):
        ch = ref_charts[b]
        ns = ch.n_steps
        db_prev_pad[b, :ns] = ch.delta_beat_prev
        db_next_pad[b, :ns] = ch.delta_beat_next
        beats_pad[b, :ns] = ch.beats
        times_pad[b, :ns] = ch.times_sec
        d_idx = meta_stacker_mod.difficulty_to_index(ch.difficulty)
        d_idx = min(max(d_idx, 0), len(constants.DIFFICULTY_LABELS) - 1)
        diff_onehot[b, d_idx] = 1.0
    inv_log1p_max_beats = 1.0 / float(meta_stacker_mod._LOG1P_MAX_BEATS)
    db_prev_norm_pad = (
        np.log1p(np.clip(db_prev_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    db_next_norm_pad = (
        np.log1p(np.clip(db_next_pad, 0.0, float(constants.MAX_DELTA_BEATS)))
        * inv_log1p_max_beats
    ).astype(np.float32)
    n_steps_real = n_steps_arr[:real_b_cnt]
    n_steps_denom = np.maximum(1, n_steps_real - 1).astype(np.float32)
    n_steps_gt1 = n_steps_real > 1
    cpu_tail_np = np.zeros(
        (b_cnt, 3 + constants.N_PANELS + len(constants.DIFFICULTY_LABELS)),
        dtype=np.float32,
    )
    cpu_tail_np[:, 3 + constants.N_PANELS :] = diff_onehot

    if meta_stacker is not None:
        meta_stacker = meta_stacker.to(device)
        meta_stacker.eval()
    meta_hidden: torch.Tensor | None = None
    weights_t = torch.tensor(weights, device=device, dtype=torch.float32).view(
        1, m_cnt, 1
    )
    logits_stack = torch.empty(
        (b_cnt, m_cnt, constants.N_ARROW_CLASSES), device=device, dtype=torch.float32
    )

    # Pre-group ensemble members once so the per-step loop performs zero key hashing.
    aux_groups: list[dict[str, Any]] = []
    aux_group_map: dict[tuple[Any, ...], int] = {}
    v3_groups: list[dict[str, Any]] = []
    v3_group_map: dict[tuple[Any, ...], int] = {}
    member_aux_gidx: list[int] = []
    member_v3_gidx: list[int | None] = []
    need_any_rec = False
    need_any_foot = False

    for mp in member_prepared:
        ds = mp["ds"]
        hold_sl = ds.hold_state_slice
        rec_sl = ds.panel_recency_slice
        mot_sl = ds.motif_slice
        foot_sl = ds.foot_stance_slice
        if rec_sl is not None:
            need_any_rec = True
        if foot_sl is not None:
            need_any_foot = True
        mot_ids = tuple(
            id(m_idx) if mot_sl is not None else 0 for m_idx in mp["motif_idxs"]
        )
        ag_key = (
            tuple(mp["aux_key_per_b"]),
            mot_ids,
            float(ds.motif_min_sim) if mot_sl is not None else 0.0,
            int(ds.motif_version) if mot_sl is not None else 0,
            int(ds.aux_dim),
        )
        ag_idx = aux_group_map.get(ag_key)
        if ag_idx is None:
            ag_idx = len(aux_groups)
            aux_group_map[ag_key] = ag_idx
            aux_groups.append(
                {
                    "aux_bases_b": [aux_base_cache[ak] for ak in mp["aux_key_per_b"]],
                    "hold_sl": hold_sl,
                    "rec_sl": rec_sl,
                    "mot_sl": mot_sl,
                    "foot_sl": foot_sl,
                    "motif_idxs": list(mp["motif_idxs"]),
                    "motif_min_sim": float(ds.motif_min_sim),
                    "motif_version": int(ds.motif_version),
                    "aux_step_np": mp["aux_step_np"],
                }
            )
        member_aux_gidx.append(ag_idx)

        if (
            mp["include_motif_v3"]
            and mp["cf_np"] is not None
            and mp["ct_np"] is not None
            and mp["cv_np"] is not None
        ):
            vg_key = (
                tuple(id(m_idx) for m_idx in mp["motif_idxs"]),
                float(ds.motif_min_sim),
                bool(ds.use_motif_v3_prev_cont),
                bool(ds.use_motif_v3_rhythm_context),
                int(mp["cand_slots"]),
                int(mp["cand_dim"]),
            )
            vg_idx = v3_group_map.get(vg_key)
            if vg_idx is None:
                vg_idx = len(v3_groups)
                v3_group_map[vg_key] = vg_idx
                v3_groups.append(
                    {
                        "motif_idxs": list(mp["motif_idxs"]),
                        "motif_min_sim": float(ds.motif_min_sim),
                        "use_prev_cont": bool(ds.use_motif_v3_prev_cont),
                        "use_rhythm_context": bool(ds.use_motif_v3_rhythm_context),
                        "cf_np": mp["cf_np"],
                        "ct_np": mp["ct_np"],
                        "cv_np": mp["cv_np"],
                    }
                )
            member_v3_gidx.append(vg_idx)
        else:
            member_v3_gidx.append(None)

    need_legal_mask = bool(meta_stacker is not None or enforce_validity)
    need_crossed_mask = bool(meta_stacker is not None or crossover_penalty > 0.0)
    legal_np = np.ones((b_cnt, constants.N_ARROW_CLASSES), dtype=bool)
    crossed_full_np = np.zeros((b_cnt, constants.N_ARROW_CLASSES), dtype=np.float32)

    fused_runner: _FusedEnsembleStepRunner | None = None
    used_fused_hit = False
    member_static_inputs: list[dict[str, Any]] = []
    aux_dims_by_grp = tuple(int(g["aux_step_np"].shape[-1]) for g in aux_groups)
    v3_specs_by_grp = tuple(
        (int(g["cf_np"].shape[2]), int(g["cf_np"].shape[3])) for g in v3_groups
    )

    if compile_step and device.type == "cuda" and m_cnt > 1:
        fused_rkey = (
            b_cnt,
            bucket_len,
            tuple(id(m) for m, _ in loaded_models),
            id(meta_stacker) if meta_stacker is not None else 0,
            tuple(float(w) for w in weights),
            str(blend_mode),
            amp_dtype,
            aux_dims_by_grp,
            v3_specs_by_grp,
            tuple(member_aux_gidx),
            tuple(member_v3_gidx),
            bool(compile_step_inductor),
        )
        cached_fused = _FUSED_ENSEMBLE_RUNNER_CACHE.get(fused_rkey)
        if cached_fused is not None:
            stream_ok = True
            for mi, mp in enumerate(member_prepared):
                ms = _prefill_member_gpu_inputs(
                    mp,
                    b_cnt=b_cnt,
                    max_n=max_n,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                )
                fresh_m = _init_member_cache_padded(
                    ms["model"],
                    ms["ds"],
                    ms["mc"],
                    batch_size=b_cnt,
                    bucket_len=bucket_len,
                    valid_pad_t=ms["valid_pad_t"],
                    aux_pad_t=ms["aux_pad_t"],
                    pre_audio_ctx=ms["pre_audio_ctx"],
                    pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                    ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                    ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    static_cache=False,
                )
                ok_m = _copy_static_song_cache_inputs(
                    cached_fused.member_caches[mi], fresh_m, batch_size=b_cnt
                )
                del fresh_m, ms
                _trim_cuda_prefill_pool_if_high(device)
                if not ok_m:
                    stream_ok = False
                    break
            if stream_ok:
                if cached_fused.meta_hidden_buf is not None:
                    cached_fused.meta_hidden_buf.zero_()
                fused_runner = cached_fused
                used_fused_hit = True
                _STATIC_STEP_RUNNER_STATS["hits"] += m_cnt
            else:
                _FUSED_ENSEMBLE_RUNNER_CACHE.clear()
                gc.collect()
                torch.cuda.empty_cache()

        if fused_runner is None:
            _evict_stale_fused_runners(fused_rkey, loaded_models, device=device)
            _guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            for mp in member_prepared:
                member_static_inputs.append(
                    _prefill_member_gpu_inputs(
                        mp,
                        b_cnt=b_cnt,
                        max_n=max_n,
                        bucket_len=bucket_len,
                        device=device,
                        amp_dtype=amp_dtype,
                        act_dtype=act_dtype,
                    )
                )
                _trim_cuda_prefill_pool_if_high(device)
            try:
                fresh_caches_list = [
                    _init_member_cache_padded(
                        ms["model"],
                        ms["ds"],
                        ms["mc"],
                        batch_size=b_cnt,
                        bucket_len=bucket_len,
                        valid_pad_t=ms["valid_pad_t"],
                        aux_pad_t=ms["aux_pad_t"],
                        pre_audio_ctx=ms["pre_audio_ctx"],
                        pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                        ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                        ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                        device=device,
                        amp_dtype=amp_dtype,
                        act_dtype=act_dtype,
                        static_cache=True,
                    )
                    for ms in member_static_inputs
                ]
                fused_runner = _FusedEnsembleStepRunner(
                    models_list=[ms["model"] for ms in member_static_inputs],
                    member_caches=fresh_caches_list,
                    member_aux_gidx=member_aux_gidx,
                    member_v3_gidx=member_v3_gidx,
                    aux_dims_by_grp=aux_dims_by_grp,
                    v3_specs_by_grp=v3_specs_by_grp,
                    weights=weights,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    tail_dim=int(cpu_tail_np.shape[1]),
                    batch_size=b_cnt,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    use_compile=bool(compile_step_inductor),
                    compile_member_mask=None,
                )
                _FUSED_ENSEMBLE_RUNNER_CACHE[fused_rkey] = fused_runner
                _STATIC_STEP_RUNNER_STATS["captures"] += m_cnt
                del fresh_caches_list
                member_static_inputs.clear()
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"Fused ensemble CUDAGraph setup failed; falling back to per-member runners: {exc}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _FUSED_ENSEMBLE_RUNNER_CACHE.clear()
                fused_runner = None
    else:
        if compile_step and device.type == "cuda":
            _evict_stale_fused_runners(None, loaded_models, device=device)
            _evict_stale_static_runners(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            _guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
        for mp in member_prepared:
            member_static_inputs.append(
                _prefill_member_gpu_inputs(
                    mp,
                    b_cnt=b_cnt,
                    max_n=max_n,
                    bucket_len=bucket_len,
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                )
            )
            _trim_cuda_prefill_pool_if_high(device)

    if fused_runner is None:
        if compile_step and device.type == "cuda" and m_cnt > 1:
            _evict_stale_fused_runners(None, loaded_models, device=device)
            _evict_stale_static_runners(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
            _guard_cuda_vram_headroom(
                loaded_models, b_cnt=b_cnt, bucket_len=bucket_len, device=device
            )
        for ms, mp in zip(member_static_inputs, member_prepared, strict=True):
            mdl_m = ms["model"]
            ds_m = ms["ds"]
            mc_m = ms["mc"]
            runner_m: _StaticMemberStepRunner | None = None
            dyn_cache_m: dict[str, Any] | None = None
            if compile_step and device.type == "cuda":
                try:
                    use_compile_member = True
                    cand_rkey = (
                        b_cnt,
                        bucket_len,
                        amp_dtype,
                        ms["include_motif_v3"],
                        ms["cand_slots"] if ms["include_motif_v3"] else 0,
                        ms["cand_dim"] if ms["include_motif_v3"] else 0,
                        use_compile_member,
                        int(ds_m.context_len),
                    )
                    per_model_cache = _STATIC_STEP_RUNNER_CACHE.get(mdl_m)
                    if per_model_cache is None:
                        per_model_cache = {}
                        _STATIC_STEP_RUNNER_CACHE[mdl_m] = per_model_cache
                    cached_runner = per_model_cache.get(cand_rkey)
                    if cached_runner is not None:
                        fresh_inputs = _init_member_cache_padded(
                            mdl_m,
                            ds_m,
                            mc_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            valid_pad_t=ms["valid_pad_t"],
                            aux_pad_t=ms["aux_pad_t"],
                            pre_audio_ctx=ms["pre_audio_ctx"],
                            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                            ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                            ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
                            static_cache=False,
                        )
                        if cached_runner.reset_for_song(fresh_inputs):
                            runner_m = cached_runner
                            _STATIC_STEP_RUNNER_STATS["hits"] += 1
                    if runner_m is None:
                        if any(k != cand_rkey for k in per_model_cache):
                            per_model_cache.clear()
                        fresh_cache = _init_member_cache_padded(
                            mdl_m,
                            ds_m,
                            mc_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            valid_pad_t=ms["valid_pad_t"],
                            aux_pad_t=ms["aux_pad_t"],
                            pre_audio_ctx=ms["pre_audio_ctx"],
                            pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                            ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                            ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
                            static_cache=True,
                        )
                        runner_m = _StaticMemberStepRunner(
                            mdl_m,
                            batch_size=b_cnt,
                            bucket_len=bucket_len,
                            device=device,
                            amp_dtype=amp_dtype,
                            act_dtype=act_dtype,
                            aux_dim=ds_m.aux_dim,
                            include_motif_v3=ms["include_motif_v3"],
                            cand_slots=ms["cand_slots"],
                            cand_dim=ms["cand_dim"],
                            init_cache=fresh_cache,
                            use_compile=use_compile_member,
                        )
                        per_model_cache[cand_rkey] = runner_m
                        _STATIC_STEP_RUNNER_STATS["captures"] += 1
                except Exception as exc:  # noqa: BLE001
                    warnings.warn(
                        f"CUDAGraph step runner setup failed for {type(mdl_m).__name__}; "
                        f"falling back to eager static decoding: {exc}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    runner_m = None
            if runner_m is None:
                dyn_cache_m = _init_member_cache_padded(
                    mdl_m,
                    ds_m,
                    mc_m,
                    batch_size=b_cnt,
                    bucket_len=max_n,
                    valid_pad_t=ms["valid_pad_t"][:, :max_n],
                    aux_pad_t=ms["aux_pad_t"],
                    pre_audio_ctx=ms["pre_audio_ctx"],
                    pre_biaudio_ctx=ms["pre_biaudio_ctx"],
                    ddc_pre_step_mert=ms["ddc_pre_step_mert"],
                    ddcl_pre_audio_feats=ms["ddcl_pre_audio_feats"],
                    device=device,
                    amp_dtype=amp_dtype,
                    act_dtype=act_dtype,
                    static_cache=False,
                )
            mp["runner"] = runner_m
            mp["dyn_cache"] = dyn_cache_m

    member_static_inputs.clear()
    for t in range(max_n):
        active_mask = t < n_steps_arr
        is_last_arr = np.asarray(n_steps_arr - 1 == t, dtype=bool)
        prev_tok_step_np = np.where(
            active_mask[:, None], prev_tok_np, constants.BLANK_TOKEN_ID
        )

        rec_feats_b = (
            [
                hold_state.panel_recency_features(
                    last_active_mat[b], has_active_mat[b], float(beats_pad[b, t])
                )
                if active_mask[b]
                else None
                for b in range(real_b_cnt)
            ]
            if need_any_rec
            else None
        )
        foot_feats_b = (
            [
                hold_state.foot_stance_features(foot_states[b])
                if active_mask[b]
                else None
                for b in range(real_b_cnt)
            ]
            if need_any_foot
            else None
        )

        aux_np_by_grp: list[np.ndarray] = []
        for grp in aux_groups:
            aux_step_np = grp["aux_step_np"]
            aux_bases_b = grp["aux_bases_b"]
            hold_sl = grp["hold_sl"]
            rec_sl = grp["rec_sl"]
            mot_sl = grp["mot_sl"]
            foot_sl = grp["foot_sl"]
            m_idxs = grp["motif_idxs"]
            mot_sim = grp["motif_min_sim"]
            mot_ver = grp["motif_version"]
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    aux_step_np[b, 0].fill(0.0)
                    continue
                row = aux_step_np[b, 0]
                row[:] = aux_bases_b[b][t]
                if hold_sl is not None:
                    row[hold_sl[0] : hold_sl[1]] = holding_mat[b]
                if rec_sl is not None and rec_feats_b is not None:
                    rf = rec_feats_b[b]
                    assert rf is not None
                    row[rec_sl[0] : rec_sl[1]] = rf
                if mot_sl is not None:
                    m_idx = m_idxs[b]
                    if m_idx is not None:
                        row[mot_sl[0] : mot_sl[1]] = motif.motif_features_for_step(
                            t,
                            generated_lists[b],
                            m_idx,
                            min_sim=mot_sim,
                            version=mot_ver,
                        )
                if foot_sl is not None and foot_feats_b is not None:
                    ff = foot_feats_b[b]
                    assert ff is not None
                    row[foot_sl[0] : foot_sl[1]] = ff
            aux_np_by_grp.append(aux_step_np)

        v3_np_by_grp: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for grp in v3_groups:
            cf_np = grp["cf_np"]
            ct_np = grp["ct_np"]
            cv_np = grp["cv_np"]
            m_idxs = grp["motif_idxs"]
            mot_sim = grp["motif_min_sim"]
            use_pc = grp["use_prev_cont"]
            use_rc = grp["use_rhythm_context"]
            cv_np[:real_b_cnt].fill(False)
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    continue
                m_idx = m_idxs[b]
                if m_idx is not None:
                    cf_np[b, 0], ct_np[b, 0], cv_np[b, 0] = (
                        motif.motif_v3_candidates_for_step(
                            t,
                            generated_lists[b],
                            m_idx,
                            min_sim=mot_sim,
                            include_prev_cont=use_pc,
                            include_rhythm_context=use_rc,
                            beats=ref_charts[b].beats,
                            consec_du=consec_du_hists[b],
                        )
                    )
            v3_np_by_grp.append((cf_np, ct_np, cv_np))

        if need_legal_mask or need_crossed_mask:
            for b in range(real_b_cnt):
                if not active_mask[b]:
                    if need_legal_mask:
                        legal_np[b].fill(True)
                    if need_crossed_mask:
                        crossed_full_np[b].fill(0.0)
                    continue
                if need_legal_mask:
                    legal_np[b] = hold_state.valid_action_mask(
                        holding_mat[b], is_last_step=bool(is_last_arr[b])
                    )
                if need_crossed_mask:
                    meta_stacker_mod.fill_step_crossed_row(
                        crossed_full_np[b],
                        foot_states[b],
                        float(beats_pad[b, t]),
                        float(times_pad[b, t]),
                    )

        if fused_runner is not None:
            if meta_stacker is not None:
                cpu_tail_np[:real_b_cnt, 0] = np.where(
                    n_steps_gt1, float(t) / n_steps_denom, 0.0
                )
                cpu_tail_np[:, 1] = db_prev_norm_pad[:, t]
                cpu_tail_np[:, 2] = db_next_norm_pad[:, t]
                cpu_tail_np[:real_b_cnt, 3 : 3 + constants.N_PANELS] = holding_mat[
                    :real_b_cnt
                ]
            ens_logits_t = fused_runner.run_step(
                t,
                prev_tok_step_np,
                aux_np_by_grp,
                v3_np_by_grp,
                legal_np=legal_np,
                crossed_np=crossed_full_np,
                tail_np=cpu_tail_np,
            )
            diag_logits_src = fused_runner.logits_stack
        else:
            prev_tok_t = torch.from_numpy(prev_tok_step_np).to(device)
            aux_t_by_grp = [
                torch.from_numpy(arr).to(device=device, dtype=act_dtype)
                for arr in aux_np_by_grp
            ]
            v3_t_by_grp = [
                (
                    torch.from_numpy(cf_arr).to(device=device, dtype=act_dtype),
                    torch.from_numpy(ct_arr).to(device),
                    torch.from_numpy(cv_arr).to(device),
                )
                for cf_arr, ct_arr, cv_arr in v3_np_by_grp
            ]

            for mi, mp in enumerate(member_prepared):
                aux_t = aux_t_by_grp[member_aux_gidx[mi]]
                vg_idx = member_v3_gidx[mi]
                if vg_idx is not None:
                    cf_t, ct_t, cv_t = v3_t_by_grp[vg_idx]
                else:
                    cf_t = ct_t = cv_t = None

                runner = mp["runner"]
                if runner is not None:
                    step_l = runner.run_step(
                        t, prev_tok_t, aux_t, cf_t=cf_t, ct_t=ct_t, cv_t=cv_t
                    )
                else:
                    dyn_c = mp["dyn_cache"]
                    assert dyn_c is not None
                    skw: dict[str, Any] = {"step_idx": t}
                    if cf_t is not None:
                        skw["motif_cand_feats"] = cf_t
                        skw["motif_cand_targets"] = ct_t
                        skw["motif_cand_valid"] = cv_t
                    with runtime.autocast_context(device, amp_dtype):
                        out, next_c = cast(Any, mp["model"]).forward_step(
                            prev_tok_t, aux_t, dyn_c, **skw
                        )
                    mp["dyn_cache"] = next_c
                    out_l = out["logits"]
                    step_l = out_l[:, -1] if out_l.ndim == 3 else out_l
                logits_stack[:, mi, :].copy_(
                    step_l if step_l.dtype == torch.float32 else step_l.float()
                )

            if meta_stacker is not None:
                progress_arr = np.where(
                    n_steps_arr > 1,
                    float(t) / np.maximum(1, n_steps_arr - 1),
                    0.0,
                ).astype(np.float32)
                cpu_tail_np[:real_b_cnt, 0] = np.where(
                    n_steps_gt1, float(t) / n_steps_denom, 0.0
                )
                cpu_tail_np[:, 1] = db_prev_norm_pad[:, t]
                cpu_tail_np[:, 2] = db_next_norm_pad[:, t]
                cpu_tail_np[:real_b_cnt, 3 : 3 + constants.N_PANELS] = holding_mat[
                    :real_b_cnt
                ]
                ens_logits_t, meta_hidden = meta_stacker.refine_step_logits_batched(
                    logits_stack,
                    weights=weights,
                    holding=holding_mat,
                    is_last_step=is_last_arr,
                    progress=progress_arr,
                    delta_beat_prev=db_prev_pad[:, t],
                    delta_beat_next=db_next_pad[:, t],
                    diff_onehot=diff_onehot,
                    foot_states=foot_states,
                    step_beats=beats_pad[:, t],
                    step_times_sec=times_pad[:, t],
                    hidden=meta_hidden,
                    precomputed_legal_np=legal_np,
                    precomputed_crossed_np=crossed_full_np,
                    precomputed_tail_np=cpu_tail_np,
                )
            elif blend_mode == "logits":
                ens_logits_t = torch.sum(logits_stack * weights_t, dim=1)
            else:
                probs_m = torch.softmax(logits_stack, dim=-1)
                blended_p = torch.sum(probs_m * weights_t, dim=1).clamp(min=1e-12)
                ens_logits_t = torch.log(blended_p)
            diag_logits_src = logits_stack

        if t % 64 == 0 and t < diag_n_steps:
            diag_row = diag_logits_src[diag_b_idx]
            tops_row = diag_row.argmax(dim=-1).tolist()
            stds_row = diag_row.std(dim=-1).tolist()
            for mi_d, (top_v, std_v) in enumerate(zip(tops_row, stds_row, strict=True)):
                diag_member_tops[mi_d].append(int(top_v))
                diag_member_stds[mi_d].append(float(std_v))

        ens_logits_np = ens_logits_t.float().detach().cpu().numpy()
        if not np.isfinite(ens_logits_np[:real_b_cnt]).all():
            if not reported_ens_nonfinite:
                reported_ens_nonfinite = True
                _STATIC_STEP_RUNNER_STATS["nonfinite_events"] += 1
                print(
                    f"[NUMERICAL WARNING] non-finite ens_logits_t "
                    f"(meta_stacker={meta_stacker is not None}) at t={t} "
                    f"(B={b_cnt}, L={bucket_len})",
                    flush=True,
                )
                bad_rows = [
                    b
                    for b in range(real_b_cnt)
                    if not np.isfinite(ens_logits_np[b]).all()
                ]
                tail_ok = bool(np.isfinite(cpu_tail_np[:real_b_cnt]).all())
                crossed_ok = bool(np.isfinite(crossed_full_np[:real_b_cnt]).all())
                logits_ok = bool(
                    torch.isfinite(diag_logits_src[:real_b_cnt]).all().item()
                )
                hid_ok = (
                    bool(torch.isfinite(fused_runner.meta_hidden_buf).all().item())
                    if (
                        fused_runner is not None
                        and fused_runner.meta_hidden_buf is not None
                    )
                    else True
                )
                eager_ok: bool | None = None
                if (
                    meta_stacker is not None
                    and fused_runner is not None
                    and meta_stacker._gpu_weights_t is not None
                    and meta_stacker._gpu_note_kind_onehot is not None
                    and meta_stacker._gpu_active_panel_frac is not None
                    and meta_stacker._gpu_rank_norm is not None
                    and fused_runner.legal_buf is not None
                    and fused_runner.crossed_buf is not None
                    and fused_runner.tail_buf is not None
                    and fused_runner.meta_hidden_buf is not None
                ):
                    eager_out, _ = meta_stacker._refine_step_logits_from_gpu_inputs(
                        fused_runner.logits_stack,
                        w_t=meta_stacker._gpu_weights_t,
                        nk_onehot=meta_stacker._gpu_note_kind_onehot,
                        act_frac=meta_stacker._gpu_active_panel_frac,
                        rank_norm=meta_stacker._gpu_rank_norm,
                        legal_t=fused_runner.legal_buf,
                        crossed_full=fused_runner.crossed_buf,
                        cpu_tail_t=fused_runner.tail_buf,
                        hidden_t=torch.zeros_like(fused_runner.meta_hidden_buf),
                    )
                    eager_ok = bool(torch.isfinite(eager_out[:real_b_cnt]).all().item())
                print(
                    f"[NUMERICAL DIAG] bad_rows={bad_rows} tail_ok={tail_ok} "
                    f"crossed_ok={crossed_ok} logits_ok={logits_ok} hid_ok={hid_ok} "
                    f"eager_ok={eager_ok} hit={used_fused_hit} "
                    f"compile={bool(compile_step_inductor)}",
                    flush=True,
                )
            for mi_chk, mp_chk in enumerate(member_prepared):
                if mi_chk in reported_nonfinite_members:
                    continue
                if not torch.isfinite(diag_logits_src[:, mi_chk, :]).all():
                    reported_nonfinite_members.add(mi_chk)
                    mode_tag = (
                        "fused"
                        if fused_runner is not None
                        else ("graph" if mp_chk["runner"] is not None else "dyn")
                    )
                    print(
                        f"[NUMERICAL WARNING] non-finite logits from member {mi_chk} "
                        f"({type(mp_chk['model']).__name__}) at t={t} "
                        f"(B={b_cnt}, L={bucket_len}, mode={mode_tag})",
                        flush=True,
                    )

        for b in range(real_b_cnt):
            if not active_mask[b]:
                continue
            ch = ref_charts[b]
            row_logits = ens_logits_np[b]
            rc = rate_ctrls[b]
            if rc is not None:
                row_logits = rc.apply(
                    row_logits,
                    holding=holding_mat[b],
                    delta_beat_next=float(ch.delta_beat_next[t]),
                )
            code = _finalize_step_choice(
                row_logits,
                generated=generated_lists[b],
                holding=holding_mat[b],
                is_last_step=bool(is_last_arr[b]),
                rng=rngs[b],
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                beats=ch.beats,
                t_idx=t,
                hold_chain_penalty=hold_chain_penalty,
                foot_state=foot_states[b],
                times_sec=ch.times_sec,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                precomputed_legal_mask=legal_np[b] if enforce_validity else None,
                precomputed_crossed_mask=crossed_full_np[b]
                if crossover_penalty > 0.0
                else None,
            )
            generated_lists[b].append(code)
            prev_tok_np[b, 0] = code
            if rc is not None:
                rc.update(code)
            consec_du_hists[b].append(
                motif.update_consec_du(consec_du_hists[b][-1], code)
            )
            holding_mat[b] = hold_state.update_hold_state(holding_mat[b], code)
            last_active_mat[b], has_active_mat[b] = (
                hold_state.update_panel_recency_state(
                    last_active_mat[b],
                    has_active_mat[b],
                    code,
                    float(ch.beats[t]),
                )
            )
            foot_states[b] = hold_state.update_foot_stance_state(
                foot_states[b],
                code,
                float(ch.beats[t]),
                float(ch.times_sec[t]),
            )

    for b, orig_i in enumerate(real_nonempty):
        results[orig_i] = np.asarray(generated_lists[b], dtype=np.int64)
    for orig_i in real_nonempty:
        cand_codes = results[orig_i]
        if cand_codes is None or cand_codes.size < 50:
            continue
        uniq_n = int(np.unique(cand_codes).size)
        run_n = _max_identical_run(cand_codes)
        if uniq_n <= 2 or run_n >= 40:
            _log_ensemble_collapse_diagnostic(
                codes=cand_codes,
                max_run=run_n,
                ens_nonfinite=reported_ens_nonfinite,
                member_prepared=member_prepared,
                diag_member_tops=diag_member_tops,
                diag_member_stds=diag_member_stds,
                fused=(fused_runner is not None),
            )
            break
    return [
        r if r is not None else np.zeros(0, dtype=np.int64)
        for r in results[:real_n_total]
    ]


@torch.inference_mode()
def generate_chart_ensemble_autoregressive(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    chart_variants: Sequence[datasets.SelectionChart],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
    compile_step: bool = False,
) -> np.ndarray:
    """Autoregressively decode one chart with a weighted multi-model ensemble.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        chart_variants: Aligned :class:`SelectionChart` instances per model.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax when True; nucleus sampling otherwise.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve unclipped note-kind marginals before
            applying ``top_p`` within each kind during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes.
        enforce_validity: Enforce 4-panel StepMania hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seed: Sampling RNG seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.
        meta_stacker: Optional trained :class:`CausalEnsembleMetaStacker` that
            replaces ``blend_selection_logits`` with causal Top-K residual
            refinement per step.

    Returns:
        Generated int64 arrow codes of shape ``(N,)``.

    Raises:
        ValueError: If ``meta_stacker`` expects a different number of models.
    """
    cache_mode = _validate_freerun_cache_mode(freerun_cache_mode)
    if meta_stacker is not None and meta_stacker.n_models != len(loaded_models):
        raise ValueError(
            f"meta_stacker expects {meta_stacker.n_models} models, "
            f"got {len(loaded_models)}"
        )
    if compile_step and cache_mode == "auto":
        return generate_charts_ensemble_autoregressive_batched(
            loaded_models,
            [chart_variants],
            weights,
            blend_mode=blend_mode,
            device=device,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            seeds=[seed],
            precision=precision,
            freerun_cache_mode=cache_mode,
            note_kind_rate_control=note_kind_rate_control,
            meta_stacker=meta_stacker,
            compile_step=True,
        )[0]
    ref_chart = chart_variants[0]
    n = ref_chart.n_steps
    if n == 0:
        return np.zeros(0, dtype=np.int64)

    states = [
        _init_ensemble_member_state(
            mdl,
            exp,
            ch,
            device=device,
            precision=precision,
            freerun_cache_mode=cache_mode,
        )
        for (mdl, exp), ch in zip(loaded_models, chart_variants, strict=True)
    ]
    rng = np.random.default_rng(int(seed))
    rate_ctrl = (
        _NoteKindRateController.for_difficulty(ref_chart.difficulty)
        if (note_kind_rate_control and not greedy)
        else None
    )
    generated: list[int] = []
    holding = np.zeros((constants.N_PANELS,), dtype=np.float32)
    last_active_beat = np.zeros((constants.N_PANELS,), dtype=np.float64)
    has_active = np.zeros((constants.N_PANELS,), dtype=bool)
    foot_state = hold_state.FootStanceState()
    meta_hidden: torch.Tensor | None = None

    for t in range(n):
        step_logits = [
            _step_ensemble_member_logits(
                st,
                t,
                generated=generated,
                holding=holding,
                last_active_beat=last_active_beat,
                has_active=has_active,
                device=device,
                foot_state=foot_state,
            )
            for st in states
        ]
        if meta_stacker is not None:
            progress = float(t) / float(max(1, n - 1)) if n > 1 else 0.0
            ens_logits, meta_hidden = meta_stacker.refine_step_logits(
                step_logits,
                weights=weights,
                holding=holding,
                is_last_step=(t == n - 1),
                progress=progress,
                delta_beat_prev=float(ref_chart.delta_beat_prev[t]),
                delta_beat_next=float(ref_chart.delta_beat_next[t]),
                difficulty=ref_chart.difficulty,
                foot_state=foot_state,
                step_beat=float(ref_chart.beats[t]),
                step_time_sec=float(ref_chart.times_sec[t]),
                hidden=meta_hidden,
                device=device,
            )
        else:
            ens_logits = blend_selection_logits(step_logits, weights, mode=blend_mode)
        if rate_ctrl is not None:
            ens_logits = rate_ctrl.apply(
                ens_logits,
                holding=holding,
                delta_beat_next=float(ref_chart.delta_beat_next[t]),
            )
        code = _finalize_step_choice(
            ens_logits,
            generated=generated,
            holding=holding,
            is_last_step=(t == n - 1),
            rng=rng,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            beats=ref_chart.beats,
            t_idx=t,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=foot_state,
            times_sec=ref_chart.times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
        )
        generated.append(code)
        if rate_ctrl is not None:
            rate_ctrl.update(code)
        holding = hold_state.update_hold_state(holding, code)
        last_active_beat, has_active = hold_state.update_panel_recency_state(
            last_active_beat, has_active, code, float(ref_chart.beats[t])
        )
        foot_state = hold_state.update_foot_stance_state(
            foot_state, code, float(ref_chart.beats[t]), float(ref_chart.times_sec[t])
        )
    return np.asarray(generated, dtype=np.int64)


@dataclasses.dataclass
class _FreeRunChartState:
    """Mutable per-chart state during batched autoregressive free-run decoding."""

    orig_idx: int
    chart: datasets.SelectionChart
    n_steps: int
    aux_base: np.ndarray
    step_audio_full: np.ndarray | None
    motif_idx: motif.CausalMotifIndex | None
    holding: np.ndarray
    last_active_beat: np.ndarray
    has_active: np.ndarray
    foot_state: hold_state.FootStanceState
    generated: list[int]
    rng: np.random.Generator
    aux_hist: np.ndarray
    cand_feats_hist: np.ndarray | None
    cand_targets_hist: np.ndarray | None
    cand_valid_hist: np.ndarray | None
    ddcl_future_rhythm: np.ndarray | None = None
    rate_ctrl: _NoteKindRateController | None = None


def _prepare_freerun_chart_state(
    orig_idx: int,
    chart: datasets.SelectionChart,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    use_step_audio: bool,
    use_ddc_step_mert: bool,
    include_motif_v3: bool,
    motif_v3_k: int,
    cand_slots: int,
    cand_dim: int,
    seed: int,
    exact_seed: int | None = None,
    note_kind_rate_control: bool = False,
) -> _FreeRunChartState:
    """Build per-chart non-autoregressive caches and initial causal AR state."""
    n = chart.n_steps
    aux_base = datasets.build_aux_features(chart, ds, mirror_mode=0)
    step_audio_full: np.ndarray | None = None
    if use_step_audio:
        if (
            (
                mc.model_type in constants.DDCL_MODEL_TYPES
                and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            )
            or use_ddc_step_mert
            or _should_pool_seq_mert(mc, ds)
        ):
            step_audio_full = chart.get_ddcl_mert_pooled(radius=ds.audio_radius)
        else:
            song_audio = chart.load_song_audio()
            assert song_audio is not None
            step_audio_full = datasets.gather_step_audio_windows(
                song_audio, chart.times_sec, radius=ds.audio_radius
            )
    motif_idx = (
        chart.get_motif_index(
            min_lag_beats=ds.motif_min_lag_beats,
            min_sim=ds.motif_min_sim,
            top_k=motif_v3_k if include_motif_v3 else ds.active_motif_top_k,
            fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
        )
        if (ds.motif_slice is not None or include_motif_v3)
        else None
    )
    ddcl_fr: np.ndarray | None = None
    if mc.model_type in constants.DDCL_MODEL_TYPES and mc.use_ddcl_future_rhythm:
        ddcl_fr = datasets.build_ddcl_future_rhythm(
            chart, np.arange(n, dtype=np.int64), int(ds.ddcl_audio_steps)
        )
    return _FreeRunChartState(
        orig_idx=orig_idx,
        chart=chart,
        n_steps=n,
        aux_base=aux_base,
        step_audio_full=step_audio_full,
        motif_idx=motif_idx,
        holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
        last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
        has_active=np.zeros((constants.N_PANELS,), dtype=bool),
        foot_state=hold_state.FootStanceState(),
        generated=[],
        rng=np.random.default_rng(
            int(exact_seed) if exact_seed is not None else (int(seed) + orig_idx)
        ),
        aux_hist=np.zeros((n, ds.aux_dim), dtype=np.float32),
        cand_feats_hist=(
            np.zeros((n, cand_slots, cand_dim), dtype=np.float32)
            if include_motif_v3
            else None
        ),
        cand_targets_hist=(
            np.zeros((n, cand_slots, 4), dtype=np.int64) if include_motif_v3 else None
        ),
        cand_valid_hist=(
            np.zeros((n, cand_slots), dtype=bool) if include_motif_v3 else None
        ),
        ddcl_future_rhythm=ddcl_fr,
        rate_ctrl=(
            _NoteKindRateController.for_difficulty(chart.difficulty)
            if note_kind_rate_control
            else None
        ),
    )


def _step_freerun_aux_and_cands(
    st: _FreeRunChartState,
    t_idx: int,
    ds: config.SelectionDatasetConfig,
    *,
    include_motif_v3: bool,
) -> np.ndarray:
    """Populate causal aux row and Motif v3 candidates for ``st`` at ``t_idx``."""
    row = st.aux_base[t_idx].copy()
    hold_sl = ds.hold_state_slice
    recency_sl = ds.panel_recency_slice
    motif_sl = ds.motif_slice
    foot_sl = ds.foot_stance_slice
    if hold_sl is not None:
        row[hold_sl[0] : hold_sl[1]] = st.holding
    if recency_sl is not None:
        row[recency_sl[0] : recency_sl[1]] = hold_state.panel_recency_features(
            st.last_active_beat, st.has_active, float(st.chart.beats[t_idx])
        )
    if motif_sl is not None and st.motif_idx is not None:
        row[motif_sl[0] : motif_sl[1]] = motif.motif_features_for_step(
            t_idx,
            st.generated,
            st.motif_idx,
            min_sim=ds.motif_min_sim,
            version=ds.motif_version,
        )
    if foot_sl is not None:
        row[foot_sl[0] : foot_sl[1]] = hold_state.foot_stance_features(st.foot_state)
    st.aux_hist[t_idx] = row

    if (
        include_motif_v3
        and st.motif_idx is not None
        and st.cand_feats_hist is not None
        and st.cand_targets_hist is not None
        and st.cand_valid_hist is not None
    ):
        cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
            t_idx,
            st.generated,
            st.motif_idx,
            min_sim=ds.motif_min_sim,
            include_prev_cont=ds.use_motif_v3_prev_cont,
            include_rhythm_context=ds.use_motif_v3_rhythm_context,
            beats=st.chart.beats,
        )
        st.cand_feats_hist[t_idx] = cf_s
        st.cand_targets_hist[t_idx] = ct_s
        st.cand_valid_hist[t_idx] = cv_s
    return row


def _advance_freerun_state(st: _FreeRunChartState, code: int, t_idx: int) -> None:
    """Append generated ``code`` and update causal hold/recency/stance state."""
    st.generated.append(code)
    st.holding = hold_state.update_hold_state(st.holding, code)
    st.last_active_beat, st.has_active = hold_state.update_panel_recency_state(
        st.last_active_beat, st.has_active, code, float(st.chart.beats[t_idx])
    )
    st.foot_state = hold_state.update_foot_stance_state(
        st.foot_state,
        code,
        float(st.chart.beats[t_idx]),
        float(st.chart.times_sec[t_idx]),
    )
    if st.rate_ctrl is not None:
        st.rate_ctrl.update(code)


def _freerun_motif_cand_kwargs(
    mb: list[_FreeRunChartState],
    active_b: int,
    t_idx: int,
    *,
    device: torch.device,
    keep_time_dim: bool,
) -> dict[str, torch.Tensor]:
    """Gather and stack step ``t_idx`` Motif v3 candidate tensors for ``mb[:active_b]``."""
    feats: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    valids: list[np.ndarray] = []
    for st in mb[:active_b]:
        assert (
            st.cand_feats_hist is not None
            and st.cand_targets_hist is not None
            and st.cand_valid_hist is not None
        )
        sl = slice(t_idx, t_idx + 1) if keep_time_dim else t_idx
        feats.append(st.cand_feats_hist[sl])
        targets.append(st.cand_targets_hist[sl])
        valids.append(st.cand_valid_hist[sl])
    return {
        "motif_cand_feats": torch.from_numpy(np.stack(feats, axis=0)).to(device),
        "motif_cand_targets": torch.from_numpy(np.stack(targets, axis=0)).to(device),
        "motif_cand_valid": torch.from_numpy(np.stack(valids, axis=0)).to(device),
    }


def _commit_freerun_step_choices(
    mb: list[_FreeRunChartState],
    logits_np: np.ndarray,
    active_b: int,
    t_idx: int,
    *,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    prev_hist: np.ndarray | None = None,
    prev_tokens: np.ndarray | None = None,
) -> None:
    """Select tokens, advance causal chart state, and record history at ``t_idx``."""
    for b in range(active_b):
        st = mb[b]
        step_logits = logits_np[b]
        if st.rate_ctrl is not None and not greedy:
            step_logits = st.rate_ctrl.apply(
                step_logits,
                holding=st.holding,
                delta_beat_next=float(st.chart.delta_beat_next[t_idx]),
            )
        code = _finalize_step_choice(
            step_logits,
            generated=st.generated,
            holding=st.holding,
            is_last_step=(t_idx == st.n_steps - 1),
            rng=st.rng,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            beats=st.chart.beats,
            t_idx=t_idx,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=st.foot_state,
            times_sec=st.chart.times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
        )
        _advance_freerun_state(st, code, t_idx)
        if prev_hist is not None:
            prev_hist[b, t_idx + 1] = code
        if prev_tokens is not None:
            prev_tokens[b] = code


def _decode_freerun_ddc_batch(
    model: nn.Module,
    mb: list[_FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_ddc_step_mert: bool,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of DDC charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    has_mixed = mb[-1].n_steps < max_n
    valid_pad = np.zeros((b_cnt, max_n), dtype=bool)
    for b, st in enumerate(mb):
        valid_pad[b, : st.n_steps] = True
    valid_t = torch.from_numpy(valid_pad).to(device) if has_mixed else None

    step_mert_t: torch.Tensor | None = None
    if use_ddc_step_mert and mb[0].step_audio_full is not None:
        m_shape = mb[0].step_audio_full.shape[1:]
        mert_pad = np.zeros((b_cnt, max_n, *m_shape), dtype=mb[0].step_audio_full.dtype)
        for b, st in enumerate(mb):
            assert st.step_audio_full is not None
            mert_pad[b, : st.n_steps] = st.step_audio_full
        step_mert_t = _to_audio_tensor(mert_pad, device, amp_dtype)

    pre_step_mert: torch.Tensor | None = None
    if (
        freerun_cache_mode != "off"
        and step_mert_t is not None
        and hasattr(model, "encode_step_mert")
    ):
        with runtime.autocast_context(device, amp_dtype):
            pre_step_mert = cast(Any, model).encode_step_mert(
                step_mert_t, torch.float32
            )

    pre_biaudio_ddc: torch.Tensor | None = None
    if mc.use_biaudio_encoder and isinstance(model, models.DdcSelectionModel):
        aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
        for b, st in enumerate(mb):
            aux_pad[b, : st.n_steps] = st.aux_base
        with runtime.autocast_context(device, amp_dtype):
            if pre_step_mert is not None:
                pre_biaudio_ddc = model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device),
                    step_mert_emb=pre_step_mert,
                    valid_mask=valid_t,
                )
            else:
                pre_biaudio_ddc = model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device),
                    step_audio=step_mert_t,
                    valid_mask=valid_t,
                )

    hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    mem_state: tuple[torch.Tensor, ...] | None = None
    prev_tokens = np.full((b_cnt,), constants.START_TOKEN_ID, dtype=np.int64)
    aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        if hidden is not None and active_b < int(hidden[0].shape[1]):
            hidden = (
                hidden[0][:, :active_b, :].contiguous(),
                hidden[1][:, :active_b, :].contiguous(),
            )
        if mem_state is not None and active_b < int(mem_state[0].shape[0]):
            mem_state = tuple(x[:active_b].contiguous() for x in mem_state)
        for b in range(active_b):
            aux_step_buf[b, 0] = _step_freerun_aux_and_cands(
                mb[b], t, ds, include_motif_v3=include_motif_v3
            )
        prev_t = torch.from_numpy(prev_tokens[:active_b, np.newaxis]).to(device)
        aux_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
        ddc_kw: dict[str, Any] = {"hidden": hidden}
        if mem_state is not None:
            ddc_kw["memory_state"] = mem_state
        if pre_step_mert is not None:
            ddc_kw["step_mert_emb"] = pre_step_mert[:active_b, t : t + 1]
        elif step_mert_t is not None:
            ddc_kw["step_audio"] = step_mert_t[:active_b, t : t + 1, :, :]
        if pre_biaudio_ddc is not None:
            ddc_kw["biaudio_ctx"] = pre_biaudio_ddc[:active_b, t : t + 1, :]
        if include_motif_v3 and mb[0].cand_feats_hist is not None:
            ddc_kw.update(
                _freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
            )
        with runtime.autocast_context(device, amp_dtype):
            out = model(prev_t, aux_t, **ddc_kw)
        hidden = out["hidden"]
        mem_state = out.get("memory_state")
        logits_np = out["logits"][:, 0].float().detach().cpu().numpy()
        _commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            prev_tokens=prev_tokens,
        )


def _precompute_ddcl_chunked_audio(
    model: nn.Module,
    mb: list[_FreeRunChartState],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    has_audio: bool,
    use_future_rhythm: bool,
    k_steps: int,
    tail_shape: tuple[int, ...],
    aud_dtype: Any,
    chunk_steps: int = 128,
) -> dict[str, torch.Tensor]:
    """Precompute DDCL/K4-DDCL audio and future-rhythm branch features in time chunks."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    cs = max(1, int(chunk_steps))
    fr_tail = (
        mb[0].ddcl_future_rhythm.shape[1:]
        if (use_future_rhythm and mb[0].ddcl_future_rhythm is not None)
        else (3,)
    )
    fr_dtype = (
        mb[0].ddcl_future_rhythm.dtype
        if (use_future_rhythm and mb[0].ddcl_future_rhythm is not None)
        else np.float32
    )

    aud_padded: torch.Tensor | None = None
    valid_t: torch.Tensor | None = None
    k_pad = max(0, int(k_steps) - 1)
    if has_audio:
        aud_pad_np = np.zeros((b_cnt, max_n, *tail_shape), dtype=aud_dtype)
        for b, st in enumerate(mb):
            assert st.step_audio_full is not None
            aud_pad_np[b, : st.n_steps] = st.step_audio_full
        aud_t = _to_audio_tensor(aud_pad_np, device, amp_dtype)
        if k_pad > 0:
            pad_spec = (0, 0) * len(tail_shape) + (k_pad, k_pad)
            aud_padded = nn_func.pad(aud_t, pad_spec)
        else:
            aud_padded = aud_t
        if mb[-1].n_steps < max_n:
            valid_np = np.zeros((b_cnt, max_n), dtype=bool)
            for b, st in enumerate(mb):
                valid_np[b, : st.n_steps] = True
            valid_t = (
                torch.from_numpy(valid_np)
                .to(device)
                .view(b_cnt, max_n, 1, *((1,) * len(tail_shape)))
            )

    chunks_by_key: dict[str, list[torch.Tensor]] = {}
    for c0 in range(0, max_n, cs):
        c1 = min(max_n, c0 + cs)
        kw: dict[str, Any] = {"chunk_size": cs}
        if aud_padded is not None:
            past_chunk = (
                aud_padded[:, c0 : c1 + k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .contiguous()
            )
            fut_chunk = (
                aud_padded[:, c0 + k_pad : c1 + 2 * k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .flip(2)
                .contiguous()
            )
            if valid_t is not None:
                v_c = valid_t[:, c0:c1]
                past_chunk = past_chunk * v_c
                fut_chunk = fut_chunk * v_c
            kw["past_audio_seq"] = past_chunk
            kw["future_audio_seq"] = fut_chunk
        if use_future_rhythm:
            fr_chunk = np.zeros((b_cnt, c1 - c0, *fr_tail), dtype=fr_dtype)
            for b, st in enumerate(mb):
                assert st.ddcl_future_rhythm is not None
                limit = min(c1, st.n_steps)
                if limit > c0:
                    fr_chunk[b, : limit - c0] = st.ddcl_future_rhythm[c0:limit]
            kw["future_rhythm_seq"] = torch.from_numpy(fr_chunk).to(device)
        with runtime.autocast_context(device, amp_dtype):
            chunk_feats = cast(Any, model).precompute_freerun_audio_features(**kw)
        for key, val in chunk_feats.items():
            chunks_by_key.setdefault(key, []).append(val)
    return {key: torch.cat(vals, dim=1) for key, vals in chunks_by_key.items()}


def _decode_freerun_ddcl_batch(
    model: nn.Module,
    mb: list[_FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of DDCL charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)
    prev_hist = np.full((b_cnt, max_n + 1), constants.START_TOKEN_ID, dtype=np.int64)

    has_audio = mb[0].step_audio_full is not None
    tail_shape = (
        mb[0].step_audio_full.shape[1:] if mb[0].step_audio_full is not None else ()
    )
    aud_dtype = (
        mb[0].step_audio_full.dtype if mb[0].step_audio_full is not None else np.float32
    )

    pre_audio_feats: dict[str, torch.Tensor] | None = None
    if (
        freerun_cache_mode != "off"
        and hasattr(model, "precompute_freerun_audio_features")
        and (has_audio or mc.use_ddcl_future_rhythm)
    ):
        pre_audio_feats = _precompute_ddcl_chunked_audio(
            model,
            mb,
            device=device,
            amp_dtype=amp_dtype,
            has_audio=has_audio,
            use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
            k_steps=k_steps,
            tail_shape=tail_shape,
            aud_dtype=aud_dtype,
            chunk_steps=128,
        )

    if freerun_cache_mode == "auto" and _supports_incremental_freerun_cache(model):
        cache_model: Any = model
        pre_biaudio_ctx: torch.Tensor | None = None
        if mc.use_biaudio_encoder and hasattr(model, "encode_biaudio_context"):
            has_mixed = mb[-1].n_steps < max_n
            valid_t: torch.Tensor | None = None
            if has_mixed:
                valid_np = np.zeros((b_cnt, max_n), dtype=bool)
                for b, st in enumerate(mb):
                    valid_np[b, : st.n_steps] = True
                valid_t = torch.from_numpy(valid_np).to(device)
            aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
            for b, st in enumerate(mb):
                aux_pad[b, : st.n_steps] = st.aux_base
            with runtime.autocast_context(device, amp_dtype):
                pre_biaudio_ctx = cache_model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device), valid_mask=valid_t
                )
        with runtime.autocast_context(device, amp_dtype):
            cache = cache_model.init_freerun_cache(
                b_cnt,
                precomputed_audio_feats=pre_audio_feats,
                biaudio_ctx=pre_biaudio_ctx,
                max_cache_len=ctx,
            )
        aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
        active_b = b_cnt
        for t in range(max_n):
            prev_active = active_b
            while active_b > 0 and mb[active_b - 1].n_steps <= t:
                active_b -= 1
            if active_b < prev_active:
                cache = cache_model.slice_freerun_cache(cache, active_b)
            for b in range(active_b):
                aux_step_buf[b, 0] = _step_freerun_aux_and_cands(
                    mb[b], t, ds, include_motif_v3=include_motif_v3
                )
            prev_step_t = torch.from_numpy(
                np.ascontiguousarray(prev_hist[:active_b, t : t + 1])
            ).to(device)
            aux_step_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
            motif_kw = (
                _freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
                if (include_motif_v3 and mb[0].cand_feats_hist is not None)
                else {}
            )
            with runtime.autocast_context(device, amp_dtype):
                out, cache = cache_model.forward_step(
                    prev_step_t, aux_step_t, cache, step_idx=t, **motif_kw
                )
            logits = out["logits"]
            logits_np = (
                (logits[:, -1] if logits.ndim == 3 else logits)
                .float()
                .detach()
                .cpu()
                .numpy()
            )
            _commit_freerun_step_choices(
                mb,
                logits_np,
                active_b,
                t,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                prev_hist=prev_hist,
            )
        return

    prev_win = np.full((b_cnt, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
    aux_win = np.zeros((b_cnt, ctx, ds.aux_dim), dtype=np.float32)
    need_raw_audio = has_audio and pre_audio_feats is None
    past_a = (
        np.zeros((b_cnt, k_steps, *tail_shape), dtype=aud_dtype)
        if need_raw_audio
        else None
    )
    fut_a = (
        np.zeros((b_cnt, k_steps, *tail_shape), dtype=aud_dtype)
        if need_raw_audio
        else None
    )

    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        src_start = max(0, t - ctx + 1)
        length = t - src_start + 1
        prev_win[:active_b].fill(constants.BLANK_TOKEN_ID)
        aux_win[:active_b].fill(0.0)
        if past_a is not None and fut_a is not None:
            past_a[:active_b].fill(0.0)
            fut_a[:active_b].fill(0.0)

        p_start = max(0, t - k_steps + 1)
        p_len = t - p_start + 1
        for b in range(active_b):
            st = mb[b]
            _step_freerun_aux_and_cands(st, t, ds, include_motif_v3=include_motif_v3)
            prev_win[b, ctx - length :] = prev_hist[b, src_start : t + 1]
            aux_win[b, ctx - length :] = st.aux_hist[src_start : t + 1]
            if (
                past_a is not None
                and fut_a is not None
                and st.step_audio_full is not None
            ):
                past_a[b, k_steps - p_len :] = st.step_audio_full[p_start : t + 1]
                f_end = min(st.n_steps - 1, t + k_steps - 1)
                f_len = f_end - t + 1
                fut_a[b, k_steps - f_len :] = st.step_audio_full[t : f_end + 1][::-1]

        kwargs: dict[str, Any] = {}
        if pre_audio_feats is not None:
            kwargs["precomputed_audio_feats"] = {
                key: val[:active_b, t] for key, val in pre_audio_feats.items()
            }
        else:
            if past_a is not None and fut_a is not None:
                kwargs["past_audio"] = _to_audio_tensor(
                    past_a[:active_b], device, amp_dtype
                )
                kwargs["future_audio"] = _to_audio_tensor(
                    fut_a[:active_b], device, amp_dtype
                )
            if mc.use_ddcl_future_rhythm:
                fr_list: list[np.ndarray] = []
                for st in mb[:active_b]:
                    assert st.ddcl_future_rhythm is not None
                    fr_list.append(st.ddcl_future_rhythm[t])
                kwargs["future_rhythm"] = torch.from_numpy(
                    np.stack(fr_list, axis=0)
                ).to(device)
        if include_motif_v3 and mb[0].cand_feats_hist is not None:
            kwargs.update(
                _freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=False
                )
            )

        with runtime.autocast_context(device, amp_dtype):
            out = model(
                torch.from_numpy(np.ascontiguousarray(prev_win[:active_b])).to(device),
                torch.from_numpy(np.ascontiguousarray(aux_win[:active_b])).to(device),
                **kwargs,
            )
        logits_np = out["logits"].float().detach().cpu().numpy()
        _commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            prev_hist=prev_hist,
        )


def _precompute_seq_audio_and_biaudio(
    model: nn.Module,
    mb: list[_FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_step_audio: bool,
    chunk_steps: int = 512,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Precompute non-autoregressive audio_ctx and biaudio_ctx for sequence models."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    valid_pad_t: torch.Tensor | None = None
    if mb[-1].n_steps < max_n:
        valid_np = np.zeros((b_cnt, max_n), dtype=bool)
        for b, st in enumerate(mb):
            valid_np[b, : st.n_steps] = True
        valid_pad_t = torch.from_numpy(valid_np).to(device)
    aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
    for b, st in enumerate(mb):
        aux_pad[b, : st.n_steps] = st.aux_base
    aux_pad_t = torch.from_numpy(aux_pad).to(device)

    seq_model: Any = model
    pre_audio_ctx: torch.Tensor | None = None
    if use_step_audio and mb[0].step_audio_full is not None:
        a_shape = mb[0].step_audio_full.shape[1:]
        aud_pad = np.zeros((b_cnt, max_n, *a_shape), dtype=mb[0].step_audio_full.dtype)
        for b, st in enumerate(mb):
            assert st.step_audio_full is not None
            aud_pad[b, : st.n_steps] = st.step_audio_full
        with runtime.autocast_context(device, amp_dtype):
            if max_n <= chunk_steps:
                pre_audio_ctx, _ = seq_model.encode_audio_context(
                    _to_audio_tensor(aud_pad, device, amp_dtype),
                    aux_pad_t,
                    valid_mask=valid_pad_t,
                )
            else:
                aud_chunks: list[torch.Tensor] = []
                for s0 in range(0, max_n, chunk_steps):
                    s1 = min(max_n, s0 + chunk_steps)
                    vm_c = valid_pad_t[:, s0:s1] if valid_pad_t is not None else None
                    ctx_c, _ = seq_model.encode_audio_context(
                        _to_audio_tensor(aud_pad[:, s0:s1], device, amp_dtype),
                        aux_pad_t[:, s0:s1],
                        valid_mask=vm_c,
                    )
                    aud_chunks.append(ctx_c)
                pre_audio_ctx = torch.cat(aud_chunks, dim=1)

    pre_biaudio_ctx: torch.Tensor | None = None
    if mc.use_biaudio_encoder:
        with runtime.autocast_context(device, amp_dtype):
            pre_biaudio_ctx = seq_model.encode_biaudio_context(
                aux_pad_t,
                audio_ctx=pre_audio_ctx,
                valid_mask=valid_pad_t,
            )
    return pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t


def _decode_freerun_itgpt_batch(
    model: nn.Module,
    mb: list[_FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_step_audio: bool,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of ITGPT charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    ctx = int(ds.context_len)
    is_short = max_n <= ctx
    use_seq_cache = (
        freerun_cache_mode == "auto" and _supports_incremental_freerun_cache(model)
    )

    prev_hist = np.full((b_cnt, max_n + 1), constants.START_TOKEN_ID, dtype=np.int64)
    if use_seq_cache:
        cache_model: Any = model
        pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t = (
            _precompute_seq_audio_and_biaudio(
                model,
                mb,
                ds,
                mc,
                device=device,
                amp_dtype=amp_dtype,
                use_step_audio=use_step_audio,
                chunk_steps=512,
            )
        )
        with runtime.autocast_context(device, amp_dtype):
            if isinstance(model, models.ItgptSelectionModel):
                cache = model.init_freerun_cache(
                    b_cnt,
                    audio_ctx=pre_audio_ctx,
                    audio_valid_mask=valid_pad_t,
                    biaudio_ctx=pre_biaudio_ctx,
                    max_cache_len=ctx,
                )
            else:
                cache = cache_model.init_freerun_cache(
                    aux_pad_t,
                    audio_ctx=pre_audio_ctx,
                    biaudio_ctx=pre_biaudio_ctx,
                    valid_mask=valid_pad_t,
                    audio_valid_mask=valid_pad_t,
                    max_cache_len=ctx,
                )
        aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
        active_b = b_cnt
        for t in range(max_n):
            prev_active = active_b
            while active_b > 0 and mb[active_b - 1].n_steps <= t:
                active_b -= 1
            if active_b < prev_active:
                cache = cache_model.slice_freerun_cache(cache, active_b)
            for b in range(active_b):
                aux_step_buf[b, 0] = _step_freerun_aux_and_cands(
                    mb[b], t, ds, include_motif_v3=include_motif_v3
                )
            prev_step_t = torch.from_numpy(
                np.ascontiguousarray(prev_hist[:active_b, t : t + 1])
            ).to(device)
            aux_step_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
            motif_kw = (
                _freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
                if (include_motif_v3 and mb[0].cand_feats_hist is not None)
                else {}
            )
            with runtime.autocast_context(device, amp_dtype):
                out, cache = cache_model.forward_step(
                    prev_step_t, aux_step_t, cache, step_idx=t, **motif_kw
                )
            logits = out["logits"]
            logits_np = (
                (logits[:, -1] if logits.ndim == 3 else logits)
                .float()
                .detach()
                .cpu()
                .numpy()
            )
            _commit_freerun_step_choices(
                mb,
                logits_np,
                active_b,
                t,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                prev_hist=prev_hist,
            )
        return

    pre_audio_ctx = None
    pre_biaudio_ctx = None
    valid_pad_t = None
    if is_short and models.is_attention_seq_model(model):
        pre_audio_ctx, pre_biaudio_ctx, _, valid_pad_t = (
            _precompute_seq_audio_and_biaudio(
                model,
                mb,
                ds,
                mc,
                device=device,
                amp_dtype=amp_dtype,
                use_step_audio=use_step_audio,
                chunk_steps=512,
            )
        )

    aux_buf = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
    cf_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_feats_hist.shape[1:]), dtype=np.float32)
        if (include_motif_v3 and mb[0].cand_feats_hist is not None)
        else None
    )
    ct_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_targets_hist.shape[1:]), dtype=np.int64)
        if (include_motif_v3 and mb[0].cand_targets_hist is not None)
        else None
    )
    cv_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_valid_hist.shape[1:]), dtype=bool)
        if (include_motif_v3 and mb[0].cand_valid_hist is not None)
        else None
    )
    need_step_aud_long = (
        pre_audio_ctx is None and use_step_audio and mb[0].step_audio_full is not None
    )
    aud_win_buf = (
        np.zeros(
            (b_cnt, min(max_n, ctx), *mb[0].step_audio_full.shape[1:]),
            dtype=mb[0].step_audio_full.dtype,
        )
        if need_step_aud_long and mb[0].step_audio_full is not None
        else None
    )

    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        start = 0 if is_short else max(0, t - ctx + 1)
        seq_len = t - start + 1
        for b in range(active_b):
            st = mb[b]
            aux_buf[b, t] = _step_freerun_aux_and_cands(
                st, t, ds, include_motif_v3=include_motif_v3
            )
            if (
                cf_buf is not None
                and ct_buf is not None
                and cv_buf is not None
                and st.cand_feats_hist is not None
                and st.cand_targets_hist is not None
                and st.cand_valid_hist is not None
            ):
                cf_buf[b, t] = st.cand_feats_hist[t]
                ct_buf[b, t] = st.cand_targets_hist[t]
                cv_buf[b, t] = st.cand_valid_hist[t]
            if aud_win_buf is not None and st.step_audio_full is not None:
                aud_win_buf[b, :seq_len] = st.step_audio_full[start : t + 1]

        prev_t = torch.from_numpy(
            np.ascontiguousarray(prev_hist[:active_b, start : t + 1])
        ).to(device)
        aux_t = torch.from_numpy(
            np.ascontiguousarray(aux_buf[:active_b, start : t + 1])
        ).to(device)
        itgpt_kw: dict[str, Any] = {"return_future": False}
        if pre_biaudio_ctx is not None:
            itgpt_kw["biaudio_ctx"] = pre_biaudio_ctx[:active_b]
        if cf_buf is not None and ct_buf is not None and cv_buf is not None:
            itgpt_kw["motif_cand_feats"] = torch.from_numpy(
                np.ascontiguousarray(cf_buf[:active_b, start : t + 1])
            ).to(device)
            itgpt_kw["motif_cand_targets"] = torch.from_numpy(
                np.ascontiguousarray(ct_buf[:active_b, start : t + 1])
            ).to(device)
            itgpt_kw["motif_cand_valid"] = torch.from_numpy(
                np.ascontiguousarray(cv_buf[:active_b, start : t + 1])
            ).to(device)

        with runtime.autocast_context(device, amp_dtype):
            if pre_audio_ctx is not None:
                if valid_pad_t is not None:
                    itgpt_kw["audio_valid_mask"] = valid_pad_t[:active_b]
                out = model(
                    prev_t,
                    aux_t,
                    audio_ctx=pre_audio_ctx[:active_b],
                    **itgpt_kw,
                )
            else:
                aud_t = (
                    _to_audio_tensor(
                        aud_win_buf[:active_b, :seq_len], device, amp_dtype
                    )
                    if aud_win_buf is not None
                    else None
                )
                out = model(prev_t, aux_t, step_audio=aud_t, **itgpt_kw)
        logits_np = out["logits"][:, -1].float().detach().cpu().numpy()
        _commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            prev_hist=prev_hist,
        )


@torch.inference_mode()
def generate_charts_autoregressive_batched(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    batch_size: int = 32,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.0,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seeds: Sequence[int] | None = None,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
) -> list[np.ndarray]:
    """Autoregressively decode a batch of charts in length-grouped mini-batches.

    Produces exact per-chart RNG semantics (``seed + chart_idx``) and causal
    decoding behavior identical to single-chart :func:`generate_chart_autoregressive`.

    Args:
        model: Trained selection model.
        charts: Sequence of charts to decode.
        experiment: Matching experiment config.
        device: Compute device.
        batch_size: Maximum charts decoded simultaneously per step loop.
        greedy: When True, choose argmax at each step; otherwise nucleus sample.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus probability threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes prior
            to validity masking.
        enforce_validity: Mask illegal actions using exact 4-panel hold state.
        repetition_penalty_base: ITGPT n-gram repetition penalty base.
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seed: Base sampling RNG seed (per-chart seed ``seed + orig_idx``).
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.

    Returns:
        List of generated int64 arrays aligned with ``charts``.
    """
    cache_mode = _validate_freerun_cache_mode(freerun_cache_mode)
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    results: list[np.ndarray | None] = [None] * len(charts)
    if not charts:
        return []
    if seeds is not None and len(seeds) != len(charts):
        raise ValueError(
            f"seeds length ({len(seeds)}) must match charts ({len(charts)})"
        )

    amp_dtype = _resolve_eval_amp_dtype(device, precision)
    use_ddc_step_mert = bool(
        mc.model_type == constants.MODEL_TYPE_DDC
        and mc.use_ddc_step_mert
        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    use_step_audio = ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
        mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
    )
    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
    cand_dim = config.effective_motif_v3_cand_dim(ds, mc)

    nonempty: list[_FreeRunChartState] = []
    for orig_idx, chart in enumerate(charts):
        if chart.n_steps <= 0:
            results[orig_idx] = np.zeros(0, dtype=np.int64)
            continue
        nonempty.append(
            _prepare_freerun_chart_state(
                orig_idx,
                chart,
                ds,
                mc,
                use_step_audio=use_step_audio,
                use_ddc_step_mert=use_ddc_step_mert,
                include_motif_v3=include_motif_v3,
                motif_v3_k=motif_v3_k,
                cand_slots=cand_slots,
                cand_dim=cand_dim,
                seed=seed,
                exact_seed=int(seeds[orig_idx]) if seeds is not None else None,
                note_kind_rate_control=(note_kind_rate_control and not greedy),
            )
        )

    eff_bs = max(1, int(batch_size))
    decode_kw: dict[str, Any] = {
        "device": device,
        "amp_dtype": amp_dtype,
        "include_motif_v3": include_motif_v3,
        "greedy": greedy,
        "temperature": temperature,
        "top_p": top_p,
        "kind_preserving_top_p": kind_preserving_top_p,
        "hold_start_bias": hold_start_bias,
        "enforce_validity": enforce_validity,
        "repetition_penalty_base": repetition_penalty_base,
        "hold_chain_penalty": hold_chain_penalty,
        "crossover_penalty": crossover_penalty,
        "doublestep_penalty": doublestep_penalty,
        "freerun_cache_mode": cache_mode,
    }
    nonempty.sort(key=lambda s: s.n_steps, reverse=True)
    use_seq_step_cache = cache_mode == "auto" and _supports_incremental_freerun_cache(
        model
    )
    if mc.model_type in _SEQ_ATTN_MODEL_TYPES and not use_seq_step_cache:
        ctx = int(ds.context_len)
        groups = [
            [s for s in nonempty if s.n_steps <= ctx],
            [s for s in nonempty if s.n_steps > ctx],
        ]
    else:
        groups = [nonempty]

    for grp in groups:
        for start in range(0, len(grp), eff_bs):
            mb = grp[start : start + eff_bs]
            if not mb:
                continue
            if mc.model_type == constants.MODEL_TYPE_DDC:
                _decode_freerun_ddc_batch(
                    model,
                    mb,
                    ds,
                    mc,
                    use_ddc_step_mert=use_ddc_step_mert,
                    **decode_kw,
                )
            elif mc.model_type in constants.DDCL_MODEL_TYPES:
                _decode_freerun_ddcl_batch(model, mb, ds, mc, **decode_kw)
            else:
                _decode_freerun_itgpt_batch(
                    model,
                    mb,
                    ds,
                    mc,
                    use_step_audio=use_step_audio,
                    **decode_kw,
                )
            for st in mb:
                results[st.orig_idx] = np.asarray(st.generated, dtype=np.int64)

    return [r if r is not None else np.zeros(0, dtype=np.int64) for r in results]


@torch.inference_mode()
def generate_chart_autoregressive(
    model: nn.Module,
    chart: datasets.SelectionChart,
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.0,
    hold_chain_penalty: float = DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
    note_kind_rate_control: bool = False,
) -> np.ndarray:
    """Autoregressively generate a full arrow sequence for ``chart`` timings.

    Args:
        model: Trained selection model.
        chart: Chart providing step timings, beat intervals, and optional audio.
        experiment: Matching experiment config.
        device: Compute device.
        greedy: When True, choose argmax at each step; otherwise nucleus sample.
        temperature: Sampling temperature when ``greedy=False``.
        top_p: Nucleus probability threshold when ``greedy=False``.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to hold-start classes prior
            to validity masking (e.g. ``0.5``–``1.0`` to counter hold under-prediction).
        enforce_validity: Mask illegal actions using exact 4-panel hold state so
            generated charts achieve 100% hard StepMania validity.
        repetition_penalty_base: ITGPT n-gram repetition penalty base
            (``1.07`` in ITGPT §5.1; ``1.0`` disables).
        hold_chain_penalty: Logit penalty curbing ``<= 0.5``-beat alternating
            hold-chain loops (``<= 0`` disables).
        crossover_penalty: Optional additive logit penalty on
            crossover-completing single steps (``<= 0`` disables).
        doublestep_penalty: Optional additive logit penalty on
            hold-coincident doublestep single steps (``<= 0`` disables).
        seed: Sampling RNG seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).
        note_kind_rate_control: When True and ``greedy=False``, apply bounded
            difficulty-conditioned proportional control over hold-start and
            jump rates to avoid zero-hold/zero-jump lock-in.

    Returns:
        Generated int64 arrow codes of shape ``(chart.n_steps,)``.
    """
    return generate_charts_autoregressive_batched(
        model,
        [chart],
        experiment,
        device=device,
        batch_size=1,
        greedy=greedy,
        temperature=temperature,
        top_p=top_p,
        kind_preserving_top_p=kind_preserving_top_p,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        hold_chain_penalty=hold_chain_penalty,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        seed=seed,
        precision=precision,
        freerun_cache_mode=freerun_cache_mode,
        note_kind_rate_control=note_kind_rate_control,
    )[0]


@torch.inference_mode()
def evaluate_freerun_charts(
    model: nn.Module,
    charts: Sequence[datasets.SelectionChart],
    experiment: config.SelectionExperimentConfig,
    *,
    device: torch.device,
    batch_size: int = 32,
    greedy: bool = True,
    temperature: float = 1.0,
    top_p: float = 0.9,
    kind_preserving_top_p: bool = True,
    hold_start_bias: float = 0.0,
    enforce_validity: bool = False,
    repetition_penalty_base: float = 1.0,
    seed: int = 42,
    precision: str | None = None,
    freerun_cache_mode: str = "auto",
) -> dict[str, float]:
    """Evaluate free-running autoregressive generation validity and ergonomics.

    Args:
        model: Trained selection model.
        charts: Evaluation charts.
        experiment: Experiment config.
        device: Compute device.
        batch_size: Number of charts decoded concurrently per mini-batch.
        greedy: Argmax vs nucleus sampling.
        temperature: Sampling temperature.
        top_p: Nucleus threshold.
        kind_preserving_top_p: Preserve note-kind marginals before within-kind
            ``top_p`` truncation during stochastic sampling.
        hold_start_bias: Additive logit bias applied to legal hold-start classes.
        enforce_validity: Apply hard 4-panel hold-state mask during decoding.
        repetition_penalty_base: ITGPT n-gram repetition penalty base.
        seed: Sampling seed.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``).

    Returns:
        Pooled free-run validity, distribution JSD match, and ergonomics stats.
    """
    cache_mode = _validate_freerun_cache_mode(freerun_cache_mode)
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)
    total_steps = 0.0
    total_violations = 0.0
    pred_erg_list: list[dict[str, float]] = []
    gt_erg_list: list[dict[str, float]] = []

    eval_device = device
    moved_for_freerun = runtime.is_tpu_device(device)
    if moved_for_freerun:
        print(
            "[selection eval] Running autoregressive free-run decoding on CPU "
            f"(avoiding step-by-step overhead on {device}).",
            flush=True,
        )
        eval_device = torch.device("cpu")
        model.to(eval_device)

    try:
        all_pred_codes = generate_charts_autoregressive_batched(
            model,
            charts,
            experiment,
            device=eval_device,
            batch_size=batch_size,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            seed=seed,
            precision=precision,
            freerun_cache_mode=cache_mode,
        )
        for chart, pred_codes in zip(charts, all_pred_codes, strict=True):
            if pred_codes.size == 0:
                continue
            one_hot = np.zeros(
                (1, pred_codes.size, constants.N_ARROW_CLASSES), dtype=np.float32
            )
            one_hot[0, np.arange(pred_codes.size), pred_codes] = 1.0
            dist_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)
            kind_metric.update_state(chart.arrow_codes[np.newaxis, :], one_hot)

            pred_erg = hold_state.compute_sequence_ergonomics(
                pred_codes, chart.delta_beat_prev
            )
            gt_erg = hold_state.compute_sequence_ergonomics(
                chart.arrow_codes, chart.delta_beat_prev
            )
            total_steps += pred_erg["n_steps"]
            total_violations += pred_erg["n_violations"]
            pred_erg_list.append(pred_erg)
            gt_erg_list.append(gt_erg)
    finally:
        if moved_for_freerun:
            model.to(device)

    def _mean(items: list[dict[str, float]], key: str) -> float:
        return float(np.mean([d[key] for d in items])) if items else 0.0

    return {
        "n_charts": float(len(pred_erg_list)),
        "n_steps": total_steps,
        "enforce_validity": float(enforce_validity),
        "hard_validity": float(
            np.clip(1.0 - total_violations / max(1.0, 4.0 * total_steps), 0.0, 1.0)
        ),
        "n_violations": total_violations,
        "arrow_dist_match": dist_metric.result(),
        "note_kind_dist_match": kind_metric.result(),
        "pred_hold_start_rate": _mean(pred_erg_list, "hold_start_rate"),
        "gt_hold_start_rate": _mean(gt_erg_list, "hold_start_rate"),
        "pred_jump_rate": _mean(pred_erg_list, "jump_rate"),
        "gt_jump_rate": _mean(gt_erg_list, "jump_rate"),
        "pred_repeat_rate": _mean(pred_erg_list, "same_panel_repeat_rate"),
        "gt_repeat_rate": _mean(gt_erg_list, "same_panel_repeat_rate"),
        "pred_fast_jack_rate": _mean(pred_erg_list, "fast_jack_rate"),
        "gt_fast_jack_rate": _mean(gt_erg_list, "fast_jack_rate"),
        "pred_panel_entropy": _mean(pred_erg_list, "panel_entropy"),
        "gt_panel_entropy": _mean(gt_erg_list, "panel_entropy"),
    }
