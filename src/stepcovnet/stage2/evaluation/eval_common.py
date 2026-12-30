"""Shared tensor, AMP, EMA swap, and hook-resolution helpers for evaluation."""

from __future__ import annotations

import queue
import threading
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, datasets, hold_state
from stepcovnet.stage2.evaluation import sampling


def resolve_facade_hook(name: str, default: Any) -> Any:
    """Resolve ``name`` on the ``stepcovnet.stage2.evaluation`` facade if loaded."""
    return runtime.facade.resolve_facade_attr(
        "stepcovnet.stage2.evaluation", name, default
    )


def resolve_eval_amp_dtype(
    device: torch.device,
    precision: str | None = None,
) -> torch.dtype | None:
    """Resolve autocast dtype for inference (``bf16`` on TPU, else ``fp32`` by default)."""
    if precision is None:
        return torch.bfloat16 if runtime.is_tpu_device(device) else None
    return runtime.resolve_amp_dtype(str(precision), device)


def to_audio_tensor(
    arr: np.ndarray,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    """Move an audio numpy array to ``device`` matching the target eval dtype."""
    arr_c = arr if arr.flags.c_contiguous else np.ascontiguousarray(arr)
    if not arr_c.flags.writeable:
        arr_c = arr_c.copy()
    cpu_t = torch.from_numpy(arr_c)
    if amp_dtype == torch.bfloat16 and runtime.is_tpu_device(device):
        return cpu_t.to(dtype=torch.bfloat16).to(device)
    if amp_dtype is None and cpu_t.dtype != torch.float32:
        return cpu_t.to(device=device, dtype=torch.float32)
    return cpu_t.to(device)


def should_pool_seq_mert(
    mc: config.SelectionModelConfig | None,
    ds: config.SelectionDatasetConfig,
) -> bool:
    """Return True when sequence MERT can use pre-pooled ``(N, 2, D)`` frames."""
    return bool(
        mc is not None
        and mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES
        and mc.use_mert_attack_sustain
        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
    )


def gather_itgpt_step_audio(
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
    if resolve_facade_hook("_should_pool_seq_mert", should_pool_seq_mert)(mc, ds):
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


def pad_batch_axis(
    arr: np.ndarray,
    pad_rows: int,
    *,
    constant_values: int | float | bool = 0,
) -> np.ndarray:
    """Right-pad axis 0 of ``arr`` by ``pad_rows`` using ``constant_values``."""
    pad_spec = ((0, pad_rows),) + ((0, 0),) * (arr.ndim - 1)
    return np.pad(arr, pad_spec, constant_values=constant_values)


DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE = 1024


DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE = 128


DUAL_EMA_CUDA_CACHE_BYTES = 384 * 1024 * 1024


DUAL_EMA_MAX_CUDA_CACHE_BYTES = 2 * 1024 * 1024 * 1024


DUAL_EMA_HOST_CACHE_BYTES = 128 * 1024 * 1024


def resolve_dual_ema_cache_bytes(device: torch.device) -> int:
    """Scale the dual-EMA CUDA batch cache with available GPU VRAM."""
    if device.type != "cuda":
        return DUAL_EMA_HOST_CACHE_BYTES
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except (RuntimeError, TypeError, AttributeError):
        return DUAL_EMA_CUDA_CACHE_BYTES
    return int(
        min(
            DUAL_EMA_MAX_CUDA_CACHE_BYTES,
            max(DUAL_EMA_CUDA_CACHE_BYTES, total_mem // 16),
        )
    )


def prefetch_iter[T](items: Iterable[T], *, maxsize: int = 2) -> Iterator[T]:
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


K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES = 10 * (1024**3)


K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE = 64


K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES = 20 * (1024**3)


K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE = 256


def resolve_ddcl_eval_batch_size(
    device: torch.device,
    ddcl_batch_size: int | None,
    *,
    model_config: config.SelectionModelConfig | None = None,
) -> int:
    """Resolve DDCL eval step-row batch size (1024 CUDA, <=256/64 low-VRAM K4-Attn or wide >=1024u K4, 128 host)."""
    if ddcl_batch_size is not None:
        return max(1, int(ddcl_batch_size))
    if device.type != "cuda":
        return DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE
    eff = DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE
    if (
        model_config is not None
        and model_config.model_type == constants.MODEL_TYPE_K4_DDCL
        and torch.cuda.is_available()
    ):
        has_attn = int(model_config.ddcl_attn_layers) > 0
        is_wide_k4 = int(model_config.lstm_units) >= 1024
        if has_attn or is_wide_k4:
            try:
                total_mem = int(torch.cuda.get_device_properties(device).total_memory)
            except (RuntimeError, TypeError, AttributeError):
                total_mem = K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES - 1
            if total_mem < K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES:
                eff = min(eff, K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE)
            elif total_mem < K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES:
                eff = min(eff, K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE)
    return eff


def foreach_copy_pairs(dsts: list[torch.Tensor], srcs: list[torch.Tensor]) -> None:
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


class EmaParamSwapper:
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
            foreach_copy_pairs(backups, params)
            foreach_copy_pairs(params, emas)
        self._is_ema = True

    def restore_raw(self) -> None:
        """Restore live weights from stashed buffers."""
        if not self._is_ema:
            return
        for params, backups, _ in self._buckets:
            foreach_copy_pairs(params, backups)
        self._is_ema = False

    def release(self) -> None:
        """Restore live weights if needed and free reusable backup buffers."""
        try:
            self.restore_raw()
        finally:
            self._buckets.clear()

    def __enter__(self) -> EmaParamSwapper:
        self.swap_to_ema()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.restore_raw()


def safe_ratio(num: float, denom: float) -> float:
    return float(num / denom) if denom > 0.0 else 0.0


def finalize_mode_logits(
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
    weights = sampling.normalize_ensemble_weights(len(unmirrored), None)
    final_logits = sampling.blend_selection_logits(
        unmirrored, weights, mode=k4_tta_blend_mode
    )
    if k4_tta_keep_step0 and final_logits.shape[0] > 0:
        id_idx = modes.index(0) if 0 in modes else 0
        final_logits = final_logits.copy()
        final_logits[0] = unmirrored[id_idx][0]
    return final_logits


__all__ = [
    "resolve_facade_hook",
    "resolve_eval_amp_dtype",
    "to_audio_tensor",
    "should_pool_seq_mert",
    "gather_itgpt_step_audio",
    "pad_batch_axis",
    "DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE",
    "DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE",
    "DUAL_EMA_CUDA_CACHE_BYTES",
    "DUAL_EMA_MAX_CUDA_CACHE_BYTES",
    "DUAL_EMA_HOST_CACHE_BYTES",
    "resolve_dual_ema_cache_bytes",
    "prefetch_iter",
    "K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES",
    "K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE",
    "K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES",
    "K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE",
    "resolve_ddcl_eval_batch_size",
    "foreach_copy_pairs",
    "EmaParamSwapper",
    "safe_ratio",
    "finalize_mode_logits",
]
