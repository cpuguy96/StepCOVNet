"""Audio LRU caching, GPU utilization sampling, and ``[PERF WARNING]`` telemetry."""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from stepcovnet.runtime import device as device_mod

AUDIO_LOAD_LOCK = threading.Lock()
AUDIO_LOAD_CACHE: dict[tuple[str, int, int, int, int], tuple[np.ndarray, int]] = {}
MAX_AUDIO_LOAD_CACHE = 4


def load_mono_audio_cached(
    audio_path: str | pathlib.Path,
    *,
    sr: int,
    load_fn: Callable[..., tuple[Any, Any]],
) -> tuple[np.ndarray, int]:
    """Decode mono audio with bounded LRU reuse across pipeline stages."""
    path = pathlib.Path(audio_path)
    if not path.is_file():
        y, loaded_sr = load_fn(audio_path, sr=int(sr), mono=True)
        return np.asarray(y, dtype=np.float32), int(loaded_sr)
    try:
        st = path.stat()
        key = (
            str(path.resolve()),
            int(st.st_mtime_ns),
            int(st.st_size),
            int(sr),
            id(load_fn),
        )
    except OSError:
        y, loaded_sr = load_fn(audio_path, sr=int(sr), mono=True)
        return np.asarray(y, dtype=np.float32), int(loaded_sr)

    with AUDIO_LOAD_LOCK:
        cached = AUDIO_LOAD_CACHE.get(key)
        if cached is not None:
            return cached
    y, loaded_sr = load_fn(audio_path, sr=int(sr), mono=True)
    result = (np.asarray(y, dtype=np.float32), int(loaded_sr))
    with AUDIO_LOAD_LOCK:
        if len(AUDIO_LOAD_CACHE) >= MAX_AUDIO_LOAD_CACHE:
            oldest = next(iter(AUDIO_LOAD_CACHE))
            AUDIO_LOAD_CACHE.pop(oldest, None)
        AUDIO_LOAD_CACHE[key] = result
    return result


def format_amp_name(amp_dtype: torch.dtype | None) -> str:
    """Map an autocast dtype to its concise log label."""
    if amp_dtype == torch.bfloat16:
        return "bf16"
    if amp_dtype == torch.float16:
        return "fp16"
    return "fp32"


def query_cuda_utilization(
    device: torch.device,
    *,
    timeout_s: float = 2.0,
) -> tuple[float | None, float | None]:
    """Query instantaneous CUDA GPU compute and memory utilization via ``nvidia-smi``."""
    if device.type != "cuda":
        return None, None
    gpu_idx = device.index
    if gpu_idx is None:
        gpu_idx = torch.cuda.current_device() if torch.cuda.is_available() else 0
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                f"--id={int(gpu_idx)}",
                "--query-gpu=utilization.gpu,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=float(timeout_s),
            check=False,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        return None, None
    if proc.returncode != 0:
        return None, None
    for line in proc.stdout.splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        parts = [part.strip() for part in cleaned.split(",")]
        if len(parts) < 2:
            continue
        try:
            return float(parts[0]), float(parts[1])
        except ValueError:
            return None, None
    return None, None


class GpuUtilSampler:
    """Lightweight context manager sampling CUDA GPU utilization during an epoch."""

    def __init__(
        self,
        device: torch.device,
        *,
        enabled: bool = True,
        initial_delay_s: float = 0.5,
        interval_s: float = 2.0,
        max_samples: int = 3,
    ) -> None:
        self._device = device
        self._enabled = bool(enabled and device.type == "cuda")
        self._initial_delay_s = float(initial_delay_s)
        self._interval_s = float(interval_s)
        self._max_samples = max(1, int(max_samples))
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.peak_gpu_util_pct: float | None = None
        self.peak_mem_util_pct: float | None = None

    def _poll_loop(self) -> None:
        if self._stop_event.wait(self._initial_delay_s):
            return
        query_fn = device_mod.resolve_facade_attr(
            "query_cuda_utilization", query_cuda_utilization
        )
        for idx in range(self._max_samples):
            gpu_u, mem_u = query_fn(self._device)
            if gpu_u is not None and (
                self.peak_gpu_util_pct is None or gpu_u > self.peak_gpu_util_pct
            ):
                self.peak_gpu_util_pct = gpu_u
            if mem_u is not None and (
                self.peak_mem_util_pct is None or mem_u > self.peak_mem_util_pct
            ):
                self.peak_mem_util_pct = mem_u
            if idx + 1 >= self._max_samples:
                break
            if self._stop_event.wait(self._interval_s):
                break

    def __enter__(self) -> GpuUtilSampler:
        if self._enabled:
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="stepcovnet-gpu-util-sampler",
                daemon=True,
            )
            self._thread.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self._thread is not None:
            self._stop_event.set()
            self._thread.join(timeout=1.0)
            self._thread = None


def format_perf_meta_line(
    *,
    stage: str,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    compiled: bool,
    batch_size: int,
    steps_per_epoch: int,
    n_params: int,
) -> str:
    """Format a parseable startup ``[perf-meta]`` line for trainer logs."""
    gpu_name = device.type
    if device.type == "cuda":
        raw_name = "unknown"
        with contextlib.suppress(Exception):
            raw_name = str(torch.cuda.get_device_name(device))
        gpu_name = "_".join(raw_name.split()) or "unknown"
    amp_label = format_amp_name(amp_dtype)
    compile_label = "true" if compiled else "false"
    return (
        f"[perf-meta] stage={stage} device={device.type} gpu_name={gpu_name} "
        f"amp={amp_label} compile={compile_label} batch_size={int(batch_size)} "
        f"steps_per_epoch={int(steps_per_epoch)} params={int(n_params)}"
    )


def format_steady_perf_line(
    *,
    epoch_num: int,
    gpu_s: float,
    steps_per_epoch: int,
    batch_size: int,
    gpu_util_pct: float | None = None,
    gpu_mem_pct: float | None = None,
) -> str:
    """Format a steady-state ``[perf-steady]`` throughput and utilization line."""
    steps = max(1, int(steps_per_epoch))
    ms_per_step = 1000.0 * float(gpu_s) / float(steps)
    samples_per_s = float(steps * max(1, int(batch_size))) / max(float(gpu_s), 1e-6)
    util_str = f"{gpu_util_pct:.0f}" if gpu_util_pct is not None else "na"
    mem_str = f"{gpu_mem_pct:.0f}" if gpu_mem_pct is not None else "na"
    return (
        f"[perf-steady] ep={int(epoch_num)} gpu_s={float(gpu_s):.2f} steps={steps} "
        f"ms_per_step={ms_per_step:.1f} samples_per_s={samples_per_s:.1f} "
        f"gpu_util_pct={util_str} gpu_mem_pct={mem_str}"
    )


def collect_epoch_perf_warnings(
    *,
    epoch_num: int,
    device: torch.device,
    data_s: float,
    gpu_s: float,
    val_s: float,
    steps_per_epoch: int,
    amp_dtype: torch.dtype | None,
    compiled: bool,
    should_eval: bool = True,
    gpu_util_pct: float | None = None,
    warned_flags: set[str] | None = None,
    cuda_steady_gpu_threshold_s: float = 60.0,
    tpu_steady_gpu_threshold_s: float = 110.0,
    low_gpu_util_threshold_pct: float = 50.0,
    steady_epoch: int = 2,
) -> list[str]:
    """Collect unified ``[PERF WARNING]`` messages for a completed epoch."""
    seen = warned_flags if warned_flags is not None else set()
    warnings: list[str] = []
    train_step_s = float(data_s) + float(gpu_s)
    if train_step_s >= 5.0 and (float(data_s) / max(train_step_s, 1e-6)) > 0.30:
        stall_pct = 100.0 * float(data_s) / train_step_s
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: CPU data stall "
            f"{data_s:.1f}s/{train_step_s:.1f}s ({stall_pct:.1f}% > 30%; "
            "increase prefetch or steps_per_chart)."
        )

    steady_ep = max(2, int(steady_epoch))
    if (
        should_eval
        and float(val_s) > 0.0
        and "val_gt_gpu" not in seen
        and (
            (
                int(epoch_num) >= steady_ep
                and float(gpu_s) > 0.0
                and float(val_s) > float(gpu_s)
            )
            or (int(epoch_num) == 1 and float(val_s) > 180.0)
        )
    ):
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: validation {val_s:.1f}s > "
            f"GPU train {gpu_s:.1f}s (check eval compilation, eval_every_epochs, "
            "or eval_ema_from_epoch)."
        )
        seen.add("val_gt_gpu")

    ms_per_step = 1000.0 * float(gpu_s) / float(max(1, int(steps_per_epoch)))
    if (
        device.type == "cuda"
        and int(epoch_num) >= steady_ep
        and float(gpu_s) > float(cuda_steady_gpu_threshold_s)
        and "cuda_steady_gpu" not in seen
    ):
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: CUDA steady-state GPU time "
            f"{gpu_s:.1f}s > {cuda_steady_gpu_threshold_s:.1f}s "
            f"({ms_per_step:.1f}ms/step; check batch_size, compile, mixed precision, "
            "or kernel fusion)."
        )
        seen.add("cuda_steady_gpu")

    if (
        device_mod.resolve_facade_attr("is_tpu_device", device_mod.is_tpu_device)(
            device
        )
        and int(epoch_num) >= steady_ep
        and float(gpu_s) > float(tpu_steady_gpu_threshold_s)
        and "tpu_remat" not in seen
    ):
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: TPU steady-state step time "
            f"{gpu_s:.1f}s > {tpu_steady_gpu_threshold_s:.1f}s (possible HBM remat "
            "cliff; consider smaller batch_size/d_model/num_layers or CUDA lane)."
        )
        seen.add("tpu_remat")

    if device.type == "cuda" and int(epoch_num) == steady_ep:
        if amp_dtype is None and float(gpu_s) >= 5.0 and "cuda_fp32" not in seen:
            warnings.append(
                f"[PERF WARNING] epoch 2: CUDA training running in fp32 without "
                f"bf16/fp16 AMP (gpu={gpu_s:.1f}s, {ms_per_step:.1f}ms/step)."
            )
            seen.add("cuda_fp32")
        if (not compiled) and float(gpu_s) >= 10.0 and "cuda_uncompiled" not in seen:
            warnings.append(
                f"[PERF WARNING] epoch 2: CUDA training running uncompiled eager "
                f"(gpu={gpu_s:.1f}s, {ms_per_step:.1f}ms/step; enable compile_model / "
                "jit_compile)."
            )
            seen.add("cuda_uncompiled")
        if (
            gpu_util_pct is not None
            and float(gpu_util_pct) < float(low_gpu_util_threshold_pct)
            and float(gpu_s) >= 5.0
            and "low_gpu_util" not in seen
        ):
            warnings.append(
                f"[PERF WARNING] epoch 2: low CUDA GPU utilization "
                f"{gpu_util_pct:.0f}% < {low_gpu_util_threshold_pct:.0f}% "
                f"(gpu={gpu_s:.1f}s, {ms_per_step:.1f}ms/step; GPU starved or "
                "under-batched)."
            )
            seen.add("low_gpu_util")

    return warnings


__all__ = [
    "AUDIO_LOAD_CACHE",
    "AUDIO_LOAD_LOCK",
    "GpuUtilSampler",
    "MAX_AUDIO_LOAD_CACHE",
    "collect_epoch_perf_warnings",
    "format_amp_name",
    "format_perf_meta_line",
    "format_steady_perf_line",
    "load_mono_audio_cached",
    "query_cuda_utilization",
]
