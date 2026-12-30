"""Audio LRU caching, GPU utilization sampling, and ``[PERF WARNING]`` telemetry."""

from __future__ import annotations

import contextlib
import pathlib
import subprocess
import threading
from collections.abc import Callable
from typing import Any

import librosa
import numpy as np
import torch

from stepcovnet.core import audio_io, subprocess_utils
from stepcovnet.runtime import device as device_mod

AUDIO_LOAD_LOCK = threading.Lock()
AUDIO_LOAD_CACHE: dict[tuple[str, int, int, int, int], tuple[np.ndarray, int]] = {}
MAX_AUDIO_LOAD_CACHE = 4


def _invoke_mono_loader(
    audio_path: str | pathlib.Path,
    *,
    sr: int,
    load_fn: Callable[..., tuple[Any, Any]],
) -> tuple[Any, Any]:
    """Call ``load_fn``, delegating ``librosa.load`` to ``audio_io.load_audio``."""
    if load_fn is librosa.load:
        return audio_io.load_audio(audio_path, sr=int(sr), mono=True)
    return load_fn(audio_path, sr=int(sr), mono=True)


def load_mono_audio_cached(
    audio_path: str | pathlib.Path,
    *,
    sr: int,
    load_fn: Callable[..., tuple[Any, Any]],
) -> tuple[np.ndarray, int]:
    """Decode mono audio with bounded LRU reuse across pipeline stages."""
    path = pathlib.Path(audio_path)
    if not path.is_file():
        y, loaded_sr = _invoke_mono_loader(audio_path, sr=int(sr), load_fn=load_fn)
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
        y, loaded_sr = _invoke_mono_loader(audio_path, sr=int(sr), load_fn=load_fn)
        return np.asarray(y, dtype=np.float32), int(loaded_sr)

    with AUDIO_LOAD_LOCK:
        cached = AUDIO_LOAD_CACHE.pop(key, None)
        if cached is not None:
            AUDIO_LOAD_CACHE[key] = cached
            return cached
    y, loaded_sr = _invoke_mono_loader(audio_path, sr=int(sr), load_fn=load_fn)
    result = (np.asarray(y, dtype=np.float32), int(loaded_sr))
    with AUDIO_LOAD_LOCK:
        while len(AUDIO_LOAD_CACHE) >= MAX_AUDIO_LOAD_CACHE:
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
        proc = subprocess_utils.run_hidden(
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
            if idx + 1 < self._max_samples and self._stop_event.wait(self._interval_s):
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


def query_host_ram_pressure() -> tuple[float, float] | None:
    """Return ``(non_reclaimable_rss_gib, total_ram_gib)`` on Linux/POSIX hosts, or None.

    Prefers ``RssAnon + RssShmem`` over ``VmRSS`` when available in
    ``/proc/self/status`` so clean file-backed page cache from read-only
    ``mmap_mode="r"`` caches (``RssFile``, immediately kernel-reclaimable)
    does not trigger false-positive OOM SIGKILL warnings.
    """
    try:
        rss_kib: int | None = None
        rss_anon_kib: int | None = None
        rss_shmem_kib = 0
        with pathlib.Path("/proc/self/status").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kib = int(parts[1])
                elif line.startswith("RssAnon:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_anon_kib = int(parts[1])
                elif line.startswith("RssShmem:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_shmem_kib = int(parts[1])
        effective_kib = (
            (rss_anon_kib + rss_shmem_kib) if rss_anon_kib is not None else rss_kib
        )
        total_kib: int | None = None
        with pathlib.Path("/proc/meminfo").open(encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        total_kib = int(parts[1])
                    break
        if effective_kib is None or total_kib is None or total_kib <= 0:
            return None
        return (
            float(effective_kib) / float(1024**2),
            float(total_kib) / float(1024**2),
        )
    except (OSError, ValueError):
        return None


def query_cuda_vram_pressure(device: torch.device) -> tuple[float, float] | None:
    """Return ``(peak_reserved_gib, total_vram_gib)`` for a CUDA device, or None."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        total = float(torch.cuda.get_device_properties(device).total_memory)
        if total <= 0.0:
            return None
        peak = float(
            max(
                torch.cuda.max_memory_reserved(device),
                torch.cuda.memory_reserved(device),
            )
        )
        return (peak / float(1024**3), total / float(1024**3))
    except (RuntimeError, AssertionError, ValueError, TypeError):
        return None


def format_steady_perf_line(
    *,
    epoch_num: int,
    gpu_s: float,
    steps_per_epoch: int,
    batch_size: int,
    gpu_util_pct: float | None = None,
    gpu_mem_pct: float | None = None,
    peak_vram_gib: float | None = None,
    total_vram_gib: float | None = None,
) -> str:
    """Format a steady-state ``[perf-steady]`` throughput and utilization line."""
    steps = max(1, int(steps_per_epoch))
    ms_per_step = 1000.0 * float(gpu_s) / float(steps)
    samples_per_s = float(steps * max(1, int(batch_size))) / max(float(gpu_s), 1e-6)
    util_str = f"{gpu_util_pct:.0f}" if gpu_util_pct is not None else "na"
    mem_str = f"{gpu_mem_pct:.0f}" if gpu_mem_pct is not None else "na"
    vram_str = ""
    if (
        peak_vram_gib is not None
        and total_vram_gib is not None
        and float(total_vram_gib) > 0.0
    ):
        vram_pct = 100.0 * float(peak_vram_gib) / float(total_vram_gib)
        vram_str = (
            f" vram={float(peak_vram_gib):.2f}/{float(total_vram_gib):.2f}GiB"
            f"({vram_pct:.0f}%)"
        )
    return (
        f"[perf-steady] ep={int(epoch_num)} gpu_s={float(gpu_s):.2f} steps={steps} "
        f"ms_per_step={ms_per_step:.1f} samples_per_s={samples_per_s:.1f} "
        f"gpu_util_pct={util_str} gpu_mem_pct={mem_str}{vram_str}"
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
    cuda_saturated_max_ms_per_step: float = 300.0,
    tpu_steady_gpu_threshold_s: float = 110.0,
    tpu_saturated_max_ms_per_step: float = 300.0,
    data_stall_ratio_threshold: float = 0.15,
    low_gpu_util_threshold_pct: float = 75.0,
    steady_epoch: int = 2,
    peak_vram_gib: float | None = None,
    total_vram_gib: float | None = None,
    vram_spillover_ratio: float = 0.88,
    host_rss_gib: float | None = None,
    host_total_ram_gib: float | None = None,
    host_ram_oom_ratio: float = 0.85,
    prior_min_steady_gpu_s: float | None = None,
) -> list[str]:
    """Collect unified ``[PERF WARNING]`` messages for a completed epoch."""
    seen = warned_flags if warned_flags is not None else set()
    warnings: list[str] = []
    train_step_s = float(data_s) + float(gpu_s)
    if train_step_s >= 5.0 and (float(data_s) / max(train_step_s, 1e-6)) > float(
        data_stall_ratio_threshold
    ):
        stall_pct = 100.0 * float(data_s) / train_step_s
        thr_pct = 100.0 * float(data_stall_ratio_threshold)
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: CPU data stall "
            f"{data_s:.1f}s/{train_step_s:.1f}s ({stall_pct:.1f}% > {thr_pct:.0f}%; "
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
                and float(val_s) >= 1.0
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
    cuda_saturated_long_epoch = (
        bool(compiled)
        and amp_dtype in (torch.bfloat16, torch.float16)
        and gpu_util_pct is not None
        and float(gpu_util_pct) >= float(low_gpu_util_threshold_pct)
        and ms_per_step <= float(cuda_saturated_max_ms_per_step)
    )
    if (
        device.type == "cuda"
        and int(epoch_num) >= steady_ep
        and float(gpu_s) > float(cuda_steady_gpu_threshold_s)
        and "cuda_steady_gpu" not in seen
    ):
        if cuda_saturated_long_epoch:
            seen.add("cuda_steady_gpu")
        else:
            warnings.append(
                f"[PERF WARNING] epoch {int(epoch_num)}: CUDA steady-state GPU time "
                f"{gpu_s:.1f}s > {cuda_steady_gpu_threshold_s:.1f}s "
                f"({ms_per_step:.1f}ms/step; check batch_size, compile, mixed precision, "
                "or kernel fusion)."
            )
            seen.add("cuda_steady_gpu")

    tpu_saturated_long_epoch = (
        bool(compiled)
        and amp_dtype == torch.bfloat16
        and int(steps_per_epoch) > 0
        and ms_per_step <= float(tpu_saturated_max_ms_per_step)
    )
    if (
        device_mod.resolve_facade_attr("is_tpu_device", device_mod.is_tpu_device)(
            device
        )
        and int(epoch_num) >= steady_ep
        and float(gpu_s) > float(tpu_steady_gpu_threshold_s)
        and "tpu_remat" not in seen
        and not tpu_saturated_long_epoch
    ):
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: TPU steady-state step time "
            f"{gpu_s:.1f}s > {tpu_steady_gpu_threshold_s:.1f}s "
            f"({ms_per_step:.1f}ms/step; possible HBM remat "
            "cliff; consider smaller batch_size/d_model/num_layers or CUDA lane)."
        )
        seen.add("tpu_remat")

    if device.type == "cuda" and int(epoch_num) == steady_ep:
        if amp_dtype is None and float(gpu_s) >= 5.0 and "cuda_fp32" not in seen:
            warnings.append(
                f"[PERF WARNING] epoch {int(epoch_num)}: CUDA training running in fp32 without "
                f"bf16/fp16 AMP (gpu={gpu_s:.1f}s, {ms_per_step:.1f}ms/step)."
            )
            seen.add("cuda_fp32")
        if (not compiled) and float(gpu_s) >= 10.0 and "cuda_uncompiled" not in seen:
            warnings.append(
                f"[PERF WARNING] epoch {int(epoch_num)}: CUDA training running uncompiled eager "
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
                f"[PERF WARNING] epoch {int(epoch_num)}: low CUDA GPU utilization "
                f"{gpu_util_pct:.0f}% < {low_gpu_util_threshold_pct:.0f}% "
                f"(gpu={gpu_s:.1f}s, {ms_per_step:.1f}ms/step; GPU starved or "
                "under-batched)."
            )
            seen.add("low_gpu_util")

    if device.type == "cuda" and "cuda_vram_spillover" not in seen:
        vram_peak = peak_vram_gib
        vram_total = total_vram_gib
        if vram_peak is None or vram_total is None:
            queried = query_cuda_vram_pressure(device)
            if queried is not None:
                vram_peak, vram_total = queried
        if (
            vram_peak is not None
            and vram_total is not None
            and float(vram_total) > 0.0
            and (float(vram_peak) / float(vram_total)) >= float(vram_spillover_ratio)
        ):
            pct = 100.0 * float(vram_peak) / float(vram_total)
            warnings.append(
                f"[PERF WARNING] epoch {int(epoch_num)}: CUDA peak reserved VRAM "
                f"{float(vram_peak):.2f}/{float(vram_total):.2f} GiB "
                f"({pct:.0f}% >= {100.0 * float(vram_spillover_ratio):.0f}%; "
                "WDDM/VRAM spillover risk — check batch_size, expandable_segments, "
                "in-place aug, or empty_cache)."
            )
            seen.add("cuda_vram_spillover")

    if "host_ram_oom_risk" not in seen:
        rss_gib = host_rss_gib
        ram_gib = host_total_ram_gib
        if rss_gib is None or ram_gib is None:
            queried_ram = query_host_ram_pressure()
            if queried_ram is not None:
                rss_gib, ram_gib = queried_ram
        if (
            rss_gib is not None
            and ram_gib is not None
            and float(ram_gib) > 0.0
            and (float(rss_gib) / float(ram_gib)) >= float(host_ram_oom_ratio)
        ):
            pct = 100.0 * float(rss_gib) / float(ram_gib)
            warnings.append(
                f"[PERF WARNING] epoch {int(epoch_num)}: host RSS "
                f"{float(rss_gib):.2f}/{float(ram_gib):.2f} GiB "
                f"({pct:.0f}% >= {100.0 * float(host_ram_oom_ratio):.0f}%; "
                "OOM SIGKILL risk — reduce lazy_mert_cache_size or num_workers)."
            )
            seen.add("host_ram_oom_risk")

    if (
        device.type == "cuda"
        and int(epoch_num) > steady_ep
        and prior_min_steady_gpu_s is not None
        and float(prior_min_steady_gpu_s) >= 5.0
        and float(gpu_s) > 2.0 * float(prior_min_steady_gpu_s)
        and (float(gpu_s) - float(prior_min_steady_gpu_s)) >= 30.0
        and "cuda_gpu_spike" not in seen
    ):
        ratio = float(gpu_s) / float(prior_min_steady_gpu_s)
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: CUDA GPU time spiked "
            f"{float(gpu_s):.1f}s vs prior steady min {float(prior_min_steady_gpu_s):.1f}s "
            f"({ratio:.1f}x; possible WDDM paging, thermal throttle, or swap thrash)."
        )
        seen.add("cuda_gpu_spike")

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
    "query_cuda_vram_pressure",
    "query_host_ram_pressure",
]
