"""Shared PyTorch device, seeding, mixed-precision, EMA, and LR utilities."""

from __future__ import annotations

import importlib
import importlib.util  # noqa: F401 - preserved for mock.patch.object(runtime.importlib.util, ...)

from stepcovnet.core import audio_io
from stepcovnet.runtime import compile as compile_mod
from stepcovnet.runtime import device, ema, facade, perf, tpu

# Public re-exports from submodules.
XLA_ENV_MARKERS = device.XLA_ENV_MARKERS
autocast_context = device.autocast_context
configure_cuda_performance = device.configure_cuda_performance
create_summary_writer = device.create_summary_writer
get_xla_device = device.get_xla_device
is_native_tpu_available = device.is_native_tpu_available
is_tpu_device = device.is_tpu_device
is_xla_available = device.is_xla_available
is_xla_device = device.is_xla_device
resolve_amp_dtype = device.resolve_amp_dtype
resolve_device = device.resolve_device
resolve_facade_attr = device.resolve_facade_attr
set_seed = device.set_seed

TPU_CLIP_CACHE = tpu.TPU_CLIP_CACHE
adam_step_kernel = tpu.adam_step_kernel
clip_grad_norm = tpu.clip_grad_norm
clip_grads_by_norm_kernel = tpu.clip_grads_by_norm_kernel
compile_tpu_callable = tpu.compile_tpu_callable
mark_step = tpu.mark_step
optimizer_step = tpu.optimizer_step
prepare_model_for_tpu = tpu.prepare_model_for_tpu
should_tpu_sync_step = tpu.should_tpu_sync_step
synchronize = tpu.synchronize
try_tpu_compiled_adam_step = tpu.try_tpu_compiled_adam_step

compile_for_device = compile_mod.compile_for_device
compute_warmup_cosine_lr = compile_mod.compute_warmup_cosine_lr
configure_inductor_cache_env = compile_mod.configure_inductor_cache_env
configure_inductor_for_host = compile_mod.configure_inductor_for_host
default_inductor_cache_dir = compile_mod.default_inductor_cache_dir
eager_compile_scope = compile_mod.eager_compile_scope
get_system_ram_gib = compile_mod.get_system_ram_gib
mark_dynamic_dims = compile_mod.mark_dynamic_dims
supports_fused_adam = compile_mod.supports_fused_adam
to_cpu_state = compile_mod.to_cpu_state

ModelEMA = ema.ModelEMA
ema_update_kernel = ema.ema_update_kernel

AUDIO_LOAD_CACHE = perf.AUDIO_LOAD_CACHE
AUDIO_LOAD_LOCK = perf.AUDIO_LOAD_LOCK
GpuUtilSampler = perf.GpuUtilSampler
MAX_AUDIO_LOAD_CACHE = perf.MAX_AUDIO_LOAD_CACHE
collect_epoch_perf_warnings = perf.collect_epoch_perf_warnings
format_amp_name = perf.format_amp_name
format_perf_meta_line = perf.format_perf_meta_line
format_steady_perf_line = perf.format_steady_perf_line
load_audio = audio_io.load_audio
decode_audio_ffmpeg = audio_io.decode_audio_ffmpeg
probe_audio_duration = audio_io.probe_audio_duration
transcode_to_wav_if_needed = audio_io.transcode_to_wav_if_needed
load_mono_audio_cached = perf.load_mono_audio_cached
query_cuda_utilization = perf.query_cuda_utilization

# Non-__all__ compatibility aliases for pre-split private names.
_XLA_ENV_MARKERS = XLA_ENV_MARKERS
_get_xla_device = get_xla_device
_clip_grads_by_norm_kernel = clip_grads_by_norm_kernel
_TPU_CLIP_CACHE = TPU_CLIP_CACHE
_adam_step_kernel = adam_step_kernel
_try_tpu_compiled_adam_step = try_tpu_compiled_adam_step
_ema_update_kernel = ema_update_kernel
_format_amp_name = format_amp_name
_AUDIO_LOAD_LOCK = AUDIO_LOAD_LOCK
_AUDIO_LOAD_CACHE = AUDIO_LOAD_CACHE
_MAX_AUDIO_LOAD_CACHE = MAX_AUDIO_LOAD_CACHE

__all__ = [
    "AUDIO_LOAD_CACHE",
    "AUDIO_LOAD_LOCK",
    "GpuUtilSampler",
    "MAX_AUDIO_LOAD_CACHE",
    "ModelEMA",
    "TPU_CLIP_CACHE",
    "XLA_ENV_MARKERS",
    "adam_step_kernel",
    "autocast_context",
    "clip_grad_norm",
    "clip_grads_by_norm_kernel",
    "collect_epoch_perf_warnings",
    "compile_for_device",
    "compile_tpu_callable",
    "compute_warmup_cosine_lr",
    "configure_cuda_performance",
    "configure_inductor_cache_env",
    "configure_inductor_for_host",
    "create_summary_writer",
    "decode_audio_ffmpeg",
    "default_inductor_cache_dir",
    "eager_compile_scope",
    "ema_update_kernel",
    "facade",
    "format_amp_name",
    "format_perf_meta_line",
    "format_steady_perf_line",
    "get_system_ram_gib",
    "get_xla_device",
    "is_native_tpu_available",
    "is_tpu_device",
    "is_xla_available",
    "is_xla_device",
    "load_audio",
    "load_mono_audio_cached",
    "mark_dynamic_dims",
    "mark_step",
    "optimizer_step",
    "prepare_model_for_tpu",
    "probe_audio_duration",
    "query_cuda_utilization",
    "resolve_amp_dtype",
    "resolve_device",
    "resolve_facade_attr",
    "set_seed",
    "should_tpu_sync_step",
    "supports_fused_adam",
    "synchronize",
    "to_cpu_state",
    "transcode_to_wav_if_needed",
    "try_tpu_compiled_adam_step",
]
