"""Device detection, seeding, CUDA backend tuning, and AMP context helpers."""

from __future__ import annotations

import builtins
import contextlib
import importlib
import importlib.util
import os
import pathlib
import random
import sys
import warnings
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from torch.utils import tensorboard

XLA_ENV_MARKERS: tuple[str, ...] = (
    "PJRT_DEVICE",
    "TPU_NAME",
    "COLAB_TPU_ADDR",
    "XRT_TPU_CONFIG",
    "TPU_ACCELERATOR_TYPE",
)


def resolve_facade_attr[T](name: str, fallback: T) -> T:
    """Resolve ``name`` on the ``stepcovnet.runtime`` facade when patched in tests."""
    mod = sys.modules.get("stepcovnet.runtime")
    if mod is not None and hasattr(mod, name):
        return getattr(mod, name)  # type: ignore[return-value]
    return fallback


def create_summary_writer(log_dir: str | pathlib.Path) -> tensorboard.SummaryWriter:
    """Lazily instantiate a TensorBoard SummaryWriter.

    Defers importing ``torch.utils.tensorboard`` (which eagerly imports
    ``tensorflow`` when installed) until training actually starts writing logs.

    Args:
        log_dir: Target TensorBoard event log directory.

    Returns:
        Initialized :class:`torch.utils.tensorboard.SummaryWriter`.
    """
    from torch.utils import tensorboard  # noqa: PLC0415

    return tensorboard.SummaryWriter(log_dir=str(log_dir))


def is_xla_device(device: torch.device) -> bool:
    """Return whether ``device`` is a PyTorch/XLA (``xla``) device."""
    return device.type == "xla"


def is_tpu_device(device: torch.device) -> bool:
    """Return whether ``device`` targets a TPU backend (native ``tpu`` or ``xla``)."""
    return device.type in ("tpu", "xla")


def is_native_tpu_available() -> bool:
    """Return whether PyTorch's native ``torch_tpu`` (``tpu``) backend is ready.

    Lazily imports ``torch_tpu`` when installed so ``torch.tpu`` is registered
    before checking availability via ``torch.accelerator`` (falling back to
    ``torch.tpu.is_available()`` on older PyTorch builds).
    """
    hasattr_fn = resolve_facade_attr("hasattr", builtins.hasattr)
    find_spec_fn = getattr(
        getattr(resolve_facade_attr("importlib", importlib), "util", importlib.util),
        "find_spec",
        importlib.util.find_spec,
    )
    if not hasattr_fn(torch, "tpu") and find_spec_fn("torch_tpu") is not None:
        try:
            __import__("torch_tpu")
        except Exception:  # noqa: BLE001
            return False
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None:
        return False
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr_fn(acc, "is_available"):
        try:
            if not acc.is_available():
                return False
            if hasattr_fn(acc, "current_accelerator"):
                cur = acc.current_accelerator()
                if cur is not None:
                    return cur.type == "tpu"
        except Exception:  # noqa: BLE001
            return False
    if hasattr_fn(tpu_mod, "is_available"):
        try:
            return bool(tpu_mod.is_available())
        except Exception:  # noqa: BLE001
            return False
    return False


def is_xla_available() -> bool:
    """Return whether ``torch_xla`` is installed in an active XLA/TPU runtime."""
    find_spec_fn = getattr(
        getattr(resolve_facade_attr("importlib", importlib), "util", importlib.util),
        "find_spec",
        importlib.util.find_spec,
    )
    if find_spec_fn("torch_xla") is None:
        return False
    return any(os.environ.get(name, "").strip() for name in XLA_ENV_MARKERS)


def get_xla_device() -> torch.device:
    """Resolve the active PyTorch/XLA device."""
    find_spec_fn = getattr(
        getattr(resolve_facade_attr("importlib", importlib), "util", importlib.util),
        "find_spec",
        importlib.util.find_spec,
    )
    if find_spec_fn("torch_xla") is None:
        raise RuntimeError(
            "XLA device requested, but torch_xla is not installed in this environment."
        )
    import torch_xla  # type: ignore[import-not-found]  # noqa: PLC0415

    if hasattr(torch_xla, "device"):
        return torch_xla.device()
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

    return xm.xla_device()


def resolve_device(device: str | torch.device | None = None) -> torch.device:
    """Resolve the target compute device.

    Prefers CUDA, then TPU (native ``torch_tpu`` or ``torch_xla``), then Apple
    MPS, then CPU when ``device`` is ``None`` or ``"auto"``.
    """
    if isinstance(device, torch.device):
        return device
    native_tpu_fn = resolve_facade_attr(
        "is_native_tpu_available", is_native_tpu_available
    )
    xla_avail_fn = resolve_facade_attr("is_xla_available", is_xla_available)
    find_spec_fn = getattr(
        getattr(resolve_facade_attr("importlib", importlib), "util", importlib.util),
        "find_spec",
        importlib.util.find_spec,
    )
    if device is not None and str(device).strip().lower() not in ("", "auto"):
        raw = str(device).strip()
        norm = raw.lower()
        if norm == "tpu" or norm.startswith("tpu:"):
            if native_tpu_fn():
                return torch.device(raw)
            if find_spec_fn("torch_xla") is not None:
                return get_xla_device()
            raise RuntimeError(
                "TPU requested, but neither torch_tpu nor torch_xla is available."
            )
        if norm == "xla" or norm.startswith("xla:"):
            if find_spec_fn("torch_xla") is not None:
                return get_xla_device()
            if native_tpu_fn():
                return torch.device("tpu")
            raise RuntimeError(
                "XLA requested, but neither torch_xla nor torch_tpu is available."
            )
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if native_tpu_fn():
        return torch.device("tpu")
    if xla_avail_fn():
        return get_xla_device()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, CUDA, and TPU/XLA RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if resolve_facade_attr("is_native_tpu_available", is_native_tpu_available)():
        warnings.filterwarnings(
            "ignore",
            message=r".*Attempted to insert a get_attr Node with no underlying reference.*",
            category=UserWarning,
            module=r"torch_tpu\._internal\.compile\.fx_passes\.sink_get_attr_constants",
        )
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "manual_seed_all"):
            with contextlib.suppress(Exception), warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    message=r".*manual_seed_all is experimental.*",
                    category=UserWarning,
                )
                tpu_mod.manual_seed_all(seed)
    elif resolve_facade_attr("is_xla_available", is_xla_available)():
        with contextlib.suppress(Exception):
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

            xm.set_rng_state(int(seed))


def resolve_amp_dtype(
    precision: str,
    device: torch.device,
) -> torch.dtype | None:
    """Map a precision setting and device to an autocast dtype."""
    mode = precision.strip().lower()
    if mode not in ("fp32", "bf16", "fp16", "auto"):
        raise ValueError(
            f"precision must be one of ('fp32', 'bf16', 'fp16', 'auto'), "
            f"got {precision!r}"
        )
    if mode == "fp32":
        return None
    if resolve_facade_attr("is_tpu_device", is_tpu_device)(device):
        return torch.bfloat16
    if device.type == "cuda":
        major, _ = torch.cuda.get_device_capability(device)
        native_bf16 = major >= 8 and torch.cuda.is_bf16_supported()
        if mode == "bf16":
            return torch.bfloat16 if native_bf16 else torch.float16
        if mode == "fp16":
            return torch.float16
        return torch.bfloat16 if native_bf16 else torch.float16
    if mode == "bf16" and device.type == "cpu":
        return torch.bfloat16
    return None


def configure_cuda_performance(
    device: torch.device,
    *,
    allow_tf32: bool = True,
    cudnn_benchmark: bool = True,
) -> bool:
    """Enable cuDNN autotuning on CUDA GPUs and TF32 on Ampere+ (SM 8.0+)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if cudnn_benchmark and not torch.backends.cudnn.deterministic:
        torch.backends.cudnn.benchmark = True
    major, _ = torch.cuda.get_device_capability(device)
    if major < 8:
        return False
    torch.backends.cuda.matmul.allow_tf32 = bool(allow_tf32)
    torch.backends.cudnn.allow_tf32 = bool(allow_tf32)
    return bool(allow_tf32)


@contextlib.contextmanager
def autocast_context(
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> Iterator[None]:
    """Context manager enabling autocast when ``amp_dtype`` is set."""
    if amp_dtype is None:
        yield
        return
    device_type = device.type if device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):  # type: ignore[attr-defined]
        yield


def _getattr_any(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


__all__ = [
    "XLA_ENV_MARKERS",
    "autocast_context",
    "configure_cuda_performance",
    "create_summary_writer",
    "get_xla_device",
    "is_native_tpu_available",
    "is_tpu_device",
    "is_xla_available",
    "is_xla_device",
    "resolve_amp_dtype",
    "resolve_device",
    "resolve_facade_attr",
    "set_seed",
]
