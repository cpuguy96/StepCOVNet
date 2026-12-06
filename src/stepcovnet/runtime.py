"""Shared PyTorch device, seeding, mixed-precision, EMA, and LR utilities."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import pathlib
import random
import subprocess
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch import nn

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

_XLA_ENV_MARKERS = (
    "PJRT_DEVICE",
    "TPU_NAME",
    "COLAB_TPU_ADDR",
    "XRT_TPU_CONFIG",
    "TPU_ACCELERATOR_TYPE",
)


def create_summary_writer(log_dir: str | pathlib.Path) -> SummaryWriter:
    """Lazily instantiate a TensorBoard SummaryWriter.

    Defers importing ``torch.utils.tensorboard`` (which eagerly imports
    ``tensorflow`` when installed) until training actually starts writing logs.

    Args:
        log_dir: Target TensorBoard event log directory.

    Returns:
        Initialized :class:`torch.utils.tensorboard.SummaryWriter`.
    """
    from torch.utils.tensorboard import SummaryWriter  # noqa: PLC0415

    return SummaryWriter(log_dir=str(log_dir))


def is_xla_device(device: torch.device) -> bool:
    """Return whether ``device`` is a PyTorch/XLA (``xla``) device.

    Args:
        device: Target compute device.

    Returns:
        ``True`` when ``device.type == "xla"``.
    """
    return device.type == "xla"


def is_tpu_device(device: torch.device) -> bool:
    """Return whether ``device`` targets a TPU backend (native ``tpu`` or ``xla``).

    Args:
        device: Target compute device.

    Returns:
        ``True`` when ``device.type`` is ``"tpu"`` or ``"xla"``.
    """
    return device.type in ("tpu", "xla")


def is_native_tpu_available() -> bool:
    """Return whether PyTorch's native ``torch_tpu`` (``tpu``) backend is ready.

    Lazily imports ``torch_tpu`` when installed so ``torch.tpu`` is registered
    before checking availability via ``torch.accelerator`` (falling back to
    ``torch.tpu.is_available()`` on older PyTorch builds).

    Returns:
        ``True`` if the native ``tpu`` backend is available.
    """
    if not hasattr(torch, "tpu") and importlib.util.find_spec("torch_tpu") is not None:
        try:
            __import__("torch_tpu")
        except Exception:  # noqa: BLE001
            return False
    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None:
        return False
    acc = getattr(torch, "accelerator", None)
    if acc is not None and hasattr(acc, "is_available"):
        try:
            if not acc.is_available():
                return False
            if hasattr(acc, "current_accelerator"):
                cur = acc.current_accelerator()
                if cur is not None:
                    return cur.type == "tpu"
        except Exception:  # noqa: BLE001
            return False
    if hasattr(tpu_mod, "is_available"):
        try:
            return bool(tpu_mod.is_available())
        except Exception:  # noqa: BLE001
            return False
    return False


def is_xla_available() -> bool:
    """Return whether ``torch_xla`` is installed in an active XLA/TPU runtime.

    Requires an explicit XLA/TPU environment marker so a CPU-only ``torch_xla``
    package does not hijack ``"auto"`` device resolution on CPU hosts.

    Returns:
        ``True`` when ``torch_xla`` is importable and XLA env vars are set.
    """
    if importlib.util.find_spec("torch_xla") is None:
        return False
    return any(os.environ.get(name, "").strip() for name in _XLA_ENV_MARKERS)


def _get_xla_device() -> torch.device:
    """Resolve the active PyTorch/XLA device.

    Returns:
        Active XLA :class:`torch.device`.

    Raises:
        RuntimeError: If ``torch_xla`` is not installed or initialization fails.
    """
    if importlib.util.find_spec("torch_xla") is None:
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

    Args:
        device: Explicit device string/object or ``None`` / ``"auto"``.

    Returns:
        Resolved :class:`torch.device`.

    Raises:
        RuntimeError: If ``"tpu"`` or ``"xla"`` is requested when unavailable.
    """
    if isinstance(device, torch.device):
        return device
    if device is not None and str(device).strip().lower() not in ("", "auto"):
        raw = str(device).strip()
        norm = raw.lower()
        if norm == "tpu" or norm.startswith("tpu:"):
            if is_native_tpu_available():
                return torch.device(raw)
            if importlib.util.find_spec("torch_xla") is not None:
                return _get_xla_device()
            raise RuntimeError(
                "TPU requested, but neither torch_tpu nor torch_xla is available."
            )
        if norm == "xla" or norm.startswith("xla:"):
            if importlib.util.find_spec("torch_xla") is not None:
                return _get_xla_device()
            if is_native_tpu_available():
                return torch.device("tpu")
            raise RuntimeError(
                "XLA requested, but neither torch_xla nor torch_tpu is available."
            )
        return torch.device(raw)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if is_native_tpu_available():
        return torch.device("tpu")
    if is_xla_available():
        return _get_xla_device()
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch, CUDA, and TPU/XLA RNGs.

    Args:
        seed: Reproducibility seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if is_native_tpu_available():
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "manual_seed_all"):
            with contextlib.suppress(Exception):
                tpu_mod.manual_seed_all(seed)
    elif is_xla_available():
        with contextlib.suppress(Exception):
            import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

            xm.set_rng_state(int(seed))


def resolve_amp_dtype(
    precision: str,
    device: torch.device,
) -> torch.dtype | None:
    """Map a precision setting and device to an autocast dtype.

    Args:
        precision: One of ``"fp32"``, ``"bf16"``, ``"fp16"``, or ``"auto"``.
        device: Target compute device.

    Returns:
        ``torch.bfloat16``, ``torch.float16``, or ``None`` (fp32).

    Raises:
        ValueError: If ``precision`` is not recognized.
    """
    mode = precision.strip().lower()
    if mode not in ("fp32", "bf16", "fp16", "auto"):
        raise ValueError(
            f"precision must be one of ('fp32', 'bf16', 'fp16', 'auto'), "
            f"got {precision!r}"
        )
    if mode == "fp32":
        return None
    if is_tpu_device(device):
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
    """Enable cuDNN autotuning on CUDA GPUs and TF32 on Ampere+ (SM 8.0+).

    Args:
        device: Target compute device.
        allow_tf32: Desired TF32 setting on SM 8.0+ GPUs.
        cudnn_benchmark: Enable ``torch.backends.cudnn.benchmark`` when
            ``torch.backends.cudnn.deterministic`` is ``False``.

    Returns:
        ``True`` if running on an SM 8.0+ CUDA GPU and TF32 flags were applied,
        else ``False``.
    """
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
    """Context manager enabling autocast when ``amp_dtype`` is set.

    Args:
        device: Compute device.
        amp_dtype: Autocast dtype or ``None`` to run in full fp32.

    Yields:
        None: Control inside the autocast (or no-op) context.
    """
    if amp_dtype is None:
        yield
        return
    device_type = device.type if device.type in ("cuda", "cpu", "tpu", "xla") else "cpu"
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype):  # type: ignore[attr-defined]
        yield


def mark_step(device: torch.device) -> None:
    """Flush pending lazy/async graph execution on XLA or native TPU devices.

    Synchronizing once per step on native ``tpu`` prevents host prefetch queues
    from racing ahead of ``MaterializationWorker`` and exhausting TPU HBM.

    Args:
        device: Target compute device.
    """
    if device.type == "tpu":
        synchronize(device)
        return
    if not is_xla_device(device):
        return
    import torch_xla  # type: ignore[import-not-found]  # noqa: PLC0415

    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
        return
    import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

    xm.mark_step()


def compile_tpu_callable(
    fn: Any,
    device: torch.device,
    *,
    backend: str = "tpu",
) -> Any:
    """Compile ``fn`` on native ``tpu`` with clean eager fallback.

    Args:
        fn: Callable or module to compile.
        device: Target compute device.
        backend: ``torch.compile`` backend name (default ``"tpu"``).

    Returns:
        Compiled callable when supported on ``tpu``, else ``fn`` unchanged.
    """
    if device.type != "tpu" or not hasattr(torch, "compile"):
        return fn
    try:
        return torch.compile(fn, backend=backend)
    except (RuntimeError, TypeError, AssertionError, NotImplementedError) as exc:
        print(
            f"[WARN] torch.compile(backend={backend!r}) failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        return fn


def _clip_grads_by_norm_kernel(
    max_norm: float,
    *grads: torch.Tensor,
) -> torch.Tensor:
    """Clip ``grads`` in-place by global L2 norm using pure static tensor ops."""
    sq_norms = torch.stack([torch.sum(g.float() * g.float()) for g in grads])
    total_norm = torch.sqrt(sq_norms.sum())
    scale = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
    for g in grads:
        g.mul_(scale.to(dtype=g.dtype))
    return total_norm


_TPU_CLIP_CACHE: dict[tuple[torch.device, int], Any] = {}


@torch.no_grad()
def clip_grad_norm(
    parameters: Any,
    max_norm: float,
    device: torch.device,
) -> torch.Tensor:
    """Clip parameter gradients by global L2 norm, compiled on native ``tpu``.

    Uses a static-shape compiled kernel when parameters reside on a native
    ``tpu`` device, with automatic fallback to
    ``torch.nn.utils.clip_grad_norm_`` on non-TPU devices, CPU-mocked tests,
    or unsupported backends.

    Args:
        parameters: Iterable of model parameters.
        max_norm: Maximum global L2 gradient norm.
        device: Target compute device.

    Returns:
        Scalar total gradient norm tensor before clipping.
    """
    params = list(parameters)
    if device.type != "tpu" or not hasattr(torch, "compile"):
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads or grads[0].device.type != "tpu":
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    cache_key = (grads[0].device, len(grads))
    compiled_fn = _TPU_CLIP_CACHE.get(cache_key)
    if compiled_fn is False:
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    if compiled_fn is None:
        compiled_fn = compile_tpu_callable(_clip_grads_by_norm_kernel, device)
        if compiled_fn is _clip_grads_by_norm_kernel:
            _TPU_CLIP_CACHE[cache_key] = False
            return torch.nn.utils.clip_grad_norm_(params, max_norm)
        _TPU_CLIP_CACHE[cache_key] = compiled_fn
    try:
        return compiled_fn(float(max_norm), *grads)
    except (RuntimeError, TypeError, AssertionError, NotImplementedError) as exc:
        print(
            f"[WARN] compiled TPU clip_grad_norm failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        _TPU_CLIP_CACHE[cache_key] = False
        return torch.nn.utils.clip_grad_norm_(params, max_norm)


def _adam_step_kernel(
    decoupled_wd: bool,
    group_specs: tuple[tuple[int, float, float, float, float], ...],
    *tensors: torch.Tensor,
) -> None:
    """Run one fused static-shape Adam/AdamW step across all parameter groups.

    ``tensors`` layout: ``(*lr_tensors, *params, *grads, *exp_avgs, *exp_avg_sqs, *steps)``.
    """
    n_groups = len(group_specs)
    n_params = sum(spec[0] for spec in group_specs)
    lr_tensors = tensors[:n_groups]
    body = tensors[n_groups:]
    idx = 0
    for g_idx, (g_size, beta1, beta2, eps, weight_decay) in enumerate(group_specs):
        lr_t = lr_tensors[g_idx]
        one_minus_b1 = 1.0 - beta1
        one_minus_b2 = 1.0 - beta2
        for _ in range(g_size):
            p = body[idx]
            g = body[n_params + idx]
            m = body[2 * n_params + idx]
            v = body[3 * n_params + idx]
            s = body[4 * n_params + idx]
            s.add_(1.0)
            bias_corr1 = 1.0 - beta1**s
            bias_corr2_sqrt = torch.sqrt(1.0 - beta2**s)
            step_size = lr_t / bias_corr1
            if weight_decay != 0.0:
                if decoupled_wd:
                    p.mul_(1.0 - lr_t * weight_decay)
                else:
                    g = g + weight_decay * p
            m.mul_(beta1).add_(g, alpha=one_minus_b1)
            v.mul_(beta2).addcmul_(g, g, value=one_minus_b2)
            denom = (torch.sqrt(v) / bias_corr2_sqrt) + eps
            p.sub_(step_size * (m / denom))
            idx += 1


@torch.no_grad()
def _try_tpu_compiled_adam_step(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> bool:
    """Execute a compiled Adam/AdamW step on real native ``tpu`` tensors."""
    if getattr(optimizer, "_stepcovnet_tpu_opt_disabled", False):
        return False
    if not isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        return False
    if not hasattr(torch, "compile"):
        return False

    decoupled_wd = isinstance(optimizer, torch.optim.AdamW)
    lr_tensors: list[torch.Tensor] = []
    group_specs: list[tuple[int, float, float, float, float]] = []
    params_list: list[torch.Tensor] = []
    grads_list: list[torch.Tensor] = []
    m_list: list[torch.Tensor] = []
    v_list: list[torch.Tensor] = []
    s_list: list[torch.Tensor] = []
    active_sig: list[int] = []

    lr_cache: dict[int, tuple[torch.Tensor, float | None]] = getattr(
        optimizer, "_stepcovnet_tpu_lr_tensors", {}
    )
    optimizer._stepcovnet_tpu_lr_tensors = lr_cache  # type: ignore[attr-defined]

    for g_idx, group in enumerate(optimizer.param_groups):
        if group.get("amsgrad", False) or group.get("maximize", False):
            return False
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])
        wd = float(group["weight_decay"])
        lr_val = float(group["lr"])
        count = 0
        group_dev: torch.device | None = None
        for p in group["params"]:
            if p.grad is None:
                continue
            if p.device.type != "tpu" or not p.is_floating_point() or p.grad.is_sparse:
                return False
            group_dev = p.device
            state = optimizer.state[p]
            if not state:
                state["step"] = torch.zeros((), dtype=torch.float32, device=p.device)
                state["exp_avg"] = torch.zeros_like(p)
                state["exp_avg_sq"] = torch.zeros_like(p)
            else:
                step_t = state["step"]
                if not isinstance(step_t, torch.Tensor):
                    state["step"] = torch.tensor(
                        float(step_t), dtype=torch.float32, device=p.device
                    )
                elif step_t.device != p.device or step_t.dtype != torch.float32:
                    state["step"] = step_t.to(device=p.device, dtype=torch.float32)
            params_list.append(p)
            grads_list.append(p.grad)
            m_list.append(state["exp_avg"])
            v_list.append(state["exp_avg_sq"])
            s_list.append(state["step"])
            active_sig.append(id(p))
            count += 1
        if count == 0:
            continue
        assert group_dev is not None
        cached_lr = lr_cache.get(g_idx)
        if cached_lr is None or cached_lr[0].device != group_dev:
            lr_t = torch.tensor(lr_val, dtype=torch.float32, device=group_dev)
            lr_cache[g_idx] = (lr_t, lr_val)
        else:
            lr_t, prev_lr = cached_lr
            if prev_lr != lr_val:
                lr_t.fill_(lr_val)
                lr_cache[g_idx] = (lr_t, lr_val)
        lr_tensors.append(lr_t)
        group_specs.append((count, float(beta1), float(beta2), eps, wd))

    if not params_list:
        return True

    compiled_cache: dict[tuple[int, ...], Any] = getattr(
        optimizer, "_stepcovnet_tpu_step_cache", {}
    )
    optimizer._stepcovnet_tpu_step_cache = compiled_cache  # type: ignore[attr-defined]
    sig_key = tuple(active_sig)
    compiled_fn = compiled_cache.get(sig_key)
    if compiled_fn is None:
        compiled_fn = compile_tpu_callable(_adam_step_kernel, device)
        if compiled_fn is _adam_step_kernel:
            optimizer._stepcovnet_tpu_opt_disabled = True  # type: ignore[attr-defined]
            return False
        compiled_cache[sig_key] = compiled_fn

    try:
        compiled_fn(
            decoupled_wd,
            tuple(group_specs),
            *lr_tensors,
            *params_list,
            *grads_list,
            *m_list,
            *v_list,
            *s_list,
        )
        return True
    except (RuntimeError, TypeError, AssertionError, NotImplementedError) as exc:
        print(
            f"[WARN] compiled TPU optimizer_step failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        optimizer._stepcovnet_tpu_opt_disabled = True  # type: ignore[attr-defined]
        return False


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    barrier: bool = True,
    compile_tpu: bool = True,
) -> None:
    """Run an optimizer step cleanly across CUDA, CPU, native TPU, and XLA.

    Uses a static-shape compiled Adam/AdamW update on real native ``tpu``
    devices when ``compile_tpu=True``, with clean fallback to
    ``optimizer.step()``.

    Args:
        optimizer: Optimizer instance.
        device: Target compute device.
        barrier: Synchronize after the step on ``xla`` and native ``tpu``
            devices (set ``False`` when EMA update runs immediately afterward).
        compile_tpu: Allow static-shape compiled AdamW update on native ``tpu``
            (Stage-2 models with ~250+ parameter tensors run faster with eager
            ``optimizer.step()`` alongside compiled clip and EMA).
    """
    if is_xla_device(device):
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

        xm.optimizer_step(optimizer, barrier=barrier)
        return
    if device.type == "tpu":
        if not (compile_tpu and _try_tpu_compiled_adam_step(optimizer, device)):
            optimizer.step()
        if barrier:
            synchronize(device)
        return
    optimizer.step()


def synchronize(device: torch.device) -> None:
    """Synchronize pending asynchronous device execution when supported.

    Args:
        device: Target compute device.
    """
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "tpu":
        acc = getattr(torch, "accelerator", None)
        if acc is not None and hasattr(acc, "synchronize"):
            acc.synchronize()
        else:
            tpu_mod = getattr(torch, "tpu", None)
            if tpu_mod is not None and hasattr(tpu_mod, "synchronize"):
                tpu_mod.synchronize()
    elif is_xla_device(device):
        mark_step(device)


def prepare_model_for_tpu(model: nn.Module, device: torch.device) -> nn.Module:
    """Wrap ``nn.LayerNorm`` layers for BF16 autocast stability on native TPU.

    ``torch_tpu 0.2.0`` can emit a StableHLO ``layer_norm`` operand dtype
    mismatch when ``float32`` LayerNorm parameters receive ``bfloat16`` inputs
    under autocast. Casting LayerNorm inputs to ``float32`` and outputs back
    to input dtype avoids the lowering error while preserving exact
    ``state_dict`` parameter names.

    Args:
        model: Target PyTorch module.
        device: Target compute device.

    Returns:
        The (optionally adapted) ``model`` instance.
    """
    if device.type != "tpu":
        return model
    for mod in model.modules():
        if isinstance(mod, nn.LayerNorm) and not getattr(
            mod, "_stepcovnet_tpu_ln_wrapped", False
        ):
            orig_forward = mod.forward

            def _fp32_ln_forward(
                x: torch.Tensor,
                _orig: Any = orig_forward,
            ) -> torch.Tensor:
                dt = x.dtype
                if dt in (torch.bfloat16, torch.float16):
                    return _orig(x.float()).to(dt)
                return _orig(x)

            mod.forward = _fp32_ln_forward  # type: ignore[method-assign]
            mod._stepcovnet_tpu_ln_wrapped = True  # type: ignore[attr-defined]
    return model


def get_system_ram_gib() -> float | None:
    """Return total Linux/POSIX host RAM in GiB from ``/proc/meminfo``, or None."""
    meminfo = pathlib.Path("/proc/meminfo")
    if not meminfo.is_file():
        return None
    try:
        for line in meminfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                parts = line.split()
                if len(parts) >= 2:
                    kb = int(parts[1])
                    return float(kb) / (1024.0 * 1024.0)
    except OSError:
        return None
    return None


def configure_inductor_for_host() -> int | None:
    """Cap TorchInductor compile worker count on constrained-RAM hosts.

    On high-core / low-RAM WSL VMs (e.g. 24 cores / 15 GiB RAM), Inductor's
    default ``compile_threads`` spawns 24 fork workers that can exhaust RAM and
    stall in swap. Bounding ``compile_threads`` avoids OOM/swap storms while
    preserving ``torch.compile`` speedups.

    Returns:
        Effective ``torch._inductor.config.compile_threads`` if updated, else
        ``None``.
    """
    mem_gib = get_system_ram_gib()
    if mem_gib is None or mem_gib > 36.0:
        return None
    max_threads = 2 if mem_gib <= 20.0 else 4
    try:
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        current = int(getattr(inductor_config, "compile_threads", max_threads))
        if current > max_threads:
            inductor_config.compile_threads = max_threads
            return max_threads
        return current
    except Exception:  # noqa: BLE001
        return None


def compile_for_device(
    model: nn.Module,
    device: torch.device,
    *,
    enable: bool = False,
    dynamic: bool | None = None,
    mode: str | None = None,
) -> nn.Module:
    """Apply graph compilation matched to ``device``.

    Uses ``torch.compile(model, backend="tpu")`` automatically on native
    ``torch_tpu`` devices, skips compilation on legacy ``xla`` devices, and
    respects ``enable`` elsewhere.

    Args:
        model: Target PyTorch module.
        device: Target compute device.
        enable: Explicit ``torch.compile`` request for non-TPU backends.
        dynamic: Optional ``dynamic`` flag forwarded to ``torch.compile`` on
            non-TPU backends.
        mode: Optional compilation ``mode`` forwarded to ``torch.compile`` on
            non-TPU backends.

    Returns:
        Compiled module (or original ``model`` when compilation is skipped).
    """
    if is_xla_device(device) or not hasattr(torch, "compile"):
        return model
    if device.type == "tpu":
        return torch.compile(model, backend="tpu")  # type: ignore[return-value]
    if enable:
        configure_inductor_for_host()
        compile_kwargs: dict[str, Any] = {}
        if dynamic is not None:
            compile_kwargs["dynamic"] = bool(dynamic)
        if mode is not None:
            compile_kwargs["mode"] = str(mode)
        return torch.compile(model, **compile_kwargs)  # type: ignore[return-value]
    return model


def to_cpu_state(obj: Any) -> Any:
    """Recursively detach and move tensor leaves in ``obj`` to CPU.

    Ensures saved checkpoints and resume states do not retain TPU/XLA or CUDA
    device storage bindings.

    Args:
        obj: Arbitrary state container (dict, list, tuple, tensor, or scalar).

    Returns:
        Structure matching ``obj`` with all :class:`torch.Tensor` leaves on CPU.
    """
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: to_cpu_state(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_cpu_state(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(to_cpu_state(v) for v in obj)
    return obj


def _ema_update_kernel(
    momentum: float,
    *shadows_and_srcs: torch.Tensor,
) -> None:
    """Update EMA shadow buffers in-place from detached model parameters."""
    n = len(shadows_and_srcs) // 2
    one_minus = 1.0 - momentum
    for idx in range(n):
        sh = shadows_and_srcs[idx]
        src = shadows_and_srcs[n + idx]
        src_cast = src if src.dtype == sh.dtype else src.to(dtype=sh.dtype)
        sh.mul_(momentum).add_(src_cast, alpha=one_minus)


class ModelEMA:
    """Exponential moving average tracker for trainable model parameters.

    Maintains shadow weights initialized from the model parameters and updated
    on every optimizer step as ``shadow = momentum * shadow + (1 - momentum) * param``;
    swap shadow weights in for validation and checkpointing.

    Args:
        model: Model whose trainable parameters are tracked.
        momentum: EMA decay factor in ``(0, 1)``.

    Raises:
        ValueError: If ``momentum`` is not in ``(0, 1)``.
    """

    def __init__(self, model: nn.Module, momentum: float = 0.99) -> None:
        if not 0.0 < momentum < 1.0:
            raise ValueError(f"momentum must be in (0, 1), got {momentum}")
        self.momentum = float(momentum)
        self.shadow: dict[str, torch.Tensor] = {
            name: param.detach().clone().float()
            for name, param in model.named_parameters()
            if param.requires_grad
        }
        self._backup: dict[str, torch.Tensor] = {}
        self._tpu_update_cache: dict[tuple[torch.device, torch.dtype, int], Any] = {}
        self._tpu_compile_disabled = False

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow weights from ``model`` parameters.

        Uses a compiled static-shape kernel on native ``tpu``, multi-tensor
        ``torch._foreach_mul_`` and ``torch._foreach_add_`` per
        ``(device, dtype)`` bucket on CPU/CUDA so eager training avoids
        per-parameter Python kernel-launch overhead, falling back cleanly to
        scalar updates on mismatched devices or unsupported backends.

        Args:
            model: Model after an optimizer step.
        """
        one_minus = 1.0 - self.momentum
        buckets: dict[
            tuple[torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor]],
        ] = {}
        scalar_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            p_det = param.detach()
            sh = self.shadow.get(name)
            if sh is None:
                self.shadow[name] = p_det.float().clone()
                continue
            if p_det.device != sh.device:
                src = p_det if p_det.dtype == sh.dtype else p_det.to(dtype=sh.dtype)
                scalar_pairs.append((sh, src.to(device=sh.device)))
            else:
                key = (sh.device, sh.dtype)
                pair_lists = buckets.get(key)
                if pair_lists is None:
                    pair_lists = ([], [])
                    buckets[key] = pair_lists
                pair_lists[0].append(sh)
                pair_lists[1].append(p_det)

        foreach_mul = getattr(torch, "_foreach_mul_", None)
        foreach_add = getattr(torch, "_foreach_add_", None)
        for (dev, dt), (shadows, raw_srcs) in buckets.items():
            if (
                dev.type == "tpu"
                and not self._tpu_compile_disabled
                and len(shadows) > 1
                and hasattr(torch, "compile")
            ):
                cache_key = (dev, dt, len(shadows))
                compiled_ema = self._tpu_update_cache.get(cache_key)
                if compiled_ema is None:
                    compiled_ema = compile_tpu_callable(_ema_update_kernel, dev)
                    if compiled_ema is _ema_update_kernel:
                        self._tpu_compile_disabled = True
                    else:
                        self._tpu_update_cache[cache_key] = compiled_ema
                if not self._tpu_compile_disabled and compiled_ema is not None:
                    try:
                        compiled_ema(self.momentum, *shadows, *raw_srcs)
                        continue
                    except (
                        RuntimeError,
                        TypeError,
                        AssertionError,
                        NotImplementedError,
                    ) as exc:
                        print(
                            f"[WARN] compiled TPU EMA update failed on {dev}; "
                            f"falling back to eager ({exc})",
                            flush=True,
                        )
                        self._tpu_compile_disabled = True

            srcs = [
                p_d if p_d.dtype == sh.dtype else p_d.to(dtype=sh.dtype)
                for sh, p_d in zip(shadows, raw_srcs, strict=True)
            ]
            if (
                dev.type in ("cpu", "cuda", "tpu")
                and foreach_mul is not None
                and foreach_add is not None
                and len(shadows) > 1
            ):
                try:
                    foreach_mul(shadows, self.momentum)
                except RuntimeError:
                    for sh, src in zip(shadows, srcs, strict=True):
                        sh.mul_(self.momentum).add_(src, alpha=one_minus)
                    continue
                try:
                    foreach_add(shadows, srcs, alpha=one_minus)
                except RuntimeError:
                    for sh, src in zip(shadows, srcs, strict=True):
                        sh.add_(src, alpha=one_minus)
                continue
            for sh, src in zip(shadows, srcs, strict=True):
                sh.mul_(self.momentum).add_(src, alpha=one_minus)

        for sh, src in scalar_pairs:
            sh.mul_(self.momentum).add_(src, alpha=one_minus)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        """Swap EMA shadow weights into ``model`` and stash live weights.

        Args:
            model: Model to swap in place.
        """
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.copy_(
                    self.shadow[name].to(device=param.device, dtype=param.dtype)
                )

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore live training weights stashed by :meth:`apply_shadow`.

        Args:
            model: Model to restore in place.
        """
        for name, param in model.named_parameters():
            if name in self._backup:
                param.copy_(self._backup[name])
        self._backup = {}

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily evaluate or save ``model`` using its EMA shadow weights.

        Args:
            model: Model to swap during the context.

        Yields:
            None: Control while ``model`` holds EMA weights.
        """
        self.apply_shadow(model)
        try:
            yield
        finally:
            self.restore(model)

    def state_dict(self) -> dict[str, object]:
        """Serialize EMA momentum and shadow tensors.

        Returns:
            Serializable state dictionary.
        """
        return {
            "momentum": self.momentum,
            "shadow": {name: tensor.cpu() for name, tensor in self.shadow.items()},
        }

    def load_state_dict(
        self,
        state: dict[str, object],
        *,
        device: torch.device | None = None,
    ) -> None:
        """Load serialized EMA momentum and shadow tensors.

        Args:
            state: Dictionary produced by :meth:`state_dict`.
            device: Optional target device for shadow tensors.
        """
        momentum = state.get("momentum")
        if isinstance(momentum, (int, float)):
            self.momentum = float(momentum)
        raw_shadow = state.get("shadow")
        if isinstance(raw_shadow, dict):
            self.shadow = {
                str(name): (
                    tensor.detach().clone().float().to(device)
                    if device is not None
                    else tensor.detach().clone().float()
                )
                for name, tensor in raw_shadow.items()
                if isinstance(tensor, torch.Tensor)
            }


def compute_warmup_cosine_lr(
    step: int,
    *,
    peak_lr: float,
    min_lr: float,
    warmup_steps: int,
    total_steps: int,
) -> float:
    """Compute step-level linear warmup + cosine decay learning rate.

    Linearly ramps from ``min_lr`` to ``peak_lr`` over ``warmup_steps`` and
    then decays along a cosine curve back to ``min_lr`` over the remaining steps.

    Args:
        step: Zero-based global optimizer step index.
        peak_lr: Peak learning rate at end of warmup.
        min_lr: Floor learning rate at step 0 (when warming up) and cosine end.
        warmup_steps: Linear warmup step count (0 disables warmup).
        total_steps: Total training steps across all epochs.

    Returns:
        Scalar learning rate for ``step``.
    """
    current = max(0, int(step))
    if warmup_steps > 0 and current < warmup_steps:
        progress = current / float(warmup_steps)
        return float(min_lr + (peak_lr - min_lr) * progress)
    decay_steps = max(1, int(total_steps) - int(warmup_steps))
    decay_step = min(max(0, current - int(warmup_steps)), decay_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * decay_step / float(decay_steps)))
    return float(min_lr + (peak_lr - min_lr) * cosine)


def supports_fused_adam(params: Sequence[nn.Parameter]) -> bool:
    """Return whether fused CUDA ``Adam`` / ``AdamW`` kernels can optimize ``params``.

    Args:
        params: Non-empty parameter sequence passed to ``Adam`` or ``AdamW``.

    Returns:
        ``True`` when all parameters are floating-point tensors on CUDA.
    """
    return bool(params) and all(
        param.is_cuda and param.is_floating_point() for param in params
    )


_AUDIO_LOAD_LOCK = threading.Lock()
_AUDIO_LOAD_CACHE: dict[tuple[str, int, int, int, int], tuple[np.ndarray, int]] = {}
_MAX_AUDIO_LOAD_CACHE = 4


def load_mono_audio_cached(
    audio_path: str | pathlib.Path,
    *,
    sr: int,
    load_fn: Callable[..., tuple[Any, Any]],
) -> tuple[np.ndarray, int]:
    """Decode mono audio with bounded LRU reuse across pipeline stages.

    Keyed by ``id(load_fn)`` in addition to resolved path, mtime, size, and
    sample rate so unit tests patching ``librosa.load`` remain isolated.
    """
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

    with _AUDIO_LOAD_LOCK:
        cached = _AUDIO_LOAD_CACHE.get(key)
        if cached is not None:
            return cached
    y, loaded_sr = load_fn(audio_path, sr=int(sr), mono=True)
    result = (np.asarray(y, dtype=np.float32), int(loaded_sr))
    with _AUDIO_LOAD_LOCK:
        if len(_AUDIO_LOAD_CACHE) >= _MAX_AUDIO_LOAD_CACHE:
            oldest = next(iter(_AUDIO_LOAD_CACHE))
            _AUDIO_LOAD_CACHE.pop(oldest, None)
        _AUDIO_LOAD_CACHE[key] = result
    return result


def _format_amp_name(amp_dtype: torch.dtype | None) -> str:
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
    """Query instantaneous CUDA GPU compute and memory utilization via ``nvidia-smi``.

    Args:
        device: Target compute device.
        timeout_s: Subprocess timeout in seconds before giving up.

    Returns:
        ``(gpu_util_pct, mem_util_pct)`` percentages, or ``(None, None)`` when
        ``device`` is not CUDA or ``nvidia-smi`` is unavailable/unparseable.
    """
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
    """Lightweight context manager sampling CUDA GPU utilization during an epoch.

    Attributes:
        peak_gpu_util_pct: Peak sampled GPU compute utilization percentage.
        peak_mem_util_pct: Peak sampled GPU memory controller utilization percentage.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        enabled: bool = True,
        initial_delay_s: float = 0.5,
        interval_s: float = 2.0,
        max_samples: int = 3,
    ) -> None:
        """Initialize the GPU utilization sampler.

        Args:
            device: Target compute device.
            enabled: Whether background sampling should run inside the context.
            initial_delay_s: Delay before the first ``nvidia-smi`` poll.
            interval_s: Delay between subsequent polls.
            max_samples: Maximum number of polls per context entry.
        """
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
        """Sample GPU utilization until stopped or ``max_samples`` is reached."""
        if self._stop_event.wait(self._initial_delay_s):
            return
        for idx in range(self._max_samples):
            gpu_u, mem_u = query_cuda_utilization(self._device)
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
        """Start background sampling when enabled on a CUDA device.

        Returns:
            Active sampler instance.
        """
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
        """Stop background sampling and join briefly."""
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
    """Format a parseable startup ``[perf-meta]`` line for trainer logs.

    Args:
        stage: Pipeline stage label (for example ``"itgpt"`` or ``"selection"``).
        device: Active compute device.
        amp_dtype: Active autocast dtype, or ``None`` for fp32.
        compiled: Whether training graph compilation is active.
        batch_size: Configured mini-batch size.
        steps_per_epoch: Optimizer/data steps per epoch.
        n_params: Total model parameter count.

    Returns:
        Formatted ``[perf-meta]`` log string.
    """
    gpu_name = device.type
    if device.type == "cuda":
        raw_name = "unknown"
        with contextlib.suppress(Exception):
            raw_name = str(torch.cuda.get_device_name(device))
        gpu_name = "_".join(raw_name.split()) or "unknown"
    amp_label = _format_amp_name(amp_dtype)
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
    """Format a steady-state ``[perf-steady]`` throughput and utilization line.

    Args:
        epoch_num: One-based epoch index.
        gpu_s: Measured device compute seconds in the epoch.
        steps_per_epoch: Training steps executed in the epoch.
        batch_size: Configured mini-batch size.
        gpu_util_pct: Peak sampled GPU compute utilization percentage, if any.
        gpu_mem_pct: Peak sampled GPU memory utilization percentage, if any.

    Returns:
        Formatted ``[perf-steady]`` log string.
    """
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
) -> list[str]:
    """Collect unified ``[PERF WARNING]`` messages for a completed epoch.

    Detects CPU data stalls, slow validation (``val > gpu``), steady CUDA
    epochs exceeding ``cuda_steady_gpu_threshold_s`` (60s default), TPU HBM
    remat cliffs, and sub-60s CUDA roofline issues (``fp32``, uncompiled eager,
    or ``gpu_util_pct < 50%`` on Epoch 2).

    Args:
        epoch_num: One-based epoch index.
        device: Active compute device.
        data_s: Host data-loading wait seconds.
        gpu_s: Device training seconds.
        val_s: Validation seconds.
        steps_per_epoch: Training steps executed in the epoch.
        amp_dtype: Active autocast dtype, or ``None`` for fp32.
        compiled: Whether training graph compilation is enabled.
        should_eval: Whether validation ran on this epoch.
        gpu_util_pct: Optional peak GPU compute utilization percentage.
        warned_flags: Mutable set used to emit once-per-run warnings at most once.
        cuda_steady_gpu_threshold_s: Steady CUDA epoch time warning ceiling.
        tpu_steady_gpu_threshold_s: Steady TPU epoch time warning ceiling.
        low_gpu_util_threshold_pct: Minimum healthy CUDA GPU utilization percent.

    Returns:
        List of formatted ``[PERF WARNING]`` lines for this epoch.
    """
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

    if (
        should_eval
        and float(val_s) > 0.0
        and "val_gt_gpu" not in seen
        and (
            (int(epoch_num) >= 2 and float(gpu_s) > 0.0 and float(val_s) > float(gpu_s))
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
        and int(epoch_num) >= 2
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
        is_tpu_device(device)
        and int(epoch_num) >= 2
        and float(gpu_s) > float(tpu_steady_gpu_threshold_s)
        and "tpu_remat" not in seen
    ):
        warnings.append(
            f"[PERF WARNING] epoch {int(epoch_num)}: TPU steady-state step time "
            f"{gpu_s:.1f}s > {tpu_steady_gpu_threshold_s:.1f}s (possible HBM remat "
            "cliff; consider smaller batch_size/d_model/num_layers or CUDA lane)."
        )
        seen.add("tpu_remat")

    if device.type == "cuda" and int(epoch_num) == 2:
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
