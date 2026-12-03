"""Shared PyTorch device, seeding, mixed-precision, EMA, and LR utilities."""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import pathlib
import random
from collections.abc import Iterator, Sequence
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
        # Enable TorchTPU DeferAndFuse for eager ops outside torch.compile graphs
        # before torch_tpu initializes, unless the caller overrides it.
        os.environ.setdefault("TORCH_TPU_DEFER_AND_FUSE", "1")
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


def optimizer_step(
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    barrier: bool = True,
) -> None:
    """Run an optimizer step cleanly across CUDA, CPU, native TPU, and XLA.

    Args:
        optimizer: Optimizer instance.
        device: Target compute device.
        barrier: Synchronize after the step on ``xla`` and native ``tpu``
            devices (set ``False`` when EMA update runs immediately afterward).
    """
    if is_xla_device(device):
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

        xm.optimizer_step(optimizer, barrier=barrier)
        return
    optimizer.step()
    if device.type == "tpu" and barrier:
        synchronize(device)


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

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Update shadow weights from ``model`` parameters.

        Uses multi-tensor ``torch._foreach_mul_`` and ``torch._foreach_add_``
        per ``(device, dtype)`` bucket on CPU/CUDA so eager training avoids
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
            src = p_det if p_det.dtype == sh.dtype else p_det.to(dtype=sh.dtype)
            if src.device != sh.device:
                scalar_pairs.append((sh, src.to(device=sh.device)))
            else:
                key = (sh.device, sh.dtype)
                pair_lists = buckets.get(key)
                if pair_lists is None:
                    pair_lists = ([], [])
                    buckets[key] = pair_lists
                pair_lists[0].append(sh)
                pair_lists[1].append(src)

        foreach_mul = getattr(torch, "_foreach_mul_", None)
        foreach_add = getattr(torch, "_foreach_add_", None)
        for (dev, _dt), (shadows, srcs) in buckets.items():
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
