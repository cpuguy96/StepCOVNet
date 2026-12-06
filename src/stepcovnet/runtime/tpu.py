"""TPU/XLA synchronization, gradient clipping, compiled AdamW steps, and LayerNorm wrapping."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from stepcovnet.runtime import device as device_mod

TPU_CLIP_CACHE: dict[tuple[torch.device, int], Any] = {}


def mark_step(device: torch.device) -> None:
    """Flush pending lazy/async graph execution on XLA or native TPU devices."""
    if device.type == "tpu":
        device_mod.resolve_facade_attr("synchronize", synchronize)(device)
        return
    if not device_mod.resolve_facade_attr("is_xla_device", device_mod.is_xla_device)(
        device
    ):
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
    """Compile ``fn`` on native ``tpu`` with clean eager fallback."""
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


def clip_grads_by_norm_kernel(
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


@torch.no_grad()
def clip_grad_norm(
    parameters: Any,
    max_norm: float,
    device: torch.device,
) -> torch.Tensor:
    """Clip parameter gradients by global L2 norm, compiled on native ``tpu``."""
    params = list(parameters)
    if device.type != "tpu" or not hasattr(torch, "compile"):
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    grads = [p.grad for p in params if p.grad is not None]
    if not grads or grads[0].device.type != "tpu":
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    cache_key = (grads[0].device, len(grads))
    compiled_fn = TPU_CLIP_CACHE.get(cache_key)
    if compiled_fn is False:
        return torch.nn.utils.clip_grad_norm_(params, max_norm)
    if compiled_fn is None:
        compile_fn = device_mod.resolve_facade_attr(
            "compile_tpu_callable", compile_tpu_callable
        )
        compiled_fn = compile_fn(clip_grads_by_norm_kernel, device)
        if compiled_fn is clip_grads_by_norm_kernel:
            TPU_CLIP_CACHE[cache_key] = False
            return torch.nn.utils.clip_grad_norm_(params, max_norm)
        TPU_CLIP_CACHE[cache_key] = compiled_fn
    try:
        return compiled_fn(float(max_norm), *grads)
    except (RuntimeError, TypeError, AssertionError, NotImplementedError) as exc:
        print(
            f"[WARN] compiled TPU clip_grad_norm failed on {device}; "
            f"falling back to eager ({exc})",
            flush=True,
        )
        TPU_CLIP_CACHE[cache_key] = False
        return torch.nn.utils.clip_grad_norm_(params, max_norm)


def adam_step_kernel(
    decoupled_wd: bool,
    group_specs: tuple[tuple[int, float, float, float, float], ...],
    *tensors: torch.Tensor,
) -> None:
    """Run one fused static-shape Adam/AdamW step across all parameter groups."""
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
def try_tpu_compiled_adam_step(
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
        compile_fn = device_mod.resolve_facade_attr(
            "compile_tpu_callable", compile_tpu_callable
        )
        compiled_fn = compile_fn(adam_step_kernel, device)
        if compiled_fn is adam_step_kernel:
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
    """Run an optimizer step cleanly across CUDA, CPU, native TPU, and XLA."""
    if device_mod.resolve_facade_attr("is_xla_device", device_mod.is_xla_device)(
        device
    ):
        import torch_xla.core.xla_model as xm  # type: ignore[import-not-found]  # noqa: PLC0415

        xm.optimizer_step(optimizer, barrier=barrier)
        return
    if device.type == "tpu":
        if not (
            compile_tpu
            and device_mod.resolve_facade_attr(
                "_try_tpu_compiled_adam_step", try_tpu_compiled_adam_step
            )(optimizer, device)
        ):
            optimizer.step()
        if barrier:
            device_mod.resolve_facade_attr("synchronize", synchronize)(device)
        return
    optimizer.step()


def synchronize(device: torch.device) -> None:
    """Synchronize pending asynchronous device execution when supported."""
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
    elif device_mod.resolve_facade_attr("is_xla_device", device_mod.is_xla_device)(
        device
    ):
        device_mod.resolve_facade_attr("mark_step", mark_step)(device)


def prepare_model_for_tpu(model: nn.Module, device: torch.device) -> nn.Module:
    """Wrap ``nn.LayerNorm`` layers for BF16 autocast stability on native TPU."""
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


def should_tpu_sync_step(
    step_idx: int,
    steps_per_epoch: int,
    sync_every_steps: int,
) -> bool:
    """Return True when 1-based step ``step_idx`` should emit a TPU sync barrier."""
    eff = max(1, int(sync_every_steps))
    return (int(step_idx) % eff == 0) or (int(step_idx) >= int(steps_per_epoch))


__all__ = [
    "TPU_CLIP_CACHE",
    "adam_step_kernel",
    "clip_grad_norm",
    "clip_grads_by_norm_kernel",
    "compile_tpu_callable",
    "mark_step",
    "optimizer_step",
    "prepare_model_for_tpu",
    "should_tpu_sync_step",
    "synchronize",
    "try_tpu_compiled_adam_step",
]
