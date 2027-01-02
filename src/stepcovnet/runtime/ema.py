"""Exponential moving average tracker with multi-tensor and TPU kernel support."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Iterator
from typing import Any

import torch
from torch import nn

from stepcovnet.runtime import device as device_mod
from stepcovnet.runtime import tpu


@dataclasses.dataclass(frozen=True)
class ForeachOps:
    """Multi-tensor foreach operations used by :meth:`ModelEMA.update`."""

    lerp: Any = None
    mul: Any = None
    add: Any = None

    @classmethod
    def from_torch(cls) -> ForeachOps:
        """Resolve default multi-tensor foreach hooks from ``torch``."""
        return cls(
            lerp=getattr(torch, "_foreach_lerp_", None),
            mul=getattr(torch, "_foreach_mul_", None),
            add=getattr(torch, "_foreach_add_", None),
        )


def ema_update_kernel(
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
        self._foreach_lerp_disabled = False

    @torch.no_grad()
    def update(
        self,
        model: nn.Module,
        *,
        step_finite: torch.Tensor | None = None,
        foreach_ops: ForeachOps | None = None,
    ) -> None:
        """Update shadow weights from ``model`` parameters.

        Args:
            model: Source model whose trainable parameters update the shadow.
            step_finite: Optional 0-d boolean/float scalar tensor on device.
                When provided, scales the blend factor by ``step_finite`` via
                zero-sync ``_foreach_lerp_`` (with list of 0-d scalar tensors)
                so non-finite CUDA steps become no-ops for finite model weights
                without a host sync.
            foreach_ops: Optional multi-tensor foreach hook overrides; defaults
                to :meth:`ForeachOps.from_torch` when omitted.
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

        ops = ForeachOps.from_torch() if foreach_ops is None else foreach_ops
        foreach_lerp = ops.lerp
        foreach_mul = ops.mul
        foreach_add = ops.add
        compile_fn = device_mod.resolve_facade_attr(
            "compile_tpu_callable", tpu.compile_tpu_callable
        )
        for (dev, dt), (shadows, raw_srcs) in buckets.items():
            if (
                step_finite is None
                and dev.type == "tpu"
                and not self._tpu_compile_disabled
                and len(shadows) > 1
                and hasattr(torch, "compile")
            ):
                cache_key = (dev, dt, len(shadows))
                compiled_ema = self._tpu_update_cache.get(cache_key)
                if compiled_ema is None:
                    compiled_ema = compile_fn(ema_update_kernel, dev)
                    if compiled_ema is ema_update_kernel:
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
            if step_finite is not None:
                eff_alpha = step_finite.to(device=dev, dtype=dt) * one_minus
                if (
                    dev.type in ("cpu", "cuda", "tpu")
                    and not self._foreach_lerp_disabled
                    and foreach_lerp is not None
                    and len(shadows) > 1
                ):
                    try:
                        # List of 0-d device tensors is zero-sync on CUDA (a bare
                        # 0-d tensor triggers a synchronizing CUDA scalar read).
                        foreach_lerp(shadows, srcs, [eff_alpha] * len(shadows))
                        continue
                    except RuntimeError as exc:
                        print(
                            f"[WARN] _foreach_lerp_ EMA update failed on {dev}; "
                            f"falling back to per-tensor lerp_ ({exc})",
                            flush=True,
                        )
                        self._foreach_lerp_disabled = True
                for sh, src in zip(shadows, srcs, strict=True):
                    sh.lerp_(src, eff_alpha)
                continue
            if (
                dev.type in ("cpu", "cuda", "tpu")
                and not self._foreach_lerp_disabled
                and foreach_lerp is not None
                and len(shadows) > 1
            ):
                try:
                    foreach_lerp(shadows, srcs, one_minus)
                    continue
                except RuntimeError:
                    pass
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
                        sh.lerp_(src, one_minus)
                    continue
                try:
                    foreach_add(shadows, srcs, alpha=one_minus)
                except RuntimeError:
                    for sh, src in zip(shadows, srcs, strict=True):
                        sh.add_(src, alpha=one_minus)
                continue
            for sh, src in zip(shadows, srcs, strict=True):
                sh.lerp_(src, one_minus)

        for sh, src in scalar_pairs:
            if step_finite is not None:
                eff_alpha = step_finite.to(device=sh.device, dtype=sh.dtype) * one_minus
                sh.lerp_(src, eff_alpha)
            else:
                sh.lerp_(src, one_minus)

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module) -> None:
        """Swap EMA shadow weights into ``model`` and stash live weights."""
        if self._backup:
            raise RuntimeError(
                "ModelEMA.apply_shadow called while shadow weights are already active; "
                "call restore() first."
            )
        self._backup = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                self._backup[name] = param.detach().clone()
                param.copy_(
                    self.shadow[name].to(device=param.device, dtype=param.dtype)
                )

    @torch.no_grad()
    def restore(self, model: nn.Module) -> None:
        """Restore live training weights stashed by :meth:`apply_shadow`."""
        for name, param in model.named_parameters():
            if name in self._backup:
                param.copy_(self._backup[name])
        self._backup = {}

    @contextlib.contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily evaluate or save ``model`` using its EMA shadow weights."""
        self.apply_shadow(model)
        try:
            yield
        finally:
            self.restore(model)

    def state_dict(self) -> dict[str, object]:
        """Serialize EMA momentum and shadow tensors."""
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
        """Load serialized EMA momentum and shadow tensors."""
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


__all__ = ["ForeachOps", "ModelEMA", "ema_update_kernel"]
