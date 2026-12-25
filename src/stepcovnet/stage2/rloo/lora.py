"""LoRA adapters for Klein-4 Stage-2 models (``k4_itgpt`` and ``k4_deltanet``).

- :class:`LoRALinear` subclasses :class:`torch.nn.Module` (NOT
  :class:`torch.nn.Linear`) so ``ChunkedGatedDeltaNet._prep_impl`` does not
  bypass LoRA via its fused ``isinstance(..., nn.Linear)`` weight-cat path.
- ``K4EquivariantHead`` stays frozen by default to protect calibration
  (opt-in ``lora_head=True`` wraps ``orbit_weight`` with :class:`LoRAOrbitHead`).
- :func:`disable_lora` yields an exact frozen ``pi_ref`` with zero extra VRAM.
"""

from __future__ import annotations

import collections.abc
import contextlib
import math

import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet.stage2 import constants
from stepcovnet.stage2.models.families.gla import layers as gla_layers
from stepcovnet.stage2.rloo import rollout as rloo_rollout

check_rollback_guard = rloo_rollout.check_rollback_guard
compute_ece_15bin = rloo_rollout.compute_ece_15bin
count_hold_violations = rloo_rollout.count_hold_violations
rloo_kl_loss = rloo_rollout.rloo_kl_loss
sample_legal_rollouts = rloo_rollout.sample_legal_rollouts
score_rollout_rewards = rloo_rollout.score_rollout_rewards

TARGET_ATTRS: frozenset[str] = frozenset(
    {"qkv", "q_proj", "k_proj", "v_proj", "out_proj"}
)
TARGET_CONTAINERS: frozenset[str] = frozenset(
    {
        "pre_cross_layers",
        "cross_interleaved_self",
        "post_cross_layers",
        "cross_layers",
        "layers",
    }
)


class LoRALinear(nn.Module):
    """Low-rank adapter wrapping a frozen :class:`torch.nn.Linear`.

    Intentionally subclasses :class:`torch.nn.Module` (not
    :class:`torch.nn.Linear`) so callers fusing raw ``.weight`` tensors on
    ``isinstance(proj, nn.Linear)`` fall back to ``proj(x)``.

    Attributes:
        base: Frozen wrapped linear layer.
        r: Low-rank bottleneck dimension.
        alpha: Scaling numerator (effective multiplier ``alpha / r``).
        scale: Precomputed ``alpha / r``.
        lora_a: Trainable ``(r, in_features)`` matrix.
        lora_b: Trainable ``(out_features, r)`` matrix, zero-initialized.
        drop: Input dropout on the LoRA branch only.
        enabled: When ``False``, ``forward`` returns ``base(x)`` bit-exact.
    """

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA rank r must be >= 1, got {r}")
        if dropout < 0.0 or dropout >= 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(r)
        dtype, device = base.weight.dtype, base.weight.device
        self.lora_a = nn.Parameter(
            torch.empty(self.r, base.in_features, device=device, dtype=dtype)
        )
        self.lora_b = nn.Parameter(
            torch.zeros(base.out_features, self.r, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(float(dropout))
        self.enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply frozen base linear projection plus optional LoRA delta."""
        out = self.base(x)
        if not self.enabled:
            return out
        h = self.drop(x).to(self.lora_a.dtype)
        delta = nn_func.linear(nn_func.linear(h, self.lora_a), self.lora_b) * self.scale
        return out + delta.to(out.dtype)

    def merge_weight(self) -> torch.Tensor:
        """Return detached merged weight ``W_base + scale * (B @ A)``."""
        delta = (
            self.lora_b.detach().float() @ self.lora_a.detach().float()
        ) * self.scale
        return self.base.weight.detach() + delta.to(self.base.weight.dtype)


class LoRAOrbitHead(nn.Module):
    """Optional low-rank wrapper around frozen :class:`K4EquivariantHead`.

    Attributes:
        base: Frozen wrapped ``K4EquivariantHead``.
        r: Low-rank bottleneck dimension.
        alpha: Scaling numerator.
        scale: Effective multiplier ``alpha / r``.
        lora_head_a: Trainable ``(r, 4 * hidden_channels)``.
        lora_head_b: Trainable ``(n_orbits, r)``, zero-initialized.
        enabled: When ``False``, returns exact ``base(x)`` logits.
    """

    def __init__(
        self,
        base: gla_layers.K4EquivariantHead,
        *,
        r: int = 16,
        alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if r < 1:
            raise ValueError(f"LoRA head rank r must be >= 1, got {r}")
        self.base = base
        for param in self.base.parameters():
            param.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = float(alpha) / float(r)
        dtype, device = base.orbit_weight.dtype, base.orbit_weight.device
        self.lora_head_a = nn.Parameter(
            torch.empty(self.r, 4 * base.hidden_channels, device=device, dtype=dtype)
        )
        self.lora_head_b = nn.Parameter(
            torch.zeros(base.n_orbits, self.r, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_head_a, a=math.sqrt(5))
        self.enabled = True

    def clear_base_cache(self) -> None:
        """Invalidate materialized eval cache on the wrapped equivariant head."""
        self.base._eval_head_key = None
        self.base._eval_head_val = None

    def _flatten_input(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten head input matching ``K4EquivariantHead.forward``."""
        d_g = self.base.hidden_channels
        if x.ndim >= 2 and x.shape[-2] == 4 and x.shape[-1] == d_g:
            return x.reshape(*x.shape[:-2], 4 * d_g)
        if self.base.in_proj is not None and x.shape[-1] == self.base.in_dim:
            return self.base.in_proj(x)
        if x.shape[-1] == 4 * d_g:
            return x
        raise ValueError(f"Expected shape (..., 4, {d_g}), got {tuple(x.shape)}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute frozen orbit-tied logits plus optional low-rank orbit delta."""
        logits = self.base(x)
        if not self.enabled:
            return logits
        z_flat = self._flatten_input(x).float()
        delta_orbit = (
            (self.lora_head_b.float() @ self.lora_head_a.float()) * self.scale
        ).view(self.base.n_orbits, 4, self.base.hidden_channels)
        w_cls = torch.bmm(
            self.base.stab_mix.float(), delta_orbit[self.base.cls_to_orbit]
        )
        w_flat = w_cls.reshape(constants.N_ARROW_CLASSES, 4 * self.base.hidden_channels)
        return logits + nn_func.linear(z_flat, w_flat)


def _inject_module_tree(
    module: nn.Module,
    adapters: list[LoRALinear],
    *,
    r: int,
    alpha: float,
    dropout: float,
) -> None:
    """Recursively replace target ``nn.Linear`` children with :class:`LoRALinear`."""
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            adapters.append(child)
        elif name in TARGET_ATTRS and isinstance(child, nn.Linear):
            wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
            setattr(module, name, wrapped)
            adapters.append(wrapped)
        else:
            _inject_module_tree(child, adapters, r=r, alpha=alpha, dropout=dropout)


def inject_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.05,
    lora_head: bool = False,
) -> list[LoRALinear]:
    """Freeze ``model`` and inject LoRA adapters into attention projections.

    Args:
        model: Stage-2 model instance (e.g. ``k4_itgpt`` or ``k4_deltanet``).
        r: Low-rank bottleneck dimension.
        alpha: LoRA scaling numerator.
        dropout: Dropout probability on the LoRA branch.
        lora_head: When ``True``, wrap ``K4EquivariantHead`` in ``model.heads``.

    Returns:
        List of injected :class:`LoRALinear` adapter modules.
    """
    for param in model.parameters():
        param.requires_grad_(False)
    adapters: list[LoRALinear] = []
    for container_name in sorted(TARGET_CONTAINERS):
        container = getattr(model, container_name, None)
        if isinstance(container, nn.Module):
            _inject_module_tree(container, adapters, r=r, alpha=alpha, dropout=dropout)
    if lora_head:
        heads = getattr(model, "heads", None)
        if isinstance(heads, nn.ModuleList):
            for idx, head in enumerate(heads):
                if isinstance(head, gla_layers.K4EquivariantHead):
                    heads[idx] = LoRAOrbitHead(head, r=r, alpha=alpha)
    return adapters


def lora_param_stats(model: nn.Module) -> dict[str, float | int]:
    """Return total, trainable, and fractional trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "total": int(total),
        "trainable": int(trainable),
        "ratio": (float(trainable) / float(total)) if total > 0 else 0.0,
    }


def _clear_k4_head_caches(model: nn.Module) -> None:
    """Clear materialized eval-mode caches on every ``K4EquivariantHead``."""
    for mod in model.modules():
        if isinstance(mod, gla_layers.K4EquivariantHead):
            mod._eval_head_key = None
            mod._eval_head_val = None


@contextlib.contextmanager
def disable_lora(
    model: nn.Module,
    adapters: collections.abc.Sequence[LoRALinear] | None = None,
) -> collections.abc.Iterator[None]:
    """Temporarily disable all LoRA adapters to obtain exact frozen ``pi_ref``.

    Args:
        model: Model with injected LoRA adapters.
        adapters: Optional explicit sequence of :class:`LoRALinear` modules.

    Yields:
        Control inside the context with all LoRA deltas disabled.
    """
    linear_list = (
        list(adapters)
        if adapters is not None
        else [m for m in model.modules() if isinstance(m, LoRALinear)]
    )
    head_list = [m for m in model.modules() if isinstance(m, LoRAOrbitHead)]
    prev_linear = [m.enabled for m in linear_list]
    prev_head = [m.enabled for m in head_list]
    for mod in (*linear_list, *head_list):
        mod.enabled = False
    _clear_k4_head_caches(model)
    try:
        yield
    finally:
        for mod, was_on in zip(linear_list, prev_linear, strict=True):
            mod.enabled = was_on
        for mod, was_on in zip(head_list, prev_head, strict=True):
            mod.enabled = was_on
        _clear_k4_head_caches(model)


def lora_state_dict(
    model: nn.Module,
    adapters: collections.abc.Sequence[LoRALinear] | None = None,
) -> dict[str, torch.Tensor]:
    """Extract lightweight adapter-only weights keyed by module path."""
    _ = adapters
    state: dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            state[f"{name}.lora_a"] = mod.lora_a.detach().cpu()
            state[f"{name}.lora_b"] = mod.lora_b.detach().cpu()
        elif isinstance(mod, LoRAOrbitHead):
            state[f"{name}.lora_head_a"] = mod.lora_head_a.detach().cpu()
            state[f"{name}.lora_head_b"] = mod.lora_head_b.detach().cpu()
    return state


def merge_and_state_dict(
    model: nn.Module,
    adapters: collections.abc.Sequence[LoRALinear] | None = None,
) -> dict[str, torch.Tensor]:
    """Return a ``best_ema.pt``-compatible state dict with LoRA weights merged."""
    _ = adapters
    linear_map = {n: m for n, m in model.named_modules() if isinstance(m, LoRALinear)}
    head_map = {n: m for n, m in model.named_modules() if isinstance(m, LoRAOrbitHead)}
    merged: dict[str, torch.Tensor] = {}
    for key, val in model.state_dict().items():
        matched = False
        for prefix, mod in linear_map.items():
            if key.startswith(f"{prefix}."):
                sub = key[len(prefix) + 1 :]
                if sub == "base.weight":
                    merged[f"{prefix}.weight"] = mod.merge_weight().cpu()
                elif sub == "base.bias":
                    merged[f"{prefix}.bias"] = val.detach().cpu()
                matched = True
                break
        if matched:
            continue
        for prefix, hmod in head_map.items():
            if key.startswith(f"{prefix}."):
                sub = key[len(prefix) + 1 :]
                if sub == "base.orbit_weight":
                    delta = (
                        (
                            hmod.lora_head_b.detach().float()
                            @ hmod.lora_head_a.detach().float()
                        )
                        * hmod.scale
                    ).view(hmod.base.n_orbits, 4, hmod.base.hidden_channels)
                    merged[f"{prefix}.orbit_weight"] = (
                        val.detach() + delta.to(val.dtype)
                    ).cpu()
                elif sub.startswith("base."):
                    merged[f"{prefix}.{sub[5:]}"] = val.detach().cpu()
                matched = True
                break
        if not matched:
            merged[key] = val.detach().cpu()
    return merged


__all__ = [
    "LoRALinear",
    "LoRAOrbitHead",
    "TARGET_ATTRS",
    "TARGET_CONTAINERS",
    "check_rollback_guard",
    "compute_ece_15bin",
    "count_hold_violations",
    "disable_lora",
    "inject_lora",
    "lora_param_stats",
    "lora_state_dict",
    "merge_and_state_dict",
    "rloo_kl_loss",
    "sample_legal_rollouts",
    "score_rollout_rewards",
]
