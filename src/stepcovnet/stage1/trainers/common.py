"""Shared constants, facade hook resolution, and tensor device/checkpoint helpers."""

from __future__ import annotations

import pathlib
from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.slot48 import placement_common as pc
from stepcovnet.stage1 import evaluation
from stepcovnet.stage1.models.baselines import itgpt as models

ItgptPlacementLoss = models.ItgptPlacementLoss

BEST_CHECKPOINT_FILENAME = pc.BEST_CHECKPOINT_FILENAME
BEST_SLOT_F1_CHECKPOINT_FILENAME = pc.BEST_SLOT_F1_CHECKPOINT_FILENAME
LAST_CHECKPOINT_FILENAME = pc.LAST_CHECKPOINT_FILENAME
BACKUP_DIRNAME = pc.BACKUP_DIRNAME
BACKUP_FILENAME = pc.BACKUP_FILENAME
LAST_EVAL_FILENAME = pc.LAST_EVAL_FILENAME
BEST_EVAL_FILENAME = pc.BEST_EVAL_FILENAME
BEST_SLOT_F1_EVAL_FILENAME = pc.BEST_SLOT_F1_EVAL_FILENAME


def resolve_facade_hook(
    public_name: str,
    default_impl: Any,
    *,
    legacy_name: str | None = None,
) -> Any:
    """Return any monkeypatched hook on ``stepcovnet.stage1.trainers`` before ``default_impl``."""
    return runtime.facade.resolve_facade_hook(
        "stepcovnet.stage1.trainers",
        public_name,
        default_impl,
        legacy_name or "",
        use_dict=True,
    )


def resolve_facade_attr(attr_name: str, default_obj: Any) -> Any:
    """Return a potentially patched submodule attribute on ``stepcovnet.stage1.trainers``."""
    return runtime.facade.resolve_facade_attr(
        "stepcovnet.stage1.trainers", attr_name, default_obj, use_dict=True
    )


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the underlying module if wrapped by ``torch.compile``.

    Args:
        model: Raw or compiled model.

    Returns:
        Unwrapped ``nn.Module``.
    """
    return pc.unwrap_model(model)


should_tpu_sync_step = runtime.should_tpu_sync_step


def compile_tpu_callable(
    fn: Callable[..., Any],
    target_device: torch.device,
) -> Callable[..., Any]:
    """Compile a model or loss callable for native ``tpu`` with eager fallback."""
    return runtime.compile_tpu_callable(fn, target_device)


def move_batch(
    batch: tuple[Any, ...],
    device: torch.device,
    *,
    audio_dtype: torch.dtype | None = None,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Move a packed chart batch onto ``device``.

    Args:
        batch: ``(inputs, slots, mask[, hold_slots])`` CPU tensors.
        device: Target compute device.
        audio_dtype: Optional device-side cast dtype for ``inputs["audio"]``
            so host-cached ``float16`` MERT transfers stay compact over PCIe.

    Returns:
        ``(inputs_dev, slots_dev, mask_dev, hold_slots_dev)`` on ``device``.
    """
    non_blocking = device.type == "cuda"
    inputs = batch[0]
    slots = batch[1]
    mask = batch[2]
    hold_slots = batch[3] if len(batch) > 3 else None
    inputs_dev: dict[str, torch.Tensor] = {}
    for key, tensor in inputs.items():
        moved = tensor.to(device, non_blocking=non_blocking)
        if (
            key in ("audio", "transient")
            and audio_dtype is not None
            and moved.dtype != audio_dtype
        ):
            moved = moved.to(dtype=audio_dtype)
        inputs_dev[key] = moved
    return (
        inputs_dev,
        slots.to(device, non_blocking=non_blocking),
        mask.to(device, non_blocking=non_blocking),
        hold_slots.to(device, non_blocking=non_blocking)
        if hold_slots is not None
        else None,
    )


def write_eval_report(
    report: evaluation.Slot48EvalReport,
    path: pathlib.Path,
    *,
    weights: str,
) -> None:
    """Write ``M-slot48`` JSON report and echo it to stdout.

    Args:
        report: Pooled scores.
        path: Destination JSON file.
        weights: Checkpoint tag (``last``, ``best``, ``best_slot_f1``).
    """
    eval_mod = resolve_facade_attr("evaluation", evaluation)
    report_as_dict = getattr(eval_mod, "report_as_dict", evaluation.report_as_dict)
    pc.write_eval_report(path, report_as_dict(report, weights=weights), echo=True)


__all__ = [
    "BACKUP_DIRNAME",
    "BACKUP_FILENAME",
    "BEST_CHECKPOINT_FILENAME",
    "BEST_EVAL_FILENAME",
    "BEST_SLOT_F1_CHECKPOINT_FILENAME",
    "BEST_SLOT_F1_EVAL_FILENAME",
    "ItgptPlacementLoss",
    "LAST_CHECKPOINT_FILENAME",
    "LAST_EVAL_FILENAME",
    "compile_tpu_callable",
    "move_batch",
    "resolve_facade_attr",
    "resolve_facade_hook",
    "should_tpu_sync_step",
    "unwrap_model",
    "write_eval_report",
]
