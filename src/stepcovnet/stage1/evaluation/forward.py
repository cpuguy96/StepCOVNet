"""Single-chart forward pass, predictor adapter, and model capability probes."""

from __future__ import annotations

import contextlib
import inspect
import threading
import typing

import numpy as np
import torch
from torch import nn

from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants, datasets
from stepcovnet.stage1.evaluation import types
from stepcovnet.stage1.models import families as arch_families

__all__ = [
    "as_predictor",
    "clear_eval_pinned_staging",
    "difficulty_source",
    "forward_aux_with_self_cond",
    "predict_chart_slots",
    "prepare_eval_tensor_inputs",
    "resolve_self_cond_args",
    "supports_beat_card",
    "supports_draft_probs",
    "supports_subslot_offset",
]

_EVAL_PINNED_MIN_BYTES = 256 * 1024
_EVAL_PINNED_MAX_BYTES = 128 * 1024 * 1024
_EVAL_PINNED_KEYS: frozenset[str] = frozenset({"audio", "transient"})
_EVAL_PINNED_LOCK = threading.Lock()
_EVAL_PINNED_SLABS: dict[tuple[int, str], tuple[torch.Tensor, typing.Any]] = {}


def clear_eval_pinned_staging() -> None:
    """Release reusable CUDA pinned host staging buffers used during eval."""
    with _EVAL_PINNED_LOCK:
        for _, prev_ev in _EVAL_PINNED_SLABS.values():
            if prev_ev is not None:
                with contextlib.suppress(RuntimeError):
                    prev_ev.synchronize()
        _EVAL_PINNED_SLABS.clear()


def _copy_cpu_to_cuda_pinned(
    key: str,
    val: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Stage large pageable CPU tensors through a reusable pinned host slab."""
    nbytes = int(val.numel()) * int(val.element_size())
    if (
        key not in _EVAL_PINNED_KEYS
        or val.device.type != "cpu"
        or val.is_pinned()
        or nbytes < _EVAL_PINNED_MIN_BYTES
        or nbytes > _EVAL_PINNED_MAX_BYTES
        or not torch.cuda.is_available()
    ):
        return val.to(device=device, non_blocking=True)
    try:
        dev_idx = (
            int(device.index)
            if device.index is not None
            else int(torch.cuda.current_device())
        )
        slab_key = (dev_idx, key)
        with _EVAL_PINNED_LOCK:
            entry = _EVAL_PINNED_SLABS.get(slab_key)
            if entry is not None:
                slab, prev_ev = entry
                if prev_ev is not None:
                    prev_ev.synchronize()
            else:
                slab = None
            with torch.cuda.device(dev_idx):
                if slab is None or int(slab.numel()) < nbytes:
                    slab = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
                done_ev = torch.cuda.Event()
            src_u8 = val.contiguous().view(torch.uint8).reshape(-1)
            view_u8 = slab[:nbytes]
            view_u8.copy_(src_u8)
            pinned_view = view_u8.view(val.dtype).reshape(val.shape)
            gpu_tensor = pinned_view.to(device=device, non_blocking=True)
            try:
                done_ev.record(torch.cuda.current_stream(device))
            except RuntimeError:
                try:
                    torch.cuda.current_stream(device).synchronize()
                    _EVAL_PINNED_SLABS[slab_key] = (slab, None)
                except RuntimeError:
                    _EVAL_PINNED_SLABS.pop(slab_key, None)
                return gpu_tensor
            _EVAL_PINNED_SLABS[slab_key] = (slab, done_ev)
            return gpu_tensor
    except RuntimeError:
        return val.to(device=device, non_blocking=True)


def as_predictor(
    model: nn.Module | types.SlotPredictor,
    *,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> types.SlotPredictor:
    """Wrap a PyTorch ``nn.Module`` in :class:`TorchSlotPredictor` if needed.

    Args:
        model: PyTorch model or an existing :class:`SlotPredictor`.
        device: Optional inference device.
        amp_dtype: Optional inference autocast dtype.

    Returns:
        Object satisfying :class:`SlotPredictor`.
    """
    if isinstance(model, nn.Module):
        return types.TorchSlotPredictor(model, device=device, amp_dtype=amp_dtype)
    return model


def difficulty_source(model: nn.Module | types.SlotPredictor) -> str:
    """Resolve ``difficulty_source`` from a model or predictor wrapper.

    Args:
        model: PyTorch model or :class:`SlotPredictor`.

    Returns:
        Configured ``difficulty_source`` (defaults to ``"meter"``).
    """
    unwrapped = getattr(model, "model", model)
    unwrapped = getattr(unwrapped, "_orig_mod", unwrapped)
    return str(
        getattr(unwrapped, "difficulty_source", constants.DIFFICULTY_SOURCE_METER)
    )


def prepare_eval_tensor_inputs(
    inputs_t: dict[str, torch.Tensor],
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, torch.Tensor]:
    """Cast inputs to target dtypes and move to ``device`` without GPU fp32 spikes.

    Transfers equal-or-smaller dtypes (e.g. ``float16 -> bfloat16``) directly
    over PCIe and casts on GPU to avoid slow single-threaded CPU casts; narrows
    larger dtypes (e.g. ``float32 -> float16/bfloat16``) on CPU first to halve
    PCIe traffic and peak GPU memory.
    """
    non_blocking = device.type == "cuda"
    target_audio_dtype = amp_dtype if amp_dtype is not None else torch.float32
    tensor_inputs: dict[str, torch.Tensor] = {}
    for key, val in inputs_t.items():
        desired = target_audio_dtype if key in ("audio", "transient") else torch.float32
        if val.dtype == desired:
            tensor_inputs[key] = (
                _copy_cpu_to_cuda_pinned(key, val, device)
                if non_blocking
                else val.to(device=device, non_blocking=False)
            )
        elif device.type == "cuda" and val.element_size() <= desired.itemsize:
            tensor_inputs[key] = _copy_cpu_to_cuda_pinned(key, val, device).to(
                dtype=desired
            )
        else:
            narrowed = val.to(dtype=desired)
            tensor_inputs[key] = (
                _copy_cpu_to_cuda_pinned(key, narrowed, device)
                if non_blocking
                else narrowed.to(device=device, non_blocking=False)
            )
    return tensor_inputs


def predict_chart_slots(
    model: nn.Module | types.SlotPredictor,
    chart: ddcl_datasets.DdclChart,
    *,
    max_beats: int | None = None,
    pad_buckets: typing.Sequence[int] | None = None,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> np.ndarray:
    """Return slot probabilities for one chart (true beats only).

    Args:
        model: PyTorch ITGPT placement model or :class:`SlotPredictor`.
        chart: Loaded beat-grid chart.
        max_beats: Optional pad cap used at train time. Defaults to the
            chart's chunk-aligned length.
        pad_buckets: Optional static pad bucket lengths.
        device: Optional inference device.
        amp_dtype: Optional autocast dtype (default fp32 for eval parity).

    Returns:
        Probabilities ``(n_beats, 48)``.
    """
    predictor = as_predictor(model, device=device, amp_dtype=amp_dtype)
    diff_source = difficulty_source(predictor)
    cap = (
        max(datasets.pad_length(chart.n_beats, chart.n_beats), constants.CHUNK_ALIGN)
        if max_beats is None
        else max(int(max_beats), constants.CHUNK_ALIGN)
    )
    inputs, _, mask = datasets.pack_chart(
        chart, max_beats=cap, difficulty_source=diff_source, pad_buckets=pad_buckets
    )
    pred = np.asarray(predictor.predict(inputs, verbose=0), dtype=np.float32)
    if pred.ndim == 2:
        pred = pred[None, ...]
    n_beats = int(mask[0].sum())
    return pred[0, :n_beats]


def resolve_self_cond_args(
    self_cond_passes: int,
    self_cond_mask_ratio: float,
    self_cond_blend: float,
) -> tuple[int, float, float]:
    """Validate iterative eval-time MaskGIT refinement hyperparameters."""
    passes = int(self_cond_passes)
    mask_ratio = float(self_cond_mask_ratio)
    cond_blend = float(self_cond_blend)
    if passes < 1:
        raise ValueError(f"self_cond_passes must be >= 1, got {self_cond_passes}")
    if not 0.0 <= mask_ratio < 1.0:
        raise ValueError(
            f"self_cond_mask_ratio must be in [0, 1), got {self_cond_mask_ratio}"
        )
    if not 0.0 <= cond_blend <= 1.0:
        raise ValueError(f"self_cond_blend must be in [0, 1], got {self_cond_blend}")
    return passes, mask_ratio, cond_blend


def supports_draft_probs(fn: object) -> bool:
    """Return True if ``fn`` accepts a ``draft_probs`` keyword argument."""
    if not callable(fn):
        return False
    sig = inspect.signature(fn)
    return "draft_probs" in sig.parameters or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
    )


def supports_subslot_offset(model: object) -> bool:
    """Return True if ``model`` exposes a ``subslot_offset_head``."""
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, nn.Module):
        return False
    return bool(getattr(unwrapped, "subslot_offset_head", False)) or (
        getattr(unwrapped, "offset_head", None) is not None
    )


def supports_beat_card(model: object) -> bool:
    """Return True if ``model`` exposes a ``card_head`` cardinality head."""
    unwrapped = getattr(model, "_orig_mod", model)
    if not isinstance(unwrapped, nn.Module):
        return False
    return bool(getattr(unwrapped, "beat_cardinality_head", False)) or (
        getattr(unwrapped, "card_head", None) is not None
    )


def forward_aux_with_self_cond(
    forward_aux_fn: typing.Callable[..., typing.Any],
    tensor_inputs: dict[str, torch.Tensor],
    *,
    passes: int,
    mask_ratio: float,
    cond_blend: float,
    audio_nonzero: torch.Tensor | None = None,
    n_beats: int | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor] | None]:
    """Run baseline (passes=1) or iterative MaskGIT refinement via ``draft_probs``."""
    if passes <= 1:
        return typing.cast(
            tuple[torch.Tensor, dict[str, torch.Tensor] | None],
            forward_aux_fn(tensor_inputs),
        )
    ref_t = tensor_inputs.get("audio")
    if ref_t is not None:
        batch_size = int(ref_t.shape[0])
        seq_len = int(ref_t.shape[1])
        dev = ref_t.device
    else:
        assert audio_nonzero is not None and n_beats is not None
        batch_size = int(audio_nonzero.shape[0])
        seq_len = int(n_beats)
        dev = audio_nonzero.device
    zero_draft = torch.zeros(
        (batch_size, seq_len, constants.N_SLOTS),
        dtype=torch.float32,
        device=dev,
    )
    logits_1, aux = typing.cast(
        tuple[torch.Tensor, dict[str, torch.Tensor] | None],
        forward_aux_fn(tensor_inputs, draft_probs=zero_draft),
    )
    logits_curr = logits_1
    for step_idx in range(1, passes):
        step_mask_ratio = (
            mask_ratio * float(passes - step_idx) / float(passes - 1)
            if mask_ratio > 0.0
            else 0.0
        )
        draft_probs, _ = (
            arch_families.BaseStage1PlacementModel.build_self_cond_draft_probs(
                logits_curr,
                tensor_inputs,
                dropout_p=0.0,
                mask_top_ratio=step_mask_ratio,
                audio_nonzero=audio_nonzero,
            )
        )
        logits_curr, aux = typing.cast(
            tuple[torch.Tensor, dict[str, torch.Tensor] | None],
            forward_aux_fn(tensor_inputs, draft_probs=draft_probs),
        )
    if cond_blend < 1.0:
        final_logits = (
            1.0 - cond_blend
        ) * logits_1.float() + cond_blend * logits_curr.float()
    else:
        final_logits = logits_curr
    return final_logits, aux
