"""Shared weight init, LSTM AMP guard, arrow head, and step-slice helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from stepcovnet.selection import constants


def _init_module(module: nn.Module) -> None:
    """Apply Xavier uniform weights and zero biases to linear/conv layers.

    Args:
        module: PyTorch layer to initialize in place.
    """
    if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _run_lstm(
    lstm: nn.LSTM,
    x: torch.Tensor,
    hidden: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Run ``nn.LSTM`` safely under CPU bfloat16 or CUDA AMP autocast."""
    if x.device.type == "cpu" and torch.is_autocast_cpu_enabled():
        with torch.amp.autocast("cpu", enabled=False):
            x_fp32 = x.float()
            h_fp32 = (
                (hidden[0].float(), hidden[1].float()) if hidden is not None else None
            )
            return lstm(x_fp32) if h_fp32 is None else lstm(x_fp32, h_fp32)
    if hidden is not None:
        target_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x.device.type == "cuda" and torch.is_autocast_enabled("cuda"))
            else x.dtype
        )
        if hidden[0].dtype != target_dtype or hidden[1].dtype != target_dtype:
            hidden = (hidden[0].to(target_dtype), hidden[1].to(target_dtype))
    return lstm(x) if hidden is None else lstm(x, hidden)


def _make_arrow_head(in_dim: int, *, use_k4: bool) -> nn.Module:
    """Create a 256-class output projection (dense Linear or K4EquivariantHead)."""
    if not use_k4:
        head = nn.Linear(in_dim, constants.N_ARROW_CLASSES)
        _init_module(head)
        return head
    from stepcovnet.selection.gla_model import (  # noqa: PLC0415
        K4EquivariantHead,
    )

    stream_dim = max(8, int(in_dim) // 4)
    in_proj_dim = None if (4 * stream_dim == int(in_dim)) else int(in_dim)
    return K4EquivariantHead(stream_dim, in_dim=in_proj_dim)


def _match_audio_dtype(audio: torch.Tensor, target_dtype: torch.dtype) -> torch.Tensor:
    """Promote mismatched audio tensors outside autocast without breaking fp16 H2D.

    Args:
        audio: Input audio tensor.
        target_dtype: Reference tensor dtype to match outside autocast.

    Returns:
        Audio tensor with compatible floating dtype.
    """
    dev_type = (
        audio.device.type
        if audio.device.type in ("cuda", "cpu", "tpu", "xla")
        else "cpu"
    )
    if torch.is_autocast_enabled(dev_type):
        if dev_type != "cuda" and audio.dtype == torch.float16:
            return audio.to(dtype=torch.get_autocast_dtype(dev_type))
        return audio
    if audio.dtype == target_dtype:
        return audio
    return audio.to(dtype=target_dtype)


def _select_step_slice(
    tensor: torch.Tensor,
    step_idx: int | torch.Tensor,
    *,
    keep_time_dim: bool = True,
) -> torch.Tensor:
    """Slice ``tensor[:, step_idx]`` cleanly for both Python ints and 0-d tensors."""
    if isinstance(step_idx, torch.Tensor):
        sel = tensor.index_select(1, step_idx.reshape(1))
        return sel if keep_time_dim else sel.squeeze(1)
    idx = int(step_idx)
    return tensor[:, idx : idx + 1] if keep_time_dim else tensor[:, idx]


def _slice_mem_state(mem_state: Any, active_b: int) -> Any:
    """Slice dynamic tuple or static dict causal-memory cache to ``:active_b``."""
    if mem_state is None:
        return None
    n = int(active_b)
    if isinstance(mem_state, dict):
        return {
            **mem_state,
            "prev_h": mem_state["prev_h"][:n],
            "prev_aud": mem_state["prev_aud"][:n],
            "k_buf": mem_state["k_buf"][:n],
            "v_buf": mem_state["v_buf"][:n],
            "arrow_buf": mem_state["arrow_buf"][:n],
        }
    return tuple(t[:n] for t in mem_state)
