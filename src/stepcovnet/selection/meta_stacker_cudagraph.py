"""Static CUDAGraph step runner and weak-key cache for CausalEnsembleMetaStacker."""

from __future__ import annotations

import collections.abc
import contextlib
import warnings
import weakref
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from stepcovnet.selection import constants

if TYPE_CHECKING:
    from stepcovnet.selection import meta_stacker as meta_stacker_mod


class MetaStackerCudaGraphRunner:
    """Reusable CUDAGraph step runner for :meth:`CausalEnsembleMetaStacker.refine_step_logits_batched`."""

    def __init__(
        self,
        meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker,
        *,
        batch_size: int,
        device: torch.device,
        w_t: torch.Tensor,
        nk_onehot: torch.Tensor,
        act_frac: torch.Tensor,
        rank_norm: torch.Tensor,
        tail_dim: int,
    ) -> None:
        self.meta_stacker = meta_stacker
        self.batch_size = int(batch_size)
        self.device = device
        self.logits_buf = torch.zeros(
            (self.batch_size, meta_stacker.n_models, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.legal_buf = torch.zeros(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.bool,
        )
        self.crossed_buf = torch.zeros(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )
        self.tail_buf = torch.zeros(
            (self.batch_size, tail_dim),
            device=device,
            dtype=torch.float32,
        )
        gru_layers = int(meta_stacker.seq_gru.num_layers)
        gru_hidden = int(meta_stacker.seq_gru.hidden_size)
        self.hidden_buf = torch.zeros(
            (gru_layers, self.batch_size, gru_hidden),
            device=device,
            dtype=torch.float32,
        )
        self.out_buf = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )

        ms = meta_stacker
        logits_b = self.logits_buf
        legal_b = self.legal_buf
        crossed_b = self.crossed_buf
        tail_b = self.tail_buf
        hid_b = self.hidden_buf

        def _gpu_step() -> torch.Tensor:
            out_l, next_h = ms._refine_step_logits_from_gpu_inputs(
                logits_b,
                w_t=w_t,
                nk_onehot=nk_onehot,
                act_frac=act_frac,
                rank_norm=rank_norm,
                legal_t=legal_b,
                crossed_full=crossed_b,
                cpu_tail_t=tail_b,
                hidden_t=hid_b,
            )
            hid_b.copy_(next_h)
            return out_l

        self._step_fn: collections.abc.Callable[[], torch.Tensor] = _gpu_step
        try:
            import torch._dynamo as dynamo  # noqa: PLC0415
            import torch._inductor.config as inductor_cfg  # noqa: PLC0415

            dynamo.config.cache_size_limit = max(
                64, int(dynamo.config.cache_size_limit)
            )
            dynamo.config.accumulated_cache_size_limit = max(
                256, int(dynamo.config.accumulated_cache_size_limit)
            )
            step_fn = torch.compile(_gpu_step, mode="default", fullgraph=False)
            cm: Any = inductor_cfg.patch(freezing=True)
        except Exception:  # noqa: BLE001
            step_fn = _gpu_step
            cm = contextlib.nullcontext()

        side = torch.cuda.Stream(device=device)
        side.wait_stream(torch.cuda.current_stream(device))
        with torch.no_grad(), cm:
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.out_buf.copy_(step_fn())
            torch.cuda.current_stream(device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.out_buf.copy_(step_fn())
            side.synchronize()
            torch.cuda.current_stream(device).wait_stream(side)
            torch.cuda.current_stream(device).synchronize()
        self.hidden_buf.zero_()
        self._graph = graph

    def run_step(
        self,
        step_logits_gpu: torch.Tensor,
        *,
        legal_np: np.ndarray,
        crossed_full_np: np.ndarray,
        cpu_tail_np: np.ndarray,
        hidden: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy CPU/GPU inputs, synchronize hidden state, and replay captured graph."""
        if hidden is None:
            self.hidden_buf.zero_()
        elif hidden is not self.hidden_buf:
            self.hidden_buf.copy_(hidden)
        self.logits_buf.copy_(step_logits_gpu.float(), non_blocking=True)
        self.legal_buf.copy_(torch.from_numpy(legal_np))
        self.crossed_buf.copy_(torch.from_numpy(crossed_full_np))
        self.tail_buf.copy_(torch.from_numpy(cpu_tail_np))
        self._graph.replay()
        return self.out_buf, self.hidden_buf


_META_CG_CACHE: weakref.WeakKeyDictionary[
    meta_stacker_mod.CausalEnsembleMetaStacker,
    dict[tuple[Any, ...], MetaStackerCudaGraphRunner | None],
] = weakref.WeakKeyDictionary()


def clear_meta_cg_cache(
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None = None,
) -> None:
    """Clear cached CUDAGraph runners for ``meta_stacker`` or all instances.

    Args:
        meta_stacker: Optional instance whose entries should be evicted. When
            omitted, clears the entire cache.
    """
    if meta_stacker is None:
        _META_CG_CACHE.clear()
    else:
        _META_CG_CACHE.pop(meta_stacker, None)


def get_or_create_meta_cg_runner(
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker,
    *,
    batch_size: int,
    device: torch.device,
    weights_key: tuple[float, ...],
    w_t: torch.Tensor,
    nk_onehot: torch.Tensor,
    act_frac: torch.Tensor,
    rank_norm: torch.Tensor,
    tail_dim: int,
) -> MetaStackerCudaGraphRunner | None:
    """Lookup or lazily build static CUDAGraph runner for ``meta_stacker``."""
    per_ms = _META_CG_CACHE.get(meta_stacker)
    if per_ms is None:
        per_ms = {}
        _META_CG_CACHE[meta_stacker] = per_ms
    key = (int(batch_size), str(device), weights_key, int(tail_dim))
    if key in per_ms:
        return per_ms[key]
    try:
        runner: MetaStackerCudaGraphRunner | None = MetaStackerCudaGraphRunner(
            meta_stacker,
            batch_size=batch_size,
            device=device,
            w_t=w_t,
            nk_onehot=nk_onehot,
            act_frac=act_frac,
            rank_norm=rank_norm,
            tail_dim=tail_dim,
        )
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"MetaStacker CUDAGraph capture failed; falling back to eager GPU path: {exc}",
            RuntimeWarning,
            stacklevel=2,
        )
        runner = None
    per_ms[key] = runner
    return runner


__all__ = [
    "MetaStackerCudaGraphRunner",
    "clear_meta_cg_cache",
    "get_or_create_meta_cg_runner",
]
