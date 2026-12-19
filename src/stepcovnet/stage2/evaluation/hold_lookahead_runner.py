"""Static-shape CUDAGraph step runner for hold-state lookahead rollouts."""

from __future__ import annotations

import contextlib
import weakref
from collections.abc import Callable, Sequence
from typing import Any, cast

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import constants
from stepcovnet.stage2.evaluation import hold_lookahead_cache_copy, static_runners

copy_cache_into_static = hold_lookahead_cache_copy.copy_cache_into_static
gather_static_cache_rows_in_place = (
    hold_lookahead_cache_copy.gather_static_cache_rows_in_place
)

_BEAM_BUCKETS: tuple[int, ...] = (4, 8, 16, 32, 64)

LOOKAHEAD_STEP_RUNNER_CACHE: weakref.WeakKeyDictionary[
    nn.Module, dict[tuple[Any, ...], StaticLookaheadStepRunner]
] = weakref.WeakKeyDictionary()

LOOKAHEAD_STEP_RUNNER_STATS: dict[str, int] = {
    "hits": 0,
    "captures": 0,
    "replays": 0,
    "fallbacks": 0,
    "evictions": 0,
}


def get_lookahead_step_runner_stats() -> dict[str, int]:
    """Return cumulative lookahead CUDAGraph runner telemetry counters."""
    return dict(LOOKAHEAD_STEP_RUNNER_STATS)


def resolve_lookahead_beam_bucket(n_beams: int) -> int:
    """Round ``n_beams`` up to a compact fixed batch bucket for graph reuse."""
    nb = max(1, int(n_beams))
    for cap in _BEAM_BUCKETS:
        if nb <= cap:
            return cap
    return ((nb + 15) // 16) * 16


class StaticLookaheadStepRunner:
    """Reusable padded-bucket CUDAGraph step runner for lookahead rollouts."""

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_cap: int,
        bucket_len: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        act_dtype: torch.dtype,
        aux_dim: int,
        include_motif_v3: bool,
        cand_slots: int,
        cand_dim: int,
        init_cache: dict[str, Any],
        use_compile: bool = False,
    ) -> None:
        self.model = model
        self.batch_cap = int(batch_cap)
        self.bucket_len = int(bucket_len)
        self.device = device
        self.amp_dtype = amp_dtype
        self.act_dtype = act_dtype
        self.include_motif_v3 = bool(include_motif_v3)
        self.cache = init_cache
        self.use_compile = bool(use_compile)
        self.prev_tok_buf = torch.full(
            (self.batch_cap, 1),
            constants.BLANK_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        self.aux_step_buf = torch.zeros(
            (self.batch_cap, 1, int(aux_dim)), device=device, dtype=act_dtype
        )
        self.step_idx_t = torch.zeros((), device=device, dtype=torch.long)
        self.cf_buf = (
            torch.zeros(
                (self.batch_cap, 1, int(cand_slots), int(cand_dim)),
                device=device,
                dtype=act_dtype,
            )
            if self.include_motif_v3
            else None
        )
        self.ct_buf = (
            torch.zeros(
                (self.batch_cap, 1, int(cand_slots), 4),
                device=device,
                dtype=torch.long,
            )
            if self.include_motif_v3
            else None
        )
        self.cv_buf = (
            torch.zeros(
                (self.batch_cap, 1, int(cand_slots)),
                device=device,
                dtype=torch.bool,
            )
            if self.include_motif_v3
            else None
        )
        self.logits_out = torch.empty(
            (self.batch_cap, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )

        m_ref, cache_ref = model, self.cache
        tok_ref, aux_ref = self.prev_tok_buf, self.aux_step_buf
        step_ref = self.step_idx_t
        cf_ref, ct_ref, cv_ref = self.cf_buf, self.ct_buf, self.cv_buf
        amp_ref = amp_dtype

        def _raw_step() -> torch.Tensor:
            kw: dict[str, Any] = {"step_idx": step_ref}
            if cf_ref is not None:
                kw["motif_cand_feats"] = cf_ref
                kw["motif_cand_targets"] = ct_ref
                kw["motif_cand_valid"] = cv_ref
            with runtime.autocast_context(device, amp_ref):
                out, _ = cast(Any, m_ref).forward_step(
                    tok_ref, aux_ref, cache_ref, **kw
                )
            logits_t = out["logits"]
            return logits_t[:, -1] if logits_t.ndim == 3 else logits_t

        self._step_fn: Callable[[], torch.Tensor] = _raw_step
        self._graph: torch.cuda.CUDAGraph | None = None
        if device.type == "cuda" and torch.cuda.is_available():
            self._capture_graph()

    def _capture_graph(self) -> None:
        step_fn = self._step_fn
        if self.use_compile:
            try:
                step_fn = torch.compile(step_fn, mode="default", fullgraph=False)
            except Exception:  # noqa: BLE001
                step_fn = self._step_fn
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        cm = (
            static_runners.inductor_freezing_context()
            if self.use_compile
            else contextlib.nullcontext()
        )
        with torch.no_grad(), cm:
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.step_idx_t.fill_(0)
                    self.logits_out.copy_(step_fn())
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.logits_out.copy_(step_fn())
            side.synchronize()
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.current_stream(self.device).synchronize()
        static_runners.reset_static_mutable_state(self.cache, batch_size=self.batch_cap)
        self._step_fn = step_fn
        self._graph = graph

    def load_from_cache(
        self,
        src_cache: dict[str, Any],
        *,
        n_beams: int,
        step_idx: int,
        row_indices_b: torch.Tensor | None = None,
        row_indices_stream: torch.Tensor | None = None,
    ) -> bool:
        """Populate static buffers from ``src_cache`` for ``n_beams`` beams."""
        return copy_cache_into_static(
            self.cache,
            src_cache,
            batch_cap=self.batch_cap,
            n_beams=n_beams,
            step_idx=step_idx,
            row_indices_b=row_indices_b,
            row_indices_stream=row_indices_stream,
        )

    def gather_rows(
        self,
        surv_parent: Sequence[int],
        *,
        n_prev: int,
        precomputed_idx_b: torch.Tensor | None = None,
        precomputed_idx_stream: torch.Tensor | None = None,
        skip_song_tensors: bool = False,
    ) -> bool:
        """Reorder active beams in-place inside ``self.cache`` without copying out."""
        return gather_static_cache_rows_in_place(
            self.cache,
            surv_parent,
            batch_cap=self.batch_cap,
            n_prev=n_prev,
            device=self.device,
            precomputed_idx_b=precomputed_idx_b,
            precomputed_idx_stream=precomputed_idx_stream,
            skip_song_tensors=skip_song_tensors,
        )

    def run_step(
        self,
        t_idx: int,
        prev_tok_t: torch.Tensor,
        aux_t: torch.Tensor,
        *,
        n_beams: int,
        cf_t: torch.Tensor | None = None,
        ct_t: torch.Tensor | None = None,
        cv_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Copy per-step inputs for ``n_beams`` beams and replay the CUDAGraph."""
        self.step_idx_t.fill_(int(t_idx))
        self.prev_tok_buf[:n_beams].copy_(prev_tok_t[:n_beams], non_blocking=True)
        if n_beams < self.batch_cap:
            self.prev_tok_buf[n_beams:].fill_(constants.BLANK_TOKEN_ID)
        aux_src = aux_t if aux_t.dtype == self.act_dtype else aux_t.to(self.act_dtype)
        self.aux_step_buf[:n_beams].copy_(aux_src[:n_beams], non_blocking=True)
        if n_beams < self.batch_cap:
            self.aux_step_buf[n_beams:].zero_()
        for buf, src in (
            (self.cf_buf, cf_t),
            (self.ct_buf, ct_t),
            (self.cv_buf, cv_t),
        ):
            if buf is not None and src is not None:
                val = src if src.dtype == buf.dtype else src.to(buf.dtype)
                buf[:n_beams].copy_(val[:n_beams], non_blocking=True)
                if n_beams < self.batch_cap:
                    buf[n_beams:].zero_()
        if self._graph is not None:
            self._graph.replay()
            LOOKAHEAD_STEP_RUNNER_STATS["replays"] += 1
            return self.logits_out[:n_beams]
        return self._step_fn()[:n_beams]


__all__ = [
    "LOOKAHEAD_STEP_RUNNER_CACHE",
    "LOOKAHEAD_STEP_RUNNER_STATS",
    "StaticLookaheadStepRunner",
    "copy_cache_into_static",
    "gather_static_cache_rows_in_place",
    "get_lookahead_step_runner_stats",
    "resolve_lookahead_beam_bucket",
]
