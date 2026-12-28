"""Static-shape step runner wrappers, inductor freezing context, and cache eviction."""

from __future__ import annotations

import contextlib
import gc
import weakref
from collections.abc import Callable, Iterator, Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants


@contextlib.contextmanager
def inductor_freezing_context() -> Iterator[None]:
    """Raise Dynamo cache caps and enable FXGraphCache without pointer freezing."""
    try:
        import torch._dynamo as dynamo_cfg  # noqa: PLC0415
        import torch._inductor.config as inductor_config  # noqa: PLC0415

        dynamo_cfg.config.cache_size_limit = max(
            64, int(dynamo_cfg.config.cache_size_limit)
        )
        dynamo_cfg.config.accumulated_cache_size_limit = max(
            256, int(dynamo_cfg.config.accumulated_cache_size_limit)
        )
        patch_cm: contextlib.AbstractContextManager[Any] = inductor_config.patch(
            freezing=False, fx_graph_cache=True
        )
    except Exception:  # noqa: BLE001
        patch_cm = contextlib.nullcontext()
    with patch_cm:
        yield


def pad_time_tensor(
    tensor: torch.Tensor | None, target_len: int
) -> torch.Tensor | None:
    """Right-zero-pad ``(B, L, ...)`` along dim 1 up to ``target_len``."""
    if tensor is None:
        return None
    cur_len = int(tensor.shape[1])
    if cur_len == target_len:
        return tensor.contiguous()
    if cur_len > target_len:
        return tensor[:, :target_len].contiguous()
    out_shape = (int(tensor.shape[0]), target_len, *tensor.shape[2:])
    out = torch.zeros(out_shape, device=tensor.device, dtype=tensor.dtype)
    if cur_len > 0:
        out[:, :cur_len].copy_(tensor)
    return out


def copy_padded_time_tensor(dst: torch.Tensor, src: torch.Tensor | None) -> None:
    """Copy ``src`` ``(B, L, ...)`` into pre-allocated ``dst`` ``(B, bucket_len, ...)``."""
    dst.zero_()
    if src is None:
        return
    copy_len = min(int(dst.shape[1]), int(src.shape[1]))
    if copy_len > 0:
        dst[:, :copy_len].copy_(src[:, :copy_len].to(dst.dtype))


def reset_static_mutable_state(dst_cache: dict[str, Any], *, batch_size: int) -> None:
    """Reset mutable recurrent, KV, and memory buffers in ``dst_cache`` to step-0."""
    prefill_snap = dst_cache.get("prefill_snapshot")
    lstm_h = dst_cache.get("lstm_hidden")
    if lstm_h is not None:
        h_buf, c_buf = lstm_h
        if isinstance(prefill_snap, dict) and prefill_snap.get("lstm") is not None:
            ph, pc = prefill_snap["lstm"]
            b4 = batch_size * 4
            if int(h_buf.shape[1]) == b4:
                h_buf.copy_(ph.repeat(1, batch_size, 1).to(h_buf.dtype))
                c_buf.copy_(pc.repeat(1, batch_size, 1).to(c_buf.dtype))
            else:
                h_buf.zero_()
                c_buf.zero_()
        else:
            h_buf.zero_()
            c_buf.zero_()

    kv_list_keys = (
        "pre_states",
        "cross_interleaved_states",
        "post_states",
        "pre_cross_kv",
        "cross_self_kv",
        "post_cross_kv",
        "attn_kv_caches",
        "layer_states",
    )
    for list_key in kv_list_keys:
        entries = dst_cache.get(list_key)
        if not isinstance(entries, list):
            continue
        for idx, entry in enumerate(entries):
            if entry is None or not isinstance(entry, dict):
                continue
            if "state" in entry:
                entry["state"].zero_()
                continue
            if "step_of_slot" in entry and (
                ("k" in entry and "v" in entry)
                or ("k_buf" in entry and "v_buf" in entry)
            ):
                k_key = "k" if "k" in entry else "k_buf"
                v_key = "v" if "v" in entry else "v_buf"
                entry[k_key].zero_()
                entry[v_key].zero_()
                entry["step_of_slot"].fill_(-1)
                if (
                    list_key == "attn_kv_caches"
                    and isinstance(prefill_snap, dict)
                    and prefill_snap.get("attn_kv") is not None
                ):
                    p_len = int(prefill_snap.get("prefix_len", 0))
                    kv1 = prefill_snap["attn_kv"][idx]
                    if kv1 is not None and p_len > 0:
                        k_buf = entry[k_key]
                        v_buf = entry[v_key]
                        k_buf[:, :, :p_len, :].copy_(
                            kv1[0].repeat(batch_size, 1, 1, 1).to(k_buf.dtype)
                        )
                        v_buf[:, :, :p_len, :].copy_(
                            kv1[1].repeat(batch_size, 1, 1, 1).to(v_buf.dtype)
                        )
                        entry["step_of_slot"][:p_len] = torch.arange(
                            p_len, device=k_buf.device, dtype=torch.long
                        )

    for mem_key in ("memory_state", "mem_state"):
        mem_s = dst_cache.get(mem_key)
        if isinstance(mem_s, dict):
            has_null0 = bool(mem_s.get("has_null_slot0", False))
            for mk in ("prev_h", "prev_aud", "k_buf", "v_buf", "arrow_buf"):
                if mk in mem_s and isinstance(mem_s[mk], torch.Tensor):
                    if has_null0 and mk in ("k_buf", "v_buf"):
                        mem_s[mk][:, :, 1:].zero_()
                    elif has_null0 and mk == "arrow_buf":
                        mem_s[mk].fill_(constants.N_ARROW_CLASSES)
                    else:
                        mem_s[mk].zero_()


def _copy_static_tensor_maybe_indexed(
    dst_v: torch.Tensor,
    src_v: torch.Tensor,
    src_row_index: torch.Tensor | None,
) -> bool:
    """Copy ``src_v`` into ``dst_v``, gathering unique batch rows when indexed."""
    if src_row_index is None or int(src_v.shape[0]) == int(dst_v.shape[0]):
        if tuple(dst_v.shape) != tuple(src_v.shape):
            return False
        if dst_v.data_ptr() == src_v.data_ptr() and dst_v.dtype == src_v.dtype:
            return True
        with torch.no_grad():
            dst_v.copy_(src_v.to(dst_v.dtype))
        return True
    if int(dst_v.shape[0]) == int(src_row_index.shape[0]) and tuple(
        dst_v.shape[1:]
    ) == tuple(src_v.shape[1:]):
        with torch.no_grad():
            dst_v.copy_(src_v.index_select(0, src_row_index).to(dst_v.dtype))
        return True
    return False


def copy_static_song_cache_inputs(
    dst_cache: dict[str, Any],
    fresh_cache: dict[str, Any],
    *,
    batch_size: int,
    src_row_index: torch.Tensor | None = None,
) -> bool:
    """Update static buffers in ``dst_cache`` for a new song and reset mutable state.

    Returns False if any static shape mismatch prevents safe in-place graph reuse.
    """
    static_tensor_keys = (
        "audio_ctx",
        "audio_ctx_mem",
        "aligned_audio_delta",
        "biaudio_delta",
        "b_ctx_mem",
        "step_mert_emb",
        "biaudio_ctx",
        "mem_mask",
        "mem_mask_streams",
        "mem_bias_streams",
        "step_pos",
    )
    for key in static_tensor_keys:
        dst_v = dst_cache.get(key)
        src_v = fresh_cache.get(key)
        if dst_v is None and src_v is None:
            continue
        if (dst_v is None) != (src_v is None):
            return False
        assert isinstance(dst_v, torch.Tensor) and isinstance(src_v, torch.Tensor)
        row_idx = None if key == "step_pos" else src_row_index
        if not _copy_static_tensor_maybe_indexed(dst_v, src_v, row_idx):
            return False

    dst_paf = dst_cache.get("precomputed_audio_feats")
    src_paf = fresh_cache.get("precomputed_audio_feats")
    if (dst_paf is None) != (src_paf is None):
        return False
    if isinstance(dst_paf, dict) and isinstance(src_paf, dict):
        if set(dst_paf.keys()) != set(src_paf.keys()):
            return False
        for pk, dst_pv in dst_paf.items():
            src_pv = src_paf[pk]
            if not _copy_static_tensor_maybe_indexed(dst_pv, src_pv, src_row_index):
                return False

    dst_ckv = dst_cache.get("cross_kv")
    src_ckv = fresh_cache.get("cross_kv")
    if dst_ckv is not None and src_ckv is not None:
        if len(dst_ckv) != len(src_ckv):
            return False
        for (dk, dv), (fk, fv) in zip(dst_ckv, src_ckv, strict=True):
            if not _copy_static_tensor_maybe_indexed(
                dk, fk, src_row_index
            ) or not _copy_static_tensor_maybe_indexed(dv, fv, src_row_index):
                return False

    reset_static_mutable_state(dst_cache, batch_size=batch_size)
    return True


class StaticMemberStepRunner:
    """Reusable static-shape CUDAGraph step runner for one Stage-2 member."""

    def __init__(
        self,
        model: nn.Module,
        *,
        batch_size: int,
        bucket_len: int,
        device: torch.device,
        amp_dtype: torch.dtype | None,
        act_dtype: torch.dtype,
        aux_dim: int,
        include_motif_v3: bool,
        cand_slots: int,
        cand_dim: int,
        init_cache: dict[str, Any],
        use_compile: bool,
    ) -> None:
        self.model = model
        self.batch_size = int(batch_size)
        self.bucket_len = int(bucket_len)
        self.device = device
        self.amp_dtype = amp_dtype
        self.act_dtype = act_dtype
        self.include_motif_v3 = bool(include_motif_v3)
        self.cache = init_cache

        self.prev_tok_buf = torch.full(
            (self.batch_size, 1),
            constants.BLANK_TOKEN_ID,
            device=device,
            dtype=torch.long,
        )
        self.aux_step_buf = torch.zeros(
            (self.batch_size, 1, aux_dim), device=device, dtype=act_dtype
        )
        self.step_idx_t = torch.zeros((), device=device, dtype=torch.long)
        self.cf_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots, cand_dim),
                device=device,
                dtype=act_dtype,
            )
            if self.include_motif_v3
            else None
        )
        self.ct_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots, 4),
                device=device,
                dtype=torch.long,
            )
            if self.include_motif_v3
            else None
        )
        self.cv_buf = (
            torch.zeros(
                (self.batch_size, 1, cand_slots),
                device=device,
                dtype=torch.bool,
            )
            if self.include_motif_v3
            else None
        )
        self.logits_out = torch.empty(
            (self.batch_size, constants.N_ARROW_CLASSES),
            device=device,
            dtype=torch.float32,
        )

        m_ref = model
        cache_ref = self.cache
        tok_ref = self.prev_tok_buf
        aux_ref = self.aux_step_buf
        step_ref = self.step_idx_t
        cf_ref = self.cf_buf
        ct_ref = self.ct_buf
        cv_ref = self.cv_buf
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
        self.use_compile = bool(use_compile)
        self._capture_graph()

    def _capture_graph(self) -> None:
        raw_step = self._step_fn
        step_fn = raw_step
        if self.use_compile:
            try:
                step_fn = torch.compile(raw_step, mode="default", fullgraph=False)
            except Exception:  # noqa: BLE001
                step_fn = raw_step
        side = torch.cuda.Stream(device=self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        cm = (
            inductor_freezing_context()
            if self.use_compile
            else contextlib.nullcontext()
        )
        with torch.no_grad(), cm:
            with torch.cuda.stream(side):
                for _ in range(4):
                    self.step_idx_t.fill_(0)
                    self.logits_out.copy_(step_fn())
            torch.cuda.current_stream(self.device).wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=side):
                self.logits_out.copy_(step_fn())
            side.synchronize()
            torch.cuda.current_stream(self.device).wait_stream(side)
            torch.cuda.current_stream(self.device).synchronize()
        # Scrub any dirty step-0 warmup/capture writes before running step t=0.
        reset_static_mutable_state(self.cache, batch_size=self.batch_size)
        self._step_fn = step_fn
        self._graph = graph

    def reset_for_song(
        self,
        fresh_cache: dict[str, Any],
        *,
        src_row_index: torch.Tensor | None = None,
    ) -> bool:
        """Copy new song static tensors into buffers and reset recurrent/KV states."""
        return copy_static_song_cache_inputs(
            self.cache,
            fresh_cache,
            batch_size=self.batch_size,
            src_row_index=src_row_index,
        )

    def run_step(
        self,
        t_idx: int,
        prev_tok_t: torch.Tensor,
        aux_step_t: torch.Tensor,
        *,
        cf_t: torch.Tensor | None = None,
        ct_t: torch.Tensor | None = None,
        cv_t: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Copy per-step inputs and replay the captured CUDAGraph."""
        self.step_idx_t.fill_(t_idx)
        self.prev_tok_buf.copy_(prev_tok_t, non_blocking=True)
        aux_src = (
            aux_step_t
            if aux_step_t.dtype == self.act_dtype
            else aux_step_t.to(self.act_dtype)
        )
        self.aux_step_buf.copy_(aux_src, non_blocking=True)
        if self.cf_buf is not None and cf_t is not None:
            cf_src = cf_t if cf_t.dtype == self.act_dtype else cf_t.to(self.act_dtype)
            self.cf_buf.copy_(cf_src, non_blocking=True)
        if self.ct_buf is not None and ct_t is not None:
            self.ct_buf.copy_(ct_t, non_blocking=True)
        if self.cv_buf is not None and cv_t is not None:
            self.cv_buf.copy_(cv_t, non_blocking=True)
        if self._graph is not None:
            self._graph.replay()
            return self.logits_out
        return self._step_fn()


STATIC_STEP_RUNNER_CACHE: weakref.WeakKeyDictionary[
    nn.Module, dict[tuple[Any, ...], StaticMemberStepRunner]
] = weakref.WeakKeyDictionary()


FUSED_ENSEMBLE_RUNNER_CACHE: dict[tuple[Any, ...], Any] = {}


STATIC_STEP_RUNNER_STATS: dict[str, int] = {
    "hits": 0,
    "captures": 0,
    "evictions": 0,
    "vram_guard_flushes": 0,
    "nonfinite_events": 0,
}


def get_static_step_runner_stats() -> dict[str, int]:
    """Return cumulative CUDA Graph step runner telemetry counters."""
    return dict(STATIC_STEP_RUNNER_STATS)


def cuda_vram_snapshot(
    device: torch.device,
) -> tuple[float, float, float, float] | None:
    """Return ``(alloc_gb, reserved_gb, free_gb, total_gb)`` or ``None`` on CPU."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    try:
        gib = float(1024**3)
        alloc_gb = torch.cuda.memory_allocated(device) / gib
        reserved_gb = torch.cuda.memory_reserved(device) / gib
        free_bytes, total_bytes = torch.cuda.mem_get_info(device)
        return (alloc_gb, reserved_gb, free_bytes / gib, total_bytes / gib)
    except RuntimeError:
        return None


def evict_stale_static_runners(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    b_cnt: int,
    bucket_len: int,
    device: torch.device,
) -> int:
    """Evict cached CUDAGraph step runners whose `(batch_size, bucket_len)` differs."""
    evicted = 0
    for mdl, _ in loaded_models:
        per_model_cache = STATIC_STEP_RUNNER_CACHE.get(mdl)
        if not per_model_cache:
            continue
        stale_keys = [
            k for k in per_model_cache if (int(k[0]), int(k[1])) != (b_cnt, bucket_len)
        ]
        for k in stale_keys:
            per_model_cache.pop(k, None)
            evicted += 1
    if evicted > 0:
        STATIC_STEP_RUNNER_STATS["evictions"] += evicted
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
    return evicted


def _has_vram_headroom(
    device: torch.device,
    *,
    min_free_gb: float = 3.5,
    max_reserved_frac: float = 0.65,
) -> bool:
    """Return True when CUDA has free VRAM headroom (or on CPU)."""
    snap = cuda_vram_snapshot(device)
    if snap is None:
        return True
    _alloc_gb, reserved_gb, free_gb, total_gb = snap
    over_reserved = total_gb > 0.0 and (reserved_gb / total_gb) > max_reserved_frac
    return free_gb >= min_free_gb and not over_reserved


def _key_bucket_len(key: tuple[Any, ...]) -> int | None:
    """Extract padded sequence ``bucket_len`` from a fused runner cache key."""
    if len(key) >= 2 and isinstance(key[1], int):
        return int(key[1])
    return None


def evict_stale_fused_runners(
    active_key: tuple[Any, ...] | None,
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    *,
    device: torch.device,
    max_cached: int = 2,
    min_free_gb: float = 3.5,
    max_reserved_frac: float = 0.65,
    evict_static: bool = True,
) -> int:
    """Keep up to ``max_cached`` same-bucket LRU fused runners when VRAM allows."""
    has_lru_headroom = _has_vram_headroom(
        device, min_free_gb=min_free_gb, max_reserved_frac=max_reserved_frac
    )
    active_bucket_len = _key_bucket_len(active_key) if active_key is not None else None
    other_keys = [
        k
        for k in list(FUSED_ENSEMBLE_RUNNER_CACHE.keys())
        if active_key is None or k != active_key
    ]
    evict_keys: list[tuple[Any, ...]] = []
    if active_key is None:
        evict_keys = other_keys
    else:
        kept_candidates: list[tuple[Any, ...]] = []
        for k in other_keys:
            k_len = _key_bucket_len(k)
            # Evict stale runners from any other sequence bucket_len (both ascending
            # intra-suite transitions like 1024->1536 and cross-suite resets like
            # 2048->1024) so oversized graphs never starve VRAM in the next suite.
            if (
                active_bucket_len is not None
                and k_len is not None
                and k_len != active_bucket_len
            ):
                evict_keys.append(k)
            else:
                kept_candidates.append(k)
        keep_other = max(0, int(max_cached) - 1) if has_lru_headroom else 0
        overflow = max(0, len(kept_candidates) - keep_other)
        if overflow > 0:
            evict_keys.extend(kept_candidates[:overflow])

    evicted_fused = 0
    evicted_compiled = False
    for k in evict_keys:
        popped = FUSED_ENSEMBLE_RUNNER_CACHE.pop(k, None)
        if popped is not None:
            if bool(getattr(popped, "use_compile", False)):
                evicted_compiled = True
            evicted_fused += 1
        del popped
    evicted_static = (
        evict_stale_static_runners(
            loaded_models, b_cnt=-1, bucket_len=-1, device=device
        )
        if evict_static
        else 0
    )
    if evicted_fused > 0:
        STATIC_STEP_RUNNER_STATS["evictions"] += evicted_fused
        gc.collect()
        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if evicted_compiled:
            snap = cuda_vram_snapshot(device)
            critically_low = snap is not None and (
                snap[2] < 1.0 or (snap[3] > 0.0 and (snap[1] / snap[3]) > 0.85)
            )
            constrained_compiled_leak = (
                active_key is None
                and not loaded_models
                and snap is not None
                and snap[3] <= 10.5
                and snap[0] >= 0.4
            )
            if critically_low or constrained_compiled_leak:
                with contextlib.suppress(Exception):
                    torch.compiler.reset()
                gc.collect()
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return evicted_fused + evicted_static


def alloc_pinned_host_pair(
    shape: tuple[int, ...], dtype: torch.dtype
) -> tuple[torch.Tensor, np.ndarray]:
    """Allocate a pinned CPU tensor and zero-copy NumPy view for fast H2D copies."""
    t_cpu = torch.empty(shape, dtype=dtype, device="cpu")
    with contextlib.suppress(RuntimeError):
        t_cpu = t_cpu.pin_memory()
    return t_cpu, t_cpu.numpy()


__all__ = [
    "inductor_freezing_context",
    "pad_time_tensor",
    "copy_padded_time_tensor",
    "reset_static_mutable_state",
    "copy_static_song_cache_inputs",
    "StaticMemberStepRunner",
    "STATIC_STEP_RUNNER_CACHE",
    "FUSED_ENSEMBLE_RUNNER_CACHE",
    "STATIC_STEP_RUNNER_STATS",
    "get_static_step_runner_stats",
    "cuda_vram_snapshot",
    "evict_stale_static_runners",
    "evict_stale_fused_runners",
    "alloc_pinned_host_pair",
]
