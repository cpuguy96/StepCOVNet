"""Pool management, eviction, and rollout lifecycle for lookahead CUDAGraph runners."""

from __future__ import annotations

import contextlib
import gc
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from stepcovnet.stage2 import config, constants
from stepcovnet.stage2.evaluation import (
    hold_lookahead_runner,
    hold_lookahead_state,
    member_prefill_inplace,
    static_runners,
)

_MIN_CAPTURE_FREE_GB = 0.50
_HARD_CAPTURE_FREE_GB = 0.35
_MAX_RUNNERS_PER_MODEL = 4


def _sync_gc_empty_cache(device: torch.device | None) -> None:
    """Drain queued CUDA work, collect evicted runners, and release cached VRAM.

    Suppresses CUDA runtime errors during cleanup so eviction inside an
    exception handler (or under CPU-only mocked-CUDA tests) never masks the
    original error.
    """
    is_cuda = device is not None and device.type == "cuda" and torch.cuda.is_available()
    if is_cuda:
        with contextlib.suppress(RuntimeError, AssertionError):
            torch.cuda.synchronize(device)
    gc.collect()
    if is_cuda:
        with contextlib.suppress(RuntimeError, AssertionError):
            torch.cuda.empty_cache()


def _cache_signature(
    src_cache: dict[str, Any],
    *,
    device: torch.device,
    bucket_len: int,
    max_cache_len: int | None,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    aux_dim: int,
    include_motif_v3: bool,
    cand_slots: int,
    cand_dim: int,
    use_compile: bool,
) -> tuple[Any, ...]:
    """Build static cache compatibility signature for runner reuse."""
    paf = src_cache.get("precomputed_audio_feats")
    paf_sig = (
        tuple(sorted((str(k), tuple(v.shape[2:])) for k, v in paf.items()))
        if isinstance(paf, dict)
        else ()
    )
    actx = src_cache.get("audio_ctx")
    if actx is None:
        actx = src_cache.get("audio_ctx_mem")
    bi = src_cache.get("biaudio_ctx")
    if bi is None:
        bi = src_cache.get("b_ctx_mem")
    sme = src_cache.get("step_mert_emb")
    has_mask = (
        src_cache.get("mem_mask") is not None
        or src_cache.get("mem_mask_streams") is not None
    )
    return (
        int(bucket_len),
        str(device),
        max_cache_len,
        amp_dtype,
        act_dtype,
        int(aux_dim),
        bool(include_motif_v3),
        int(cand_slots),
        int(cand_dim),
        has_mask,
        bool(src_cache.get("cross_kv_shared", False)),
        int(src_cache.get("pos_offset", 0)),
        paf_sig,
        int(bi.shape[-1]) if isinstance(bi, torch.Tensor) else 0,
        int(actx.shape[-1]) if isinstance(actx, torch.Tensor) else 0,
        int(sme.shape[-1]) if isinstance(sme, torch.Tensor) else 0,
        bool(use_compile),
    )


def _allocate_static_cache_from_src(
    model: nn.Module,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    src_cache: dict[str, Any],
    *,
    batch_cap: int,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
) -> dict[str, Any] | None:
    """Allocate zero-initialized static cache matching ``src_cache`` schema."""
    try:
        aux_pad_t = torch.zeros(
            (batch_cap, bucket_len, int(ds.aux_dim)), device=device, dtype=act_dtype
        )
        valid_pad_t = torch.ones(
            (batch_cap, bucket_len), device=device, dtype=torch.bool
        )
        paf_src = src_cache.get("precomputed_audio_feats")
        ddcl_paf = (
            {
                pk: torch.zeros(
                    (batch_cap, bucket_len, *pv.shape[2:]),
                    device=device,
                    dtype=act_dtype,
                )
                for pk, pv in paf_src.items()
            }
            if isinstance(paf_src, dict)
            else None
        )
        actx_src = src_cache.get("audio_ctx")
        if actx_src is None:
            actx_src = src_cache.get("audio_ctx_mem")
        bi_src = src_cache.get("biaudio_ctx")
        if bi_src is None:
            bi_src = src_cache.get("b_ctx_mem")
        sme_src = src_cache.get("step_mert_emb")
        return member_prefill_inplace.init_member_cache_padded(
            model,
            ds,
            mc,
            batch_size=batch_cap,
            bucket_len=bucket_len,
            valid_pad_t=valid_pad_t,
            aux_pad_t=aux_pad_t,
            pre_audio_ctx=(
                torch.zeros(
                    (batch_cap, bucket_len, int(actx_src.shape[-1])),
                    device=device,
                    dtype=act_dtype,
                )
                if isinstance(actx_src, torch.Tensor)
                else None
            ),
            pre_biaudio_ctx=(
                torch.zeros(
                    (batch_cap, bucket_len, int(bi_src.shape[-1])),
                    device=device,
                    dtype=act_dtype,
                )
                if isinstance(bi_src, torch.Tensor)
                else None
            ),
            ddc_pre_step_mert=(
                torch.zeros(
                    (batch_cap, bucket_len, int(sme_src.shape[-1])),
                    device=device,
                    dtype=act_dtype,
                )
                if isinstance(sme_src, torch.Tensor)
                else None
            ),
            ddcl_pre_audio_feats=ddcl_paf,
            device=device,
            amp_dtype=amp_dtype,
            act_dtype=act_dtype,
            static_cache=True,
        )
    except Exception:  # noqa: BLE001
        return None


def evict_lookahead_runners(
    models: Sequence[nn.Module] | None = None,
    *,
    min_bucket_len: int | None = None,
    device: torch.device | None = None,
) -> int:
    """Evict cached lookahead CUDAGraph runners (optionally only smaller buckets)."""
    cache = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE
    stats = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_STATS
    targets = list(models) if models is not None else list(cache)
    evicted = 0
    for mdl in targets:
        per_model = cache.get(mdl)
        if not per_model:
            continue
        if min_bucket_len is None:
            evicted += len(per_model)
            per_model.clear()
            cache.pop(mdl, None)
        else:
            for k in [k for k in per_model if int(k[1][0]) < int(min_bucket_len)]:
                per_model.pop(k, None)
                evicted += 1
    if evicted > 0:
        stats["evictions"] += evicted
        _sync_gc_empty_cache(device)
    return evicted


def evict_single_lookahead_runner(
    runner: hold_lookahead_runner.StaticLookaheadStepRunner,
    *,
    device: torch.device | None = None,
) -> bool:
    """Remove one failed runner instance from the module cache."""
    cache = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE
    stats = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_STATS
    per_model = cache.get(runner.model)
    if not per_model:
        return False
    removed = False
    for k in [k for k, v in per_model.items() if v is runner]:
        per_model.pop(k, None)
        stats["evictions"] += 1
        removed = True
    if removed:
        _sync_gc_empty_cache(device)
    return removed


def get_or_create_lookahead_runner(
    mp: dict[str, Any],
    src_cache: dict[str, Any],
    *,
    n_beams: int,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    use_compile: bool = False,
) -> hold_lookahead_runner.StaticLookaheadStepRunner | None:
    """Return a cached or freshly captured CUDA lookahead runner, or ``None``."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    mdl, ds, mc = mp.get("model"), mp.get("ds"), mp.get("mc")
    if (
        not isinstance(mdl, nn.Module)
        or not isinstance(ds, config.SelectionDatasetConfig)
        or not isinstance(mc, config.SelectionModelConfig)
        or not hasattr(mdl, "init_freerun_cache")
        or not hasattr(mdl, "forward_step")
    ):
        return None
    stats = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_STATS
    sig = _cache_signature(
        src_cache,
        device=device,
        bucket_len=bucket_len,
        max_cache_len=src_cache.get("max_cache_len"),
        amp_dtype=amp_dtype,
        act_dtype=act_dtype,
        aux_dim=int(ds.aux_dim),
        include_motif_v3=bool(mp.get("include_motif_v3", False)),
        cand_slots=int(mp.get("cand_slots", 0)),
        cand_dim=int(mp.get("cand_dim", 0)),
        use_compile=use_compile,
    )
    per_model = hold_lookahead_runner.LOOKAHEAD_STEP_RUNNER_CACHE.setdefault(mdl, {})
    warm_hits = [
        (int(k[0]), k) for k in per_model if k[1] == sig and int(n_beams) <= int(k[0])
    ]
    if warm_hits:
        _, hit_key = min(warm_hits)
        runner = per_model.pop(hit_key)
        per_model[hit_key] = runner
        stats["hits"] += 1
        return runner

    beam_cap = hold_lookahead_runner.resolve_lookahead_beam_bucket(n_beams)
    stale_keys = [
        k
        for k in per_model
        if int(k[1][0]) < int(bucket_len) or (k[1] == sig and int(k[0]) < int(beam_cap))
    ]
    evicted_any = len(stale_keys)
    for k in stale_keys:
        per_model.pop(k, None)
        stats["evictions"] += 1
    while len(per_model) >= _MAX_RUNNERS_PER_MODEL:
        per_model.pop(next(iter(per_model)), None)
        stats["evictions"] += 1
        evicted_any += 1
    if evicted_any > 0:
        _sync_gc_empty_cache(device)

    snap = static_runners.cuda_vram_snapshot(device)
    if snap is not None and snap[2] < _MIN_CAPTURE_FREE_GB:
        evict_lookahead_runners(device=device)
        snap = static_runners.cuda_vram_snapshot(device)
        if snap is not None and snap[2] < _HARD_CAPTURE_FREE_GB:
            stats["fallbacks"] += 1
            return None

    init_cache = _allocate_static_cache_from_src(
        mdl,
        ds,
        mc,
        src_cache,
        batch_cap=beam_cap,
        bucket_len=bucket_len,
        device=device,
        amp_dtype=amp_dtype,
        act_dtype=act_dtype,
    )
    if init_cache is None:
        stats["fallbacks"] += 1
        return None
    try:
        runner = hold_lookahead_runner.StaticLookaheadStepRunner(
            mdl,
            batch_cap=beam_cap,
            bucket_len=bucket_len,
            device=device,
            amp_dtype=amp_dtype,
            act_dtype=act_dtype,
            aux_dim=int(ds.aux_dim),
            include_motif_v3=bool(mp.get("include_motif_v3", False)),
            cand_slots=int(mp.get("cand_slots", 0)),
            cand_dim=int(mp.get("cand_dim", 0)),
            init_cache=init_cache,
            use_compile=use_compile,
        )
        per_model[(beam_cap, sig)] = runner
        stats["captures"] += 1
        return runner
    except Exception:  # noqa: BLE001
        stats["fallbacks"] += 1
        return None


def _k4_stream_indices(idx_np: np.ndarray, device: torch.device) -> torch.Tensor:
    idx_4 = (idx_np[:, None] * 4 + np.arange(4, dtype=np.int64)[None, :]).reshape(-1)
    return torch.from_numpy(idx_4).to(device=device, dtype=torch.long)


def init_lookahead_beam_caches_and_runners(
    member_prepared: Sequence[dict[str, Any]],
    source_caches: Sequence[dict[str, Any]],
    meta_hidden: torch.Tensor | None,
    beam_orig_b: Sequence[int],
    *,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    step_idx: int,
    member_indices: Sequence[int] | None,
    enable_runners: bool,
    peak_beams: int | None = None,
    use_compile: bool = False,
) -> tuple[
    list[dict[str, Any]],
    torch.Tensor | None,
    list[hold_lookahead_runner.StaticLookaheadStepRunner | None],
]:
    """Initialize per-member lookahead caches (direct static load on CUDA when able)."""
    eff_indices = (
        tuple(member_indices)
        if member_indices is not None
        else tuple(range(len(member_prepared)))
    )
    active_runners: list[hold_lookahead_runner.StaticLookaheadStepRunner | None] = [
        None
    ] * len(eff_indices)
    n_beams = len(beam_orig_b)
    alloc_beams = max(n_beams, int(peak_beams)) if peak_beams is not None else n_beams
    if not (
        enable_runners
        and device.type == "cuda"
        and torch.cuda.is_available()
        and n_beams > 0
    ):
        beam_c, beam_m = hold_lookahead_state.gather_beam_caches_and_meta(
            member_prepared,
            source_caches,
            meta_hidden,
            beam_orig_b,
            device=device,
            step_idx=step_idx,
            member_indices=member_indices,
        )
        return beam_c, beam_m, active_runners

    idx_np = np.asarray(beam_orig_b, dtype=np.int64)
    idx_b = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    idx_stream: torch.Tensor | None = None
    beam_caches: list[dict[str, Any]] = []
    used_runner_ids: set[int] = set()
    for pos_i, mi in enumerate(eff_indices):
        mp, src_c = member_prepared[mi], source_caches[mi]
        is_k4 = mp["exp"].model.model_type in constants.EXACT_K4_MODEL_TYPES
        r_stream: torch.Tensor | None = None
        if is_k4:
            if idx_stream is None:
                idx_stream = _k4_stream_indices(idx_np, device)
            r_stream = idx_stream
        runner = get_or_create_lookahead_runner(
            mp,
            src_c,
            n_beams=alloc_beams,
            bucket_len=bucket_len,
            device=device,
            amp_dtype=amp_dtype,
            act_dtype=act_dtype,
            use_compile=use_compile,
        )
        if (
            runner is not None
            and id(runner) not in used_runner_ids
            and runner.load_from_cache(
                src_c,
                n_beams=n_beams,
                step_idx=step_idx + 1,
                row_indices_b=idx_b,
                row_indices_stream=r_stream,
            )
        ):
            used_runner_ids.add(id(runner))
            active_runners[pos_i] = runner
            beam_caches.append(runner.cache)
            continue
        beam_caches.append(
            hold_lookahead_state.gather_freerun_cache(
                mp["model"],
                mp["exp"],
                src_c,
                beam_orig_b,
                device=device,
                step_idx=step_idx,
                precomputed_idx_b=idx_b,
                precomputed_idx_stream_k4=r_stream,
            )
        )
    beam_meta = (
        None if meta_hidden is None else meta_hidden.index_select(1, idx_b).contiguous()
    )
    return beam_caches, beam_meta, active_runners


def gather_lookahead_active_caches(
    member_prepared: Sequence[dict[str, Any]],
    cur_caches: Sequence[dict[str, Any]],
    cur_meta: torch.Tensor | None,
    row_sel: Sequence[int],
    *,
    n_prev: int,
    active_runners: list[hold_lookahead_runner.StaticLookaheadStepRunner | None],
    device: torch.device,
    member_indices: Sequence[int] | None,
    step_idx: int | None = None,
    skip_song_tensors: bool = False,
) -> tuple[list[dict[str, Any]], torch.Tensor | None]:
    """Reorder surviving beams in-place for runner-owned caches, dynamically otherwise."""
    if not any(r is not None for r in active_runners):
        return hold_lookahead_state.gather_beam_caches_and_meta(
            member_prepared,
            cur_caches,
            cur_meta,
            row_sel,
            device=device,
            step_idx=step_idx,
            member_indices=member_indices,
        )
    eff_indices = (
        tuple(member_indices)
        if member_indices is not None
        else tuple(range(len(member_prepared)))
    )
    idx_np = np.asarray(row_sel, dtype=np.int64)
    idx_b = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
    idx_stream: torch.Tensor | None = None
    next_cs: list[dict[str, Any]] = []
    for pos_i, mi in enumerate(eff_indices):
        mp = member_prepared[mi]
        is_k4 = mp["exp"].model.model_type in constants.EXACT_K4_MODEL_TYPES
        r_stream: torch.Tensor | None = None
        if is_k4:
            if idx_stream is None:
                idx_stream = _k4_stream_indices(idx_np, device)
            r_stream = idx_stream
        r_obj = active_runners[pos_i]
        if r_obj is not None and cur_caches[pos_i] is r_obj.cache:
            if r_obj.gather_rows(
                row_sel,
                n_prev=n_prev,
                precomputed_idx_b=idx_b,
                precomputed_idx_stream=r_stream,
                skip_song_tensors=skip_song_tensors,
            ):
                next_cs.append(r_obj.cache)
                continue
            active_runners[pos_i] = None
        next_cs.append(
            hold_lookahead_state.gather_freerun_cache(
                mp["model"],
                mp["exp"],
                cur_caches[pos_i],
                row_sel,
                device=device,
                step_idx=step_idx,
                precomputed_idx_b=idx_b,
                precomputed_idx_stream_k4=r_stream,
            )
        )
    next_m = None if cur_meta is None else cur_meta.index_select(1, idx_b).contiguous()
    return next_cs, next_m


__all__ = [
    "evict_lookahead_runners",
    "evict_single_lookahead_runner",
    "gather_lookahead_active_caches",
    "get_or_create_lookahead_runner",
    "init_lookahead_beam_caches_and_runners",
]
