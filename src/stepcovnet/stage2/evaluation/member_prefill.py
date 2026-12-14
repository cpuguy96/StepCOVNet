"""Deduplicated GPU member input prefill and CUDA pool trimming helpers."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, models
from stepcovnet.stage2.evaluation import (
    eval_common,
    freerun_state,
    member_prefill_inplace,
    static_runners,
)


def prefill_member_gpu_inputs(
    mp: dict[str, Any],
    *,
    b_cnt: int,
    max_n: int,
    bucket_len: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    expand_to_batch: bool = True,
    include_unique: bool = True,
    shared_gpu_cache: dict[str, dict[Any, Any]] | None = None,
) -> dict[str, Any]:
    """Prefill one ensemble member's padded GPU inputs with no grad or dangling temps.

    Deduplicates identical ``(n_steps, aux_base, step_audio_full, ddcl_future_rhythm)``
    rows across chart variants/seeds/padding before running GPU audio/biaudio encoders,
    then gathers back to ``b_cnt``.
    """
    mdl: nn.Module = mp["model"]
    ds: config.SelectionDatasetConfig = mp["ds"]
    mc: config.SelectionModelConfig = mp["mc"]
    proxies: list[freerun_state.FreeRunChartState] = mp["proxies"]
    can_fast = bool(mp["can_fast"])
    use_ddc_step_mert = bool(mp["use_ddc_step_mert"])
    use_step_audio = bool(mp["use_step_audio"])

    row_to_uid: dict[tuple[int, int, int, int], int] = {}
    unique_proxies: list[freerun_state.FreeRunChartState] = []
    inv_unique_idx: list[int] = []
    for px in proxies:
        rkey = (
            int(px.n_steps),
            id(px.aux_base),
            id(px.step_audio_full) if px.step_audio_full is not None else 0,
            id(px.ddcl_future_rhythm) if px.ddcl_future_rhythm is not None else 0,
        )
        uid = row_to_uid.get(rkey)
        if uid is None:
            uid = len(unique_proxies)
            row_to_uid[rkey] = uid
            unique_proxies.append(dataclasses.replace(px, orig_idx=uid))
        inv_unique_idx.append(uid)

    u_cnt = len(unique_proxies)
    has_dups = u_cnt < b_cnt

    aux_cache = (
        shared_gpu_cache.setdefault("aux", {}) if shared_gpu_cache is not None else None
    )
    aud_cache = (
        shared_gpu_cache.setdefault("aud", {}) if shared_gpu_cache is not None else None
    )
    aux_gpu_key = (
        max_n,
        bucket_len,
        int(ds.aux_dim),
        tuple((int(px.n_steps), id(px.aux_base)) for px in unique_proxies),
    )
    cached_aux = aux_cache.get(aux_gpu_key) if aux_cache is not None else None
    if cached_aux is not None:
        u_valid_pad_t, u_aux_pad_t, u_valid_mask_max = cached_aux
    else:
        u_valid_np = np.zeros((u_cnt, bucket_len), dtype=bool)
        u_aux_pad_np = np.zeros((u_cnt, max_n, ds.aux_dim), dtype=np.float32)
        for u_idx, px in enumerate(unique_proxies):
            u_valid_np[u_idx, : px.n_steps] = True
            u_aux_pad_np[u_idx, : px.n_steps] = px.aux_base
        u_valid_pad_t = torch.from_numpy(u_valid_np).to(device)
        u_aux_pad_t = torch.from_numpy(u_aux_pad_np).to(device)
        u_valid_mask_max = (
            u_valid_pad_t[:, :max_n]
            if any(px.n_steps < max_n for px in unique_proxies)
            else None
        )
        if aux_cache is not None:
            aux_cache[aux_gpu_key] = (u_valid_pad_t, u_aux_pad_t, u_valid_mask_max)

    u_pre_audio_ctx: torch.Tensor | None = None
    u_pre_biaudio_ctx: torch.Tensor | None = None
    u_ddc_pre_step_mert: torch.Tensor | None = None
    u_ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None

    if can_fast:
        with torch.no_grad():
            if mc.model_type == constants.MODEL_TYPE_DDC:
                if (
                    use_ddc_step_mert
                    and unique_proxies[0].step_audio_full is not None
                    and hasattr(mdl, "encode_step_mert")
                ):
                    ddc_aud_key = (
                        "ddc_aud",
                        max_n,
                        amp_dtype,
                        tuple(
                            (int(px.n_steps), id(px.step_audio_full))
                            for px in unique_proxies
                        ),
                    )
                    aud_t_tmp = (
                        aud_cache.get(ddc_aud_key) if aud_cache is not None else None
                    )
                    if aud_t_tmp is None:
                        a_sh = unique_proxies[0].step_audio_full.shape[1:]
                        sm_np = np.zeros(
                            (u_cnt, max_n, *a_sh),
                            dtype=unique_proxies[0].step_audio_full.dtype,
                        )
                        for u_idx, px in enumerate(unique_proxies):
                            assert px.step_audio_full is not None
                            sm_np[u_idx, : px.n_steps] = px.step_audio_full
                        aud_t_tmp = eval_common.to_audio_tensor(
                            sm_np, device, amp_dtype
                        )
                        del sm_np
                        if aud_cache is not None:
                            aud_cache[ddc_aud_key] = aud_t_tmp
                    with runtime.autocast_context(device, amp_dtype):
                        u_ddc_pre_step_mert = cast(Any, mdl).encode_step_mert(
                            aud_t_tmp, act_dtype
                        )
                    if aud_cache is None:
                        del aud_t_tmp
                if mc.use_biaudio_encoder and isinstance(mdl, models.DdcSelectionModel):
                    with runtime.autocast_context(device, amp_dtype):
                        if u_ddc_pre_step_mert is not None:
                            u_pre_biaudio_ctx = mdl.encode_biaudio_context(
                                u_aux_pad_t,
                                step_mert_emb=u_ddc_pre_step_mert,
                                valid_mask=u_valid_mask_max,
                            )
                        else:
                            u_pre_biaudio_ctx = mdl.encode_biaudio_context(
                                u_aux_pad_t, valid_mask=u_valid_mask_max
                            )
            elif mc.model_type in constants.DDCL_MODEL_TYPES:
                has_audio = unique_proxies[0].step_audio_full is not None
                if hasattr(mdl, "precompute_freerun_audio_features") and (
                    has_audio or mc.use_ddcl_future_rhythm
                ):
                    tail_shape = (
                        unique_proxies[0].step_audio_full.shape[1:]
                        if unique_proxies[0].step_audio_full is not None
                        else ()
                    )
                    aud_dtype = (
                        unique_proxies[0].step_audio_full.dtype
                        if unique_proxies[0].step_audio_full is not None
                        else np.float32
                    )
                    px_for_ddcl = sorted(
                        unique_proxies, key=lambda p: p.n_steps, reverse=True
                    )
                    ddcl_k_steps = int(ds.ddcl_audio_steps)
                    ddcl_chunk_steps = freerun_state.resolve_ddcl_audio_chunk_steps(
                        u_cnt,
                        ddcl_k_steps,
                        tail_shape,
                        device=device,
                        amp_dtype=amp_dtype,
                    )
                    paf_sorted = freerun_state.precompute_ddcl_chunked_audio(
                        mdl,
                        px_for_ddcl,
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=ddcl_k_steps,
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=ddcl_chunk_steps,
                        shared_aud_cache=aud_cache,
                    )
                    inv_perm = torch.empty((u_cnt,), device=device, dtype=torch.long)
                    for sorted_i, px in enumerate(px_for_ddcl):
                        inv_perm[px.orig_idx] = sorted_i
                    u_ddcl_pre_audio_feats = {
                        pk: pv[inv_perm] for pk, pv in paf_sorted.items()
                    }
                    del paf_sorted, inv_perm
                if mc.use_biaudio_encoder and hasattr(mdl, "encode_biaudio_context"):
                    with runtime.autocast_context(device, amp_dtype):
                        u_pre_biaudio_ctx = cast(Any, mdl).encode_biaudio_context(
                            u_aux_pad_t, valid_mask=u_valid_mask_max
                        )
            else:
                px_sorted = sorted(
                    unique_proxies, key=lambda p: p.n_steps, reverse=True
                )
                is_sorted_id = all(i == p.orig_idx for i, p in enumerate(px_sorted))
                if is_sorted_id:
                    s_aux_t = u_aux_pad_t
                    s_valid_t = u_valid_mask_max
                else:
                    perm_t = torch.tensor(
                        [p.orig_idx for p in px_sorted],
                        device=device,
                        dtype=torch.long,
                    )
                    s_aux_t = u_aux_pad_t.index_select(0, perm_t)
                    s_valid_t = (
                        u_valid_mask_max.index_select(0, perm_t)
                        if u_valid_mask_max is not None
                        else None
                    )
                pa_s, pbi_s, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
                    mdl,
                    px_sorted,
                    ds,
                    mc,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_step_audio=use_step_audio,
                    chunk_steps=512,
                    pre_aux_pad_t=s_aux_t,
                    pre_valid_pad_t=s_valid_t,
                    shared_aud_cache=aud_cache,
                )
                if is_sorted_id:
                    u_pre_audio_ctx = pa_s
                    u_pre_biaudio_ctx = pbi_s
                else:
                    inv_perm = torch.empty((u_cnt,), device=device, dtype=torch.long)
                    for sorted_i, px in enumerate(px_sorted):
                        inv_perm[px.orig_idx] = sorted_i
                    u_pre_audio_ctx = pa_s[inv_perm] if pa_s is not None else None
                    u_pre_biaudio_ctx = pbi_s[inv_perm] if pbi_s is not None else None
                    del inv_perm
                del pa_s, pbi_s

    inv_t: torch.Tensor | None = None
    valid_pad_t: torch.Tensor | None = None
    aux_pad_t: torch.Tensor | None = None
    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    if has_dups:
        inv_cache = (
            shared_gpu_cache.setdefault("inv", {})
            if shared_gpu_cache is not None
            else None
        )
        inv_key = tuple(inv_unique_idx)
        inv_t = inv_cache.get(inv_key) if inv_cache is not None else None
        if inv_t is None:
            inv_t = torch.tensor(inv_unique_idx, device=device, dtype=torch.long)
            if inv_cache is not None:
                inv_cache[inv_key] = inv_t
        if expand_to_batch:
            valid_pad_t = u_valid_pad_t.index_select(0, inv_t)
            aux_pad_t = u_aux_pad_t.index_select(0, inv_t)
            pre_audio_ctx = (
                u_pre_audio_ctx.index_select(0, inv_t)
                if u_pre_audio_ctx is not None
                else None
            )
            pre_biaudio_ctx = (
                u_pre_biaudio_ctx.index_select(0, inv_t)
                if u_pre_biaudio_ctx is not None
                else None
            )
            ddc_pre_step_mert = (
                u_ddc_pre_step_mert.index_select(0, inv_t)
                if u_ddc_pre_step_mert is not None
                else None
            )
            ddcl_pre_audio_feats = (
                {
                    pk: pv.index_select(0, inv_t)
                    for pk, pv in u_ddcl_pre_audio_feats.items()
                }
                if u_ddcl_pre_audio_feats is not None
                else None
            )
    else:
        valid_pad_t = u_valid_pad_t
        aux_pad_t = u_aux_pad_t
        pre_audio_ctx = u_pre_audio_ctx
        pre_biaudio_ctx = u_pre_biaudio_ctx
        ddc_pre_step_mert = u_ddc_pre_step_mert
        ddcl_pre_audio_feats = u_ddcl_pre_audio_feats

    return {
        "model": mdl,
        "ds": ds,
        "mc": mc,
        "can_fast": can_fast,
        "include_motif_v3": bool(mp["include_motif_v3"]),
        "cand_slots": int(mp["cand_slots"]),
        "cand_dim": int(mp["cand_dim"]),
        "valid_pad_t": valid_pad_t,
        "aux_pad_t": aux_pad_t,
        "pre_audio_ctx": pre_audio_ctx,
        "pre_biaudio_ctx": pre_biaudio_ctx,
        "ddc_pre_step_mert": ddc_pre_step_mert,
        "ddcl_pre_audio_feats": ddcl_pre_audio_feats,
        "unique_count": u_cnt,
        "unique_inv_idx": inv_t,
        "unique_valid_pad_t": u_valid_pad_t if include_unique else None,
        "unique_aux_pad_t": u_aux_pad_t if include_unique else None,
        "unique_pre_audio_ctx": u_pre_audio_ctx if include_unique else None,
        "unique_pre_biaudio_ctx": u_pre_biaudio_ctx if include_unique else None,
        "unique_ddc_pre_step_mert": u_ddc_pre_step_mert if include_unique else None,
        "unique_ddcl_pre_audio_feats": u_ddcl_pre_audio_feats
        if include_unique
        else None,
    }


def trim_cuda_prefill_pool_if_high(
    device: torch.device, max_frac: float = 0.65
) -> None:
    """Release inactive PyTorch caching-allocator blocks during multi-model prefill."""
    snap = eval_common.resolve_facade_hook(
        "_cuda_vram_snapshot", static_runners.cuda_vram_snapshot
    )(device)
    if snap is not None and snap[3] > 0.0:
        eff_frac = (
            min(float(max_frac), 0.55)
            if snap[3] <= 10.5 * (1024**3)
            else float(max_frac)
        )
        if snap[1] > eff_frac * snap[3]:
            torch.cuda.empty_cache()


init_member_cache_padded = member_prefill_inplace.init_member_cache_padded


__all__ = [
    "init_member_cache_padded",
    "prefill_member_gpu_inputs",
    "trim_cuda_prefill_pool_if_high",
]
