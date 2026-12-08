"""Deduplicated GPU member input prefill and CUDA pool trimming helpers."""

from __future__ import annotations

import dataclasses
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, models
from stepcovnet.selection.evaluation import eval_common, freerun_state, static_runners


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

    u_valid_np = np.zeros((u_cnt, bucket_len), dtype=bool)
    u_aux_pad_np = np.zeros((u_cnt, max_n, ds.aux_dim), dtype=np.float32)
    for u_idx, px in enumerate(unique_proxies):
        u_valid_np[u_idx, : px.n_steps] = True
        u_aux_pad_np[u_idx, : px.n_steps] = px.aux_base
    u_valid_pad_t = torch.from_numpy(u_valid_np).to(device)
    u_aux_pad_t = torch.from_numpy(u_aux_pad_np).to(device)

    u_pre_audio_ctx: torch.Tensor | None = None
    u_pre_biaudio_ctx: torch.Tensor | None = None
    u_ddc_pre_step_mert: torch.Tensor | None = None
    u_ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    u_valid_mask_max: torch.Tensor | None = (
        u_valid_pad_t[:, :max_n]
        if any(px.n_steps < max_n for px in unique_proxies)
        else None
    )

    if can_fast:
        with torch.no_grad():
            if mc.model_type == constants.MODEL_TYPE_DDC:
                if (
                    use_ddc_step_mert
                    and unique_proxies[0].step_audio_full is not None
                    and hasattr(mdl, "encode_step_mert")
                ):
                    a_sh = unique_proxies[0].step_audio_full.shape[1:]
                    sm_np = np.zeros(
                        (u_cnt, max_n, *a_sh),
                        dtype=unique_proxies[0].step_audio_full.dtype,
                    )
                    for u_idx, px in enumerate(unique_proxies):
                        assert px.step_audio_full is not None
                        sm_np[u_idx, : px.n_steps] = px.step_audio_full
                    with runtime.autocast_context(device, amp_dtype):
                        aud_t_tmp = eval_common.to_audio_tensor(
                            sm_np, device, amp_dtype
                        )
                        u_ddc_pre_step_mert = cast(Any, mdl).encode_step_mert(
                            aud_t_tmp, act_dtype
                        )
                        del aud_t_tmp
                    del sm_np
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
                    paf_sorted = freerun_state.precompute_ddcl_chunked_audio(
                        mdl,
                        px_for_ddcl,
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=int(ds.ddcl_audio_steps),
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=128,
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
                pa_s, pbi_s, _, _ = freerun_state.precompute_seq_audio_and_biaudio(
                    mdl,
                    px_sorted,
                    ds,
                    mc,
                    device=device,
                    amp_dtype=amp_dtype,
                    use_step_audio=use_step_audio,
                    chunk_steps=512,
                )
                inv_perm = torch.empty((u_cnt,), device=device, dtype=torch.long)
                for sorted_i, px in enumerate(px_sorted):
                    inv_perm[px.orig_idx] = sorted_i
                u_pre_audio_ctx = pa_s[inv_perm] if pa_s is not None else None
                u_pre_biaudio_ctx = pbi_s[inv_perm] if pbi_s is not None else None
                del pa_s, pbi_s, inv_perm

    inv_t: torch.Tensor | None = None
    valid_pad_t: torch.Tensor | None = None
    aux_pad_t: torch.Tensor | None = None
    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    if has_dups:
        inv_t = torch.tensor(inv_unique_idx, device=device, dtype=torch.long)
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
    if snap is not None and snap[3] > 0.0 and snap[1] > max_frac * snap[3]:
        torch.cuda.empty_cache()


def init_member_cache_padded(
    model: nn.Module,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    batch_size: int,
    bucket_len: int,
    valid_pad_t: torch.Tensor,
    aux_pad_t: torch.Tensor,
    pre_audio_ctx: torch.Tensor | None,
    pre_biaudio_ctx: torch.Tensor | None,
    ddc_pre_step_mert: torch.Tensor | None,
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    act_dtype: torch.dtype,
    static_cache: bool,
) -> dict[str, Any]:
    """Initialize member free-run cache padded to ``bucket_len``."""
    cache_model: Any = model
    with runtime.autocast_context(device, amp_dtype):
        if mc.model_type in constants.DDCL_MODEL_TYPES:
            paf_pad = (
                {
                    pk: cast(
                        torch.Tensor, static_runners.pad_time_tensor(pv, bucket_len)
                    ).to(act_dtype)
                    for pk, pv in ddcl_pre_audio_feats.items()
                }
                if ddcl_pre_audio_feats is not None
                else None
            )
            bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddcl: dict[str, Any] = {
                "precomputed_audio_feats": paf_pad,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddcl["static_cache"] = True
                kw_ddcl["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddcl)

        if mc.model_type == constants.MODEL_TYPE_DDC:
            sme_pad = static_runners.pad_time_tensor(ddc_pre_step_mert, bucket_len)
            if sme_pad is not None:
                sme_pad = sme_pad.to(act_dtype)
            bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
            if bi_pad is not None:
                bi_pad = bi_pad.to(act_dtype)
            kw_ddc: dict[str, Any] = {
                "step_mert_emb": sme_pad,
                "biaudio_ctx": bi_pad,
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_ddc["static_cache"] = True
                kw_ddc["max_steps"] = bucket_len
            return cache_model.init_freerun_cache(batch_size, **kw_ddc)

        actx_pad = static_runners.pad_time_tensor(pre_audio_ctx, bucket_len)
        bi_pad = static_runners.pad_time_tensor(pre_biaudio_ctx, bucket_len)
        if isinstance(model, models.ItgptSelectionModel):
            kw_it: dict[str, Any] = {
                "audio_ctx": actx_pad,
                "audio_valid_mask": valid_pad_t,
                "biaudio_ctx": bi_pad,
                "max_cache_len": int(ds.context_len),
                "device": device,
                "dtype": act_dtype,
            }
            if static_cache:
                kw_it["static_cache"] = True
                kw_it["max_steps"] = bucket_len
            return model.init_freerun_cache(batch_size, **kw_it)

        aux_padded = cast(
            torch.Tensor, static_runners.pad_time_tensor(aux_pad_t, bucket_len)
        )
        kw_k4: dict[str, Any] = {
            "audio_ctx": actx_pad,
            "biaudio_ctx": bi_pad,
            "valid_mask": valid_pad_t,
            "audio_valid_mask": valid_pad_t,
            "max_cache_len": int(ds.context_len),
            "dtype": act_dtype,
        }
        if static_cache:
            kw_k4["static_cache"] = True
            kw_k4["max_steps"] = bucket_len
        return cache_model.init_freerun_cache(aux_padded, **kw_k4)


__all__ = [
    "init_member_cache_padded",
    "prefill_member_gpu_inputs",
    "trim_cuda_prefill_pool_if_high",
]
