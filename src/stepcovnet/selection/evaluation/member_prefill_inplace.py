"""Direct in-place static cache updates on ``graph=HIT`` without temp allocations."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, models
from stepcovnet.selection.evaluation import static_runners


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


def _copy_unpadded_into_static(
    dst_v: torch.Tensor,
    src_u: torch.Tensor,
    src_row_index: torch.Tensor | None,
) -> bool:
    """Copy unpadded ``(U, L_src, ...)`` into static ``(B, L_dst, ...)`` in-place."""
    if dst_v.ndim < 2 or src_u.ndim != dst_v.ndim:
        return False
    l_dst = int(dst_v.shape[1])
    l_src = int(src_u.shape[1])
    if l_src > l_dst or tuple(dst_v.shape[2:]) != tuple(src_u.shape[2:]):
        return False
    if src_row_index is None:
        if int(src_u.shape[0]) != int(dst_v.shape[0]):
            return False
    elif int(dst_v.shape[0]) != int(src_row_index.shape[0]):
        return False

    with torch.no_grad():
        if l_src < l_dst:
            dst_v[:, l_src:].zero_()
        if l_src > 0:
            rows = (
                src_u if src_row_index is None else src_u.index_select(0, src_row_index)
            )
            dst_v[:, :l_src].copy_(rows.to(dst_v.dtype))
    return True


def _copy_opt_unpadded(
    dst_cache: dict[str, Any],
    key: str,
    src_u: torch.Tensor | None,
    src_row_index: torch.Tensor | None,
) -> bool:
    dst_v = dst_cache.get(key)
    if dst_v is None and src_u is None:
        return True
    if (dst_v is None) != (src_u is None):
        return False
    assert isinstance(dst_v, torch.Tensor) and isinstance(src_u, torch.Tensor)
    return _copy_unpadded_into_static(dst_v, src_u, src_row_index)


def _copy_seq_cache_in_place(
    dst_cache: dict[str, Any],
    ms: dict[str, Any],
    *,
    bucket_len: int,
    act_dtype: torch.dtype,
    inv_idx: torch.Tensor | None,
) -> bool:
    mdl: nn.Module = ms["model"]
    u_valid_pad_t: torch.Tensor | None = ms.get("unique_valid_pad_t")
    u_actx: torch.Tensor | None = ms.get("unique_pre_audio_ctx")
    u_bi: torch.Tensor | None = ms.get("unique_pre_biaudio_ctx")

    if "audio_ctx" in dst_cache and not _copy_opt_unpadded(
        dst_cache, "audio_ctx", u_actx, inv_idx
    ):
        return False
    dst_actx_mem = dst_cache.get("audio_ctx_mem")
    if dst_actx_mem is not None and (
        u_actx is None or not _copy_unpadded_into_static(dst_actx_mem, u_actx, inv_idx)
    ):
        return False

    if not _copy_opt_unpadded(dst_cache, "b_ctx_mem", u_bi, inv_idx):
        return False

    dst_aligned = dst_cache.get("aligned_audio_delta")
    if dst_aligned is not None:
        if u_actx is None:
            return False
        actx_t = u_actx.to(act_dtype)
        m_any = cast(Any, mdl)
        if hasattr(m_any, "_project_aligned_audio"):
            u_aligned = m_any._project_aligned_audio(
                actx_t, int(actx_t.shape[1]), act_dtype
            )
        else:
            u_aligned = m_any.aligned_audio_drop(
                m_any.aligned_audio_gate.to(act_dtype)
                * m_any.aligned_audio_proj(m_any.aligned_audio_norm(actx_t))
            )
        if u_aligned is None or not _copy_unpadded_into_static(
            dst_aligned, u_aligned, inv_idx
        ):
            return False

    dst_bi_delta = dst_cache.get("biaudio_delta")
    if dst_bi_delta is not None:
        if u_bi is None:
            return False
        m_any = cast(Any, mdl)
        bi_t = u_bi.to(act_dtype)
        u_bi_delta = m_any.biaudio_drop(
            m_any.biaudio_gate.to(act_dtype) * m_any.biaudio_proj(bi_t)
        )
        if not _copy_unpadded_into_static(dst_bi_delta, u_bi_delta, inv_idx):
            return False

    if u_valid_pad_t is not None:
        u_mask = u_valid_pad_t[:, None, None, :].to(torch.bool)
        for mkey in ("mem_mask", "mem_mask_streams"):
            dst_m = dst_cache.get(mkey)
            if (
                dst_m is not None
                and not static_runners._copy_static_tensor_maybe_indexed(
                    dst_m, u_mask, inv_idx
                )
            ):
                return False
        dst_bias = dst_cache.get("mem_bias_streams")
        if dst_bias is not None:
            dst_ms = dst_cache.get("mem_mask_streams")
            if not isinstance(dst_ms, torch.Tensor) or tuple(dst_bias.shape) != tuple(
                dst_ms.shape
            ):
                return False
            dst_bias.zero_().masked_fill_(~dst_ms, -1e4)

    dst_ckv = dst_cache.get("cross_kv")
    cross_layers = getattr(mdl, "cross_layers", None)
    if dst_ckv:
        if u_actx is None or not cross_layers or len(dst_ckv) != len(cross_layers):
            return False
        actx_pad = cast(
            torch.Tensor, static_runners.pad_time_tensor(u_actx, bucket_len)
        ).to(act_dtype)
        cross_proj = getattr(mdl, "cross_audio_proj", None)
        kv_src = cross_proj(actx_pad) if cross_proj is not None else actx_pad
        for (dk, dv), cross in zip(dst_ckv, cross_layers, strict=True):
            uk, uv = cast(Any, cross).precompute_kv(kv_src)
            if not static_runners._copy_static_tensor_maybe_indexed(
                dk, uk, inv_idx
            ) or not static_runners._copy_static_tensor_maybe_indexed(dv, uv, inv_idx):
                return False
    return True


def copy_ms_into_static_cache(
    dst_cache: dict[str, Any],
    ms: dict[str, Any],
    *,
    batch_size: int,
    bucket_len: int,
    act_dtype: torch.dtype,
    device: torch.device | None = None,
    amp_dtype: torch.dtype | None = None,
) -> bool:
    """Update ``dst_cache`` directly from prefilled ``ms`` without temp cache dicts."""
    mc = ms["mc"]
    inv_idx: torch.Tensor | None = ms.get("unique_inv_idx")
    mdl: nn.Module = ms["model"]
    if device is None:
        first_p = next(mdl.parameters(), None)
        eff_device = first_p.device if first_p is not None else torch.device("cpu")
    else:
        eff_device = device
    eff_amp = (
        amp_dtype
        if amp_dtype is not None
        else (
            act_dtype
            if eff_device.type == "cuda"
            and act_dtype in (torch.float16, torch.bfloat16)
            else None
        )
    )

    with torch.no_grad(), runtime.autocast_context(eff_device, eff_amp):
        if mc.model_type in constants.DDCL_MODEL_TYPES:
            dst_paf = dst_cache.get("precomputed_audio_feats")
            src_paf = ms.get("unique_ddcl_pre_audio_feats")
            if (dst_paf is None) != (src_paf is None):
                return False
            if isinstance(dst_paf, dict) and isinstance(src_paf, dict):
                if set(dst_paf.keys()) != set(src_paf.keys()):
                    return False
                for pk, dst_pv in dst_paf.items():
                    if not _copy_unpadded_into_static(dst_pv, src_paf[pk], inv_idx):
                        return False
            if not _copy_opt_unpadded(
                dst_cache, "biaudio_ctx", ms.get("unique_pre_biaudio_ctx"), inv_idx
            ):
                return False
        elif mc.model_type == constants.MODEL_TYPE_DDC:
            if not _copy_opt_unpadded(
                dst_cache, "step_mert_emb", ms.get("unique_ddc_pre_step_mert"), inv_idx
            ):
                return False
            if not _copy_opt_unpadded(
                dst_cache, "biaudio_ctx", ms.get("unique_pre_biaudio_ctx"), inv_idx
            ):
                return False
        else:
            if not _copy_seq_cache_in_place(
                dst_cache,
                ms,
                bucket_len=bucket_len,
                act_dtype=act_dtype,
                inv_idx=inv_idx,
            ):
                return False

    static_runners.reset_static_mutable_state(dst_cache, batch_size=batch_size)
    return True


__all__ = ["copy_ms_into_static_cache", "init_member_cache_padded"]
