"""Incremental KV/causal-memory cache helpers for ``ItgptSelectionModel``."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models.common import (
    _select_step_slice,
    _slice_mem_state,
)


def init_itgpt_freerun_cache(
    model: Any,
    batch_size: int,
    *,
    audio_ctx: torch.Tensor | None = None,
    audio_valid_mask: torch.Tensor | None = None,
    biaudio_ctx: torch.Tensor | None = None,
    max_cache_len: int | None = None,
    max_steps: int | None = None,
    static_cache: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Initialize incremental KV-cache and precomputed audio state."""
    eff_dev = (
        device
        if device is not None
        else (
            audio_ctx.device
            if audio_ctx is not None
            else (
                biaudio_ctx.device
                if biaudio_ctx is not None
                else model.proj_up.weight.device
            )
        )
    )
    eff_dtype = (
        dtype
        if dtype is not None
        else (
            audio_ctx.dtype
            if audio_ctx is not None
            else (
                biaudio_ctx.dtype
                if biaudio_ctx is not None
                else model.proj_up.weight.dtype
            )
        )
    )
    aligned_audio_delta: torch.Tensor | None = None
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    cross_rel_tables: list[torch.Tensor | None] = []
    cross_k_arange: torch.Tensor | None = None
    cross_max_q: int | None = None
    mem_mask: torch.Tensor | None = None
    audio_ctx_mem: torch.Tensor | None = None
    if model.has_audio and audio_ctx is not None:
        actx = audio_ctx.to(eff_dtype)
        if (
            model.aligned_audio_norm is not None
            and model.aligned_audio_proj is not None
            and model.aligned_audio_gate is not None
            and model.aligned_audio_drop is not None
        ):
            aligned_audio_delta = model.aligned_audio_drop(
                model.aligned_audio_gate.to(eff_dtype)
                * model.aligned_audio_proj(model.aligned_audio_norm(actx))
            )
        if model.cross_layers:
            cross_kv = [
                cast(Any, cross).precompute_kv(actx) for cross in model.cross_layers
            ]
            kv_len = int(actx.shape[1])
            cross_max_q = max(
                kv_len, int(max_steps) if max_steps is not None else kv_len
            )
            cross_k_arange = torch.arange(kv_len, device=eff_dev, dtype=torch.long)
            cross_rel_tables = [
                cast(Any, cross).precompute_rel_bias_table(
                    cross_max_q, kv_len, device=eff_dev, dtype=eff_dtype
                )
                for cross in model.cross_layers
            ]
        if audio_valid_mask is not None:
            mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
        if model.causal_song_memory_head is not None:
            audio_ctx_mem = actx

    biaudio_delta: torch.Tensor | None = None
    b_ctx_mem: torch.Tensor | None = None
    if (
        biaudio_ctx is not None
        and model.biaudio_proj is not None
        and model.biaudio_gate is not None
        and model.biaudio_drop is not None
    ):
        b_ctx_mem = biaudio_ctx.to(eff_dtype)
        biaudio_delta = model.biaudio_drop(
            model.biaudio_gate.to(eff_dtype) * model.biaudio_proj(b_ctx_mem)
        )

    b = max(1, int(batch_size))
    cap = (
        max(1, int(max_cache_len))
        if (max_cache_len is not None and int(max_cache_len) > 0)
        else max(1, int(max_steps) if max_steps is not None else 512)
    )
    if static_cache:
        pre_cross_kv: list[Any] = [
            cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
            for blk in model.pre_cross_layers
        ]
        cross_self_kv: list[Any] = [
            cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
            for blk in model.cross_interleaved_self
        ]
        post_cross_kv: list[Any] = [
            cast(Any, blk).init_static_kv(b, cap, device=eff_dev, dtype=eff_dtype)
            for blk in model.post_cross_layers
        ]
        m_cap = int(max_steps) if max_steps is not None else cap
        mem_state = (
            model.causal_song_memory_head.init_static_state(
                b, m_cap, device=eff_dev, dtype=eff_dtype
            )
            if model.causal_song_memory_head is not None
            else None
        )
    else:
        pre_cross_kv = [None] * len(model.pre_cross_layers)
        cross_self_kv = [None] * len(model.cross_interleaved_self)
        post_cross_kv = [None] * len(model.post_cross_layers)
        mem_state = None

    return {
        "pre_cross_kv": pre_cross_kv,
        "cross_self_kv": cross_self_kv,
        "post_cross_kv": post_cross_kv,
        "cross_kv": cross_kv,
        "cross_rel_tables": cross_rel_tables,
        "cross_k_arange": cross_k_arange,
        "cross_max_q": cross_max_q,
        "mem_mask": mem_mask,
        "aligned_audio_delta": aligned_audio_delta,
        "audio_ctx_mem": audio_ctx_mem,
        "biaudio_delta": biaudio_delta,
        "b_ctx_mem": b_ctx_mem,
        "mem_state": mem_state,
        "max_cache_len": max_cache_len,
        "static_cache": bool(static_cache),
    }


def slice_itgpt_freerun_cache(cache: dict[str, Any], active_b: int) -> dict[str, Any]:
    """Slice cached ITGPT KV/memory/audio tensors to active batch ``:active_b``."""
    n = int(active_b)

    def _slice_kv(kv: Any) -> Any:
        if kv is None:
            return None
        if isinstance(kv, dict):
            return {
                **kv,
                "k_buf": kv["k_buf"][:n],
                "v_buf": kv["v_buf"][:n],
            }
        return (kv[0][:n], kv[1][:n])

    return {
        "pre_cross_kv": [_slice_kv(kv) for kv in cache["pre_cross_kv"]],
        "cross_self_kv": [_slice_kv(kv) for kv in cache["cross_self_kv"]],
        "post_cross_kv": [_slice_kv(kv) for kv in cache["post_cross_kv"]],
        "cross_kv": (
            [(k[:n], v[:n]) for k, v in cache["cross_kv"]]
            if cache["cross_kv"] is not None
            else None
        ),
        "cross_rel_tables": cache.get("cross_rel_tables", []),
        "cross_k_arange": cache.get("cross_k_arange"),
        "cross_max_q": cache.get("cross_max_q"),
        "mem_mask": (cache["mem_mask"][:n] if cache["mem_mask"] is not None else None),
        "aligned_audio_delta": (
            cache["aligned_audio_delta"][:n]
            if cache["aligned_audio_delta"] is not None
            else None
        ),
        "audio_ctx_mem": (
            cache["audio_ctx_mem"][:n] if cache["audio_ctx_mem"] is not None else None
        ),
        "biaudio_delta": (
            cache["biaudio_delta"][:n] if cache["biaudio_delta"] is not None else None
        ),
        "b_ctx_mem": (
            cache["b_ctx_mem"][:n] if cache["b_ctx_mem"] is not None else None
        ),
        "mem_state": _slice_mem_state(cache.get("mem_state"), n),
        "max_cache_len": cache["max_cache_len"],
        "static_cache": bool(cache.get("static_cache", False)),
    }


def forward_itgpt_step(
    model: Any,
    prev_token: torch.Tensor,
    aux_step: torch.Tensor,
    cache: dict[str, Any],
    *,
    step_idx: int | torch.Tensor,
    motif_cand_feats: torch.Tensor | None = None,
    motif_cand_targets: torch.Tensor | None = None,
    motif_cand_valid: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run single-step incremental decoding returning ``(out_dict, cache)``."""
    tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
    aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
    toks = tok_in.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
    step_aux_emb = model.step_aux_enc(aux_in)
    tok_emb = model.step_emb(toks)
    if model.bag_proj is not None:
        bag_feat = nn_func.embedding(toks, model.bag_table).to(tok_emb.dtype)
        tok_emb = tok_emb + model.bag_proj(bag_feat)
    h = tok_emb
    if model.step_pos is not None:
        max_p = int(model.step_pos.shape[1]) - 1
        if isinstance(step_idx, torch.Tensor):
            pos_t = step_idx.clamp(0, max_p)
            h = h + _select_step_slice(model.step_pos, pos_t).to(tok_emb.dtype)
        else:
            pos_i = min(int(step_idx), max_p)
            h = h + model.step_pos[:, pos_i : pos_i + 1, :].to(tok_emb.dtype)
    h = model.tok_drop(model.tok_ln(h))

    max_cl = cache["max_cache_len"]
    pre_kv = list(cache["pre_cross_kv"])
    for i, block in enumerate(model.pre_cross_layers):
        h, pre_kv[i] = cast(Any, block).forward_step(
            h, step_aux_emb, pre_kv[i], pos_idx=step_idx, max_cache_len=max_cl
        )
    h = model.proj_up(h)
    post_aux_emb = (
        model.post_aux_proj(step_aux_emb) if model.post_aux_proj is not None else None
    )

    aligned_delta = cache["aligned_audio_delta"]
    if aligned_delta is not None:
        if isinstance(step_idx, torch.Tensor):
            h = h + _select_step_slice(aligned_delta, step_idx).to(h.dtype)
        elif int(step_idx) < int(aligned_delta.shape[1]):
            h = h + aligned_delta[:, int(step_idx) : int(step_idx) + 1, :].to(h.dtype)

    cross_self_kv = list(cache["cross_self_kv"])
    cross_kv = cache["cross_kv"]
    if model.has_audio and cross_kv is not None:
        mem_mask = cache["mem_mask"]
        rel_tables = cache.get("cross_rel_tables") or [None] * len(model.cross_layers)
        k_arange = cache.get("cross_k_arange")
        max_q = cache.get("cross_max_q")
        for i, (cross, self_blk, c_kv, r_tbl) in enumerate(
            zip(
                model.cross_layers,
                model.cross_interleaved_self,
                cross_kv,
                rel_tables,
                strict=True,
            )
        ):
            h = cast(Any, cross).forward_step(
                h,
                c_kv,
                pos_idx=step_idx,
                memory_mask=mem_mask,
                rel_bias_table=r_tbl,
                k_arange=k_arange,
                max_q_len=max_q,
            )
            h, cross_self_kv[i] = cast(Any, self_blk).forward_step(
                h,
                post_aux_emb,
                cross_self_kv[i],
                pos_idx=step_idx,
                max_cache_len=max_cl,
            )

    post_kv = list(cache["post_cross_kv"])
    for i, block in enumerate(model.post_cross_layers):
        h, post_kv[i] = cast(Any, block).forward_step(
            h, post_aux_emb, post_kv[i], pos_idx=step_idx, max_cache_len=max_cl
        )

    biaudio_delta = cache["biaudio_delta"]
    if biaudio_delta is not None:
        if isinstance(step_idx, torch.Tensor):
            h = h + _select_step_slice(biaudio_delta, step_idx).to(h.dtype)
        elif int(step_idx) < int(biaudio_delta.shape[1]):
            h = h + biaudio_delta[:, int(step_idx) : int(step_idx) + 1, :].to(h.dtype)

    h = model.final_norm(h)
    if model.aux_head_skip is not None:
        h = h + model.aux_head_skip(aux_in.to(h.dtype))

    copy_delta: torch.Tensor | None = None
    if model.motif_v3_head is not None and motif_cand_feats is not None:
        cf = (
            motif_cand_feats.unsqueeze(1)
            if motif_cand_feats.ndim == 3
            else motif_cand_feats
        )
        ct = (
            (
                motif_cand_targets.unsqueeze(1)
                if motif_cand_targets.ndim == 3
                else motif_cand_targets
            )
            if motif_cand_targets is not None
            else None
        )
        cv = (
            (
                motif_cand_valid.unsqueeze(1)
                if motif_cand_valid.ndim == 2
                else motif_cand_valid
            )
            if motif_cand_valid is not None
            else None
        )
        h, copy_delta = model.motif_v3_head(h, cf, ct, cv)

    next_mem_state = cache["mem_state"]
    if model.causal_song_memory_head is not None:
        aux_for_mem = (
            aux_in.index_select(-1, model.audio_aux_idx)
            if model._slice_audio_aux
            else aux_in
        )
        mem_parts = [aux_for_mem]
        aud_mem = cache["audio_ctx_mem"]
        if model.has_audio and aud_mem is not None:
            mem_parts.append(
                _select_step_slice(aud_mem, step_idx).to(aux_for_mem.dtype)
            )
        b_ctx_mem = cache["b_ctx_mem"]
        if b_ctx_mem is not None:
            mem_parts.append(
                _select_step_slice(b_ctx_mem, step_idx).to(aux_for_mem.dtype)
            )
        aud_for_mem = (
            torch.cat(mem_parts, dim=-1) if len(mem_parts) > 1 else mem_parts[0]
        )
        h, mem_copy_delta, next_mem_state = model.causal_song_memory_head(
            h, aud_for_mem, toks, memory_state=next_mem_state, step_idx=step_idx
        )
        copy_delta = (
            mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
        )

    logits = model.heads[0](h).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    next_cache = {
        **cache,
        "pre_cross_kv": pre_kv,
        "cross_self_kv": cross_self_kv,
        "post_cross_kv": post_kv,
        "mem_state": next_mem_state,
    }
    return {"logits": logits}, next_cache


__all__ = [
    "forward_itgpt_step",
    "init_itgpt_freerun_cache",
    "slice_itgpt_freerun_cache",
]
