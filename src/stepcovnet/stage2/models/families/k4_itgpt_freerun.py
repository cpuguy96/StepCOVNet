"""Incremental KV-cache initialization, slicing, and step decoding for ``k4_itgpt``."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn import functional as nn_func

from stepcovnet.stage2 import models


def init_k4_itgpt_freerun_cache(
    model: Any,
    aux: torch.Tensor,
    *,
    step_audio: torch.Tensor | None = None,
    audio_ctx: torch.Tensor | None = None,
    biaudio_ctx: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    audio_valid_mask: torch.Tensor | None = None,
    max_cache_len: int | None = None,
    max_steps: int | None = None,
    static_cache: bool = False,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Precompute encoders, cross-attention KVs, and empty RoPE KV caches."""
    target_dtype = dtype or model.step_emb.weight.dtype
    cache = model._init_base_freerun_cache(
        aux,
        step_audio=step_audio,
        audio_ctx=audio_ctx,
        biaudio_ctx=biaudio_ctx,
        valid_mask=valid_mask,
        step_pos=model.step_pos,
        target_dtype=target_dtype,
        max_steps=max_steps,
        static_cache=static_cache,
    )
    cross_kv: list[tuple[torch.Tensor, torch.Tensor]] = []
    cross_rel_tables: list[tuple[torch.Tensor, torch.Tensor, int] | None] = []
    mem_mask_streams: torch.Tensor | None = None
    mem_bias_streams: torch.Tensor | None = None
    resolved_audio_ctx = cache["audio_ctx"]
    if (
        model.has_audio
        and resolved_audio_ctx is not None
        and model.cross_audio_proj is not None
        and len(model.cross_layers) > 0
    ):
        audio_kv = model.cross_audio_proj(resolved_audio_ctx.to(target_dtype))
        mem_mask: torch.Tensor | None = None
        if audio_valid_mask is not None:
            mem_mask = audio_valid_mask[:, None, None, :].to(torch.bool)
        elif valid_mask is not None:
            mem_mask = valid_mask[:, None, None, :].to(torch.bool)
        mem_mask_streams = mem_mask
        if mem_mask is not None:
            mem_bias_streams = torch.zeros(
                mem_mask.shape, device=mem_mask.device, dtype=target_dtype
            ).masked_fill(~mem_mask, -1e4)
        cross_kv = [
            cast(Any, cross).precompute_kv(audio_kv) for cross in model.cross_layers
        ]
        kv_len = int(resolved_audio_ctx.shape[1])
        q_max = max(int(max_steps or 0), int(aux.shape[1]), kv_len, 1)
        cross_rel_tables = [
            cast(Any, cross).precompute_rel_bias_table(
                q_max,
                kv_len,
                device=audio_kv.device,
                dtype=target_dtype,
            )
            for cross in model.cross_layers
        ]
    b = int(aux.shape[0])
    seq_len = int(aux.shape[1])
    if static_cache:
        cap = (
            int(max_cache_len)
            if (max_cache_len is not None and int(max_cache_len) > 0)
            else max(int(max_steps or 0), seq_len, 1)
        )
        cache["pre_states"] = [
            cast(Any, blk).attn.init_static_kv(
                b * 4, cap, device=aux.device, dtype=target_dtype
            )
            for blk in model.pre_cross_layers
        ]
        cache["cross_interleaved_states"] = [
            cast(Any, blk).attn.init_static_kv(
                b * 4, cap, device=aux.device, dtype=target_dtype
            )
            for blk in model.cross_interleaved_self
        ]
        cache["post_states"] = [
            cast(Any, blk).attn.init_static_kv(
                b * 4, cap, device=aux.device, dtype=target_dtype
            )
            for blk in model.post_cross_layers
        ]
    else:
        cache["pre_states"] = [None] * len(model.pre_cross_layers)
        cache["cross_interleaved_states"] = [None] * len(model.cross_interleaved_self)
        cache["post_states"] = [None] * len(model.post_cross_layers)
    cache["cross_kv"] = cross_kv
    cache["cross_rel_tables"] = cross_rel_tables
    cache["cross_kv_shared"] = True
    cache["mem_mask_streams"] = mem_mask_streams
    cache["mem_bias_streams"] = mem_bias_streams
    cache["max_cache_len"] = max_cache_len
    cache["static_cache"] = bool(static_cache)
    return cache


def slice_k4_itgpt_freerun_cache(
    model: Any, cache: dict[str, Any], active_b: int
) -> dict[str, Any]:
    """Slice K4 RoPE KV caches, cross-attention KVs, and audio caches."""
    active_streams = int(active_b) * 4
    cross_rows = (
        int(active_b) if cache.get("cross_kv_shared", False) else active_streams
    )
    sliced = model._slice_base_freerun_cache(cache, active_b)
    sliced["pre_states"] = [
        model._slice_state_entry(s, active_streams) for s in cache["pre_states"]
    ]
    sliced["cross_interleaved_states"] = [
        model._slice_state_entry(s, active_streams)
        for s in cache["cross_interleaved_states"]
    ]
    sliced["post_states"] = [
        model._slice_state_entry(s, active_streams) for s in cache["post_states"]
    ]
    sliced["cross_kv"] = [
        (k[:cross_rows], v[:cross_rows]) for k, v in cache["cross_kv"]
    ]
    sliced["cross_rel_tables"] = cache.get("cross_rel_tables", [])
    sliced["cross_kv_shared"] = cache.get("cross_kv_shared", False)
    sliced["mem_mask_streams"] = model._slice_state_entry(
        cache.get("mem_mask_streams"), cross_rows
    )
    sliced["mem_bias_streams"] = model._slice_state_entry(
        cache.get("mem_bias_streams"), cross_rows
    )
    sliced["max_cache_len"] = cache.get("max_cache_len")
    sliced["static_cache"] = cache.get("static_cache", False)
    return sliced


def forward_k4_itgpt_step(
    model: Any,
    prev_token: torch.Tensor,
    aux_step: torch.Tensor,
    cache: dict[str, Any],
    *,
    step_idx: int | torch.Tensor,
    step_aux: torch.Tensor | None = None,
    motif_cand_feats: torch.Tensor | None = None,
    motif_cand_targets: torch.Tensor | None = None,
    motif_cand_valid: torch.Tensor | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run one exact K4 RoPE + CrossAttn incremental decoding step."""
    toks, aux_s, aux_tok = model._normalize_step_inputs(prev_token, aux_step, step_aux)
    toks_streams = model.k4_tok_table[:, toks].permute(1, 2, 0)
    aux_streams = aux_tok[:, :, model.aux_k4_perm]

    step_aux_emb = model.step_aux_enc(aux_streams)
    tok_emb = model.step_emb(toks_streams)
    if model.bag_proj is not None:
        bag_feat = nn_func.embedding(toks_streams, model.bag_table).to(tok_emb.dtype)
        tok_emb = tok_emb + model.bag_proj(bag_feat)
    h = tok_emb
    pos_step = model._step_pos_at(cache.get("step_pos"), step_idx, tok_emb.dtype)
    if pos_step is not None:
        h = h + pos_step.unsqueeze(2)
    h = model.tok_drop(model.tok_ln(h))

    max_cache_len = cache.get("max_cache_len")
    rope_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None
    ref_blk = (
        model.pre_cross_layers[0]
        if len(model.pre_cross_layers) > 0
        else (
            model.cross_interleaved_self[0]
            if len(model.cross_interleaved_self) > 0
            else (
                model.post_cross_layers[0] if len(model.post_cross_layers) > 0 else None
            )
        )
    )
    if ref_blk is not None:
        inv_freq = cast(Any, ref_blk).attn.inv_freq
        if int(inv_freq.numel()) > 0:
            angles = (
                step_idx.to(device=inv_freq.device, dtype=inv_freq.dtype) * inv_freq
                if isinstance(step_idx, torch.Tensor)
                else float(step_idx) * inv_freq
            )
            dev_type = h.device.type
            rope_dtype = (
                torch.get_autocast_dtype(dev_type)
                if dev_type in ("cuda", "cpu", "xla")
                and torch.is_autocast_enabled(dev_type)
                else h.dtype
            )
            rope_cos_sin = (angles.cos().to(rope_dtype), angles.sin().to(rope_dtype))

    slot_idx: torch.Tensor | None = None
    kv_valid_mask: torch.Tensor | None = None
    ref_kv = (
        cache["pre_states"][0]
        if len(cache["pre_states"]) > 0
        else (
            cache["cross_interleaved_states"][0]
            if len(cache["cross_interleaved_states"]) > 0
            else (cache["post_states"][0] if len(cache["post_states"]) > 0 else None)
        )
    )
    if isinstance(ref_kv, dict):
        step_of_slot = ref_kv["step_of_slot"]
        cap = int(ref_kv["k"].shape[-2])
        pos_t = (
            step_idx.to(device=step_of_slot.device, dtype=torch.long)
            if isinstance(step_idx, torch.Tensor)
            else torch.tensor(
                int(step_idx), device=step_of_slot.device, dtype=torch.long
            )
        )
        slot_idx = (pos_t % cap).view(1)
        step_of_slot.index_copy_(0, slot_idx, pos_t.view(1))
        kv_valid_mask = (
            (step_of_slot >= 0)
            & (step_of_slot <= pos_t)
            & (step_of_slot > (pos_t - cap))
        )

    pre_cond = step_aux_emb.to(h.dtype)
    next_pre_states: list[Any] = []
    for block, kv in zip(model.pre_cross_layers, cache["pre_states"], strict=True):
        h, next_kv = cast(Any, block).forward_step(
            h,
            pre_cond,
            kv,
            pos_idx=step_idx,
            max_cache_len=max_cache_len,
            rope_cos_sin=rope_cos_sin,
            slot_idx=slot_idx,
            kv_valid_mask=kv_valid_mask,
        )
        next_pre_states.append(next_kv)

    post_cond = pre_cond if model.use_factored_step_input else None
    next_cross_self_states: list[Any] = list(cache["cross_interleaved_states"])
    if model.has_audio and cache.get("audio_ctx") is not None:
        aligned_audio_delta = cache.get("aligned_audio_delta")
        if aligned_audio_delta is not None:
            delta_t = models._select_step_slice(aligned_audio_delta, step_idx)
            h = h + delta_t.to(h.dtype).unsqueeze(-2)
        cross_kv = cache["cross_kv"]
        if model.cross_audio_proj is not None and len(model.cross_layers) > 0:
            mem_mask_streams = cache.get("mem_mask_streams")
            mem_bias_streams = cache.get("mem_bias_streams")
            cross_rel_tables = cache.get("cross_rel_tables") or [None] * len(
                model.cross_layers
            )
            next_cross_self_states = []
            for cross, self_blk, kv_pair, rel_tbl, self_kv in zip(
                model.cross_layers,
                model.cross_interleaved_self,
                cross_kv,
                cross_rel_tables,
                cache["cross_interleaved_states"],
                strict=True,
            ):
                h = cast(Any, cross).forward_step(
                    h,
                    kv_pair,
                    pos_idx=step_idx,
                    memory_mask=mem_mask_streams,
                    mem_bias_mask=mem_bias_streams,
                    rel_bias_table=rel_tbl,
                )
                h, next_self_kv = cast(Any, self_blk).forward_step(
                    h,
                    post_cond,
                    self_kv,
                    pos_idx=step_idx,
                    max_cache_len=max_cache_len,
                    rope_cos_sin=rope_cos_sin,
                    slot_idx=slot_idx,
                    kv_valid_mask=kv_valid_mask,
                )
                next_cross_self_states.append(next_self_kv)

    next_post_states: list[Any] = []
    for block, kv in zip(model.post_cross_layers, cache["post_states"], strict=True):
        h, next_kv = cast(Any, block).forward_step(
            h,
            post_cond,
            kv,
            pos_idx=step_idx,
            max_cache_len=max_cache_len,
            rope_cos_sin=rope_cos_sin,
            slot_idx=slot_idx,
            kv_valid_mask=kv_valid_mask,
        )
        next_post_states.append(next_kv)

    biaudio_delta = cache.get("biaudio_delta")
    if biaudio_delta is not None:
        bi_delta_t = models._select_step_slice(biaudio_delta, step_idx)
        h = h + bi_delta_t.to(h.dtype).unsqueeze(-2)

    h = model.final_norm(h)
    if model.aux_head_skip is not None:
        h = h + model.aux_head_skip(aux_streams.to(h.dtype))

    logits, next_mem_state = model._apply_k4_heads_step(
        h,
        toks,
        aux_s,
        cache,
        step_idx=step_idx,
        stream_dim=model.stream_dim,
        cand_k4_perm=model.cand_k4_perm,
        cand_target_k4_perm=model.cand_target_k4_perm,
        k4_cls_table=model.k4_cls_table,
        head=model.heads[0],
        motif_cand_feats=motif_cand_feats,
        motif_cand_targets=motif_cand_targets,
        motif_cand_valid=motif_cand_valid,
    )
    next_cache = {
        **cache,
        "pre_states": next_pre_states,
        "cross_interleaved_states": next_cross_self_states,
        "post_states": next_post_states,
        "memory_state": next_mem_state,
    }
    out_step: dict[str, Any] = {"logits": logits}
    hd_head = getattr(model, "hold_dur_head", None)
    if hd_head is not None:
        out_step["hold_dur_logits"] = hd_head(h.mean(dim=-2).float())
    roll_head = getattr(model, "roll_head", None)
    if roll_head is not None:
        out_step["roll_logits"] = roll_head(h)
    return out_step, next_cache


__all__ = [
    "forward_k4_itgpt_step",
    "init_k4_itgpt_freerun_cache",
    "slice_k4_itgpt_freerun_cache",
]
