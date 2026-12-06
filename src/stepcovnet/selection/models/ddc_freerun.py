"""Incremental LSTM and causal memory cache helpers for ``DdcSelectionModel``."""

from __future__ import annotations

from typing import Any, cast

import torch

from stepcovnet.selection.models.common import (
    _run_lstm,
    _select_step_slice,
    _slice_mem_state,
)


def init_ddc_freerun_cache(
    model: Any,
    batch_size: int,
    *,
    step_mert_emb: torch.Tensor | None = None,
    biaudio_ctx: torch.Tensor | None = None,
    max_steps: int | None = None,
    static_cache: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Initialize incremental LSTM, audio, and optional static memory state."""
    eff_dev = (
        device
        if device is not None
        else (
            step_mert_emb.device
            if step_mert_emb is not None
            else (
                biaudio_ctx.device
                if biaudio_ctx is not None
                else model.head.weight.device
                if hasattr(model.head, "weight")
                else next(model.parameters()).device
            )
        )
    )
    eff_dtype = (
        dtype
        if dtype is not None
        else (
            step_mert_emb.dtype
            if step_mert_emb is not None
            else (
                biaudio_ctx.dtype
                if biaudio_ctx is not None
                else next(model.parameters()).dtype
            )
        )
    )
    b = max(1, int(batch_size))
    lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    mem_state: Any = None
    if static_cache:
        lstm_dev = cast(torch.device, eff_dev)
        n_layers = cast(int, model.lstm_layers)
        n_units = int(model.lstm_units)
        lstm_hidden = (
            torch.zeros(
                (n_layers, b, n_units),
                device=lstm_dev,
                dtype=eff_dtype,
            ),
            torch.zeros(
                (n_layers, b, n_units),
                device=lstm_dev,
                dtype=eff_dtype,
            ),
        )
        if model.causal_song_memory_head is not None and max_steps is not None:
            mem_state = model.causal_song_memory_head.init_static_state(
                b, int(max_steps), device=lstm_dev, dtype=eff_dtype
            )
    return {
        "lstm_hidden": lstm_hidden,
        "mem_state": mem_state,
        "step_mert_emb": step_mert_emb,
        "biaudio_ctx": biaudio_ctx,
        "static_cache": bool(static_cache),
    }


def slice_ddc_freerun_cache(cache: dict[str, Any], active_b: int) -> dict[str, Any]:
    """Slice cached DDC LSTM, audio, and memory state to ``:active_b``."""
    n = int(active_b)
    lstm_h = cache["lstm_hidden"]
    sme = cache.get("step_mert_emb")
    bi = cache.get("biaudio_ctx")
    return {
        "lstm_hidden": (
            (lstm_h[0][:, :n, :].contiguous(), lstm_h[1][:, :n, :].contiguous())
            if lstm_h is not None
            else None
        ),
        "mem_state": _slice_mem_state(cache.get("mem_state"), n),
        "step_mert_emb": sme[:n] if sme is not None else None,
        "biaudio_ctx": bi[:n] if bi is not None else None,
        "static_cache": bool(cache.get("static_cache", False)),
    }


def forward_ddc_step(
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
    """Run one incremental DDC step returning ``({"logits": (B, 256)}, cache)``."""
    tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
    aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
    sme = cache.get("step_mert_emb")
    sme_step = (
        _select_step_slice(sme, step_idx, keep_time_dim=True).to(aux_in.dtype)
        if sme is not None
        else None
    )
    tok_feat = model._embed_tokens(tok_in).to(aux_in.dtype)
    x = (
        torch.cat([tok_feat, aux_in, sme_step], dim=-1)
        if sme_step is not None
        else torch.cat([tok_feat, aux_in], dim=-1)
    )
    cur_hidden = cache["lstm_hidden"]
    out, next_hidden = _run_lstm(model.lstm, x, cur_hidden)
    if cache.get("static_cache", False) and cur_hidden is not None:
        cur_hidden[0].copy_(next_hidden[0])
        cur_hidden[1].copy_(next_hidden[1])
        next_hidden = cur_hidden
    h = model.out_drop(out)
    if model.aux_head_skip is not None:
        h = h + model.aux_head_skip(aux_in.to(h.dtype))
    bi_ctx = cache.get("biaudio_ctx")
    bi_step = (
        _select_step_slice(bi_ctx, step_idx, keep_time_dim=True)
        if bi_ctx is not None
        else None
    )
    if (
        bi_step is not None
        and model.biaudio_proj is not None
        and model.biaudio_gate is not None
        and model.biaudio_drop is not None
    ):
        h = h + model.biaudio_drop(
            model.biaudio_gate.to(h.dtype) * model.biaudio_proj(bi_step.to(h.dtype))
        )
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
    next_mem_state = cache.get("mem_state")
    if model.causal_song_memory_head is not None:
        aud_for_mem = model._build_biaudio_input(aux_in, sme_step)
        if bi_step is not None:
            aud_for_mem = torch.cat(
                [aud_for_mem, bi_step.to(aud_for_mem.dtype)], dim=-1
            )
        h, mem_copy_delta, next_mem_state = model.causal_song_memory_head(
            h,
            aud_for_mem,
            tok_in,
            memory_state=next_mem_state,
            step_idx=step_idx,
        )
        copy_delta = (
            mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
        )
    logits = model.head(h).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    next_cache = {
        **cache,
        "lstm_hidden": next_hidden,
        "mem_state": next_mem_state,
    }
    return {"logits": logits[:, 0, :]}, next_cache


__all__ = [
    "forward_ddc_step",
    "init_ddc_freerun_cache",
    "slice_ddc_freerun_cache",
]
