"""Incremental freerun cache and multi-target rollout helpers for ``DdclSelectionModel``."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants
from stepcovnet.selection.models.common import (
    _match_audio_dtype,
    _run_lstm,
    _select_step_slice,
    _slice_mem_state,
)


def forward_ddcl_multi_target(
    model: Any,
    *,
    prev_tokens: torch.Tensor,
    aux: torch.Tensor,
    step_out: torch.Tensor,
    bi_ctx: torch.Tensor | None,
    valid_m: torch.Tensor | None,
    k_tgt: int,
    past_audio: torch.Tensor | None,
    future_audio: torch.Tensor | None,
    future_rhythm: torch.Tensor | None,
    precomputed_audio_feats: dict[str, torch.Tensor] | None,
    motif_cand_feats: torch.Tensor | None,
    motif_cand_targets: torch.Tensor | None,
    motif_cand_valid: torch.Tensor | None,
    return_future: bool,
) -> dict[str, Any]:
    b = int(prev_tokens.shape[0])
    bk = b * k_tgt
    step_vec = model.step_drop(step_out[:, -k_tgt:, :]).reshape(bk, -1)
    # Keep branch outputs in named locals and concatenate once so Dynamo does
    # not guard on intermediate Python list mutations across sub-branches.
    cnn_feat: torch.Tensor | None = None
    past_feat: torch.Tensor | None = None
    future_feat: torch.Tensor | None = None
    if model.cnn_encoder is not None:
        if (
            precomputed_audio_feats is not None
            and "cnn_feat" in precomputed_audio_feats
        ):
            cnn_feat = (
                precomputed_audio_feats["cnn_feat"].flatten(0, 1).to(step_vec.dtype)
            )
        else:
            assert past_audio is not None
            center = past_audio[:, :, -1].flatten(0, 1)
            cnn_feat = model.cnn_encoder(_match_audio_dtype(center, aux.dtype))
    elif model.past_branch is not None and model.future_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "past_feat" in precomputed_audio_feats
            and "future_feat" in precomputed_audio_feats
        ):
            past_feat = (
                precomputed_audio_feats["past_feat"].flatten(0, 1).to(step_vec.dtype)
            )
            future_feat = (
                precomputed_audio_feats["future_feat"].flatten(0, 1).to(step_vec.dtype)
            )
        else:
            assert past_audio is not None and future_audio is not None
            past_feat = model.past_branch(
                _match_audio_dtype(past_audio.flatten(0, 1), aux.dtype)
            )
            future_feat = model.future_branch(
                _match_audio_dtype(future_audio.flatten(0, 1), aux.dtype)
            )
    rhythm_feat: torch.Tensor | None = None
    if model.future_rhythm_branch is not None:
        if (
            precomputed_audio_feats is not None
            and "rhythm_feat" in precomputed_audio_feats
        ):
            rhythm_feat = (
                precomputed_audio_feats["rhythm_feat"].flatten(0, 1).to(step_vec.dtype)
            )
        else:
            assert future_rhythm is not None
            rhythm_feat = model.future_rhythm_branch(future_rhythm.flatten(0, 1))
    target_aux_feat: torch.Tensor | None = None
    if model.target_aux_proj is not None and model.target_aux_drop is not None:
        target_aux_feat = model.target_aux_drop(
            nn_func.gelu(model.target_aux_proj(aux[:, -k_tgt:, :].reshape(bk, -1)))
        )
    bi_feat: torch.Tensor | None = None
    if bi_ctx is not None and model.biaudio_drop is not None:
        bi_feat = model.biaudio_drop(
            bi_ctx[:, -k_tgt:, :].reshape(bk, -1).to(step_vec.dtype)
        )

    fused = torch.cat(
        [
            feat
            for feat in (
                step_vec,
                cnn_feat,
                past_feat,
                future_feat,
                rhythm_feat,
                target_aux_feat,
                bi_feat,
            )
            if feat is not None
        ],
        dim=-1,
    )
    h_flat = model.drop0(nn_func.leaky_relu(model.fc0(fused), negative_slope=0.3))
    h_flat = model.drop1(nn_func.leaky_relu(model.fc1(h_flat), negative_slope=0.3))
    h_k = h_flat.view(b, k_tgt, -1)
    future_logits = (
        [m_head(h_k).float() for m_head in model.mtp_heads]
        if (return_future and model.mtp_heads is not None)
        else []
    )
    copy_delta: torch.Tensor | None = None
    if model.motif_v3_head is not None and motif_cand_feats is not None:
        h_k, copy_delta = model.motif_v3_head(
            h_k,
            motif_cand_feats,
            motif_cand_targets,
            motif_cand_valid,
        )
    if (
        model.causal_song_memory_head is not None
        and model.causal_song_memory_proj is not None
    ):
        if valid_m is None:
            valid_m = prev_tokens != constants.BLANK_TOKEN_ID
        past_mem_h = model.drop1(
            nn_func.leaky_relu(
                model.causal_song_memory_proj(model.step_drop(step_out[:, :-1, :])),
                negative_slope=0.3,
            )
        )
        h_seq = torch.cat([past_mem_h, h_k[:, -1:, :]], dim=1)
        aud_for_mem = model._causal_memory_audio_rhythm(aux, bi_ctx)
        h_mem, mem_copy_delta, _ = model.causal_song_memory_head(
            h_seq,
            aud_for_mem,
            prev_tokens,
            valid_mask=valid_m,
            query_last_n=k_tgt,
            query_h=h_k,
        )
        h_k = h_mem
        copy_delta = (
            mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
        )
    logits = model.head(h_k).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    res: dict[str, Any] = {"logits": logits}
    if return_future and model.mtp_heads is not None:
        res["future_logits"] = future_logits
    return res


def init_ddcl_freerun_cache(
    model: Any,
    batch_size: int,
    *,
    precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
    biaudio_ctx: torch.Tensor | None = None,
    max_cache_len: int | None = None,
    max_steps: int | None = None,
    static_cache: bool = False,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Initialize incremental LSTM, audio, and memory state for DDCL free-run."""
    b = max(1, int(batch_size))
    eff_dev = (
        device
        if device is not None
        else (
            biaudio_ctx.device
            if biaudio_ctx is not None
            else (
                next(iter(precomputed_audio_feats.values())).device
                if precomputed_audio_feats
                else next(model.parameters()).device
            )
        )
    )
    eff_dtype = (
        dtype
        if dtype is not None
        else (
            biaudio_ctx.dtype
            if biaudio_ctx is not None
            else next(model.parameters()).dtype
        )
    )
    lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    mem_state: Any = None
    if static_cache:
        lstm_dev = cast(torch.device, eff_dev)
        n_layers = int(model.step_lstm.num_layers)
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
        "precomputed_audio_feats": precomputed_audio_feats,
        "biaudio_ctx": biaudio_ctx,
        "max_cache_len": max_cache_len,
        "static_cache": bool(static_cache),
    }


def slice_ddcl_freerun_cache(cache: dict[str, Any], active_b: int) -> dict[str, Any]:
    """Slice cached DDCL LSTM, audio, and memory state to ``:active_b``."""
    n = int(active_b)
    lstm_h = cache["lstm_hidden"]
    mem_s = cache["mem_state"]
    paf = cache["precomputed_audio_feats"]
    bi = cache["biaudio_ctx"]
    return {
        "lstm_hidden": (
            (lstm_h[0][:, :n, :].contiguous(), lstm_h[1][:, :n, :].contiguous())
            if lstm_h is not None
            else None
        ),
        "mem_state": _slice_mem_state(mem_s, n),
        "precomputed_audio_feats": (
            {k: v[:n] for k, v in paf.items()} if paf is not None else None
        ),
        "biaudio_ctx": bi[:n] if bi is not None else None,
        "max_cache_len": cache["max_cache_len"],
        "static_cache": bool(cache.get("static_cache", False)),
    }


def forward_ddcl_step(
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
    """Run one incremental DDCL step returning ``({"logits": (B, 256)}, cache)``."""
    tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
    aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
    tok_feat = model._embed_tokens(tok_in).to(aux_in.dtype)
    step_in = torch.cat([tok_feat, aux_in], dim=-1)
    cur_hidden = cache["lstm_hidden"]
    step_out, next_lstm_hidden = _run_lstm(model.step_lstm, step_in, cur_hidden)
    if cache.get("static_cache", False) and cur_hidden is not None:
        cur_hidden[0].copy_(next_lstm_hidden[0])
        cur_hidden[1].copy_(next_lstm_hidden[1])
        next_lstm_hidden = cur_hidden
    step_vec = model.step_drop(step_out[:, 0, :])

    paf = cache["precomputed_audio_feats"]
    parts = [step_vec]
    if model.cnn_encoder is not None:
        if paf is None or "cnn_feat" not in paf:
            raise ValueError("precomputed_audio_feats['cnn_feat'] required")
        parts.append(
            _select_step_slice(paf["cnn_feat"], step_idx, keep_time_dim=False).to(
                step_vec.dtype
            )
        )
    elif model.past_branch is not None and model.future_branch is not None:
        if paf is None or "past_feat" not in paf or "future_feat" not in paf:
            raise ValueError(
                "precomputed_audio_feats['past_feat'/'future_feat'] required"
            )
        parts.append(
            _select_step_slice(paf["past_feat"], step_idx, keep_time_dim=False).to(
                step_vec.dtype
            )
        )
        parts.append(
            _select_step_slice(paf["future_feat"], step_idx, keep_time_dim=False).to(
                step_vec.dtype
            )
        )
    if model.future_rhythm_branch is not None:
        if paf is None or "rhythm_feat" not in paf:
            raise ValueError("precomputed_audio_feats['rhythm_feat'] required")
        parts.append(
            _select_step_slice(paf["rhythm_feat"], step_idx, keep_time_dim=False).to(
                step_vec.dtype
            )
        )
    if model.target_aux_proj is not None and model.target_aux_drop is not None:
        parts.append(
            model.target_aux_drop(nn_func.gelu(model.target_aux_proj(aux_in[:, 0, :])))
        )
    bi_ctx = cache["biaudio_ctx"]
    bi_step = (
        _select_step_slice(bi_ctx, step_idx, keep_time_dim=True)
        if bi_ctx is not None
        else None
    )
    if bi_step is not None and model.biaudio_drop is not None:
        parts.append(model.biaudio_drop(bi_step[:, 0, :].to(step_vec.dtype)))

    fused = torch.cat(parts, dim=-1)
    h = model.drop0(nn_func.leaky_relu(model.fc0(fused), negative_slope=0.3))
    h = model.drop1(nn_func.leaky_relu(model.fc1(h), negative_slope=0.3))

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
        h_v3, copy_delta_v3 = model.motif_v3_head(h.unsqueeze(1), cf, ct, cv)
        h = h_v3[:, 0, :]
        copy_delta = copy_delta_v3[:, 0, :]

    next_mem_state = cache["mem_state"]
    if (
        model.causal_song_memory_head is not None
        and model.causal_song_memory_proj is not None
    ):
        cur_mem_h = model.drop1(
            nn_func.leaky_relu(
                model.causal_song_memory_proj(model.step_drop(step_out)),
                negative_slope=0.3,
            )
        )
        aud_for_mem = model._causal_memory_audio_rhythm(aux_in, bi_step)
        h_mem, mem_copy_delta, next_mem_state = model.causal_song_memory_head(
            cur_mem_h,
            aud_for_mem,
            tok_in,
            memory_state=next_mem_state,
            query_h=h.unsqueeze(1),
            step_idx=step_idx,
        )
        h = h_mem[:, 0, :]
        mem_bias = mem_copy_delta[:, 0, :]
        copy_delta = mem_bias if copy_delta is None else (copy_delta + mem_bias)

    logits = model.head(h).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    next_cache = {
        **cache,
        "lstm_hidden": next_lstm_hidden,
        "mem_state": next_mem_state,
    }
    return {"logits": logits}, next_cache


__all__ = [
    "forward_ddcl_multi_target",
    "forward_ddcl_step",
    "init_ddcl_freerun_cache",
    "slice_ddcl_freerun_cache",
]
