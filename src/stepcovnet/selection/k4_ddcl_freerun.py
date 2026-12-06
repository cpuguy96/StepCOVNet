"""Incremental KV/LSTM cache initialization, slicing, and step execution for ``k4_ddcl``."""

from __future__ import annotations

from typing import Any, cast

import torch
from torch.nn import functional as nn_func

from stepcovnet.selection import constants, gla_model, k4_ddcl_blocks, models


def register_k4_ddcl_perm_buffers(
    model: Any,
    *,
    aux_dim: int,
    hold_state_slice: tuple[int, int] | None = None,
    panel_recency_slice: tuple[int, int] | None = None,
    motif_slice: tuple[int, int] | None = None,
    foot_stance_slice: tuple[int, int] | None = None,
    motif_v3_cand_dim: int = constants.MOTIF_V3_CAND_DIM,
) -> None:
    """Register non-persistent Klein-4 permutation and token/candidate lookup buffers."""
    model.register_buffer(
        "k4_cls_table",
        torch.tensor(
            [list(constants.MIRROR_TABLES[m]) for m in constants.MIRROR_MODES],
            dtype=torch.long,
        ),
        persistent=False,
    )
    model.register_buffer(
        "k4_tok_table",
        torch.tensor(
            [
                [
                    *constants.MIRROR_TABLES[m],
                    constants.START_TOKEN_ID,
                    constants.BLANK_TOKEN_ID,
                ]
                for m in constants.MIRROR_MODES
            ],
            dtype=torch.long,
        ),
        persistent=False,
    )
    model.register_buffer(
        "aux_k4_perm",
        gla_model.build_aux_k4_perm_table(
            aux_dim,
            hold_state_slice=hold_state_slice,
            panel_recency_slice=panel_recency_slice,
            motif_slice=motif_slice,
            foot_stance_slice=foot_stance_slice,
        ),
        persistent=False,
    )
    model.register_buffer(
        "cand_k4_perm",
        gla_model.build_cand_k4_perm_table(int(motif_v3_cand_dim)),
        persistent=False,
    )
    model.register_buffer(
        "cand_target_k4_perm",
        torch.tensor(
            [[k ^ m for k in range(4)] for m in constants.MIRROR_MODES],
            dtype=torch.long,
        ),
        persistent=False,
    )


def resolve_k4_ddcl_target_steps(
    model: Any,
    *,
    past_audio: torch.Tensor | None,
    future_rhythm: torch.Tensor | None,
    motif_cand_feats: torch.Tensor | None,
    target_steps: int | None,
    precomputed_audio_feats: dict[str, torch.Tensor] | None = None,
) -> int:
    """Resolve target rollout step count ``K`` from explicit or tensor inputs."""
    if target_steps is not None:
        k_tgt = int(target_steps)
        if k_tgt < 1:
            raise ValueError(f"target_steps must be >= 1, got {k_tgt}")
        return k_tgt
    if precomputed_audio_feats is not None:
        for feat_t in precomputed_audio_feats.values():
            if feat_t.ndim >= 3:
                return int(feat_t.shape[1])
    if past_audio is not None:
        single_ndim = 5 if model.audio_feature_type == constants.AUDIO_TYPE_MEL else 4
        if past_audio.ndim > single_ndim:
            return int(past_audio.shape[1])
    if future_rhythm is not None and future_rhythm.ndim >= 4:
        return int(future_rhythm.shape[1])
    if motif_cand_feats is not None and motif_cand_feats.ndim >= 4:
        return int(motif_cand_feats.shape[1])
    return 1


def init_k4_ddcl_freerun_cache(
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
    prefill_blank_prefix: bool = True,
) -> dict[str, Any]:
    """Initialize incremental LSTM, K4 attention KV, audio, and memory state."""
    eff_dev = device if device is not None else model.bag_table.device
    eff_dtype = (
        dtype
        if dtype is not None
        else (biaudio_ctx.dtype if biaudio_ctx is not None else model.fc0.weight.dtype)
    )
    b = max(1, int(batch_size))
    lstm_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    attn_kv_caches: list[Any] = [None] * len(model.step_attn_blocks)
    pos_offset = 0
    prefix_len = (
        int(max_cache_len) - 1
        if (
            prefill_blank_prefix
            and model.step_attn_blocks
            and max_cache_len is not None
            and int(max_cache_len) > 1
        )
        else 0
    )
    prefill_h1: torch.Tensor | None = None
    prefill_c1: torch.Tensor | None = None
    prefill_kv1: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * len(
        model.step_attn_blocks
    )
    if prefix_len > 0:
        blank_toks = torch.full(
            (1, prefix_len),
            constants.BLANK_TOKEN_ID,
            dtype=torch.long,
            device=eff_dev,
        )
        toks_streams = model.k4_tok_table[:, blank_toks].permute(1, 2, 0)
        if model.use_bag_of_arrows:
            tok_feat = nn_func.embedding(toks_streams, model.bag_table).to(eff_dtype)
        else:
            assert model.token_emb is not None
            tok_feat = model.token_emb(toks_streams).to(eff_dtype)
        zero_aux = torch.zeros(
            (1, prefix_len, 4, model.aux_dim), dtype=eff_dtype, device=eff_dev
        )
        step_in_1 = (
            torch.cat([tok_feat, zero_aux], dim=-1)
            .permute(0, 2, 1, 3)
            .reshape(4, prefix_len, -1)
        )
        step_out_1, (h1, c1) = models._run_lstm(model.step_lstm, step_in_1)
        prefill_h1 = h1.detach()
        prefill_c1 = c1.detach()
        if not static_cache:
            lstm_hidden = (
                h1.repeat(1, b, 1).contiguous(),
                c1.repeat(1, b, 1).contiguous(),
            )
        for idx, attn_blk in enumerate(model.step_attn_blocks):
            step_out_1, kv_1 = cast(
                k4_ddcl_blocks.K4DdclCausalAttnBlock, attn_blk
            ).prefill_kv(step_out_1, batch_size=1)
            prefill_kv1[idx] = kv_1
            if not static_cache and kv_1 is not None:
                attn_kv_caches[idx] = (
                    kv_1[0].repeat(b, 1, 1, 1).contiguous(),
                    kv_1[1].repeat(b, 1, 1, 1).contiguous(),
                )
        pos_offset = prefix_len

    mem_state: Any = None
    prefill_snapshot: dict[str, Any] | None = None
    if static_cache:
        h_buf = torch.zeros(
            (int(model.step_lstm.num_layers), b * 4, int(model.lstm_stream_dim)),
            device=eff_dev,
            dtype=eff_dtype,
        )
        c_buf = torch.zeros_like(h_buf)
        if prefill_h1 is not None and prefill_c1 is not None:
            h_buf.copy_(prefill_h1.repeat(1, b, 1).to(eff_dtype))
            c_buf.copy_(prefill_c1.repeat(1, b, 1).to(eff_dtype))
        lstm_hidden = (h_buf, c_buf)
        if model.step_attn_blocks:
            cap = (
                int(max_cache_len)
                if (max_cache_len is not None and int(max_cache_len) > 0)
                else max(int(max_steps or 0) + prefix_len, 1)
            )
            for idx, attn_blk in enumerate(model.step_attn_blocks):
                kv_buf = cast(
                    k4_ddcl_blocks.K4DdclCausalAttnBlock, attn_blk
                ).init_static_kv(b * 4, cap, device=eff_dev, dtype=eff_dtype)
                kv_1 = prefill_kv1[idx]
                if kv_1 is not None and prefix_len > 0:
                    kv_buf["k"][:, :, :prefix_len, :].copy_(
                        kv_1[0].repeat(b, 1, 1, 1).to(eff_dtype)
                    )
                    kv_buf["v"][:, :, :prefix_len, :].copy_(
                        kv_1[1].repeat(b, 1, 1, 1).to(eff_dtype)
                    )
                    kv_buf["step_of_slot"][:prefix_len] = torch.arange(
                        prefix_len, device=eff_dev, dtype=torch.long
                    )
                attn_kv_caches[idx] = kv_buf
        if prefix_len > 0:
            prefill_snapshot = {
                "lstm": (prefill_h1, prefill_c1),
                "attn_kv": prefill_kv1,
                "prefix_len": prefix_len,
            }
        if model.causal_song_memory_head is not None and max_steps is not None:
            mem_state = model.causal_song_memory_head.init_static_state(
                b, int(max_steps), device=eff_dev, dtype=eff_dtype
            )
    return {
        "lstm_hidden": lstm_hidden,
        "attn_kv_caches": attn_kv_caches,
        "mem_state": mem_state,
        "precomputed_audio_feats": precomputed_audio_feats,
        "biaudio_ctx": biaudio_ctx,
        "max_cache_len": max_cache_len,
        "pos_offset": pos_offset,
        "static_cache": bool(static_cache),
        "prefill_snapshot": prefill_snapshot,
    }


def slice_k4_ddcl_freerun_cache(cache: dict[str, Any], active_b: int) -> dict[str, Any]:
    """Slice cached 4-stream K4-DDCL state to active batch ``:active_b``."""
    n = int(active_b)
    n4 = n * 4
    lstm_h = cache["lstm_hidden"]
    paf = cache["precomputed_audio_feats"]
    bi = cache["biaudio_ctx"]
    sliced_attn: list[Any] = []
    for kv in cache["attn_kv_caches"]:
        if kv is None:
            sliced_attn.append(None)
        elif isinstance(kv, dict):
            sliced_attn.append(
                {
                    "k": kv["k"][:n4],
                    "v": kv["v"][:n4],
                    "step_of_slot": kv["step_of_slot"],
                }
            )
        else:
            sliced_attn.append((kv[0][:n4], kv[1][:n4]))
    return {
        "lstm_hidden": (
            (lstm_h[0][:, :n4, :].contiguous(), lstm_h[1][:, :n4, :].contiguous())
            if lstm_h is not None
            else None
        ),
        "attn_kv_caches": sliced_attn,
        "mem_state": models._slice_mem_state(cache.get("mem_state"), n),
        "precomputed_audio_feats": (
            {k: v[:n] for k, v in paf.items()} if paf is not None else None
        ),
        "biaudio_ctx": bi[:n] if bi is not None else None,
        "max_cache_len": cache["max_cache_len"],
        "pos_offset": int(cache.get("pos_offset", 0)),
        "static_cache": bool(cache.get("static_cache", False)),
        "prefill_snapshot": cache.get("prefill_snapshot"),
    }


def forward_k4_ddcl_step(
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
    """Run one incremental K4-DDCL step returning ``({"logits": (B, 256)}, cache)``."""
    tok_in = prev_token.unsqueeze(1) if prev_token.ndim == 1 else prev_token
    aux_in = aux_step.unsqueeze(1) if aux_step.ndim == 2 else aux_step
    b = int(tok_in.shape[0])

    toks = tok_in.to(torch.long).clamp(0, constants.VOCAB_SIZE - 1)
    toks_streams = model.k4_tok_table[:, toks].permute(1, 2, 0)
    aux_streams = aux_in[:, :, model.aux_k4_perm]
    if model.use_bag_of_arrows:
        tok_feat = nn_func.embedding(toks_streams, model.bag_table).to(aux_in.dtype)
    else:
        assert model.token_emb is not None
        tok_feat = model.token_emb(toks_streams).to(aux_in.dtype)
    step_in = (
        torch.cat([tok_feat, aux_streams], dim=-1)
        .permute(0, 2, 1, 3)
        .reshape(b * 4, 1, -1)
    )
    step_out_flat, next_lstm_hidden = models._run_lstm(
        model.step_lstm, step_in, cache["lstm_hidden"]
    )
    if cache.get("static_cache", False) and cache["lstm_hidden"] is not None:
        h_buf, c_buf = cache["lstm_hidden"]
        h_buf.copy_(next_lstm_hidden[0].to(h_buf.dtype))
        c_buf.copy_(next_lstm_hidden[1].to(c_buf.dtype))
        next_lstm_hidden = (h_buf, c_buf)

    attn_kv = list(cache["attn_kv_caches"])
    max_cl = cache["max_cache_len"]
    pos_offset = int(cache.get("pos_offset", 0))
    eff_attn_pos: int | torch.Tensor = (
        step_idx + pos_offset
        if isinstance(step_idx, torch.Tensor)
        else int(step_idx) + pos_offset
    )
    for idx, attn_blk in enumerate(model.step_attn_blocks):
        step_out_flat, attn_kv[idx] = cast(Any, attn_blk).forward_step(
            step_out_flat,
            attn_kv[idx],
            batch_size=b,
            pos_idx=eff_attn_pos,
            max_cache_len=max_cl,
        )
    step_out = step_out_flat.view(b, 4, 1, model.lstm_stream_dim).permute(0, 2, 1, 3)
    step_vec = model.step_drop(step_out[:, 0, :, :])

    target_aux_feat: torch.Tensor | None = None
    if model.target_aux_proj is not None and model.target_aux_drop is not None:
        target_aux_feat = model.target_aux_drop(
            nn_func.gelu(model.target_aux_proj(aux_streams[:, 0, :, :]))
        )
    stream_in = (
        torch.cat([step_vec, target_aux_feat], dim=-1)
        if target_aux_feat is not None
        else step_vec
    )
    h0 = model.fc0(stream_in)

    paf = cache["precomputed_audio_feats"]
    step_audio_feats = (
        {k: models._select_step_slice(v, step_idx)[:, 0] for k, v in paf.items()}
        if paf is not None
        else None
    )
    bi_ctx = cache["biaudio_ctx"]
    bi_step = (
        models._select_step_slice(bi_ctx, step_idx) if bi_ctx is not None else None
    )
    inv_proj = k4_ddcl_blocks.compute_k4_ddcl_invariant_features(
        model,
        aux=aux_in,
        bi_ctx=bi_step,
        step_dtype=step_vec.dtype,
        k_tgt=1,
        past_audio=None,
        future_audio=None,
        future_rhythm=None,
        precomputed_audio_feats=step_audio_feats,
    )
    if inv_proj is not None:
        h0 = h0 + inv_proj
    h_flat = model.drop0(nn_func.leaky_relu(h0, negative_slope=0.3))
    h_flat = model.drop1(nn_func.leaky_relu(model.fc1(h_flat), negative_slope=0.3))
    h_k = h_flat.view(b, 1, 4, model.fc1_stream_dim)

    h_k, copy_delta = k4_ddcl_blocks.apply_k4_ddcl_motif_v3(
        model,
        h_k,
        b=b,
        k_tgt=1,
        motif_cand_feats=motif_cand_feats,
        motif_cand_targets=motif_cand_targets,
        motif_cand_valid=motif_cand_valid,
    )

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
        ).mean(dim=-2)
        query_h_inv = h_k.mean(dim=-2)
        aud_for_mem = model._causal_memory_audio_rhythm(aux_in, bi_step)
        h_mem, mem_copy_delta, next_mem_state = model.causal_song_memory_head(
            cur_mem_h,
            aud_for_mem,
            toks,
            memory_state=next_mem_state,
            query_h=query_h_inv,
            step_idx=step_idx,
        )
        h_k = h_k + (h_mem - query_h_inv).unsqueeze(-2)
        copy_delta = (
            mem_copy_delta if copy_delta is None else (copy_delta + mem_copy_delta)
        )

    logits = model.head(h_k).float()
    if copy_delta is not None:
        logits = logits + copy_delta
    next_cache = {
        **cache,
        "lstm_hidden": next_lstm_hidden,
        "attn_kv_caches": attn_kv,
        "mem_state": next_mem_state,
    }
    return {"logits": logits[:, 0, :]}, next_cache


__all__ = [
    "forward_k4_ddcl_step",
    "init_k4_ddcl_freerun_cache",
    "register_k4_ddcl_perm_buffers",
    "resolve_k4_ddcl_target_steps",
    "slice_k4_ddcl_freerun_cache",
]
