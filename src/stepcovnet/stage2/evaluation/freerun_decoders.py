"""Single-model free-run autoregressive batch decoders for DDC, DDCL, and ITGPT."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.stage2 import config, constants, models
from stepcovnet.stage2.evaluation import eval_common, freerun_state, sampling


def _extract_hold_dur_probs_np(
    out: dict[str, Any], hold_dur_decode_weight: float
) -> np.ndarray | None:
    """Return softmaxed ``(B, 8)`` hold-duration probs when decoding uses them."""
    if float(hold_dur_decode_weight) <= 0.0:
        return None
    hd_logits = out.get("hold_dur_logits")
    if hd_logits is None:
        return None
    t_hd = hd_logits[:, -1] if hd_logits.ndim == 3 else hd_logits
    return torch.softmax(t_hd.float(), dim=-1).detach().cpu().numpy()


def decode_freerun_ddc_batch(
    model: nn.Module,
    mb: list[freerun_state.FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_ddc_step_mert: bool,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    note_kind_temperature: float = 1.0,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of DDC charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    has_mixed = mb[-1].n_steps < max_n
    valid_pad = np.zeros((b_cnt, max_n), dtype=bool)
    for b, st in enumerate(mb):
        valid_pad[b, : st.n_steps] = True
    valid_t = torch.from_numpy(valid_pad).to(device) if has_mixed else None

    step_mert_t: torch.Tensor | None = None
    if use_ddc_step_mert and mb[0].step_audio_full is not None:
        m_shape = mb[0].step_audio_full.shape[1:]
        mert_pad = np.zeros((b_cnt, max_n, *m_shape), dtype=mb[0].step_audio_full.dtype)
        for b, st in enumerate(mb):
            assert st.step_audio_full is not None
            mert_pad[b, : st.n_steps] = st.step_audio_full
        step_mert_t = eval_common.to_audio_tensor(mert_pad, device, amp_dtype)

    pre_step_mert: torch.Tensor | None = None
    if (
        freerun_cache_mode != "off"
        and step_mert_t is not None
        and hasattr(model, "encode_step_mert")
    ):
        with runtime.autocast_context(device, amp_dtype):
            pre_step_mert = cast(Any, model).encode_step_mert(
                step_mert_t, torch.float32
            )

    pre_biaudio_ddc: torch.Tensor | None = None
    if mc.use_biaudio_encoder and isinstance(model, models.DdcSelectionModel):
        aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
        for b, st in enumerate(mb):
            aux_pad[b, : st.n_steps] = st.aux_base
        with runtime.autocast_context(device, amp_dtype):
            if pre_step_mert is not None:
                pre_biaudio_ddc = model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device),
                    step_mert_emb=pre_step_mert,
                    valid_mask=valid_t,
                )
            else:
                pre_biaudio_ddc = model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device),
                    step_audio=step_mert_t,
                    valid_mask=valid_t,
                )

    hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    mem_state: tuple[torch.Tensor, ...] | None = None
    prev_tokens = np.full((b_cnt,), constants.START_TOKEN_ID, dtype=np.int64)
    aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        if hidden is not None and active_b < int(hidden[0].shape[1]):
            hidden = (
                hidden[0][:, :active_b, :].contiguous(),
                hidden[1][:, :active_b, :].contiguous(),
            )
        if mem_state is not None and active_b < int(mem_state[0].shape[0]):
            mem_state = tuple(x[:active_b].contiguous() for x in mem_state)
        for b in range(active_b):
            aux_step_buf[b, 0] = freerun_state.step_freerun_aux_and_cands(
                mb[b], t, ds, include_motif_v3=include_motif_v3
            )
        prev_t = torch.from_numpy(prev_tokens[:active_b, np.newaxis]).to(device)
        aux_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
        ddc_kw: dict[str, Any] = {"hidden": hidden}
        if mem_state is not None:
            ddc_kw["memory_state"] = mem_state
        if pre_step_mert is not None:
            ddc_kw["step_mert_emb"] = pre_step_mert[:active_b, t : t + 1]
        elif step_mert_t is not None:
            ddc_kw["step_audio"] = step_mert_t[:active_b, t : t + 1, :, :]
        if pre_biaudio_ddc is not None:
            ddc_kw["biaudio_ctx"] = pre_biaudio_ddc[:active_b, t : t + 1, :]
        if include_motif_v3 and mb[0].cand_feats_hist is not None:
            ddc_kw.update(
                freerun_state.freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
            )
        with runtime.autocast_context(device, amp_dtype):
            out = model(prev_t, aux_t, **ddc_kw)
        hidden = out["hidden"]
        mem_state = out.get("memory_state")
        logits_np = out["logits"][:, 0].float().detach().cpu().numpy()
        freerun_state.commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=extreme_twist_penalty,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_jump_prior_alpha=s1_jump_prior_alpha,
            s1_jump_prior_center=s1_jump_prior_center,
            s2a_logodds_beta=s2a_logodds_beta,
            s2a_kind_pool_weight=s2a_kind_pool_weight,
            s2a_kind_pool_mode=s2a_kind_pool_mode,
            note_kind_temperature=note_kind_temperature,
            streak_penalty=streak_penalty,
            hold_dur_decode_weight=hold_dur_decode_weight,
            hold_dur_probs_np=_extract_hold_dur_probs_np(out, hold_dur_decode_weight),
            prev_tokens=prev_tokens,
        )


def decode_freerun_ddcl_batch(
    model: nn.Module,
    mb: list[freerun_state.FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    note_kind_temperature: float = 1.0,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of DDCL charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    ctx = int(ds.context_len)
    k_steps = int(ds.ddcl_audio_steps)
    prev_hist = np.full((b_cnt, max_n + 1), constants.START_TOKEN_ID, dtype=np.int64)

    has_audio = mb[0].step_audio_full is not None
    tail_shape = (
        mb[0].step_audio_full.shape[1:] if mb[0].step_audio_full is not None else ()
    )
    aud_dtype = (
        mb[0].step_audio_full.dtype if mb[0].step_audio_full is not None else np.float32
    )

    pre_audio_feats: dict[str, torch.Tensor] | None = None
    if (
        freerun_cache_mode != "off"
        and hasattr(model, "precompute_freerun_audio_features")
        and (has_audio or mc.use_ddcl_future_rhythm)
    ):
        pre_audio_feats = freerun_state.precompute_ddcl_chunked_audio(
            model,
            mb,
            device=device,
            amp_dtype=amp_dtype,
            has_audio=has_audio,
            use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
            k_steps=k_steps,
            tail_shape=tail_shape,
            aud_dtype=aud_dtype,
            chunk_steps=128,
        )

    if freerun_cache_mode == "auto" and sampling.supports_incremental_freerun_cache(
        model
    ):
        cache_model: Any = model
        pre_biaudio_ctx: torch.Tensor | None = None
        if mc.use_biaudio_encoder and hasattr(model, "encode_biaudio_context"):
            has_mixed = mb[-1].n_steps < max_n
            valid_t: torch.Tensor | None = None
            if has_mixed:
                valid_np = np.zeros((b_cnt, max_n), dtype=bool)
                for b, st in enumerate(mb):
                    valid_np[b, : st.n_steps] = True
                valid_t = torch.from_numpy(valid_np).to(device)
            aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
            for b, st in enumerate(mb):
                aux_pad[b, : st.n_steps] = st.aux_base
            with runtime.autocast_context(device, amp_dtype):
                pre_biaudio_ctx = cache_model.encode_biaudio_context(
                    torch.from_numpy(aux_pad).to(device), valid_mask=valid_t
                )
        with runtime.autocast_context(device, amp_dtype):
            cache = cache_model.init_freerun_cache(
                b_cnt,
                precomputed_audio_feats=pre_audio_feats,
                biaudio_ctx=pre_biaudio_ctx,
                max_cache_len=ctx,
            )
        aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
        active_b = b_cnt
        for t in range(max_n):
            prev_active = active_b
            while active_b > 0 and mb[active_b - 1].n_steps <= t:
                active_b -= 1
            if active_b < prev_active:
                cache = cache_model.slice_freerun_cache(cache, active_b)
            for b in range(active_b):
                aux_step_buf[b, 0] = freerun_state.step_freerun_aux_and_cands(
                    mb[b], t, ds, include_motif_v3=include_motif_v3
                )
            prev_step_t = torch.from_numpy(
                np.ascontiguousarray(prev_hist[:active_b, t : t + 1])
            ).to(device)
            aux_step_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
            motif_kw = (
                freerun_state.freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
                if (include_motif_v3 and mb[0].cand_feats_hist is not None)
                else {}
            )
            with runtime.autocast_context(device, amp_dtype):
                out, cache = cache_model.forward_step(
                    prev_step_t, aux_step_t, cache, step_idx=t, **motif_kw
                )
            logits = out["logits"]
            logits_np = (
                (logits[:, -1] if logits.ndim == 3 else logits)
                .float()
                .detach()
                .cpu()
                .numpy()
            )
            freerun_state.commit_freerun_step_choices(
                mb,
                logits_np,
                active_b,
                t,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                extreme_twist_penalty=extreme_twist_penalty,
                s1_hold_prior_alpha=s1_hold_prior_alpha,
                s1_hold_prior_center=s1_hold_prior_center,
                s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                s2a_logodds_beta=s2a_logodds_beta,
                s2a_kind_pool_weight=s2a_kind_pool_weight,
                s2a_kind_pool_mode=s2a_kind_pool_mode,
                note_kind_temperature=note_kind_temperature,
                streak_penalty=streak_penalty,
                hold_dur_decode_weight=hold_dur_decode_weight,
                hold_dur_probs_np=_extract_hold_dur_probs_np(
                    out, hold_dur_decode_weight
                ),
                prev_hist=prev_hist,
            )
        return

    prev_win = np.full((b_cnt, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
    aux_win = np.zeros((b_cnt, ctx, ds.aux_dim), dtype=np.float32)
    need_raw_audio = has_audio and pre_audio_feats is None
    past_a = (
        np.zeros((b_cnt, k_steps, *tail_shape), dtype=aud_dtype)
        if need_raw_audio
        else None
    )
    fut_a = (
        np.zeros((b_cnt, k_steps, *tail_shape), dtype=aud_dtype)
        if need_raw_audio
        else None
    )

    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        src_start = max(0, t - ctx + 1)
        length = t - src_start + 1
        prev_win[:active_b].fill(constants.BLANK_TOKEN_ID)
        aux_win[:active_b].fill(0.0)
        if past_a is not None and fut_a is not None:
            past_a[:active_b].fill(0.0)
            fut_a[:active_b].fill(0.0)

        p_start = max(0, t - k_steps + 1)
        p_len = t - p_start + 1
        for b in range(active_b):
            st = mb[b]
            freerun_state.step_freerun_aux_and_cands(
                st, t, ds, include_motif_v3=include_motif_v3
            )
            prev_win[b, ctx - length :] = prev_hist[b, src_start : t + 1]
            aux_win[b, ctx - length :] = st.aux_hist[src_start : t + 1]
            if (
                past_a is not None
                and fut_a is not None
                and st.step_audio_full is not None
            ):
                past_a[b, k_steps - p_len :] = st.step_audio_full[p_start : t + 1]
                f_end = min(st.n_steps - 1, t + k_steps - 1)
                f_len = f_end - t + 1
                fut_a[b, k_steps - f_len :] = st.step_audio_full[t : f_end + 1][::-1]

        kwargs: dict[str, Any] = {}
        if pre_audio_feats is not None:
            kwargs["precomputed_audio_feats"] = {
                key: val[:active_b, t] for key, val in pre_audio_feats.items()
            }
        else:
            if past_a is not None and fut_a is not None:
                kwargs["past_audio"] = eval_common.to_audio_tensor(
                    past_a[:active_b], device, amp_dtype
                )
                kwargs["future_audio"] = eval_common.to_audio_tensor(
                    fut_a[:active_b], device, amp_dtype
                )
            if mc.use_ddcl_future_rhythm:
                fr_list: list[np.ndarray] = []
                for st in mb[:active_b]:
                    assert st.ddcl_future_rhythm is not None
                    fr_list.append(st.ddcl_future_rhythm[t])
                kwargs["future_rhythm"] = torch.from_numpy(
                    np.stack(fr_list, axis=0)
                ).to(device)
        if include_motif_v3 and mb[0].cand_feats_hist is not None:
            kwargs.update(
                freerun_state.freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=False
                )
            )

        with runtime.autocast_context(device, amp_dtype):
            out = model(
                torch.from_numpy(np.ascontiguousarray(prev_win[:active_b])).to(device),
                torch.from_numpy(np.ascontiguousarray(aux_win[:active_b])).to(device),
                **kwargs,
            )
        logits_np = out["logits"].float().detach().cpu().numpy()
        freerun_state.commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=extreme_twist_penalty,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_jump_prior_alpha=s1_jump_prior_alpha,
            s1_jump_prior_center=s1_jump_prior_center,
            s2a_logodds_beta=s2a_logodds_beta,
            s2a_kind_pool_weight=s2a_kind_pool_weight,
            s2a_kind_pool_mode=s2a_kind_pool_mode,
            note_kind_temperature=note_kind_temperature,
            streak_penalty=streak_penalty,
            hold_dur_decode_weight=hold_dur_decode_weight,
            hold_dur_probs_np=_extract_hold_dur_probs_np(out, hold_dur_decode_weight),
            prev_hist=prev_hist,
        )


def decode_freerun_itgpt_batch(
    model: nn.Module,
    mb: list[freerun_state.FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_step_audio: bool,
    include_motif_v3: bool,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float = sampling.DEFAULT_HOLD_CHAIN_PENALTY,
    crossover_penalty: float = 0.0,
    doublestep_penalty: float = 0.0,
    extreme_twist_penalty: float = 0.0,
    s1_hold_prior_alpha: float = sampling.DEFAULT_S1_HOLD_PRIOR_ALPHA,
    s1_hold_prior_center: float = sampling.DEFAULT_S1_HOLD_PRIOR_CENTER,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_logodds_beta: float = sampling.DEFAULT_S2A_LOGODDS_BETA,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    note_kind_temperature: float = 1.0,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_decode_weight: float = 0.0,
    freerun_cache_mode: str = "auto",
) -> None:
    """Decode one descending-length mini-batch of ITGPT charts autoregressively."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    ctx = int(ds.context_len)
    is_short = max_n <= ctx
    use_seq_cache = (
        freerun_cache_mode == "auto"
        and sampling.supports_incremental_freerun_cache(model)
    )

    prev_hist = np.full((b_cnt, max_n + 1), constants.START_TOKEN_ID, dtype=np.int64)
    if use_seq_cache:
        cache_model: Any = model
        pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t = (
            freerun_state.precompute_seq_audio_and_biaudio(
                model,
                mb,
                ds,
                mc,
                device=device,
                amp_dtype=amp_dtype,
                use_step_audio=use_step_audio,
                chunk_steps=512,
            )
        )
        with runtime.autocast_context(device, amp_dtype):
            if isinstance(model, models.ItgptSelectionModel):
                cache = model.init_freerun_cache(
                    b_cnt,
                    audio_ctx=pre_audio_ctx,
                    audio_valid_mask=valid_pad_t,
                    biaudio_ctx=pre_biaudio_ctx,
                    max_cache_len=ctx,
                )
            else:
                cache = cache_model.init_freerun_cache(
                    aux_pad_t,
                    audio_ctx=pre_audio_ctx,
                    biaudio_ctx=pre_biaudio_ctx,
                    valid_mask=valid_pad_t,
                    audio_valid_mask=valid_pad_t,
                    max_cache_len=ctx,
                )
        aux_step_buf = np.zeros((b_cnt, 1, ds.aux_dim), dtype=np.float32)
        active_b = b_cnt
        for t in range(max_n):
            prev_active = active_b
            while active_b > 0 and mb[active_b - 1].n_steps <= t:
                active_b -= 1
            if active_b < prev_active:
                cache = cache_model.slice_freerun_cache(cache, active_b)
            for b in range(active_b):
                aux_step_buf[b, 0] = freerun_state.step_freerun_aux_and_cands(
                    mb[b], t, ds, include_motif_v3=include_motif_v3
                )
            prev_step_t = torch.from_numpy(
                np.ascontiguousarray(prev_hist[:active_b, t : t + 1])
            ).to(device)
            aux_step_t = torch.from_numpy(aux_step_buf[:active_b]).to(device)
            motif_kw = (
                freerun_state.freerun_motif_cand_kwargs(
                    mb, active_b, t, device=device, keep_time_dim=True
                )
                if (include_motif_v3 and mb[0].cand_feats_hist is not None)
                else {}
            )
            with runtime.autocast_context(device, amp_dtype):
                out, cache = cache_model.forward_step(
                    prev_step_t, aux_step_t, cache, step_idx=t, **motif_kw
                )
            logits = out["logits"]
            logits_np = (
                (logits[:, -1] if logits.ndim == 3 else logits)
                .float()
                .detach()
                .cpu()
                .numpy()
            )
            freerun_state.commit_freerun_step_choices(
                mb,
                logits_np,
                active_b,
                t,
                greedy=greedy,
                temperature=temperature,
                top_p=top_p,
                kind_preserving_top_p=kind_preserving_top_p,
                hold_start_bias=hold_start_bias,
                enforce_validity=enforce_validity,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                extreme_twist_penalty=extreme_twist_penalty,
                s1_hold_prior_alpha=s1_hold_prior_alpha,
                s1_hold_prior_center=s1_hold_prior_center,
                s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                s2a_logodds_beta=s2a_logodds_beta,
                s2a_kind_pool_weight=s2a_kind_pool_weight,
                s2a_kind_pool_mode=s2a_kind_pool_mode,
                note_kind_temperature=note_kind_temperature,
                streak_penalty=streak_penalty,
                hold_dur_decode_weight=hold_dur_decode_weight,
                hold_dur_probs_np=_extract_hold_dur_probs_np(
                    out, hold_dur_decode_weight
                ),
                prev_hist=prev_hist,
            )
        return

    pre_audio_ctx = None
    pre_biaudio_ctx = None
    valid_pad_t = None
    if is_short and models.is_attention_seq_model(model):
        pre_audio_ctx, pre_biaudio_ctx, _, valid_pad_t = (
            freerun_state.precompute_seq_audio_and_biaudio(
                model,
                mb,
                ds,
                mc,
                device=device,
                amp_dtype=amp_dtype,
                use_step_audio=use_step_audio,
                chunk_steps=512,
            )
        )

    aux_buf = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
    cf_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_feats_hist.shape[1:]), dtype=np.float32)
        if (include_motif_v3 and mb[0].cand_feats_hist is not None)
        else None
    )
    ct_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_targets_hist.shape[1:]), dtype=np.int64)
        if (include_motif_v3 and mb[0].cand_targets_hist is not None)
        else None
    )
    cv_buf = (
        np.zeros((b_cnt, max_n, *mb[0].cand_valid_hist.shape[1:]), dtype=bool)
        if (include_motif_v3 and mb[0].cand_valid_hist is not None)
        else None
    )
    need_step_aud_long = (
        pre_audio_ctx is None and use_step_audio and mb[0].step_audio_full is not None
    )
    aud_win_buf = (
        np.zeros(
            (b_cnt, min(max_n, ctx), *mb[0].step_audio_full.shape[1:]),
            dtype=mb[0].step_audio_full.dtype,
        )
        if need_step_aud_long and mb[0].step_audio_full is not None
        else None
    )

    active_b = b_cnt
    for t in range(max_n):
        while active_b > 0 and mb[active_b - 1].n_steps <= t:
            active_b -= 1
        start = 0 if is_short else max(0, t - ctx + 1)
        seq_len = t - start + 1
        for b in range(active_b):
            st = mb[b]
            aux_buf[b, t] = freerun_state.step_freerun_aux_and_cands(
                st, t, ds, include_motif_v3=include_motif_v3
            )
            if (
                cf_buf is not None
                and ct_buf is not None
                and cv_buf is not None
                and st.cand_feats_hist is not None
                and st.cand_targets_hist is not None
                and st.cand_valid_hist is not None
            ):
                cf_buf[b, t] = st.cand_feats_hist[t]
                ct_buf[b, t] = st.cand_targets_hist[t]
                cv_buf[b, t] = st.cand_valid_hist[t]
            if aud_win_buf is not None and st.step_audio_full is not None:
                aud_win_buf[b, :seq_len] = st.step_audio_full[start : t + 1]

        prev_t = torch.from_numpy(
            np.ascontiguousarray(prev_hist[:active_b, start : t + 1])
        ).to(device)
        aux_t = torch.from_numpy(
            np.ascontiguousarray(aux_buf[:active_b, start : t + 1])
        ).to(device)
        itgpt_kw: dict[str, Any] = {"return_future": False}
        if pre_biaudio_ctx is not None:
            itgpt_kw["biaudio_ctx"] = pre_biaudio_ctx[:active_b]
        if cf_buf is not None and ct_buf is not None and cv_buf is not None:
            itgpt_kw["motif_cand_feats"] = torch.from_numpy(
                np.ascontiguousarray(cf_buf[:active_b, start : t + 1])
            ).to(device)
            itgpt_kw["motif_cand_targets"] = torch.from_numpy(
                np.ascontiguousarray(ct_buf[:active_b, start : t + 1])
            ).to(device)
            itgpt_kw["motif_cand_valid"] = torch.from_numpy(
                np.ascontiguousarray(cv_buf[:active_b, start : t + 1])
            ).to(device)

        with runtime.autocast_context(device, amp_dtype):
            if pre_audio_ctx is not None:
                if valid_pad_t is not None:
                    itgpt_kw["audio_valid_mask"] = valid_pad_t[:active_b]
                out = model(
                    prev_t,
                    aux_t,
                    audio_ctx=pre_audio_ctx[:active_b],
                    **itgpt_kw,
                )
            else:
                aud_t = (
                    eval_common.to_audio_tensor(
                        aud_win_buf[:active_b, :seq_len], device, amp_dtype
                    )
                    if aud_win_buf is not None
                    else None
                )
                out = model(prev_t, aux_t, step_audio=aud_t, **itgpt_kw)
        logits_np = out["logits"][:, -1].float().detach().cpu().numpy()
        freerun_state.commit_freerun_step_choices(
            mb,
            logits_np,
            active_b,
            t,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=extreme_twist_penalty,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_jump_prior_alpha=s1_jump_prior_alpha,
            s1_jump_prior_center=s1_jump_prior_center,
            s2a_logodds_beta=s2a_logodds_beta,
            s2a_kind_pool_weight=s2a_kind_pool_weight,
            s2a_kind_pool_mode=s2a_kind_pool_mode,
            note_kind_temperature=note_kind_temperature,
            streak_penalty=streak_penalty,
            hold_dur_decode_weight=hold_dur_decode_weight,
            hold_dur_probs_np=_extract_hold_dur_probs_np(out, hold_dur_decode_weight),
            prev_hist=prev_hist,
        )


__all__ = [
    "decode_freerun_ddc_batch",
    "decode_freerun_ddcl_batch",
    "decode_freerun_itgpt_batch",
]
