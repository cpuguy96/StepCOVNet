"""Ensemble member incremental cache initialization and per-step logit stepping."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch
from torch import nn

from stepcovnet import runtime
from stepcovnet.selection import config, constants, datasets, hold_state, models, motif
from stepcovnet.selection.evaluation import eval_common, freerun_state, sampling


@dataclasses.dataclass
class EnsembleMemberState:
    """Per-model decoding state during step-by-step autoregressive ensemble gen.

    Attributes:
        model: Loaded selection model.
        experiment: Matching experiment configuration.
        chart: Target selection chart.
        aux_base: Precomputed non-autoregressive base aux features ``(N, A)``.
        aux_hist: Running causal aux buffer ``(N, A)``.
        step_audio_full: Pre-gathered step audio windows, or ``None``.
        pre_audio_ctx: Pre-encoded ITGPT audio context, or ``None``.
        pre_biaudio_ctx: Pre-encoded bidirectional audio-rhythm context, or ``None``.
        motif_idx: Precomputed causal motif index, or ``None``.
        ddc_hidden: Running DDC LSTM ``(h, c)`` hidden state, or ``None``.
        ddc_memory_state: Running DDC full-song causal memory KV state, or ``None``.
        include_motif_v3: Whether Motif v3 candidate tensors are active.
        cand_feats_hist: Running Motif v3 candidate features ``(N, K, 55)``.
        cand_targets_hist: Running Motif v3 K4 targets ``(N, K, 4)``.
        cand_valid_hist: Running Motif v3 validity mask ``(N, K)``.
        freerun_cache: Optional incremental step-decode cache (KV/GLA/RNN state).
        use_freerun_cache: Whether ``_step_ensemble_member_logits`` uses
            ``model.forward_step`` with ``freerun_cache``.
        ddcl_pre_audio_feats: Optional precomputed DDCL audio/rhythm branch tensors.
        ddcl_future_rhythm: Optional precomputed DDCL future rhythm array ``(N, 3)``.
        ddc_pre_step_mert: Optional pre-encoded DDC step MERT embeddings ``(1, N, D)``.
        amp_dtype: Resolved autocast dtype for this ensemble member.
    """

    model: nn.Module
    experiment: config.SelectionExperimentConfig
    chart: datasets.SelectionChart
    aux_base: np.ndarray
    aux_hist: np.ndarray
    step_audio_full: np.ndarray | None
    pre_audio_ctx: torch.Tensor | None
    pre_biaudio_ctx: torch.Tensor | None = None
    motif_idx: motif.CausalMotifIndex | None = None
    ddc_hidden: tuple[torch.Tensor, torch.Tensor] | None = None
    ddc_memory_state: tuple[torch.Tensor, ...] | None = None
    include_motif_v3: bool = False
    cand_feats_hist: np.ndarray | None = None
    cand_targets_hist: np.ndarray | None = None
    cand_valid_hist: np.ndarray | None = None
    freerun_cache: Any = None
    use_freerun_cache: bool = False
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    ddcl_future_rhythm: np.ndarray | None = None
    ddc_pre_step_mert: torch.Tensor | None = None
    amp_dtype: torch.dtype | None = None


def make_single_freerun_proxy(
    chart: datasets.SelectionChart,
    aux_base: np.ndarray,
    step_audio_full: np.ndarray | None,
    *,
    ddcl_future_rhythm: np.ndarray | None = None,
) -> freerun_state.FreeRunChartState:
    """Wrap one ensemble member's non-AR arrays for shared precompute helpers."""
    return freerun_state.FreeRunChartState(
        orig_idx=0,
        chart=chart,
        n_steps=chart.n_steps,
        aux_base=aux_base,
        step_audio_full=step_audio_full,
        motif_idx=None,
        holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
        last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
        has_active=np.zeros((constants.N_PANELS,), dtype=bool),
        foot_state=hold_state.FootStanceState(),
        generated=[],
        rng=np.random.default_rng(0),
        aux_hist=np.zeros((0, 0), dtype=np.float32),
        cand_feats_hist=None,
        cand_targets_hist=None,
        cand_valid_hist=None,
        ddcl_future_rhythm=ddcl_future_rhythm,
    )


def precompute_biaudio_context(
    model: nn.Module,
    mc: config.SelectionModelConfig,
    ds: config.SelectionDatasetConfig,
    aux_base: np.ndarray,
    pre_audio_ctx: torch.Tensor | None,
    *,
    step_audio: torch.Tensor | None = None,
    n_steps: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Pre-encode bidirectional audio-rhythm context once when safe for full chart.

    Args:
        model: Selection model in eval mode.
        mc: Model configuration.
        ds: Dataset configuration.
        aux_base: Base auxiliary feature matrix ``(N, aux_dim)``.
        pre_audio_ctx: Optional pre-encoded ITGPT audio context.
        step_audio: Optional pre-gathered DDC step MERT tensor ``(1, N, 2, D)``.
        n_steps: Number of steps ``N`` in the chart.
        device: Compute device.

    Returns:
        Pre-encoded context tensor or ``None``.
    """
    if not mc.use_biaudio_encoder or n_steps == 0:
        return None
    if mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES:
        if n_steps <= int(ds.context_len) and models.is_attention_seq_model(model):
            with torch.no_grad():
                return cast(Any, model).encode_biaudio_context(
                    torch.from_numpy(aux_base[np.newaxis]).to(device),
                    audio_ctx=pre_audio_ctx,
                )
        return None
    if mc.model_type == constants.MODEL_TYPE_DDC and isinstance(
        model, models.DdcSelectionModel
    ):
        with torch.no_grad():
            return model.encode_biaudio_context(
                torch.from_numpy(aux_base[np.newaxis]).to(device),
                step_audio=step_audio,
            )
    return None


def init_ensemble_member_state(
    model: nn.Module,
    experiment: config.SelectionExperimentConfig,
    chart: datasets.SelectionChart,
    *,
    device: torch.device,
    precision: str | None = None,
    freerun_cache_mode: str = "exact",
) -> EnsembleMemberState:
    """Prepare precomputed audio/aux buffers and caches for one ensemble member.

    Args:
        model: Selection model to decode with.
        experiment: Experiment config matching ``model``.
        chart: Target selection chart.
        device: Compute device.
        precision: Optional inference precision (``"fp32"``, ``"bf16"``,
            ``"fp16"``, ``"auto"``).
        freerun_cache_mode: Incremental caching mode (``"auto"``, ``"exact"``,
            or ``"off"``). Defaults to ``"exact"`` for step-level logit parity;
            :func:`generate_chart_ensemble_autoregressive` passes ``"auto"``.

    Returns:
        Initialized :class:`_EnsembleMemberState`.
    """
    cache_mode = sampling.validate_freerun_cache_mode(freerun_cache_mode)
    amp_dtype = eval_common.resolve_facade_hook(
        "_resolve_eval_amp_dtype", eval_common.resolve_eval_amp_dtype
    )(device, precision)
    model.eval()
    ds = experiment.dataset
    mc = experiment.model
    n = chart.n_steps
    aux_base = datasets.build_aux_features(chart, ds, mirror_mode=0)
    use_ddc_step_mert = bool(
        mc.model_type == constants.MODEL_TYPE_DDC
        and mc.use_ddc_step_mert
        and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
    )
    step_audio_full: np.ndarray | None = None
    if ds.audio_feature_type != constants.AUDIO_TYPE_NONE and (
        mc.model_type != constants.MODEL_TYPE_DDC or use_ddc_step_mert
    ):
        if (
            (
                mc.model_type in constants.DDCL_MODEL_TYPES
                and ds.audio_feature_type == constants.AUDIO_TYPE_MERT
            )
            or use_ddc_step_mert
            or eval_common.resolve_facade_hook(
                "_should_pool_seq_mert", eval_common.should_pool_seq_mert
            )(mc, ds)
        ):
            step_audio_full = chart.get_ddcl_mert_pooled(radius=ds.audio_radius)
        else:
            song_audio = chart.load_song_audio()
            assert song_audio is not None
            step_audio_full = datasets.gather_step_audio_windows(
                song_audio, chart.times_sec, radius=ds.audio_radius
            )

    pre_audio_ctx: torch.Tensor | None = None
    pre_biaudio_ctx: torch.Tensor | None = None
    freerun_cache: Any = None
    use_freerun_cache = False
    ddcl_pre_audio_feats: dict[str, torch.Tensor] | None = None
    ddcl_future_rhythm: np.ndarray | None = None
    ddc_pre_step_mert: torch.Tensor | None = None

    if n > 0:
        if mc.model_type == constants.MODEL_TYPE_DDC:
            ddc_step_mert_t = (
                eval_common.to_audio_tensor(
                    step_audio_full[np.newaxis], device, amp_dtype
                )
                if (use_ddc_step_mert and step_audio_full is not None)
                else None
            )
            if (
                cache_mode != "off"
                and ddc_step_mert_t is not None
                and hasattr(model, "encode_step_mert")
            ):
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    ddc_pre_step_mert = cast(Any, model).encode_step_mert(
                        ddc_step_mert_t, torch.float32
                    )
            if mc.use_biaudio_encoder and isinstance(model, models.DdcSelectionModel):
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    if ddc_pre_step_mert is not None:
                        pre_biaudio_ctx = model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                            step_mert_emb=ddc_pre_step_mert,
                        )
                    else:
                        pre_biaudio_ctx = model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                            step_audio=ddc_step_mert_t,
                        )
        elif mc.model_type in constants.DDCL_MODEL_TYPES:
            if mc.use_ddcl_future_rhythm:
                ddcl_future_rhythm = datasets.build_ddcl_future_rhythm(
                    chart,
                    np.arange(n, dtype=np.int64),
                    int(ds.ddcl_audio_steps),
                )
            has_audio = step_audio_full is not None
            if (
                cache_mode != "off"
                and hasattr(model, "precompute_freerun_audio_features")
                and (has_audio or mc.use_ddcl_future_rhythm)
            ):
                proxy = make_single_freerun_proxy(
                    chart,
                    aux_base,
                    step_audio_full,
                    ddcl_future_rhythm=ddcl_future_rhythm,
                )
                tail_shape = (
                    step_audio_full.shape[1:] if step_audio_full is not None else ()
                )
                aud_dtype = (
                    step_audio_full.dtype if step_audio_full is not None else np.float32
                )
                with torch.no_grad():
                    ddcl_pre_audio_feats = freerun_state.precompute_ddcl_chunked_audio(
                        model,
                        [proxy],
                        device=device,
                        amp_dtype=amp_dtype,
                        has_audio=has_audio,
                        use_future_rhythm=bool(mc.use_ddcl_future_rhythm),
                        k_steps=int(ds.ddcl_audio_steps),
                        tail_shape=tail_shape,
                        aud_dtype=aud_dtype,
                        chunk_steps=128,
                    )
            if cache_mode == "auto" and sampling.supports_incremental_freerun_cache(
                model
            ):
                cache_model: Any = model
                if mc.use_biaudio_encoder and hasattr(model, "encode_biaudio_context"):
                    with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                        pre_biaudio_ctx = cache_model.encode_biaudio_context(
                            torch.from_numpy(aux_base[np.newaxis]).to(device)
                        )
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    freerun_cache = cache_model.init_freerun_cache(
                        1,
                        precomputed_audio_feats=ddcl_pre_audio_feats,
                        biaudio_ctx=pre_biaudio_ctx,
                        max_cache_len=int(ds.context_len),
                    )
                use_freerun_cache = True
        elif mc.model_type in sampling.SEQ_ATTN_MODEL_TYPES:
            if cache_mode == "auto" and sampling.supports_incremental_freerun_cache(
                model
            ):
                proxy = make_single_freerun_proxy(chart, aux_base, step_audio_full)
                with torch.no_grad():
                    pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t = (
                        freerun_state.precompute_seq_audio_and_biaudio(
                            model,
                            [proxy],
                            ds,
                            mc,
                            device=device,
                            amp_dtype=amp_dtype,
                            use_step_audio=(step_audio_full is not None),
                            chunk_steps=512,
                        )
                    )
                with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                    if isinstance(model, models.ItgptSelectionModel):
                        freerun_cache = model.init_freerun_cache(
                            1,
                            audio_ctx=pre_audio_ctx,
                            audio_valid_mask=valid_pad_t,
                            biaudio_ctx=pre_biaudio_ctx,
                            max_cache_len=int(ds.context_len),
                        )
                    else:
                        freerun_cache = cast(Any, model).init_freerun_cache(
                            aux_pad_t,
                            audio_ctx=pre_audio_ctx,
                            biaudio_ctx=pre_biaudio_ctx,
                            valid_mask=valid_pad_t,
                            audio_valid_mask=valid_pad_t,
                            max_cache_len=int(ds.context_len),
                        )
                use_freerun_cache = True
            else:
                if (
                    step_audio_full is not None
                    and n <= int(ds.context_len)
                    and models.is_attention_seq_model(model)
                ):
                    with torch.no_grad(), runtime.autocast_context(device, amp_dtype):
                        pre_audio_ctx, _ = cast(Any, model).encode_audio_context(
                            eval_common.to_audio_tensor(
                                step_audio_full[np.newaxis], device, amp_dtype
                            ),
                            torch.from_numpy(aux_base[np.newaxis]).to(device),
                        )
                pre_biaudio_ctx = precompute_biaudio_context(
                    model,
                    mc,
                    ds,
                    aux_base,
                    pre_audio_ctx,
                    n_steps=n,
                    device=device,
                )

    include_motif_v3 = config.uses_motif_v3(ds, mc)
    motif_v3_k = config.effective_motif_top_k(ds, mc)
    cand_slots = config.effective_motif_v3_num_candidates(ds, mc)
    motif_idx = (
        chart.get_motif_index(
            min_lag_beats=ds.motif_min_lag_beats,
            min_sim=ds.motif_min_sim,
            top_k=motif_v3_k if include_motif_v3 else ds.active_motif_top_k,
            fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
        )
        if ds.use_motif_input
        else None
    )
    cand_dim = config.effective_motif_v3_cand_dim(ds, mc)
    cand_feats_hist = (
        np.zeros((n, cand_slots, cand_dim), dtype=np.float32)
        if include_motif_v3
        else None
    )
    cand_targets_hist = (
        np.zeros((n, cand_slots, 4), dtype=np.int64) if include_motif_v3 else None
    )
    cand_valid_hist = (
        np.zeros((n, cand_slots), dtype=bool) if include_motif_v3 else None
    )
    return EnsembleMemberState(
        model=model,
        experiment=experiment,
        chart=chart,
        aux_base=aux_base,
        aux_hist=np.zeros((n, ds.aux_dim), dtype=np.float32),
        step_audio_full=step_audio_full,
        pre_audio_ctx=pre_audio_ctx,
        pre_biaudio_ctx=pre_biaudio_ctx,
        motif_idx=motif_idx,
        include_motif_v3=include_motif_v3,
        cand_feats_hist=cand_feats_hist,
        cand_targets_hist=cand_targets_hist,
        cand_valid_hist=cand_valid_hist,
        freerun_cache=freerun_cache,
        use_freerun_cache=use_freerun_cache,
        ddcl_pre_audio_feats=ddcl_pre_audio_feats,
        ddcl_future_rhythm=ddcl_future_rhythm,
        ddc_pre_step_mert=ddc_pre_step_mert,
        amp_dtype=amp_dtype,
    )


@torch.no_grad()
def step_ensemble_member_logits(
    state: EnsembleMemberState,
    t_idx: int,
    *,
    generated: Sequence[int],
    holding: np.ndarray,
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    device: torch.device,
    foot_state: hold_state.FootStanceState | None = None,
) -> np.ndarray:
    """Run one causal step for an ensemble member and return ``(256,)`` logits.

    Args:
        state: Member decoding state.
        t_idx: Current step index.
        generated: Previously generated arrow codes ``[0 .. t_idx - 1]``.
        holding: Current 4-panel hold state prior to ``t_idx``.
        last_active_beat: Beat positions of last press per panel.
        has_active: Boolean mask of panels pressed at least once.
        device: Compute device.
        foot_state: Optional causal 2-foot stance state prior to ``t_idx``.

    Returns:
        Float32 logit array of shape ``(256,)``.
    """
    ds = state.experiment.dataset
    mc = state.experiment.model
    n = state.chart.n_steps

    row = state.aux_base[t_idx].copy()
    if ds.hold_state_slice is not None:
        h_lo, h_hi = ds.hold_state_slice
        row[h_lo:h_hi] = holding
    if ds.panel_recency_slice is not None:
        r_lo, r_hi = ds.panel_recency_slice
        row[r_lo:r_hi] = hold_state.panel_recency_features(
            last_active_beat, has_active, float(state.chart.beats[t_idx])
        )
    if ds.motif_slice is not None and state.motif_idx is not None:
        m_lo, m_hi = ds.motif_slice
        row[m_lo:m_hi] = motif.motif_features_for_step(
            t_idx,
            generated,
            state.motif_idx,
            min_sim=ds.motif_min_sim,
            version=ds.motif_version,
        )
    if ds.foot_stance_slice is not None:
        f_lo, f_hi = ds.foot_stance_slice
        fs_obj = foot_state if foot_state is not None else hold_state.FootStanceState()
        row[f_lo:f_hi] = hold_state.foot_stance_features(fs_obj)
    state.aux_hist[t_idx] = row

    if (
        state.include_motif_v3
        and state.motif_idx is not None
        and state.cand_feats_hist is not None
        and state.cand_targets_hist is not None
        and state.cand_valid_hist is not None
    ):
        cf_step, ct_step, cv_step = motif.motif_v3_candidates_for_step(
            t_idx,
            generated,
            state.motif_idx,
            min_sim=ds.motif_min_sim,
            include_prev_cont=ds.use_motif_v3_prev_cont,
            include_rhythm_context=ds.use_motif_v3_rhythm_context,
            beats=state.chart.beats,
        )
        state.cand_feats_hist[t_idx] = cf_step
        state.cand_targets_hist[t_idx] = ct_step
        state.cand_valid_hist[t_idx] = cv_step

    if mc.model_type == constants.MODEL_TYPE_DDC:
        prev_tok = constants.START_TOKEN_ID if t_idx == 0 else int(generated[-1])
        prev_t = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
        aux_t = torch.from_numpy(row[np.newaxis, np.newaxis, :]).to(device)
        ddc_kw: dict[str, Any] = {
            "hidden": state.ddc_hidden,
            "memory_state": state.ddc_memory_state,
        }
        if state.ddc_pre_step_mert is not None:
            ddc_kw["step_mert_emb"] = state.ddc_pre_step_mert[:, t_idx : t_idx + 1]
        elif mc.use_ddc_step_mert and state.step_audio_full is not None:
            ddc_kw["step_audio"] = eval_common.to_audio_tensor(
                state.step_audio_full[t_idx : t_idx + 1][np.newaxis],
                device,
                state.amp_dtype,
            )
        if state.pre_biaudio_ctx is not None:
            ddc_kw["biaudio_ctx"] = state.pre_biaudio_ctx[:, t_idx : t_idx + 1, :]
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            ddc_kw["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            ddc_kw["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out = state.model(prev_t, aux_t, **ddc_kw)
        state.ddc_hidden = out["hidden"]
        state.ddc_memory_state = out.get("memory_state")
        return out["logits"][0, 0].float().detach().cpu().numpy()

    if state.use_freerun_cache and state.freerun_cache is not None:
        prev_tok = constants.START_TOKEN_ID if t_idx == 0 else int(generated[-1])
        prev_step_t = torch.tensor([[prev_tok]], dtype=torch.long, device=device)
        aux_step_t = torch.from_numpy(row[np.newaxis, np.newaxis, :]).to(device)
        step_kw: dict[str, Any] = {}
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            step_kw["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            step_kw["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
            step_kw["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1][np.newaxis]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out, state.freerun_cache = cast(Any, state.model).forward_step(
                prev_step_t,
                aux_step_t,
                state.freerun_cache,
                step_idx=t_idx,
                **step_kw,
            )
        logits = out["logits"]
        step_logits = logits[0, -1] if logits.ndim == 3 else logits[0]
        return step_logits.float().detach().cpu().numpy()

    ctx = int(ds.context_len)
    seq_in = [constants.START_TOKEN_ID, *generated]
    if mc.model_type in constants.DDCL_MODEL_TYPES:
        k_steps = int(ds.ddcl_audio_steps)
        prev_win = np.full((1, ctx), constants.BLANK_TOKEN_ID, dtype=np.int64)
        aux_win = np.zeros((1, ctx, ds.aux_dim), dtype=np.float32)
        src_start = max(0, t_idx - ctx + 1)
        length = t_idx - src_start + 1
        prev_win[0, ctx - length :] = seq_in[src_start : t_idx + 1]
        aux_win[0, ctx - length :] = state.aux_hist[src_start : t_idx + 1]
        kwargs: dict[str, Any] = {}
        if state.ddcl_pre_audio_feats is not None:
            kwargs["precomputed_audio_feats"] = {
                key: val[:, t_idx] for key, val in state.ddcl_pre_audio_feats.items()
            }
        else:
            if state.step_audio_full is not None:
                tail_shape = state.step_audio_full.shape[1:]
                past_a = np.zeros(
                    (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
                )
                fut_a = np.zeros(
                    (1, k_steps, *tail_shape), dtype=state.step_audio_full.dtype
                )
                p_start = max(0, t_idx - k_steps + 1)
                p_len = t_idx - p_start + 1
                past_a[0, k_steps - p_len :] = state.step_audio_full[
                    p_start : t_idx + 1
                ]
                f_end = min(n - 1, t_idx + k_steps - 1)
                f_len = f_end - t_idx + 1
                fut_a[0, k_steps - f_len :] = state.step_audio_full[t_idx : f_end + 1][
                    ::-1
                ]
                kwargs["past_audio"] = eval_common.to_audio_tensor(
                    past_a, device, state.amp_dtype
                )
                kwargs["future_audio"] = eval_common.to_audio_tensor(
                    fut_a, device, state.amp_dtype
                )
            if mc.use_ddcl_future_rhythm:
                fut_r = (
                    state.ddcl_future_rhythm[t_idx : t_idx + 1]
                    if state.ddcl_future_rhythm is not None
                    else datasets.build_ddcl_future_rhythm(
                        state.chart, np.array([t_idx], dtype=np.int64), k_steps
                    )
                )
                kwargs["future_rhythm"] = torch.from_numpy(fut_r).to(device)
        if (
            state.include_motif_v3
            and state.cand_feats_hist is not None
            and state.cand_targets_hist is not None
            and state.cand_valid_hist is not None
        ):
            kwargs["motif_cand_feats"] = torch.from_numpy(
                state.cand_feats_hist[t_idx : t_idx + 1]
            ).to(device)
            kwargs["motif_cand_targets"] = torch.from_numpy(
                state.cand_targets_hist[t_idx : t_idx + 1]
            ).to(device)
            kwargs["motif_cand_valid"] = torch.from_numpy(
                state.cand_valid_hist[t_idx : t_idx + 1]
            ).to(device)
        with runtime.autocast_context(device, state.amp_dtype):
            out = state.model(
                torch.from_numpy(prev_win).to(device),
                torch.from_numpy(aux_win).to(device),
                **kwargs,
            )
        return out["logits"][0].float().detach().cpu().numpy()

    start = max(0, t_idx - ctx + 1)
    prev_slice = np.asarray(seq_in[start : t_idx + 1], dtype=np.int64)[np.newaxis, :]
    aux_slice = state.aux_hist[start : t_idx + 1][np.newaxis, :, :]
    prev_t = torch.from_numpy(prev_slice).to(device)
    aux_t = torch.from_numpy(aux_slice).to(device)
    itgpt_kw: dict[str, Any] = {"return_future": False}
    if state.pre_biaudio_ctx is not None:
        itgpt_kw["biaudio_ctx"] = state.pre_biaudio_ctx
    if (
        state.include_motif_v3
        and state.cand_feats_hist is not None
        and state.cand_targets_hist is not None
        and state.cand_valid_hist is not None
    ):
        itgpt_kw["motif_cand_feats"] = torch.from_numpy(
            state.cand_feats_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
        itgpt_kw["motif_cand_targets"] = torch.from_numpy(
            state.cand_targets_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
        itgpt_kw["motif_cand_valid"] = torch.from_numpy(
            state.cand_valid_hist[start : t_idx + 1][np.newaxis]
        ).to(device)
    with runtime.autocast_context(device, state.amp_dtype):
        if state.pre_audio_ctx is not None:
            out = state.model(
                prev_t,
                aux_t,
                audio_ctx=state.pre_audio_ctx,
                **itgpt_kw,
            )
        else:
            aud_t = (
                eval_common.to_audio_tensor(
                    state.step_audio_full[start : t_idx + 1][np.newaxis],
                    device,
                    state.amp_dtype,
                )
                if state.step_audio_full is not None
                else None
            )
            out = state.model(prev_t, aux_t, step_audio=aud_t, **itgpt_kw)
    return out["logits"][0, -1].float().detach().cpu().numpy()


__all__ = [
    "EnsembleMemberState",
    "make_single_freerun_proxy",
    "precompute_biaudio_context",
    "init_ensemble_member_state",
    "step_ensemble_member_logits",
]
