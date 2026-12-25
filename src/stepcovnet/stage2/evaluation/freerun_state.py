"""Autoregressive free-run chart state, hold progression, and audio precompute."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from torch.nn import functional as nn_func

from stepcovnet import runtime
from stepcovnet.core import hold_duration
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    hold_state,
    motif,
    playability,
)
from stepcovnet.stage2.evaluation import eval_common, sampling
from stepcovnet.stage2.models.baselines import ddcl_branches


@dataclasses.dataclass
class FreeRunChartState:
    """Mutable per-chart state during batched autoregressive free-run decoding."""

    orig_idx: int
    chart: datasets.SelectionChart
    n_steps: int
    aux_base: np.ndarray
    step_audio_full: np.ndarray | None
    motif_idx: motif.CausalMotifIndex | None
    holding: np.ndarray
    last_active_beat: np.ndarray
    has_active: np.ndarray
    foot_state: hold_state.FootStanceState
    generated: list[int]
    rng: np.random.Generator
    aux_hist: np.ndarray
    cand_feats_hist: np.ndarray | None
    cand_targets_hist: np.ndarray | None
    cand_valid_hist: np.ndarray | None
    ddcl_future_rhythm: np.ndarray | None = None
    rate_ctrl: sampling.NoteKindRateController | None = None
    active_hold_start_beats: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=np.float64)
    )
    active_hold_dur_probs: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros(
            (constants.N_PANELS, hold_duration.HOLD_DUR_NUM_BUCKETS),
            dtype=np.float32,
        )
    )
    active_hold_dur_valid: np.ndarray = dataclasses.field(
        default_factory=lambda: np.zeros((constants.N_PANELS,), dtype=bool)
    )
    biomech_state: playability.BioMechState = dataclasses.field(
        default_factory=playability.BioMechState
    )
    logp_acc: sampling.StepLogpAccumulator | None = None


def prepare_freerun_chart_state(
    orig_idx: int,
    chart: datasets.SelectionChart,
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    use_step_audio: bool,
    use_ddc_step_mert: bool,
    include_motif_v3: bool,
    motif_v3_k: int,
    cand_slots: int,
    cand_dim: int,
    seed: int,
    exact_seed: int | None = None,
    note_kind_rate_control: bool = False,
    crossover_deadband: float = 0.0,
    apply_note_kind: bool | None = None,
    s1_hold_rate_control: float = 0.0,
    s1_hold_rc_gate: float = 0.0,
) -> FreeRunChartState:
    """Build per-chart non-autoregressive caches and initial causal AR state."""
    n = chart.n_steps
    aux_base = datasets.build_aux_features(chart, ds, mirror_mode=0)
    step_audio_full: np.ndarray | None = None
    if use_step_audio:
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
    motif_idx = (
        chart.get_motif_index(
            min_lag_beats=ds.motif_min_lag_beats,
            min_sim=ds.motif_min_sim,
            top_k=motif_v3_k if include_motif_v3 else ds.active_motif_top_k,
            fallback_min_lag_beats=ds.active_motif_fallback_min_lag_beats,
        )
        if (ds.motif_slice is not None or include_motif_v3)
        else None
    )
    ddcl_fr: np.ndarray | None = None
    if mc.model_type in constants.DDCL_MODEL_TYPES and mc.use_ddcl_future_rhythm:
        ddcl_fr = datasets.build_ddcl_future_rhythm(
            chart, np.arange(n, dtype=np.int64), int(ds.ddcl_audio_steps)
        )
    cd_val = sampling.validate_crossover_deadband(crossover_deadband)
    s1_rc_strength = sampling.validate_s1_hold_rate_control(s1_hold_rate_control)
    s1_rc_gate = sampling.validate_s1_hold_rc_gate(s1_hold_rc_gate)
    eff_nk = (
        bool(note_kind_rate_control)
        if apply_note_kind is None
        else bool(apply_note_kind)
    )
    return FreeRunChartState(
        orig_idx=orig_idx,
        chart=chart,
        n_steps=n,
        aux_base=aux_base,
        step_audio_full=step_audio_full,
        motif_idx=motif_idx,
        holding=np.zeros((constants.N_PANELS,), dtype=np.float32),
        last_active_beat=np.zeros((constants.N_PANELS,), dtype=np.float64),
        has_active=np.zeros((constants.N_PANELS,), dtype=bool),
        foot_state=hold_state.FootStanceState(),
        generated=[],
        rng=np.random.default_rng(
            int(exact_seed) if exact_seed is not None else (int(seed) + orig_idx)
        ),
        aux_hist=np.zeros((n, ds.aux_dim), dtype=np.float32),
        cand_feats_hist=(
            np.zeros((n, cand_slots, cand_dim), dtype=np.float32)
            if include_motif_v3
            else None
        ),
        cand_targets_hist=(
            np.zeros((n, cand_slots, 4), dtype=np.int64) if include_motif_v3 else None
        ),
        cand_valid_hist=(
            np.zeros((n, cand_slots), dtype=bool) if include_motif_v3 else None
        ),
        ddcl_future_rhythm=ddcl_fr,
        rate_ctrl=(
            sampling.NoteKindRateController.for_difficulty(
                chart.difficulty,
                crossover_deadband=cd_val,
                apply_note_kind=eff_nk,
                s1_hold_start_probs=chart.s1_hold_start_probs,
                s1_hold_rate_control=s1_rc_strength,
                s1_hold_rc_gate=s1_rc_gate,
                times_sec=chart.times_sec,
                stage2a_posteriors=getattr(chart, "stage2a_posteriors", None),
            )
            if (eff_nk or cd_val > 0.0)
            else None
        ),
    )


def step_freerun_aux_and_cands(
    st: FreeRunChartState,
    t_idx: int,
    ds: config.SelectionDatasetConfig,
    *,
    include_motif_v3: bool,
) -> np.ndarray:
    """Populate causal aux row and Motif v3 candidates for ``st`` at ``t_idx``."""
    row = st.aux_base[t_idx].copy()
    hold_sl = ds.hold_state_slice
    recency_sl = ds.panel_recency_slice
    motif_sl = ds.motif_slice
    foot_sl = ds.foot_stance_slice
    if hold_sl is not None:
        row[hold_sl[0] : hold_sl[1]] = st.holding
    if recency_sl is not None:
        row[recency_sl[0] : recency_sl[1]] = hold_state.panel_recency_features(
            st.last_active_beat, st.has_active, float(st.chart.beats[t_idx])
        )
    if motif_sl is not None and st.motif_idx is not None:
        row[motif_sl[0] : motif_sl[1]] = motif.motif_features_for_step(
            t_idx,
            st.generated,
            st.motif_idx,
            min_sim=ds.motif_min_sim,
            version=ds.motif_version,
        )
    if foot_sl is not None:
        row[foot_sl[0] : foot_sl[1]] = hold_state.foot_stance_features(st.foot_state)
    st.aux_hist[t_idx] = row

    if (
        include_motif_v3
        and st.motif_idx is not None
        and st.cand_feats_hist is not None
        and st.cand_targets_hist is not None
        and st.cand_valid_hist is not None
    ):
        cf_s, ct_s, cv_s = motif.motif_v3_candidates_for_step(
            t_idx,
            st.generated,
            st.motif_idx,
            min_sim=ds.motif_min_sim,
            include_prev_cont=ds.use_motif_v3_prev_cont,
            include_rhythm_context=ds.use_motif_v3_rhythm_context,
            beats=st.chart.beats,
        )
        st.cand_feats_hist[t_idx] = cf_s
        st.cand_targets_hist[t_idx] = ct_s
        st.cand_valid_hist[t_idx] = cv_s
    return row


def advance_freerun_state(
    st: FreeRunChartState,
    code: int,
    t_idx: int,
    *,
    hold_dur_probs_row: np.ndarray | None = None,
    track_biomech: bool = False,
) -> None:
    """Append generated ``code`` and update causal hold/recency/stance state."""
    digits = constants.ARROW_TO_DIGITS[int(code)]
    cur_beat = float(st.chart.beats[t_idx])
    for p_idx in range(constants.N_PANELS):
        d = int(digits[p_idx])
        if d == 3:
            st.active_hold_dur_valid[p_idx] = False
        elif d == 2:
            st.active_hold_start_beats[p_idx] = cur_beat
            if hold_dur_probs_row is not None:
                st.active_hold_dur_probs[p_idx] = hold_dur_probs_row
                st.active_hold_dur_valid[p_idx] = True
            else:
                st.active_hold_dur_valid[p_idx] = False
    st.generated.append(code)
    st.holding = hold_state.update_hold_state(st.holding, code)
    st.last_active_beat, st.has_active = hold_state.update_panel_recency_state(
        st.last_active_beat, st.has_active, code, float(st.chart.beats[t_idx])
    )
    st.foot_state = hold_state.update_foot_stance_state(
        st.foot_state,
        code,
        float(st.chart.beats[t_idx]),
        float(st.chart.times_sec[t_idx]),
    )
    if track_biomech:
        st.biomech_state, _ = playability.step_biomech_transition(
            st.biomech_state,
            code,
            beat=float(st.chart.beats[t_idx]),
            time_sec=float(st.chart.times_sec[t_idx]),
        )
    if st.rate_ctrl is not None:
        st.rate_ctrl.update(
            code, is_crossover=hold_state.is_crossed_stance(st.foot_state)
        )


def freerun_motif_cand_kwargs(
    mb: list[FreeRunChartState],
    active_b: int,
    t_idx: int,
    *,
    device: torch.device,
    keep_time_dim: bool,
) -> dict[str, torch.Tensor]:
    """Gather and stack step ``t_idx`` Motif v3 candidate tensors for ``mb[:active_b]``."""
    feats: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    valids: list[np.ndarray] = []
    for st in mb[:active_b]:
        assert (
            st.cand_feats_hist is not None
            and st.cand_targets_hist is not None
            and st.cand_valid_hist is not None
        )
        sl = slice(t_idx, t_idx + 1) if keep_time_dim else t_idx
        feats.append(st.cand_feats_hist[sl])
        targets.append(st.cand_targets_hist[sl])
        valids.append(st.cand_valid_hist[sl])
    return {
        "motif_cand_feats": torch.from_numpy(np.stack(feats, axis=0)).to(device),
        "motif_cand_targets": torch.from_numpy(np.stack(targets, axis=0)).to(device),
        "motif_cand_valid": torch.from_numpy(np.stack(valids, axis=0)).to(device),
    }


def commit_freerun_step_choices(
    mb: list[FreeRunChartState],
    logits_np: np.ndarray,
    active_b: int,
    t_idx: int,
    *,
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
    hold_dur_probs_np: np.ndarray | None = None,
    prev_hist: np.ndarray | None = None,
    prev_tokens: np.ndarray | None = None,
) -> None:
    """Select tokens, advance causal chart state, and record history at ``t_idx``."""
    collect_logp = sampling.get_active_step_logp_collector() is not None
    for b in range(active_b):
        st = mb[b]
        raw_step_logits = logits_np[b].copy() if collect_logp else logits_np[b]
        step_logits = logits_np[b]
        if st.rate_ctrl is not None and (
            not greedy or st.rate_ctrl.crossover_deadband > 0.0
        ):
            rc_legal = (
                hold_state.valid_action_mask(
                    st.holding, is_last_step=(t_idx == st.n_steps - 1)
                )
                if (enforce_validity and st.rate_ctrl.crossover_deadband > 0.0)
                else None
            )
            step_logits = st.rate_ctrl.apply(
                step_logits,
                holding=st.holding,
                delta_beat_next=float(st.chart.delta_beat_next[t_idx]),
                foot_state=st.foot_state,
                step_beat=float(st.chart.beats[t_idx]),
                step_time_sec=float(st.chart.times_sec[t_idx]),
                dt_prev_sec=(
                    float(st.chart.times_sec[t_idx] - st.chart.times_sec[t_idx - 1])
                    if t_idx > 0
                    else None
                ),
                dt_next_sec=(
                    float(st.chart.times_sec[t_idx + 1] - st.chart.times_sec[t_idx])
                    if t_idx + 1 < st.n_steps
                    else None
                ),
                legal_mask=rc_legal,
                s1_hold_prob=(
                    sampling.get_s1_hold_prob_at_step(
                        st.chart.s1_hold_start_probs, t_idx
                    )
                    if st.rate_ctrl.s1_hold_rc_gate > 0.0
                    else None
                ),
            )
        hd_bias: np.ndarray | None = None
        if (
            float(hold_dur_decode_weight) > 0.0
            and bool(np.any(st.holding > 0.5))
            and bool(np.any(st.active_hold_dur_valid))
        ):
            hd_bias = np.zeros((constants.N_PANELS,), dtype=np.float32)
            cur_beat = float(st.chart.beats[t_idx])
            for p_idx in range(constants.N_PANELS):
                if float(st.holding[p_idx]) > 0.5 and bool(
                    st.active_hold_dur_valid[p_idx]
                ):
                    elapsed = cur_beat - float(st.active_hold_start_beats[p_idx])
                    hd_bias[p_idx] = float(
                        hold_dur_decode_weight
                    ) * hold_duration.compute_hold_release_log_odds(
                        st.active_hold_dur_probs[p_idx], elapsed
                    )
        code = sampling.finalize_step_choice(
            step_logits,
            generated=st.generated,
            holding=st.holding,
            is_last_step=(t_idx == st.n_steps - 1),
            rng=st.rng,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            kind_preserving_top_p=kind_preserving_top_p,
            hold_start_bias=hold_start_bias,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            beats=st.chart.beats,
            t_idx=t_idx,
            hold_chain_penalty=hold_chain_penalty,
            foot_state=st.foot_state,
            times_sec=st.chart.times_sec,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            extreme_twist_penalty=extreme_twist_penalty,
            facing_state=st.biomech_state
            if float(extreme_twist_penalty) > 0.0
            else None,
            streak_penalty=streak_penalty,
            note_kind_temperature=note_kind_temperature,
            hold_dur_release_bias=hd_bias,
            s1_hold_prior_bias=sampling.compute_s1_hold_prior_bias(
                st.chart.s1_hold_start_probs,
                t_idx,
                alpha=s1_hold_prior_alpha,
                center=s1_hold_prior_center,
            ),
            s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
            s1_hold_end_bias=sampling.compute_s1_hold_end_bias(
                getattr(st.chart, "s1_hold_end_probs", None),
                t_idx,
                holding=st.holding,
                alpha=s1_hold_end_alpha,
                center=s1_hold_end_center,
            ),
            s1_jump_prior_bias=sampling.compute_s1_jump_prior_delta(
                getattr(st.chart, "s1_jump_probs", None),
                t_idx,
                alpha=s1_jump_prior_alpha,
                center=s1_jump_prior_center,
            ),
            s2a_logodds_kind_deltas=sampling.compute_s2a_logodds_kind_deltas(
                getattr(st.chart, "stage2a_posteriors", None),
                t_idx,
                beta=s2a_logodds_beta,
                difficulty=st.chart.difficulty,
            ),
            s2a_posteriors=getattr(st.chart, "stage2a_posteriors", None),
            s2a_kind_pool_weight=s2a_kind_pool_weight,
            s2a_kind_pool_mode=s2a_kind_pool_mode,
            motif_chart=st.chart,
        )
        if collect_logp:
            if st.logp_acc is None:
                st.logp_acc = sampling.StepLogpAccumulator()
            st.logp_acc.update(raw_step_logits, code)
        advance_freerun_state(
            st,
            code,
            t_idx,
            hold_dur_probs_row=(
                hold_dur_probs_np[b] if hold_dur_probs_np is not None else None
            ),
            track_biomech=(float(extreme_twist_penalty) > 0.0),
        )
        if prev_hist is not None:
            prev_hist[b, t_idx + 1] = code
        if prev_tokens is not None:
            prev_tokens[b] = code


def resolve_ddcl_audio_chunk_steps(
    u_cnt: int,
    k_steps: int,
    tail_shape: tuple[int, ...],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None = None,
) -> int:
    """Choose a VRAM-bounded chunk length for DDCL audio branch precompute."""
    elem_bytes = 2 if amp_dtype in (torch.float16, torch.bfloat16) else 4
    tail_elems = max(1, math.prod(max(1, int(d)) for d in tail_shape))
    bytes_per_step = max(1, int(u_cnt) * max(1, int(k_steps)) * tail_elems * elem_bytes)
    budget_mib = 96
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            total_gib = float(
                torch.cuda.get_device_properties(device).total_memory
            ) / float(1024**3)
            if total_gib <= 10.5:
                budget_mib = 48
        except Exception:
            budget_mib = 48
    target_steps = (budget_mib * 1024 * 1024) // bytes_per_step
    return max(8, min(512, int(target_steps)))


def precompute_ddcl_chunked_audio(
    model: nn.Module,
    mb: list[FreeRunChartState],
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    has_audio: bool,
    use_future_rhythm: bool,
    k_steps: int,
    tail_shape: tuple[int, ...],
    aud_dtype: Any,
    chunk_steps: int = 128,
    shared_aud_cache: dict[Any, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """Precompute DDCL/K4-DDCL audio and future-rhythm branch features in time chunks."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    cs = max(1, int(chunk_steps))
    fr_tail = (
        mb[0].ddcl_future_rhythm.shape[1:]
        if (use_future_rhythm and mb[0].ddcl_future_rhythm is not None)
        else (3,)
    )
    fr_dtype = (
        mb[0].ddcl_future_rhythm.dtype
        if (use_future_rhythm and mb[0].ddcl_future_rhythm is not None)
        else np.float32
    )

    aud_padded: torch.Tensor | None = None
    valid_t: torch.Tensor | None = None
    k_pad = max(0, int(k_steps) - 1)
    if has_audio:
        aud_key = (
            "ddcl_aud",
            max_n,
            k_pad,
            amp_dtype,
            tuple((int(st.n_steps), id(st.step_audio_full)) for st in mb),
        )
        cached_aud = (
            shared_aud_cache.get(aud_key) if shared_aud_cache is not None else None
        )
        if cached_aud is not None:
            aud_padded, valid_t = cached_aud
        else:
            aud_pad_np = np.zeros((b_cnt, max_n, *tail_shape), dtype=aud_dtype)
            for b, st in enumerate(mb):
                assert st.step_audio_full is not None
                aud_pad_np[b, : st.n_steps] = st.step_audio_full
            aud_t = eval_common.to_audio_tensor(aud_pad_np, device, amp_dtype)
            if k_pad > 0:
                pad_spec = (0, 0) * len(tail_shape) + (k_pad, k_pad)
                aud_padded = nn_func.pad(aud_t, pad_spec)
            else:
                aud_padded = aud_t
            if mb[-1].n_steps < max_n:
                valid_np = np.zeros((b_cnt, max_n), dtype=bool)
                for b, st in enumerate(mb):
                    valid_np[b, : st.n_steps] = True
                valid_t = (
                    torch.from_numpy(valid_np)
                    .to(device)
                    .view(b_cnt, max_n, 1, *((1,) * len(tail_shape)))
                )
            if shared_aud_cache is not None:
                shared_aud_cache[aud_key] = (aud_padded, valid_t)

    fr_full_t: torch.Tensor | None = None
    if use_future_rhythm:
        fr_key = (
            "ddcl_fr",
            max_n,
            tuple((int(st.n_steps), id(st.ddcl_future_rhythm)) for st in mb),
        )
        fr_full_t = (
            shared_aud_cache.get(fr_key) if shared_aud_cache is not None else None
        )
        if fr_full_t is None:
            fr_full_np = np.zeros((b_cnt, max_n, *fr_tail), dtype=fr_dtype)
            for b, st in enumerate(mb):
                assert st.ddcl_future_rhythm is not None
                fr_full_np[b, : st.n_steps] = st.ddcl_future_rhythm
            fr_full_t = torch.from_numpy(fr_full_np).to(device)
            if shared_aud_cache is not None:
                shared_aud_cache[fr_key] = fr_full_t

    can_preproject_mert = (
        aud_padded is not None
        and getattr(model, "cnn_encoder", None) is None
        and isinstance(
            getattr(model, "past_branch", None), ddcl_branches._DdclStepMertBranch
        )
        and isinstance(
            getattr(model, "future_branch", None), ddcl_branches._DdclStepMertBranch
        )
    )
    if can_preproject_mert and aud_padded is not None:
        valid_mask_2d = valid_t.view(b_cnt, max_n) if valid_t is not None else None
        step_dtype = amp_dtype if amp_dtype is not None else torch.float32
        with runtime.autocast_context(device, amp_dtype):
            out = ddcl_branches.precompute_ddcl_padded_mert_features(
                model,
                aud_padded=aud_padded,
                k_steps=int(k_steps),
                max_n=max_n,
                valid_mask_2d=valid_mask_2d,
                step_dtype=step_dtype,
                chunk_steps=cs,
            )
            if (
                fr_full_t is not None
                and getattr(model, "future_rhythm_branch", None) is not None
            ):
                r_chunks: list[torch.Tensor] = []
                for c0 in range(0, max_n, cs):
                    c1 = min(max_n, c0 + cs)
                    r_chunks.append(
                        cast(Any, model)
                        .future_rhythm_branch(fr_full_t[:, c0:c1].flatten(0, 1))
                        .view(b_cnt, c1 - c0, -1)
                    )
                out["rhythm_feat"] = (
                    torch.cat(r_chunks, dim=1)
                    if r_chunks
                    else fr_full_t.new_empty((b_cnt, 0, 0), dtype=step_dtype)
                )
        return out

    chunks_by_key: dict[str, list[torch.Tensor]] = {}
    for c0 in range(0, max_n, cs):
        c1 = min(max_n, c0 + cs)
        kw: dict[str, Any] = {"chunk_size": cs}
        if aud_padded is not None:
            past_chunk = (
                aud_padded[:, c0 : c1 + k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .contiguous()
            )
            fut_chunk = (
                aud_padded[:, c0 + k_pad : c1 + 2 * k_pad]
                .unfold(1, k_steps, 1)
                .movedim(-1, 2)
                .flip(2)
                .contiguous()
            )
            if valid_t is not None:
                v_c = valid_t[:, c0:c1]
                past_chunk.mul_(v_c)
                fut_chunk.mul_(v_c)
            kw["past_audio_seq"] = past_chunk
            kw["future_audio_seq"] = fut_chunk
        if fr_full_t is not None:
            kw["future_rhythm_seq"] = fr_full_t[:, c0:c1]
        with runtime.autocast_context(device, amp_dtype):
            chunk_feats = cast(Any, model).precompute_freerun_audio_features(**kw)
        for key, val in chunk_feats.items():
            chunks_by_key.setdefault(key, []).append(val)
    return {key: torch.cat(vals, dim=1) for key, vals in chunks_by_key.items()}


def precompute_seq_audio_and_biaudio(
    model: nn.Module,
    mb: list[FreeRunChartState],
    ds: config.SelectionDatasetConfig,
    mc: config.SelectionModelConfig,
    *,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    use_step_audio: bool,
    chunk_steps: int = 512,
    pre_aux_pad_t: torch.Tensor | None = None,
    pre_valid_pad_t: torch.Tensor | None = None,
    shared_aud_cache: dict[Any, Any] | None = None,
    biaudio_chunk_size: int | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None]:
    """Precompute non-autoregressive audio_ctx and biaudio_ctx for sequence models."""
    b_cnt = len(mb)
    max_n = mb[0].n_steps
    if pre_aux_pad_t is not None:
        aux_pad_t = pre_aux_pad_t
        valid_pad_t = pre_valid_pad_t
    else:
        valid_pad_t = None
        if mb[-1].n_steps < max_n:
            valid_np = np.zeros((b_cnt, max_n), dtype=bool)
            for b, st in enumerate(mb):
                valid_np[b, : st.n_steps] = True
            valid_pad_t = torch.from_numpy(valid_np).to(device)
        aux_pad = np.zeros((b_cnt, max_n, ds.aux_dim), dtype=np.float32)
        for b, st in enumerate(mb):
            aux_pad[b, : st.n_steps] = st.aux_base
        aux_pad_t = torch.from_numpy(aux_pad).to(device)

    seq_model: Any = model
    pre_audio_ctx: torch.Tensor | None = None
    if use_step_audio and mb[0].step_audio_full is not None:
        aud_key = (
            "seq_aud",
            max_n,
            amp_dtype,
            tuple((int(st.n_steps), id(st.step_audio_full)) for st in mb),
        )
        aud_t: torch.Tensor | None = (
            shared_aud_cache.get(aud_key) if shared_aud_cache is not None else None
        )
        if aud_t is None:
            a_shape = mb[0].step_audio_full.shape[1:]
            aud_pad = np.zeros(
                (b_cnt, max_n, *a_shape), dtype=mb[0].step_audio_full.dtype
            )
            for b, st in enumerate(mb):
                assert st.step_audio_full is not None
                aud_pad[b, : st.n_steps] = st.step_audio_full
            aud_t = eval_common.to_audio_tensor(aud_pad, device, amp_dtype)
            if shared_aud_cache is not None:
                shared_aud_cache[aud_key] = aud_t
        with runtime.autocast_context(device, amp_dtype):
            if max_n <= chunk_steps:
                pre_audio_ctx, _ = seq_model.encode_audio_context(
                    aud_t,
                    aux_pad_t,
                    valid_mask=valid_pad_t,
                )
            else:
                aud_chunks: list[torch.Tensor] = []
                for s0 in range(0, max_n, chunk_steps):
                    s1 = min(max_n, s0 + chunk_steps)
                    vm_c = valid_pad_t[:, s0:s1] if valid_pad_t is not None else None
                    ctx_c, _ = seq_model.encode_audio_context(
                        aud_t[:, s0:s1],
                        aux_pad_t[:, s0:s1],
                        valid_mask=vm_c,
                    )
                    aud_chunks.append(ctx_c)
                pre_audio_ctx = torch.cat(aud_chunks, dim=1)

    pre_biaudio_ctx: torch.Tensor | None = None
    if mc.use_biaudio_encoder:
        if biaudio_chunk_size is not None:
            biaudio_chunk_b = max(1, int(biaudio_chunk_size))
        else:
            biaudio_chunk_b = (
                4 if (device.type == "cuda" and b_cnt > 4 and max_n >= 1024) else b_cnt
            )
        with runtime.autocast_context(device, amp_dtype):
            if b_cnt <= biaudio_chunk_b:
                pre_biaudio_ctx = seq_model.encode_biaudio_context(
                    aux_pad_t,
                    audio_ctx=pre_audio_ctx,
                    valid_mask=valid_pad_t,
                )
            else:
                bi_chunks: list[torch.Tensor] = []
                for b0 in range(0, b_cnt, biaudio_chunk_b):
                    b1 = min(b_cnt, b0 + biaudio_chunk_b)
                    ac_c = pre_audio_ctx[b0:b1] if pre_audio_ctx is not None else None
                    vm_c = valid_pad_t[b0:b1] if valid_pad_t is not None else None
                    bi_chunks.append(
                        seq_model.encode_biaudio_context(
                            aux_pad_t[b0:b1],
                            audio_ctx=ac_c,
                            valid_mask=vm_c,
                        )
                    )
                pre_biaudio_ctx = torch.cat(bi_chunks, dim=0)
    return pre_audio_ctx, pre_biaudio_ctx, aux_pad_t, valid_pad_t


__all__ = [
    "FreeRunChartState",
    "prepare_freerun_chart_state",
    "step_freerun_aux_and_cands",
    "advance_freerun_state",
    "freerun_motif_cand_kwargs",
    "commit_freerun_step_choices",
    "precompute_ddcl_chunked_audio",
    "precompute_seq_audio_and_biaudio",
]
