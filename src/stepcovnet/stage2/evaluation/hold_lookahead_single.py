"""Single-chart autoregressive hold-state lookahead resolver."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import hold_state, playability
from stepcovnet.stage2.evaluation import (
    ensemble_member,
    hold_lookahead_biomech,
    hold_lookahead_core,
    hold_lookahead_state,
    sampling,
)


def _clone_member_state(
    st: ensemble_member.EnsembleMemberState,
) -> ensemble_member.EnsembleMemberState:
    """Shallow-copy an ``EnsembleMemberState`` with isolated mutable NumPy buffers."""
    return ensemble_member.EnsembleMemberState(
        model=st.model,
        experiment=st.experiment,
        chart=st.chart,
        aux_base=st.aux_base,
        aux_hist=st.aux_hist.copy(),
        step_audio_full=st.step_audio_full,
        pre_audio_ctx=st.pre_audio_ctx,
        pre_biaudio_ctx=st.pre_biaudio_ctx,
        motif_idx=st.motif_idx,
        ddc_hidden=st.ddc_hidden,
        ddc_memory_state=st.ddc_memory_state,
        include_motif_v3=st.include_motif_v3,
        cand_feats_hist=st.cand_feats_hist.copy()
        if st.cand_feats_hist is not None
        else None,
        cand_targets_hist=st.cand_targets_hist.copy()
        if st.cand_targets_hist is not None
        else None,
        cand_valid_hist=st.cand_valid_hist.copy()
        if st.cand_valid_hist is not None
        else None,
        freerun_cache=dict(st.freerun_cache)
        if isinstance(st.freerun_cache, dict)
        else st.freerun_cache,
        use_freerun_cache=st.use_freerun_cache,
        ddcl_pre_audio_feats=st.ddcl_pre_audio_feats,
        ddcl_future_rhythm=st.ddcl_future_rhythm,
        ddc_pre_step_mert=st.ddc_pre_step_mert,
        amp_dtype=st.amp_dtype,
    )


def resolve_single_lookahead_choice(
    states: Sequence[ensemble_member.EnsembleMemberState],
    t: int,
    *,
    ens_logits: np.ndarray,
    ref_chart: Any,
    generated: list[int],
    holding: np.ndarray,
    last_active_beat: np.ndarray,
    has_active: np.ndarray,
    foot_state: hold_state.FootStanceState,
    rate_ctrl: sampling.NoteKindRateController | None,
    meta_hidden_next: torch.Tensor | None,
    weights: Sequence[float],
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    hold_lookahead: int,
    mbr_beam: int,
    mbr_use_marginal: bool,
    hold_lookahead_margin: float,
    diverse_hold_states: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
    extreme_twist_penalty: float = 0.0,
    facing_state: playability.BioMechState | None = None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    s1_jump_prior_alpha: float = sampling.DEFAULT_S1_JUMP_PRIOR_ALPHA,
    s1_jump_prior_center: float = sampling.DEFAULT_S1_JUMP_PRIOR_CENTER,
    s2a_kind_pool_weight: float = sampling.DEFAULT_S2A_POOL_WEIGHT,
    s2a_kind_pool_mode: str = sampling.DEFAULT_S2A_POOL_MODE,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    hold_lookahead_top_m: int = 0,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
) -> int | None:
    """Evaluate single-chart ``H``-step ``K``-beam lookahead at step ``t``.

    Returns the selected arrow code if lookahead triggers, else ``None``.
    """
    n = int(ref_chart.n_steps)
    h_val, k_val, gate_val, _ = sampling.validate_hold_lookahead_options(
        hold_lookahead,
        mbr_beam,
        hold_lookahead_margin=hold_lookahead_margin,
        mbr_mode="mbr" if mbr_use_marginal else "map",
    )
    if h_val <= 0 or k_val <= 1 or t >= n - 1:
        return None
    beam_cfg = (
        hold_lookahead_biomech.LookaheadBeamConfig()
        if beam_config is None
        else beam_config.validated()
    )
    beam_t_nk = beam_cfg.resolve_beam_t_nk(note_kind_temperature)
    et_pen_val = sampling.validate_extreme_twist_penalty(extreme_twist_penalty)
    cur_facing_0 = (
        facing_state
        if facing_state is not None
        else (
            hold_lookahead_biomech.build_initial_biomech_state(
                generated, ref_chart.beats, ref_chart.times_sec
            )
            if et_pen_val > 0.0
            else None
        )
    )
    raw_box: list[np.ndarray] | None = [] if beam_cfg.uses_raw_log_probs else None
    lp_0, leg_0 = hold_lookahead_state.score_chart_step_logprobs(
        ens_logits,
        chart=ref_chart,
        t_idx=t,
        n_steps=n,
        generated=generated,
        holding=holding,
        foot_state=foot_state,
        rate_ctrl=rate_ctrl,
        hold_start_bias=hold_start_bias,
        enforce_validity=enforce_validity,
        repetition_penalty_base=repetition_penalty_base,
        hold_chain_penalty=hold_chain_penalty,
        crossover_penalty=crossover_penalty,
        doublestep_penalty=doublestep_penalty,
        extreme_twist_penalty=et_pen_val,
        facing_state=cur_facing_0,
        s1_hold_prior_alpha=s1_hold_prior_alpha,
        s1_hold_prior_center=s1_hold_prior_center,
        note_kind_temperature=beam_t_nk,
        s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
        s1_hold_end_alpha=s1_hold_end_alpha,
        s1_hold_end_center=s1_hold_end_center,
        s1_jump_prior_alpha=s1_jump_prior_alpha,
        s1_jump_prior_center=s1_jump_prior_center,
        s2a_kind_pool_weight=s2a_kind_pool_weight,
        s2a_kind_pool_mode=s2a_kind_pool_mode,
        streak_penalty=streak_penalty,
        raw_out=raw_box,
    )
    lp_raw_0 = raw_box[0] if raw_box is not None else None
    hb_0 = hold_lookahead_core.hold_bits_from_array(holding)
    cand_0 = hold_lookahead_core.select_lookahead_candidates(
        lp_0,
        leg_0,
        hb_0,
        beam_width=k_val,
        diverse_hold_states=diverse_hold_states,
        diverse_kinds=beam_cfg.diverse_kinds,
        raw_log_probs=lp_raw_0,
        diverse_kind_min_prob=beam_cfg.diverse_kind_min_prob,
    )
    if not hold_lookahead_core.should_trigger_lookahead(
        lp_0,
        cand_0,
        hb_0,
        is_last_step=False,
        margin_gate=gate_val,
        trigger_kinds=beam_cfg.trigger_kinds,
        raw_log_probs=lp_raw_0,
        jump_trigger_range=(beam_cfg.jump_trigger_lo, beam_cfg.jump_trigger_hi),
    ):
        return None

    sur_indices, sur_weights = hold_lookahead_state.select_lookahead_surrogate_members(
        weights, hold_lookahead_top_m
    )
    is_surrogate = len(sur_indices) < len(states)
    active_states = [states[mi] for mi in sur_indices]
    end_t = min(n - 1, t + h_val)
    # Snapshot mutable numpy history slices so probing never mutates main states.
    saved_hist = [
        (
            st.aux_hist[t + 1 : end_t + 1].copy(),
            st.cand_feats_hist[t + 1 : end_t + 1].copy()
            if st.cand_feats_hist is not None
            else None,
            st.cand_targets_hist[t + 1 : end_t + 1].copy()
            if st.cand_targets_hist is not None
            else None,
            st.cand_valid_hist[t + 1 : end_t + 1].copy()
            if st.cand_valid_hist is not None
            else None,
        )
        for st in active_states
    ]

    try:
        beams: list[
            tuple[
                float,
                int,
                list[ensemble_member.EnsembleMemberState],
                torch.Tensor | None,
                list[int],
                np.ndarray,
                np.ndarray,
                np.ndarray,
                hold_state.FootStanceState,
                sampling.NoteKindRateController | None,
                playability.BioMechState | None,
            ]
        ] = []
        b_beat = float(ref_chart.beats[t])
        b_time = float(ref_chart.times_sec[t])
        cur_bio = (
            cur_facing_0
            if cur_facing_0 is not None
            else (
                hold_lookahead_biomech.build_initial_biomech_state(
                    generated, ref_chart.beats, ref_chart.times_sec
                )
                if beam_cfg.uses_biomech
                else None
            )
        )
        m_tgt_0, m_bon_0 = hold_lookahead_biomech.resolve_beam_motif_bonus(
            t, generated, lp_0, leg_0, ref_chart, beam_cfg
        )
        for a_np in cand_0:
            a_i = int(a_np)
            nh, nlb, nha, nfs, rc_c = hold_lookahead_state.advance_beam_step_state(
                holding,
                last_active_beat,
                has_active,
                foot_state,
                rate_ctrl,
                action=a_i,
                beat=b_beat,
                time_sec=b_time,
            )
            nb_i, r_bio_i = hold_lookahead_biomech.step_biomech_and_reward(
                cur_bio, a_i, beat=b_beat, time_sec=b_time, cfg=beam_cfg
            )
            r_mot_i = m_bon_0 if (m_tgt_0 is not None and a_i == m_tgt_0) else 0.0
            beams.append(
                (
                    float(lp_0[a_i]) + r_bio_i + r_mot_i,
                    a_i,
                    [_clone_member_state(st) for st in active_states],
                    None if is_surrogate else meta_hidden_next,
                    generated + [a_i],
                    nh,
                    nlb,
                    nha,
                    nfs,
                    rc_c,
                    nb_i,
                )
            )

        for tau in range(t + 1, end_t + 1):
            nxt_beams = []
            progress = float(tau) / float(max(1, n - 1)) if n > 1 else 0.0
            t_beat = float(ref_chart.beats[tau])
            t_time = float(ref_chart.times_sec[tau])
            for (
                sc,
                fa,
                b_states,
                b_mh,
                b_gen,
                b_h,
                b_lb,
                b_ha,
                b_fs,
                b_rc,
                b_bio,
            ) in beams:
                step_l = [
                    ensemble_member.step_ensemble_member_logits(
                        st,
                        tau,
                        generated=b_gen,
                        holding=b_h,
                        last_active_beat=b_lb,
                        has_active=b_ha,
                        device=device,
                        foot_state=b_fs,
                    )
                    for st in b_states
                ]
                if meta_stacker is not None and not is_surrogate:
                    ens_l, nxt_mh = meta_stacker.refine_step_logits(
                        step_l,
                        weights=weights,
                        holding=b_h,
                        is_last_step=(tau == n - 1),
                        progress=progress,
                        delta_beat_prev=float(ref_chart.delta_beat_prev[tau]),
                        delta_beat_next=float(ref_chart.delta_beat_next[tau]),
                        difficulty=ref_chart.difficulty,
                        foot_state=b_fs,
                        step_beat=t_beat,
                        step_time_sec=t_time,
                        hidden=b_mh,
                        device=device,
                    )
                else:
                    ens_l = sampling.blend_selection_logits(
                        step_l, sur_weights, mode=blend_mode
                    )
                    nxt_mh = None
                lp_tau, leg_tau = hold_lookahead_state.score_chart_step_logprobs(
                    ens_l,
                    chart=ref_chart,
                    t_idx=tau,
                    n_steps=n,
                    generated=b_gen,
                    holding=b_h,
                    foot_state=b_fs,
                    rate_ctrl=b_rc,
                    hold_start_bias=hold_start_bias,
                    enforce_validity=enforce_validity,
                    repetition_penalty_base=repetition_penalty_base,
                    hold_chain_penalty=hold_chain_penalty,
                    crossover_penalty=crossover_penalty,
                    doublestep_penalty=doublestep_penalty,
                    extreme_twist_penalty=et_pen_val,
                    facing_state=b_bio,
                    s1_hold_prior_alpha=s1_hold_prior_alpha,
                    s1_hold_prior_center=s1_hold_prior_center,
                    note_kind_temperature=beam_t_nk,
                    s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
                    s1_hold_end_alpha=s1_hold_end_alpha,
                    s1_hold_end_center=s1_hold_end_center,
                    s1_jump_prior_alpha=s1_jump_prior_alpha,
                    s1_jump_prior_center=s1_jump_prior_center,
                    s2a_kind_pool_weight=s2a_kind_pool_weight,
                    s2a_kind_pool_mode=s2a_kind_pool_mode,
                    streak_penalty=streak_penalty,
                )
                m_tgt_t, m_bon_t = hold_lookahead_biomech.resolve_beam_motif_bonus(
                    tau, b_gen, lp_tau, leg_tau, ref_chart, beam_cfg
                )
                c_tau = hold_lookahead_core.select_lookahead_candidates(
                    lp_tau,
                    leg_tau,
                    hold_lookahead_core.hold_bits_from_array(b_h),
                    beam_width=k_val,
                    diverse_hold_states=False,
                )
                for a2_np in c_tau:
                    a2 = int(a2_np)
                    nb2, r_bio2 = hold_lookahead_biomech.step_biomech_and_reward(
                        b_bio, a2, beat=t_beat, time_sec=t_time, cfg=beam_cfg
                    )
                    r_mot2 = m_bon_t if (m_tgt_t is not None and a2 == m_tgt_t) else 0.0
                    if tau < end_t:
                        nh2, nlb2, nha2, nfs2, rc2 = (
                            hold_lookahead_state.advance_beam_step_state(
                                b_h,
                                b_lb,
                                b_ha,
                                b_fs,
                                b_rc,
                                action=a2,
                                beat=t_beat,
                                time_sec=t_time,
                            )
                        )
                        nxt_states = [_clone_member_state(st) for st in b_states]
                    else:
                        nh2, nlb2, nha2, nfs2, rc2, nxt_states = (
                            b_h,
                            b_lb,
                            b_ha,
                            b_fs,
                            b_rc,
                            b_states,
                        )
                    nxt_beams.append(
                        (
                            sc + float(lp_tau[a2]) + r_bio2 + r_mot2,
                            fa,
                            nxt_states,
                            nxt_mh,
                            b_gen + [a2],
                            nh2,
                            nlb2,
                            nha2,
                            nfs2,
                            rc2,
                            nb2,
                        )
                    )
            nxt_beams.sort(key=lambda item: (-item[0], item[1], item[4][-1]))
            cap = k_val * 2 if (mbr_use_marginal and tau < end_t) else k_val
            beams = nxt_beams[:cap]

        scs = np.asarray([b[0] for b in beams], dtype=np.float64)
        fas = np.asarray([b[1] for b in beams], dtype=np.int64)
        return hold_lookahead_core.aggregate_mbr_or_map(
            scs, fas, cand_0, use_marginal=mbr_use_marginal
        )
    finally:
        for st, (ah, cf, ct, cv) in zip(active_states, saved_hist, strict=True):
            st.aux_hist[t + 1 : end_t + 1] = ah
            if cf is not None and st.cand_feats_hist is not None:
                st.cand_feats_hist[t + 1 : end_t + 1] = cf
            if ct is not None and st.cand_targets_hist is not None:
                st.cand_targets_hist[t + 1 : end_t + 1] = ct
            if cv is not None and st.cand_valid_hist is not None:
                st.cand_valid_hist[t + 1 : end_t + 1] = cv
