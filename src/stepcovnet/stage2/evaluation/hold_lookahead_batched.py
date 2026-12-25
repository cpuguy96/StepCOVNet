"""Batched autoregressive hold-state lookahead resolver across active charts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

from stepcovnet.stacking import meta_stacker as meta_stacker_mod
from stepcovnet.stage2 import hold_state, motif, playability
from stepcovnet.stage2.evaluation import (
    ensemble_prepare,
    hold_lookahead_beam_step,
    hold_lookahead_biomech,
    hold_lookahead_core,
    hold_lookahead_runner_pool,
    hold_lookahead_state,
    sampling,
)

_step_batched_beam_ensemble_logits = (
    hold_lookahead_beam_step.step_batched_beam_ensemble_logits
)

_CONSTRAINED_VRAM_MAX_GB = 10.5
_CONSTRAINED_MIN_ACTIVE_BEAMS = 8
_CONSTRAINED_MAX_ACTIVE_BEAMS = 32
_LARGE_CUDA_MAX_ACTIVE_BEAMS = 64
_EST_BYTES_PER_BEAM_STEP_PER_MEMBER = 32 * 1024
_EST_BASE_BYTES_PER_BEAM_PER_MEMBER = 24 * 1024 * 1024
_VRAM_HEADROOM_RESERVE_BYTES = 1024**3


def _resolve_max_active_beams(
    device: torch.device,
    override: int | None = None,
    *,
    step_idx: int = 0,
    n_members: int = 1,
) -> int:
    """Return peak active-beam budget per chunk from live VRAM and ``step_idx``."""
    if override is not None and int(override) > 0:
        return int(override)
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            free_b, total_b = torch.cuda.mem_get_info(device)
        except RuntimeError:
            return _CONSTRAINED_MIN_ACTIVE_BEAMS
        total_gb = float(total_b) / float(1024**3)
        is_constrained = total_gb <= _CONSTRAINED_VRAM_MAX_GB
        cap_hi = (
            _CONSTRAINED_MAX_ACTIVE_BEAMS
            if is_constrained
            else _LARGE_CUDA_MAX_ACTIVE_BEAMS
        )
        usable_b = max(0, int(free_b) - _VRAM_HEADROOM_RESERVE_BYTES)
        per_beam_b = max(1, int(n_members)) * (
            _EST_BASE_BYTES_PER_BEAM_PER_MEMBER
            + max(1, int(step_idx)) * _EST_BYTES_PER_BEAM_STEP_PER_MEMBER
        )
        est_beams = usable_b // per_beam_b
        if est_beams >= cap_hi:
            return cap_hi
        if est_beams >= 16:
            return 16
        return _CONSTRAINED_MIN_ACTIVE_BEAMS
    return 0


def _chunk_trig_specs_by_beam_budget(
    trig_specs: Sequence[Any],
    max_active_beams: int,
) -> list[list[Any]]:
    """Partition independent triggered chart specs to bound peak ``B_trig * K`` VRAM."""
    if max_active_beams <= 0 or len(trig_specs) <= 1:
        return [list(trig_specs)]
    chunks: list[list[Any]] = []
    cur: list[Any] = []
    cur_beams = 0
    for spec in trig_specs:
        # spec = (b, h_b, k_b, mbr_b, gate_b, lp_0, leg_0, cand_0, b_cfg)
        h_b = int(spec[1])
        k_b = int(spec[2])
        mbr_b = bool(spec[3])
        est_beams = k_b * (2 if (mbr_b and h_b > 1) else 1)
        if cur and cur_beams + est_beams > max_active_beams:
            chunks.append(cur)
            cur = [spec]
            cur_beams = est_beams
        else:
            cur.append(spec)
            cur_beams += est_beams
    chunks.append(cur)
    return chunks


def _resolve_trig_group_choices(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    trig_specs: Sequence[
        tuple[
            int,
            int,
            int,
            bool,
            float,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            hold_lookahead_biomech.LookaheadBeamConfig,
        ]
    ],
    top_m_val: int,
    source_caches: Sequence[dict[str, Any]],
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    generated_lists: Sequence[list[int]],
    consec_du_hists: Sequence[list[int]],
    holding_mat: np.ndarray,
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    meta_hidden_next: torch.Tensor | None,
    weights: Sequence[float],
    weights_t: torch.Tensor,
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    need_crossed_mask: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
    extreme_twist_penalty: float,
    facing_states: Sequence[playability.BioMechState] | None,
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str,
    s1_hold_end_alpha: float,
    s1_hold_end_center: float,
    s1_jump_prior_alpha: float,
    s1_jump_prior_center: float,
    s2a_kind_pool_weight: float,
    s2a_kind_pool_mode: str,
    streak_penalty: float,
    row_decoding: Sequence[dict[str, Any] | None] | None,
) -> dict[int, int]:
    """Evaluate one surrogate-width group of triggered charts over ``H`` steps."""
    sur_indices, sur_weights = hold_lookahead_state.select_lookahead_surrogate_members(
        weights, top_m_val
    )
    is_surrogate = len(sur_indices) < len(weights)
    member_indices = sur_indices if is_surrogate else None
    sur_weights_t = (
        torch.tensor(sur_weights, device=device, dtype=torch.float32).view(
            1, len(sur_indices), 1
        )
        if is_surrogate
        else weights_t
    )

    chart_root_cands: dict[int, np.ndarray] = {}
    chart_end_t: dict[int, int] = {}
    chart_cfg: dict[int, tuple[int, bool]] = {}
    chart_beam_cfg: dict[int, hold_lookahead_biomech.LookaheadBeamConfig] = {}
    beam_orig_b: list[int] = []
    beam_scores: list[float] = []
    beam_first_act: list[int] = []
    beam_prev_tok: list[int] = []
    beam_gen: list[list[int]] = []
    beam_consec_du: list[list[int]] = []
    beam_holding: list[np.ndarray] = []
    beam_last_active: list[np.ndarray] = []
    beam_has_active: list[np.ndarray] = []
    beam_foot: list[hold_state.FootStanceState] = []
    beam_rc: list[sampling.NoteKindRateController | None] = []
    beam_bio: list[playability.BioMechState | None] = []

    max_end_t = t
    for b, h_b, k_b, mbr_b, _gate_b, lp_0, leg_0, cand_0, b_cfg in trig_specs:
        ch = prep.ref_charts[b]
        n_b = int(prep.n_steps_arr[b])
        end_t_b = min(n_b - 1, t + h_b)
        max_end_t = max(max_end_t, end_t_b)
        chart_root_cands[b] = cand_0
        chart_end_t[b] = end_t_b
        chart_cfg[b] = (k_b, mbr_b)
        chart_beam_cfg[b] = b_cfg
        b_beat = float(ch.beats[t])
        b_time = float(ch.times_sec[t])
        rd_b = row_decoding[b] if row_decoding is not None else None
        r_et = (
            float(rd_b.get("extreme_twist_penalty", extreme_twist_penalty))
            if rd_b is not None
            else extreme_twist_penalty
        )
        cur_bio_b = (
            facing_states[b]
            if facing_states is not None
            else (
                hold_lookahead_biomech.build_initial_biomech_state(
                    generated_lists[b], ch.beats, ch.times_sec
                )
                if (b_cfg.uses_biomech or r_et > 0.0)
                else None
            )
        )
        m_tgt_0, m_bon_0 = hold_lookahead_biomech.resolve_beam_motif_bonus(
            t, generated_lists[b], lp_0, leg_0, ch, b_cfg
        )
        for a_np in cand_0:
            a_i = int(a_np)
            nh, nlb, nha, nfs, rc_c = hold_lookahead_state.advance_beam_step_state(
                holding_mat[b],
                last_active_mat[b],
                has_active_mat[b],
                foot_states[b],
                rate_ctrls[b],
                action=a_i,
                beat=b_beat,
                time_sec=b_time,
            )
            nb_i, r_bio_i = hold_lookahead_biomech.step_biomech_and_reward(
                cur_bio_b, a_i, beat=b_beat, time_sec=b_time, cfg=b_cfg
            )
            r_mot_i = m_bon_0 if (m_tgt_0 is not None and a_i == m_tgt_0) else 0.0
            beam_orig_b.append(b)
            beam_scores.append(float(lp_0[a_i]) + r_bio_i + r_mot_i)
            beam_first_act.append(a_i)
            beam_prev_tok.append(a_i)
            beam_gen.append(generated_lists[b] + [a_i])
            beam_consec_du.append(
                consec_du_hists[b]
                + [motif.update_consec_du(consec_du_hists[b][-1], a_i)]
            )
            beam_holding.append(nh)
            beam_last_active.append(nlb)
            beam_has_active.append(nha)
            beam_foot.append(nfs)
            beam_rc.append(rc_c)
            beam_bio.append(nb_i)

    peak_beams = sum(
        int(spec[2]) * (2 if (bool(spec[3]) and int(spec[1]) > 1) else 1)
        for spec in trig_specs
    )
    beam_caches, beam_meta_hidden, active_runners = (
        hold_lookahead_runner_pool.init_lookahead_beam_caches_and_runners(
            prep.member_prepared,
            source_caches,
            None if is_surrogate else meta_hidden_next,
            beam_orig_b,
            bucket_len=prep.bucket_len,
            device=device,
            amp_dtype=prep.amp_dtype,
            act_dtype=prep.act_dtype,
            step_idx=t,
            member_indices=member_indices,
            enable_runners=bool(prep.compile_step) and max_end_t >= t + 1,
            peak_beams=peak_beams,
            use_compile=bool(prep.compile_step_inductor),
        )
    )

    finished_beams: dict[int, list[tuple[float, int]]] = {}
    tau = t
    while True:
        tau += 1

        logits_tau, legal_tau, crossed_tau, next_caches, next_meta_h = (
            hold_lookahead_beam_step.step_batched_beam_ensemble_logits(
                prep,
                tau,
                beam_orig_b=beam_orig_b,
                beam_prev_tok=beam_prev_tok,
                beam_gen=beam_gen,
                beam_consec_du=beam_consec_du,
                beam_holding=beam_holding,
                beam_last_active=beam_last_active,
                beam_has_active=beam_has_active,
                beam_foot=beam_foot,
                beam_caches=beam_caches,
                beam_meta_hidden=beam_meta_hidden,
                weights=weights,
                weights_t=weights_t,
                blend_mode=blend_mode,
                meta_stacker=meta_stacker,
                device=device,
                need_crossed_mask=need_crossed_mask,
                member_indices=member_indices,
                surrogate_weights_t=sur_weights_t,
                active_runners=active_runners,
            )
        )

        per_chart_cands: dict[
            int, list[tuple[float, int, int, int, playability.BioMechState | None]]
        ] = {}
        for bi, orig_b in enumerate(beam_orig_b):
            rd = row_decoding[orig_b] if row_decoding is not None else None
            b_cfg = chart_beam_cfg[orig_b]
            (
                r_hb,
                r_rep,
                r_hc,
                r_cr,
                r_ds,
                r_a,
                r_c,
                r_nk,
                r_jg,
                r_hea,
                r_hec,
                r_ja,
                r_jc,
                r_sp,
            ) = hold_lookahead_state.beam_row_decoding_params(
                rd,
                hold_start_bias=hold_start_bias,
                repetition_penalty_base=repetition_penalty_base,
                hold_chain_penalty=hold_chain_penalty,
                crossover_penalty=crossover_penalty,
                doublestep_penalty=doublestep_penalty,
                s1_hold_prior_alpha=s1_hold_prior_alpha,
                s1_hold_prior_center=s1_hold_prior_center,
                note_kind_temperature=note_kind_temperature,
                s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
                s1_hold_end_alpha=s1_hold_end_alpha,
                s1_hold_end_center=s1_hold_end_center,
                s1_jump_prior_alpha=s1_jump_prior_alpha,
                s1_jump_prior_center=s1_jump_prior_center,
                streak_penalty=streak_penalty,
            )
            ch = prep.ref_charts[orig_b]
            r_et = (
                float(rd.get("extreme_twist_penalty", extreme_twist_penalty))
                if rd is not None
                else extreme_twist_penalty
            )
            r_pw = (
                float(rd.get("s2a_kind_pool_weight", s2a_kind_pool_weight))
                if rd is not None
                else s2a_kind_pool_weight
            )
            r_pm = (
                str(rd.get("s2a_kind_pool_mode", s2a_kind_pool_mode))
                if rd is not None
                else s2a_kind_pool_mode
            )
            r_fg, r_fj_ms = hold_lookahead_state.beam_row_guard_overrides(rd)
            r_fj, r_fjo = hold_lookahead_state.beam_row_fast_transition_overrides(rd)
            r_trill = hold_lookahead_state.beam_row_trill_penalty_override(rd)
            r_cycle = hold_lookahead_state.beam_row_cycle_penalty_override(rd)
            r_s2a_jmp = hold_lookahead_state.beam_row_s2a_jump_logodds_override(rd)
            r_drum_rep = hold_lookahead_state.beam_row_drum_repeat_override(rd)
            lp_tau, leg_tau = hold_lookahead_state.score_chart_step_logprobs(
                logits_tau[bi],
                chart=ch,
                t_idx=tau,
                n_steps=int(prep.n_steps_arr[orig_b]),
                generated=beam_gen[bi],
                holding=beam_holding[bi],
                foot_state=beam_foot[bi],
                rate_ctrl=beam_rc[bi],
                hold_start_bias=r_hb,
                enforce_validity=enforce_validity,
                repetition_penalty_base=r_rep,
                hold_chain_penalty=r_hc,
                crossover_penalty=r_cr,
                doublestep_penalty=r_ds,
                extreme_twist_penalty=r_et,
                facing_state=beam_bio[bi],
                s1_hold_prior_alpha=r_a,
                s1_hold_prior_center=r_c,
                note_kind_temperature=b_cfg.resolve_beam_t_nk(r_nk),
                s1_hold_prior_jump_guard=r_jg,
                s1_hold_end_alpha=r_hea,
                s1_hold_end_center=r_hec,
                s1_jump_prior_alpha=r_ja,
                s1_jump_prior_center=r_jc,
                s2a_kind_pool_weight=r_pw,
                s2a_kind_pool_mode=r_pm,
                streak_penalty=r_sp,
                fourgram_rep_penalty=r_fg,
                fast_jack_penalty=r_fj,
                fast_jump_overlap_penalty=r_fjo,
                fast_jack_max_ms=r_fj_ms,
                trill_penalty=r_trill,
                cycle_penalty=r_cycle,
                s2a_jump_logodds_beta=r_s2a_jmp,
                drum_repeat_override=r_drum_rep,
                precomputed_legal_mask=legal_tau[bi] if enforce_validity else None,
                precomputed_crossed_mask=crossed_tau[bi],
            )
            m_tgt_t, m_bon_t = hold_lookahead_biomech.resolve_beam_motif_bonus(
                tau, beam_gen[bi], lp_tau, leg_tau, ch, b_cfg
            )
            k_b, _ = chart_cfg[orig_b]
            hb_tau = hold_lookahead_core.hold_bits_from_array(beam_holding[bi])
            c_tau = hold_lookahead_core.select_lookahead_candidates(
                lp_tau,
                leg_tau,
                hb_tau,
                beam_width=k_b,
                diverse_hold_states=False,
            )
            b_beat_t = float(ch.beats[tau])
            b_time_t = float(ch.times_sec[tau])
            bucket = per_chart_cands.setdefault(orig_b, [])
            for a2_np in c_tau:
                a2 = int(a2_np)
                nb2, r_bio2 = hold_lookahead_biomech.step_biomech_and_reward(
                    beam_bio[bi], a2, beat=b_beat_t, time_sec=b_time_t, cfg=b_cfg
                )
                r_mot2 = m_bon_t if (m_tgt_t is not None and a2 == m_tgt_t) else 0.0
                bucket.append(
                    (
                        beam_scores[bi] + float(lp_tau[a2]) + r_bio2 + r_mot2,
                        bi,
                        beam_first_act[bi],
                        a2,
                        nb2,
                    )
                )

        surv_parent: list[int] = []
        nxt_orig_b: list[int] = []
        nxt_scores: list[float] = []
        nxt_first_act: list[int] = []
        nxt_prev_tok: list[int] = []
        nxt_gen: list[list[int]] = []
        nxt_consec_du: list[list[int]] = []
        nxt_holding: list[np.ndarray] = []
        nxt_last_active: list[np.ndarray] = []
        nxt_has_active: list[np.ndarray] = []
        nxt_foot: list[hold_state.FootStanceState] = []
        nxt_rc: list[sampling.NoteKindRateController | None] = []
        nxt_bio: list[playability.BioMechState | None] = []

        for orig_b, entries in per_chart_cands.items():
            k_b, mbr_b = chart_cfg[orig_b]
            end_t_b = chart_end_t[orig_b]
            entries.sort(key=lambda item: (-item[0], item[2], item[3]))
            cap = k_b * 2 if (mbr_b and tau < end_t_b) else k_b
            kept = entries[:cap]
            if tau == end_t_b:
                finished_beams[orig_b] = [(sc, fa) for sc, _, fa, _, _ in kept]
                continue
            ch = prep.ref_charts[orig_b]
            b_beat = float(ch.beats[tau])
            b_time = float(ch.times_sec[tau])
            for sc, p_bi, fa, a2, nb2 in kept:
                nh, nlb, nha, nfs, rc_c = hold_lookahead_state.advance_beam_step_state(
                    beam_holding[p_bi],
                    beam_last_active[p_bi],
                    beam_has_active[p_bi],
                    beam_foot[p_bi],
                    beam_rc[p_bi],
                    action=a2,
                    beat=b_beat,
                    time_sec=b_time,
                )
                surv_parent.append(p_bi)
                nxt_orig_b.append(orig_b)
                nxt_scores.append(sc)
                nxt_first_act.append(fa)
                nxt_prev_tok.append(a2)
                nxt_gen.append(beam_gen[p_bi] + [a2])
                nxt_consec_du.append(
                    beam_consec_du[p_bi]
                    + [motif.update_consec_du(beam_consec_du[p_bi][-1], a2)]
                )
                nxt_holding.append(nh)
                nxt_last_active.append(nlb)
                nxt_has_active.append(nha)
                nxt_foot.append(nfs)
                nxt_rc.append(rc_c)
                nxt_bio.append(nb2)

        if not surv_parent:
            break
        if len(surv_parent) == len(beam_orig_b) and surv_parent == list(
            range(len(beam_orig_b))
        ):
            # Exact identity survival: reuse dynamic beam caches with zero copies.
            beam_caches, beam_meta_hidden = next_caches, next_meta_h
        else:
            same_song = len(surv_parent) == len(beam_orig_b) and all(
                beam_orig_b[p] == beam_orig_b[i] for i, p in enumerate(surv_parent)
            )
            beam_caches, beam_meta_hidden = (
                hold_lookahead_runner_pool.gather_lookahead_active_caches(
                    prep.member_prepared,
                    next_caches,
                    next_meta_h,
                    surv_parent,
                    n_prev=len(beam_orig_b),
                    active_runners=active_runners,
                    device=device,
                    member_indices=member_indices,
                    step_idx=tau,
                    skip_song_tensors=same_song,
                )
            )
            del next_caches, next_meta_h
        beam_orig_b = nxt_orig_b
        beam_scores = nxt_scores
        beam_first_act = nxt_first_act
        beam_prev_tok = nxt_prev_tok
        beam_gen = nxt_gen
        beam_consec_du = nxt_consec_du
        beam_holding = nxt_holding
        beam_last_active = nxt_last_active
        beam_has_active = nxt_has_active
        beam_foot = nxt_foot
        beam_rc = nxt_rc
        beam_bio = nxt_bio

    del beam_caches, beam_meta_hidden
    decisions: dict[int, int] = {}
    for b, _, _, mbr_b, _, _, _, cand_0, _ in trig_specs:
        pairs = finished_beams[b]
        scs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        fas = np.asarray([p[1] for p in pairs], dtype=np.int64)
        decisions[b] = hold_lookahead_core.aggregate_mbr_or_map(
            scs, fas, cand_0, use_marginal=mbr_b
        )
    return decisions


def resolve_batched_lookahead_choices(
    prep: ensemble_prepare.EnsembleBatchPrep,
    t: int,
    *,
    ens_logits_np: np.ndarray,
    active_mask: np.ndarray,
    is_last_arr: np.ndarray,
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    generated_lists: Sequence[list[int]],
    consec_du_hists: Sequence[list[int]],
    holding_mat: np.ndarray,
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray,
    meta_hidden_next: torch.Tensor | None,
    weights: Sequence[float],
    weights_t: torch.Tensor,
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    need_crossed_mask: bool,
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
    facing_states: Sequence[playability.BioMechState] | None = None,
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
    source_caches: Sequence[dict[str, Any]] | None = None,
    row_decoding: Sequence[dict[str, Any] | None] | None = None,
    beam_config: hold_lookahead_biomech.LookaheadBeamConfig | None = None,
) -> dict[int, int]:
    """Evaluate triggered charts' ``H``-step ``K``-beam lookahead in batches.

    Returns a mapping ``{chart_row_idx: chosen_arrow_code}`` for charts that
    triggered lookahead at step ``t``; non-triggered charts are omitted.
    """
    real_b_cnt = prep.real_b_cnt
    default_top_m = hold_lookahead_state.validate_hold_lookahead_top_m(
        hold_lookahead_top_m
    )
    trig_by_top_m: dict[
        int,
        list[
            tuple[
                int,
                int,
                int,
                bool,
                float,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                hold_lookahead_biomech.LookaheadBeamConfig,
            ]
        ],
    ] = {}
    for b in range(real_b_cnt):
        if not active_mask[b] or bool(is_last_arr[b]):
            continue
        rd = row_decoding[b] if row_decoding is not None else None
        h_b = (
            int(rd.get("hold_lookahead", hold_lookahead))
            if rd is not None
            else hold_lookahead
        )
        k_b = int(rd.get("mbr_beam", mbr_beam)) if rd is not None else mbr_beam
        if h_b <= 0 or k_b <= 1:
            continue
        mbr_b = (
            bool(rd.get("mbr_use_marginal", mbr_use_marginal))
            if rd is not None
            else mbr_use_marginal
        )
        gate_b = (
            float(rd.get("hold_lookahead_margin", hold_lookahead_margin))
            if rd is not None
            else hold_lookahead_margin
        )
        top_m_b = hold_lookahead_state.validate_hold_lookahead_top_m(
            int(rd.get("hold_lookahead_top_m", default_top_m))
            if rd is not None
            else default_top_m
        )
        diverse_b = (
            bool(rd.get("diverse_hold_states", diverse_hold_states))
            if rd is not None
            else diverse_hold_states
        )
        h_b, k_b, gate_b, _ = sampling.validate_hold_lookahead_options(
            h_b,
            k_b,
            hold_lookahead_margin=gate_b,
            mbr_mode="mbr" if mbr_b else "map",
        )
        (
            r_hb,
            r_rep,
            r_hc,
            r_cr,
            r_ds,
            r_a,
            r_c,
            r_nk,
            r_jg,
            r_hea,
            r_hec,
            r_ja,
            r_jc,
            r_sp,
        ) = hold_lookahead_state.beam_row_decoding_params(
            rd,
            hold_start_bias=hold_start_bias,
            repetition_penalty_base=repetition_penalty_base,
            hold_chain_penalty=hold_chain_penalty,
            crossover_penalty=crossover_penalty,
            doublestep_penalty=doublestep_penalty,
            s1_hold_prior_alpha=s1_hold_prior_alpha,
            s1_hold_prior_center=s1_hold_prior_center,
            note_kind_temperature=note_kind_temperature,
            s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
            s1_hold_end_alpha=s1_hold_end_alpha,
            s1_hold_end_center=s1_hold_end_center,
            s1_jump_prior_alpha=s1_jump_prior_alpha,
            s1_jump_prior_center=s1_jump_prior_center,
            streak_penalty=streak_penalty,
        )
        b_cfg = hold_lookahead_biomech.resolve_row_beam_config(rd, beam_config)
        r_et = (
            float(rd.get("extreme_twist_penalty", extreme_twist_penalty))
            if rd is not None
            else extreme_twist_penalty
        )
        r_pw = (
            float(rd.get("s2a_kind_pool_weight", s2a_kind_pool_weight))
            if rd is not None
            else s2a_kind_pool_weight
        )
        r_pm = (
            str(rd.get("s2a_kind_pool_mode", s2a_kind_pool_mode))
            if rd is not None
            else s2a_kind_pool_mode
        )
        r_fg, r_fj_ms = hold_lookahead_state.beam_row_guard_overrides(rd)
        r_fj, r_fjo = hold_lookahead_state.beam_row_fast_transition_overrides(rd)
        r_trill = hold_lookahead_state.beam_row_trill_penalty_override(rd)
        r_cycle = hold_lookahead_state.beam_row_cycle_penalty_override(rd)
        r_s2a_jmp = hold_lookahead_state.beam_row_s2a_jump_logodds_override(rd)
        r_drum_rep = hold_lookahead_state.beam_row_drum_repeat_override(rd)
        raw_box: list[np.ndarray] | None = [] if b_cfg.uses_raw_log_probs else None
        ch = prep.ref_charts[b]
        lp_0, leg_0 = hold_lookahead_state.score_chart_step_logprobs(
            ens_logits_np[b],
            chart=ch,
            t_idx=t,
            n_steps=int(prep.n_steps_arr[b]),
            generated=generated_lists[b],
            holding=holding_mat[b],
            foot_state=foot_states[b],
            rate_ctrl=rate_ctrls[b],
            hold_start_bias=r_hb,
            enforce_validity=enforce_validity,
            repetition_penalty_base=r_rep,
            hold_chain_penalty=r_hc,
            crossover_penalty=r_cr,
            doublestep_penalty=r_ds,
            extreme_twist_penalty=r_et,
            facing_state=(
                facing_states[b]
                if facing_states is not None
                else (
                    hold_lookahead_biomech.build_initial_biomech_state(
                        generated_lists[b], ch.beats, ch.times_sec
                    )
                    if r_et > 0.0
                    else None
                )
            ),
            s1_hold_prior_alpha=r_a,
            s1_hold_prior_center=r_c,
            note_kind_temperature=b_cfg.resolve_beam_t_nk(r_nk),
            s1_hold_prior_jump_guard=r_jg,
            s1_hold_end_alpha=r_hea,
            s1_hold_end_center=r_hec,
            s1_jump_prior_alpha=r_ja,
            s1_jump_prior_center=r_jc,
            s2a_kind_pool_weight=r_pw,
            s2a_kind_pool_mode=r_pm,
            streak_penalty=r_sp,
            fourgram_rep_penalty=r_fg,
            fast_jack_penalty=r_fj,
            fast_jump_overlap_penalty=r_fjo,
            fast_jack_max_ms=r_fj_ms,
            trill_penalty=r_trill,
            cycle_penalty=r_cycle,
            s2a_jump_logodds_beta=r_s2a_jmp,
            drum_repeat_override=r_drum_rep,
            precomputed_legal_mask=legal_np[b] if enforce_validity else None,
            precomputed_crossed_mask=crossed_full_np[b],
            raw_out=raw_box,
        )
        lp_raw_0 = raw_box[0] if raw_box is not None else None
        hb_0 = hold_lookahead_core.hold_bits_from_array(holding_mat[b])
        cand_0 = hold_lookahead_core.select_lookahead_candidates(
            lp_0,
            leg_0,
            hb_0,
            beam_width=k_b,
            diverse_hold_states=diverse_b,
            diverse_kinds=b_cfg.diverse_kinds,
            raw_log_probs=lp_raw_0,
            diverse_kind_min_prob=b_cfg.diverse_kind_min_prob,
        )
        if hold_lookahead_core.should_trigger_lookahead(
            lp_0,
            cand_0,
            hb_0,
            is_last_step=False,
            margin_gate=gate_b,
            trigger_kinds=b_cfg.trigger_kinds,
            raw_log_probs=lp_raw_0,
            jump_trigger_range=(b_cfg.jump_trigger_lo, b_cfg.jump_trigger_hi),
        ):
            trig_by_top_m.setdefault(top_m_b, []).append(
                (b, h_b, k_b, mbr_b, gate_b, lp_0, leg_0, cand_0, b_cfg)
            )

    if not trig_by_top_m:
        return {}

    eff_source_caches = (
        list(source_caches)
        if source_caches is not None
        else [mp["dyn_cache"] for mp in prep.member_prepared]
    )
    decisions: dict[int, int] = {}
    for top_m_g, grp_specs in trig_by_top_m.items():
        eff_members = (
            min(int(top_m_g), len(weights)) if int(top_m_g) > 0 else len(weights)
        )
        max_active_beams = _resolve_max_active_beams(
            device,
            step_idx=t,
            n_members=max(1, eff_members),
        )
        for spec_chunk in _chunk_trig_specs_by_beam_budget(grp_specs, max_active_beams):
            decisions.update(
                _resolve_trig_group_choices(
                    prep,
                    t,
                    trig_specs=spec_chunk,
                    top_m_val=top_m_g,
                    source_caches=eff_source_caches,
                    rate_ctrls=rate_ctrls,
                    generated_lists=generated_lists,
                    consec_du_hists=consec_du_hists,
                    holding_mat=holding_mat,
                    last_active_mat=last_active_mat,
                    has_active_mat=has_active_mat,
                    foot_states=foot_states,
                    meta_hidden_next=meta_hidden_next,
                    weights=weights,
                    weights_t=weights_t,
                    blend_mode=blend_mode,
                    meta_stacker=meta_stacker,
                    device=device,
                    need_crossed_mask=need_crossed_mask,
                    hold_start_bias=hold_start_bias,
                    enforce_validity=enforce_validity,
                    repetition_penalty_base=repetition_penalty_base,
                    hold_chain_penalty=hold_chain_penalty,
                    crossover_penalty=crossover_penalty,
                    doublestep_penalty=doublestep_penalty,
                    extreme_twist_penalty=extreme_twist_penalty,
                    facing_states=facing_states,
                    s1_hold_prior_alpha=s1_hold_prior_alpha,
                    s1_hold_prior_center=s1_hold_prior_center,
                    note_kind_temperature=note_kind_temperature,
                    s1_hold_prior_jump_guard=s1_hold_prior_jump_guard,
                    s1_hold_end_alpha=s1_hold_end_alpha,
                    s1_hold_end_center=s1_hold_end_center,
                    s1_jump_prior_alpha=s1_jump_prior_alpha,
                    s1_jump_prior_center=s1_jump_prior_center,
                    s2a_kind_pool_weight=s2a_kind_pool_weight,
                    s2a_kind_pool_mode=s2a_kind_pool_mode,
                    streak_penalty=streak_penalty,
                    row_decoding=row_decoding,
                )
            )
    return decisions
