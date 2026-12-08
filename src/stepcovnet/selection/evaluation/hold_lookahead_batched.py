"""Batched autoregressive hold-state lookahead resolver across active charts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

import numpy as np
import torch

from stepcovnet import runtime
from stepcovnet.selection import constants, hold_state, motif
from stepcovnet.selection import meta_stacker as meta_stacker_mod
from stepcovnet.selection.evaluation import (
    ensemble_prepare,
    hold_lookahead_core,
    hold_lookahead_state,
    sampling,
)


def _step_batched_beam_ensemble_logits(
    prep: ensemble_prepare.EnsembleBatchPrep,
    tau: int,
    *,
    beam_orig_b: list[int],
    beam_prev_tok: list[int],
    beam_gen: list[list[int]],
    beam_consec_du: list[list[int]],
    beam_holding: list[np.ndarray],
    beam_last_active: list[np.ndarray],
    beam_has_active: list[np.ndarray],
    beam_foot: list[hold_state.FootStanceState],
    beam_caches: list[dict[str, Any]],
    beam_meta_hidden: torch.Tensor | None,
    weights: Sequence[float],
    weights_t: torch.Tensor,
    blend_mode: str,
    meta_stacker: meta_stacker_mod.CausalEnsembleMetaStacker | None,
    device: torch.device,
    need_crossed_mask: bool,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, list[dict[str, Any]], torch.Tensor | None
]:
    """Run one batched forward pass across ``len(beam_orig_b)`` lookahead beams."""
    n_beams = len(beam_orig_b)
    prev_tok_np = np.asarray(beam_prev_tok, dtype=np.int64).reshape(n_beams, 1)
    prev_tok_t = torch.from_numpy(prev_tok_np).to(device)

    aux_t_by_grp: list[torch.Tensor] = []
    for grp in prep.aux_groups:
        adim = int(grp["aux_step_np"].shape[2])
        aux_np = np.zeros((n_beams, 1, adim), dtype=np.float32)
        aux_bases_b = grp["aux_bases_b"]
        hold_sl = grp["hold_sl"]
        rec_sl = grp["rec_sl"]
        mot_sl = grp["mot_sl"]
        foot_sl = grp["foot_sl"]
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        mot_ver = grp["motif_version"]
        for bi, orig_b in enumerate(beam_orig_b):
            row = aux_np[bi, 0]
            row[:] = aux_bases_b[orig_b][tau]
            if hold_sl is not None:
                row[hold_sl[0] : hold_sl[1]] = beam_holding[bi]
            if rec_sl is not None:
                row[rec_sl[0] : rec_sl[1]] = hold_state.panel_recency_features(
                    beam_last_active[bi],
                    beam_has_active[bi],
                    float(prep.beats_pad[orig_b, tau]),
                )
            if mot_sl is not None:
                m_idx = m_idxs[orig_b]
                if m_idx is not None:
                    row[mot_sl[0] : mot_sl[1]] = motif.motif_features_for_step(
                        tau,
                        beam_gen[bi],
                        m_idx,
                        min_sim=mot_sim,
                        version=mot_ver,
                    )
            if foot_sl is not None:
                row[foot_sl[0] : foot_sl[1]] = hold_state.foot_stance_features(
                    beam_foot[bi]
                )
        aux_t_by_grp.append(
            torch.from_numpy(aux_np).to(device=device, dtype=prep.act_dtype)
        )

    v3_t_by_grp: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    for grp in prep.v3_groups:
        slots = int(grp["cf_np"].shape[2])
        cdim = int(grp["cf_np"].shape[3])
        cf_np = np.zeros((n_beams, 1, slots, cdim), dtype=np.float32)
        ct_np = np.zeros((n_beams, 1, slots, 4), dtype=np.int64)
        cv_np = np.zeros((n_beams, 1, slots), dtype=bool)
        m_idxs = grp["motif_idxs"]
        mot_sim = grp["motif_min_sim"]
        use_pc = grp["use_prev_cont"]
        use_rc = grp["use_rhythm_context"]
        for bi, orig_b in enumerate(beam_orig_b):
            m_idx = m_idxs[orig_b]
            if m_idx is not None:
                motif.motif_v3_candidates_for_step(
                    tau,
                    beam_gen[bi],
                    m_idx,
                    min_sim=mot_sim,
                    include_prev_cont=use_pc,
                    include_rhythm_context=use_rc,
                    beats=prep.ref_charts[orig_b].beats,
                    consec_du=beam_consec_du[bi],
                    out_feats=cf_np[bi, 0],
                    out_targets=ct_np[bi, 0],
                    out_valid=cv_np[bi, 0],
                )
        v3_t_by_grp.append(
            (
                torch.from_numpy(cf_np).to(device=device, dtype=prep.act_dtype),
                torch.from_numpy(ct_np).to(device),
                torch.from_numpy(cv_np).to(device),
            )
        )

    m_cnt = len(prep.member_prepared)
    logits_stack = torch.empty(
        (n_beams, m_cnt, constants.N_ARROW_CLASSES), device=device, dtype=torch.float32
    )
    next_caches: list[dict[str, Any]] = []
    for mi, mp in enumerate(prep.member_prepared):
        aux_t = aux_t_by_grp[prep.member_aux_gidx[mi]]
        vg_idx = prep.member_v3_gidx[mi]
        skw: dict[str, Any] = {"step_idx": tau}
        if vg_idx is not None:
            cf_t, ct_t, cv_t = v3_t_by_grp[vg_idx]
            skw["motif_cand_feats"] = cf_t
            skw["motif_cand_targets"] = ct_t
            skw["motif_cand_valid"] = cv_t
        with runtime.autocast_context(device, prep.amp_dtype):
            out, nxt_c = cast(Any, mp["model"]).forward_step(
                prev_tok_t, aux_t, beam_caches[mi], **skw
            )
        next_caches.append(nxt_c)
        out_l = out["logits"]
        step_l = out_l[:, -1] if out_l.ndim == 3 else out_l
        logits_stack[:, mi, :].copy_(
            step_l if step_l.dtype == torch.float32 else step_l.float()
        )

    legal_np = np.ones((n_beams, constants.N_ARROW_CLASSES), dtype=bool)
    crossed_np = np.zeros((n_beams, constants.N_ARROW_CLASSES), dtype=np.float32)
    is_last_tau = np.zeros((n_beams,), dtype=bool)
    holding_tau = np.stack(beam_holding, axis=0)
    for bi, orig_b in enumerate(beam_orig_b):
        is_last_b = tau == int(prep.n_steps_arr[orig_b]) - 1
        is_last_tau[bi] = is_last_b
        hold_state.fill_valid_action_mask(
            legal_np[bi], holding_tau[bi], is_last_step=is_last_b
        )
        if meta_stacker is not None or need_crossed_mask:
            meta_stacker_mod.fill_step_crossed_row(
                crossed_np[bi],
                beam_foot[bi],
                float(prep.beats_pad[orig_b, tau]),
                float(prep.times_pad[orig_b, tau]),
            )

    next_meta_hidden = beam_meta_hidden
    if meta_stacker is not None:
        orig_arr = np.asarray(beam_orig_b, dtype=np.int64)
        n_steps_b = prep.n_steps_arr[orig_arr]
        denom_b = np.maximum(1, n_steps_b - 1).astype(np.float32)
        progress_arr = np.where(n_steps_b > 1, float(tau) / denom_b, 0.0).astype(
            np.float32
        )
        tail_np = np.zeros((n_beams, int(prep.cpu_tail_np.shape[1])), dtype=np.float32)
        tail_np[:, 0] = progress_arr
        tail_np[:, 1] = prep.db_prev_norm_pad[orig_arr, tau]
        tail_np[:, 2] = prep.db_next_norm_pad[orig_arr, tau]
        tail_np[:, 3 : 3 + constants.N_PANELS] = holding_tau
        tail_np[:, 3 + constants.N_PANELS :] = prep.diff_onehot[orig_arr]
        ens_logits_t, next_meta_hidden = meta_stacker.refine_step_logits_batched(
            logits_stack,
            weights=weights,
            holding=holding_tau,
            is_last_step=is_last_tau,
            progress=progress_arr,
            delta_beat_prev=prep.db_prev_pad[orig_arr, tau],
            delta_beat_next=prep.db_next_pad[orig_arr, tau],
            diff_onehot=prep.diff_onehot[orig_arr],
            foot_states=beam_foot,
            step_beats=prep.beats_pad[orig_arr, tau],
            step_times_sec=prep.times_pad[orig_arr, tau],
            hidden=beam_meta_hidden,
            precomputed_legal_np=legal_np,
            precomputed_crossed_np=crossed_np,
            precomputed_tail_np=tail_np,
        )
    elif blend_mode == "logits":
        ens_logits_t = torch.sum(logits_stack * weights_t, dim=1)
    else:
        probs_m = torch.softmax(logits_stack, dim=-1)
        blended_p = torch.sum(probs_m * weights_t, dim=1).clamp(min=1e-12)
        ens_logits_t = torch.log(blended_p)

    return (
        ens_logits_t.float().detach().cpu().numpy(),
        legal_np,
        crossed_np,
        next_caches,
        next_meta_hidden,
    )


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
    s1_hold_prior_alpha: float,
    s1_hold_prior_center: float,
    note_kind_temperature: float,
    s1_hold_prior_jump_guard: str = sampling.DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    s1_hold_end_alpha: float = sampling.DEFAULT_S1_HOLD_END_ALPHA,
    s1_hold_end_center: float = sampling.DEFAULT_S1_HOLD_END_CENTER,
    row_decoding: Sequence[dict[str, Any] | None] | None = None,
) -> dict[int, int]:
    """Evaluate triggered charts' ``H``-step ``K``-beam lookahead in batches.

    Returns a mapping ``{chart_row_idx: chosen_arrow_code}`` for charts that
    triggered lookahead at step ``t``; non-triggered charts are omitted.
    """
    real_b_cnt = prep.real_b_cnt
    trig_specs: list[tuple[int, int, int, bool, float, np.ndarray, np.ndarray]] = []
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
        h_b, k_b, gate_b, _ = sampling.validate_hold_lookahead_options(
            h_b,
            k_b,
            hold_lookahead_margin=gate_b,
            mbr_mode="mbr" if mbr_b else "map",
        )
        r_hb, r_rep, r_hc, r_cr, r_ds, r_a, r_c, r_nk, r_jg, r_hea, r_hec = (
            hold_lookahead_state.beam_row_decoding_params(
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
            )
        )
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
            s1_hold_prior_alpha=r_a,
            s1_hold_prior_center=r_c,
            note_kind_temperature=r_nk,
            s1_hold_prior_jump_guard=r_jg,
            s1_hold_end_alpha=r_hea,
            s1_hold_end_center=r_hec,
            precomputed_legal_mask=legal_np[b] if enforce_validity else None,
            precomputed_crossed_mask=crossed_full_np[b],
        )
        hb_0 = hold_lookahead_core.hold_bits_from_array(holding_mat[b])
        cand_0 = hold_lookahead_core.select_lookahead_candidates(
            lp_0,
            leg_0,
            hb_0,
            beam_width=k_b,
            diverse_hold_states=diverse_hold_states,
        )
        if hold_lookahead_core.should_trigger_lookahead(
            lp_0,
            cand_0,
            hb_0,
            is_last_step=False,
            margin_gate=gate_b,
        ):
            trig_specs.append((b, h_b, k_b, mbr_b, gate_b, lp_0, cand_0))

    if not trig_specs:
        return {}

    chart_root_cands: dict[int, np.ndarray] = {}
    chart_end_t: dict[int, int] = {}
    chart_cfg: dict[int, tuple[int, bool]] = {}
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

    max_end_t = t
    for b, h_b, k_b, mbr_b, _gate_b, lp_0, cand_0 in trig_specs:
        ch = prep.ref_charts[b]
        n_b = int(prep.n_steps_arr[b])
        end_t_b = min(n_b - 1, t + h_b)
        max_end_t = max(max_end_t, end_t_b)
        chart_root_cands[b] = cand_0
        chart_end_t[b] = end_t_b
        chart_cfg[b] = (k_b, mbr_b)
        b_beat = float(ch.beats[t])
        b_time = float(ch.times_sec[t])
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
            beam_orig_b.append(b)
            beam_scores.append(float(lp_0[a_i]))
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

    beam_caches, beam_meta_hidden = hold_lookahead_state.gather_beam_caches_and_meta(
        prep.member_prepared,
        [mp["dyn_cache"] for mp in prep.member_prepared],
        meta_hidden_next,
        beam_orig_b,
        device=device,
    )

    finished_beams: dict[int, list[tuple[float, int]]] = {}
    for tau in range(t + 1, max_end_t + 1):
        act_indices = [
            bi for bi, ob in enumerate(beam_orig_b) if tau <= chart_end_t[ob]
        ]
        if not act_indices:
            break
        if len(act_indices) < len(beam_orig_b):
            beam_caches, beam_meta_hidden = (
                hold_lookahead_state.gather_beam_caches_and_meta(
                    prep.member_prepared,
                    beam_caches,
                    beam_meta_hidden,
                    act_indices,
                    device=device,
                )
            )
            beam_orig_b = [beam_orig_b[i] for i in act_indices]
            beam_scores = [beam_scores[i] for i in act_indices]
            beam_first_act = [beam_first_act[i] for i in act_indices]
            beam_prev_tok = [beam_prev_tok[i] for i in act_indices]
            beam_gen = [beam_gen[i] for i in act_indices]
            beam_consec_du = [beam_consec_du[i] for i in act_indices]
            beam_holding = [beam_holding[i] for i in act_indices]
            beam_last_active = [beam_last_active[i] for i in act_indices]
            beam_has_active = [beam_has_active[i] for i in act_indices]
            beam_foot = [beam_foot[i] for i in act_indices]
            beam_rc = [beam_rc[i] for i in act_indices]

        logits_tau, legal_tau, crossed_tau, next_caches, next_meta_h = (
            _step_batched_beam_ensemble_logits(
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
            )
        )

        # Group expanded candidates by orig_b, prune per chart.
        per_chart_cands: dict[int, list[tuple[float, int, int, int]]] = {}
        for bi, orig_b in enumerate(beam_orig_b):
            rd = row_decoding[orig_b] if row_decoding is not None else None
            r_hb, r_rep, r_hc, r_cr, r_ds, r_a, r_c, r_nk, r_jg, r_hea, r_hec = (
                hold_lookahead_state.beam_row_decoding_params(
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
                )
            )
            ch = prep.ref_charts[orig_b]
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
                s1_hold_prior_alpha=r_a,
                s1_hold_prior_center=r_c,
                note_kind_temperature=r_nk,
                s1_hold_prior_jump_guard=r_jg,
                s1_hold_end_alpha=r_hea,
                s1_hold_end_center=r_hec,
                precomputed_legal_mask=legal_tau[bi] if enforce_validity else None,
                precomputed_crossed_mask=crossed_tau[bi],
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
            bucket = per_chart_cands.setdefault(orig_b, [])
            for a2_np in c_tau:
                a2 = int(a2_np)
                bucket.append(
                    (beam_scores[bi] + float(lp_tau[a2]), bi, beam_first_act[bi], a2)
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

        for orig_b, entries in per_chart_cands.items():
            k_b, mbr_b = chart_cfg[orig_b]
            end_t_b = chart_end_t[orig_b]
            entries.sort(key=lambda item: -item[0])
            cap = k_b * 2 if (mbr_b and tau < end_t_b) else k_b
            kept = entries[:cap]
            if tau == end_t_b:
                finished_beams[orig_b] = [(sc, fa) for sc, _, fa, _ in kept]
                continue
            ch = prep.ref_charts[orig_b]
            b_beat = float(ch.beats[tau])
            b_time = float(ch.times_sec[tau])
            for sc, p_bi, fa, a2 in kept:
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

        if not surv_parent:
            break
        beam_caches, beam_meta_hidden = (
            hold_lookahead_state.gather_beam_caches_and_meta(
                prep.member_prepared,
                next_caches,
                next_meta_h,
                surv_parent,
                device=device,
            )
        )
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

    decisions: dict[int, int] = {}
    for b, _, _, mbr_b, _, _, cand_0 in trig_specs:
        pairs = finished_beams.get(b, [])
        if not pairs:
            decisions[b] = int(cand_0[0])
            continue
        scs = np.asarray([p[0] for p in pairs], dtype=np.float64)
        fas = np.asarray([p[1] for p in pairs], dtype=np.int64)
        decisions[b] = hold_lookahead_core.aggregate_mbr_or_map(
            scs, fas, cand_0, use_marginal=mbr_b
        )
    return decisions
