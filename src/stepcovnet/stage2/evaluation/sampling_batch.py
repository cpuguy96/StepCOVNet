"""Vectorized batch nucleus sampling and O(1) ensemble step advancement."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from stepcovnet.stage2 import constants, hold_state, motif, playability
from stepcovnet.stage2.evaluation import (
    sampling,
    sampling_batch_scoring,
    sampling_batch_state,
)

BatchStepTracker = sampling_batch_state.BatchStepTracker
fill_valid_action_masks_batched = sampling_batch_state.fill_valid_action_masks_batched
panel_recency_features_batched = sampling_batch_state.panel_recency_features_batched
apply_rep_penalty_row_inplace = sampling_batch_scoring.apply_rep_penalty_row_inplace
score_step_logits_batched = sampling_batch_scoring.score_step_logits_batched

_NOTE_KIND_CLASS_ARRAYS: tuple[np.ndarray, ...] = tuple(
    np.asarray(idx, dtype=np.int64) for idx in constants.NOTE_KIND_CLASS_INDICES
)


def sample_from_logits_batched(
    logits: np.ndarray,
    rngs: Sequence[np.random.Generator],
    *,
    greedy: np.ndarray,
    temperature: np.ndarray,
    top_p: np.ndarray,
    kind_preserving_top_p: np.ndarray,
    note_kind_temperature: np.ndarray,
) -> np.ndarray:
    """Vectorized batch equivalent of :func:`sampling.sample_from_logits`."""
    b_s = int(logits.shape[0])
    out = np.empty((b_s,), dtype=np.int64)
    if b_s == 0:
        return out

    t_nk_vals = np.array(
        [
            sampling.validate_note_kind_temperature(float(v))
            for v in note_kind_temperature
        ],
        dtype=np.float64,
    )
    greedy_mask = greedy | (temperature <= 0.0)
    if bool(np.any(greedy_mask)):
        out[greedy_mask] = np.argmax(logits[greedy_mask], axis=-1)

    stoch_idx = np.flatnonzero(~greedy_mask)
    if stoch_idx.size == 0:
        return out

    l_sub = logits[stoch_idx]
    l64 = l_sub.astype(np.float64)
    inv = l_sub <= -1e8
    raw_probs = np.exp(l64 - np.max(l64, axis=-1, keepdims=True))
    raw_probs[~np.isfinite(raw_probs) | inv] = 0.0
    raw_total = np.sum(raw_probs, axis=-1)
    raw_ok = np.isfinite(raw_total) & (raw_total > 0.0)

    temps = temperature[stoch_idx].astype(np.float64)
    is_t1 = np.abs(temps - 1.0) <= 1e-12
    probs = np.empty_like(raw_probs)
    probs_ok = np.zeros((stoch_idx.size,), dtype=bool)
    if bool(np.any(is_t1)):
        probs_ok[is_t1] = raw_ok[is_t1]
        probs[is_t1] = (
            raw_probs[is_t1] / np.where(raw_ok[is_t1], raw_total[is_t1], 1.0)[:, None]
        )
    if bool(np.any(~is_t1)):
        nt1 = ~is_t1
        sc = l64[nt1] / temps[nt1, None]
        p_nt1 = np.exp(sc - np.max(sc, axis=-1, keepdims=True))
        p_nt1[~np.isfinite(p_nt1) | inv[nt1]] = 0.0
        tot_nt1 = np.sum(p_nt1, axis=-1)
        ok_nt1 = np.isfinite(tot_nt1) & (tot_nt1 > 0.0)
        probs_ok[nt1] = ok_nt1
        probs[nt1] = p_nt1 / np.where(ok_nt1, tot_nt1, 1.0)[:, None]

    if bool(np.any(~probs_ok)):
        out[stoch_idx[~probs_ok]] = np.argmax(l_sub[~probs_ok], axis=-1)

    good_pos = np.flatnonzero(probs_ok)
    if good_pos.size == 0:
        return out

    kind_src = np.where(
        (raw_ok & (~is_t1))[:, None],
        raw_probs / np.where(raw_ok, raw_total, 1.0)[:, None],
        probs,
    )
    tp_sub = top_p[stoch_idx].astype(np.float64)
    kp_sub = kind_preserving_top_p[stoch_idx] & (tp_sub > 0.0)
    t_nk_sub = t_nk_vals[stoch_idx]

    handled = np.zeros((stoch_idx.size,), dtype=bool)
    kp_pos = good_pos[kp_sub[good_pos]]
    if kp_pos.size > 0:
        kind_probs = kind_src[kp_pos] @ sampling.NOTE_KIND_MASK_MAT.T
        kp_tnk = t_nk_sub[kp_pos]
        need_scale = np.abs(kp_tnk - 1.0) > 1e-12
        if bool(np.any(need_scale)):
            k_sc = kind_probs[need_scale]
            pos = k_sc > 0.0
            has_pos = np.any(pos, axis=-1)
            log_k = np.where(
                pos,
                np.log(np.where(pos, k_sc, 1.0)) / kp_tnk[need_scale, None],
                -np.inf,
            )
            max_lk = np.where(
                has_pos, np.max(np.where(pos, log_k, -np.inf), axis=-1), 0.0
            )
            kind_probs[need_scale] = np.where(
                has_pos[:, None],
                np.where(pos, np.exp(log_k - max_lk[:, None]), 0.0),
                k_sc,
            )

        k_tot = np.sum(kind_probs, axis=-1)
        k_ok = np.isfinite(k_tot) & (k_tot > 0.0)
        kp_ok_idx = kp_pos[k_ok]
        if kp_ok_idx.size > 0:
            u_k = np.array(
                [rngs[int(stoch_idx[j])].random() for j in kp_ok_idx], dtype=np.float64
            )
            kcdf = np.cumsum(kind_probs[k_ok] / k_tot[k_ok, None], axis=-1)
            kcdf /= kcdf[:, -1:]
            chosen_k = np.minimum(np.sum(kcdf <= u_k[:, None], axis=-1), 4)

            for k_val in range(constants.N_NOTE_KINDS):
                sel = np.flatnonzero(chosen_k == k_val)
                if sel.size == 0:
                    continue
                row_j = kp_ok_idx[sel]
                c_idx = _NOTE_KIND_CLASS_ARRAYS[k_val]
                sub_p = probs[row_j][:, c_idx]
                sub_tot = np.sum(sub_p, axis=-1)
                sub_ok = np.isfinite(sub_tot) & (sub_tot > 0.0)
                if not bool(np.any(sub_ok)):
                    continue
                valid_j = row_j[sub_ok]
                sub_norm = sub_p[sub_ok] / sub_tot[sub_ok, None]
                u_t = np.array(
                    [rngs[int(stoch_idx[j])].random() for j in valid_j],
                    dtype=np.float64,
                )
                tp_k = tp_sub[valid_j]
                top1_mask = tp_k >= 1.0
                if bool(np.any(~top1_mask)):
                    j_tp = valid_j[~top1_mask]
                    order = np.argsort(sub_norm[~top1_mask], axis=-1)[:, ::-1]
                    sorted_s = np.take_along_axis(sub_norm[~top1_mask], order, axis=-1)
                    cum = np.cumsum(sorted_s, axis=-1)
                    keep = np.ones_like(sorted_s, dtype=bool)
                    keep[:, 1:] = cum[:, :-1] < tp_k[~top1_mask, None]
                    tcdf = np.cumsum(np.where(keep, sorted_s, 0.0), axis=-1)
                    tcdf /= tcdf[:, -1:]
                    pos_idx = np.minimum(
                        np.sum(tcdf <= u_t[~top1_mask, None], axis=-1),
                        c_idx.shape[0] - 1,
                    )
                    out[stoch_idx[j_tp]] = c_idx[order[np.arange(j_tp.size), pos_idx]]
                    handled[j_tp] = True
                if bool(np.any(top1_mask)):
                    j_full = valid_j[top1_mask]
                    tcdf = np.cumsum(sub_norm[top1_mask], axis=-1)
                    tcdf /= tcdf[:, -1:]
                    pos_idx = np.minimum(
                        np.sum(tcdf <= u_t[top1_mask, None], axis=-1),
                        c_idx.shape[0] - 1,
                    )
                    out[stoch_idx[j_full]] = c_idx[pos_idx]
                    handled[j_full] = True

    for j in good_pos[~handled[good_pos]].tolist():
        b = int(stoch_idx[j])
        p_row = probs[j]
        t_nk = float(t_nk_sub[j])
        if abs(t_nk - 1.0) > 1e-12:
            kp_row = sampling._scale_kind_probs(
                sampling.NOTE_KIND_MASK_MAT @ kind_src[j], t_nk
            )
            factored = np.zeros_like(p_row)
            for k_i, c_idx in enumerate(_NOTE_KIND_CLASS_ARRAYS):
                km = float(kp_row[k_i])
                if km > 0.0:
                    sub = p_row[c_idx]
                    ss = float(sub.sum())
                    if np.isfinite(ss) and ss > 0.0:
                        factored[c_idx] = km * (sub / ss)
            ft = float(factored.sum())
            if np.isfinite(ft) and ft > 0.0:
                p_row = factored / ft
        tp = float(tp_sub[j])
        if 0.0 < tp < 1.0:
            order = np.argsort(p_row)[::-1]
            sp = p_row[order]
            cutoff = max(
                1, min(int(np.searchsorted(np.cumsum(sp), tp, side="left")) + 1, 256)
            )
            kept = sp[:cutoff]
            out[b] = int(rngs[b].choice(order[:cutoff], p=kept / float(kept.sum())))
        else:
            out[b] = int(rngs[b].choice(256, p=p_row))
    return out


def sample_step_and_advance_state_batched(
    prep: Any,
    t: int,
    *,
    ens_logits_np: np.ndarray,
    active_mask: np.ndarray,
    is_last_arr: np.ndarray,
    rngs: Sequence[np.random.Generator],
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    generated_lists: Sequence[list[int]],
    prev_tok_np: np.ndarray,
    consec_du_hists: Sequence[list[int]],
    holding_mat: np.ndarray,
    last_active_mat: np.ndarray,
    has_active_mat: np.ndarray,
    foot_states: list[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray,
    greedy: bool,
    temperature: float,
    top_p: float,
    kind_preserving_top_p: bool,
    hold_start_bias: float,
    enforce_validity: bool,
    repetition_penalty_base: float,
    hold_chain_penalty: float,
    crossover_penalty: float,
    doublestep_penalty: float,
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
    extreme_twist_penalty: float = 0.0,
    fourgram_rep_penalty: float = 0.0,
    trill_penalty: float = sampling.DEFAULT_TRILL_PENALTY,
    cycle_penalty: float = sampling.DEFAULT_CYCLE_PENALTY,
    facing_states: list[playability.BioMechState] | None = None,
    note_kind_temperature: float = 1.0,
    streak_penalty: float = sampling.DEFAULT_STREAK_PENALTY,
    row_decoding: Sequence[dict[str, Any] | None] | None = None,
    forced_choices: Mapping[int, int] | None = None,
    tracker: BatchStepTracker | None = None,
) -> None:
    """Vectorized batch step scoring, sampling, and O(1) state advancement."""
    real_b_cnt = int(prep.real_b_cnt)
    active_rows = np.flatnonzero(active_mask[:real_b_cnt])
    if active_rows.size == 0:
        return

    if tracker is None:
        tracker = getattr(prep, "_batch_step_tracker", None)
        if tracker is None or tracker.b_cnt != real_b_cnt:
            tracker = BatchStepTracker(real_b_cnt)
            prep._batch_step_tracker = tracker

    ft_active = sampling.get_active_fast_transition_guard()
    fg_active = sampling.get_active_fourgram_rep_guard()
    tg_active = sampling.get_active_trill_guard()
    cg_active = sampling.get_active_cycle_guard()
    dr_active = sampling.get_active_drum_repeat_guard()
    s2a_jmp_active = sampling.get_active_s2a_jump_logodds_beta()
    trill_pen_val = sampling.validate_trill_penalty(trill_penalty)
    cycle_pen_val = sampling.validate_cycle_penalty(cycle_penalty)
    default_fg_pen = (
        float(fourgram_rep_penalty)
        if float(fourgram_rep_penalty) > 0.0
        else float(fg_active.penalty)
    )
    default_tg_pen = trill_pen_val if trill_pen_val > 0.0 else float(tg_active.penalty)
    default_cg_pen = cycle_pen_val if cycle_pen_val > 0.0 else float(cg_active.penalty)
    cfg = sampling_batch_state.resolve_batch_decoding_arrays(
        real_b_cnt,
        tracker=tracker,
        row_decoding=row_decoding,
        defaults={
            "greedy": greedy,
            "temperature": temperature,
            "top_p": top_p,
            "kind_preserving_top_p": kind_preserving_top_p,
            "hold_start_bias": hold_start_bias,
            "repetition_penalty_base": repetition_penalty_base,
            "hold_chain_penalty": hold_chain_penalty,
            "streak_penalty": streak_penalty,
            "crossover_penalty": crossover_penalty,
            "doublestep_penalty": doublestep_penalty,
            "extreme_twist_penalty": extreme_twist_penalty,
            "fast_jack_penalty": float(ft_active.fast_jack_penalty),
            "fast_jump_overlap_penalty": float(ft_active.fast_jump_overlap_penalty),
            "fast_jack_max_ms": float(
                ft_active.max_dt_sec * sampling.fourgram_guard.MS_PER_SEC
            ),
            "fourgram_rep_penalty": default_fg_pen,
            "trill_penalty": default_tg_pen,
            "cycle_penalty": default_cg_pen,
            "s1_hold_prior_alpha": s1_hold_prior_alpha,
            "s1_hold_prior_center": s1_hold_prior_center,
            "s1_hold_prior_jump_guard": s1_hold_prior_jump_guard,
            "s1_hold_end_alpha": s1_hold_end_alpha,
            "s1_hold_end_center": s1_hold_end_center,
            "s1_jump_prior_alpha": s1_jump_prior_alpha,
            "s1_jump_prior_center": s1_jump_prior_center,
            "s2a_logodds_beta": s2a_logodds_beta,
            "s2a_jump_logodds_beta": float(s2a_jmp_active),
            "s2a_kind_pool_weight": s2a_kind_pool_weight,
            "s2a_kind_pool_mode": s2a_kind_pool_mode,
            "drum_repeat_guard": bool(dr_active.enabled),
            "drum_repeat_jack_bonus": float(dr_active.jack_bonus),
            "note_kind_temperature": note_kind_temperature,
        },
    )
    need_facing = bool(np.any(cfg["extreme_twist_penalty"] > 0.0))
    eff_facing: list[playability.BioMechState] | None = facing_states
    if eff_facing is None and need_facing:
        if tracker.biomech_states is None or len(tracker.biomech_states) != real_b_cnt:
            tracker.biomech_states = [
                playability.BioMechState() for _ in range(real_b_cnt)
            ]
        eff_facing = tracker.biomech_states

    codes_by_row = np.empty((active_rows.size,), dtype=np.int64)
    if forced_choices:
        sample_sel = np.array(
            [int(b) not in forced_choices for b in active_rows], dtype=bool
        )
        for idx, b in enumerate(active_rows.tolist()):
            if not sample_sel[idx]:
                codes_by_row[idx] = int(forced_choices[b])
        sample_rows = active_rows[sample_sel]
    else:
        sample_sel = None
        sample_rows = active_rows

    if sample_rows.size > 0:
        scored = score_step_logits_batched(
            ens_logits_np,
            row_indices=sample_rows,
            ref_charts=prep.ref_charts,
            t=t,
            rate_ctrls=rate_ctrls,
            generated_lists=generated_lists,
            holding_mat=holding_mat,
            is_last_arr=is_last_arr,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=crossed_full_np,
            hold_start_bias=cfg["hold_start_bias"][sample_rows],
            enforce_validity=enforce_validity,
            repetition_penalty_base=cfg["repetition_penalty_base"][sample_rows],
            hold_chain_penalty=cfg["hold_chain_penalty"][sample_rows],
            crossover_penalty=cfg["crossover_penalty"][sample_rows],
            doublestep_penalty=cfg["doublestep_penalty"][sample_rows],
            s1_hold_prior_alpha=cfg["s1_hold_prior_alpha"][sample_rows],
            s1_hold_prior_center=cfg["s1_hold_prior_center"][sample_rows],
            s1_hold_prior_jump_guard=[
                cfg["s1_hold_prior_jump_guard"][b] for b in sample_rows.tolist()
            ],
            s1_hold_end_alpha=cfg["s1_hold_end_alpha"][sample_rows],
            s1_hold_end_center=cfg["s1_hold_end_center"][sample_rows],
            s1_jump_prior_alpha=cfg["s1_jump_prior_alpha"][sample_rows],
            s1_jump_prior_center=cfg["s1_jump_prior_center"][sample_rows],
            s2a_logodds_beta=cfg["s2a_logodds_beta"][sample_rows],
            s2a_jump_logodds_beta=cfg["s2a_jump_logodds_beta"][sample_rows],
            s2a_kind_pool_weight=cfg["s2a_kind_pool_weight"][sample_rows],
            s2a_kind_pool_mode=[
                cfg["s2a_kind_pool_mode"][b] for b in sample_rows.tolist()
            ],
            drum_repeat_guard=cfg["drum_repeat_guard"][sample_rows],
            drum_repeat_jack_bonus=cfg["drum_repeat_jack_bonus"][sample_rows],
            extreme_twist_penalty=cfg["extreme_twist_penalty"][sample_rows],
            fast_jack_penalty=cfg["fast_jack_penalty"][sample_rows],
            fast_jump_overlap_penalty=cfg["fast_jump_overlap_penalty"][sample_rows],
            fast_jack_max_dt_sec=(
                cfg["fast_jack_max_ms"][sample_rows]
                / sampling.fourgram_guard.MS_PER_SEC
            ),
            fourgram_rep_penalty=cfg["fourgram_rep_penalty"][sample_rows],
            trill_penalty=cfg["trill_penalty"][sample_rows],
            cycle_penalty=cfg["cycle_penalty"][sample_rows],
            facing_states=eff_facing,
            tracker=tracker,
            streak_penalty=cfg["streak_penalty"][sample_rows],
        )
        sampled = sample_from_logits_batched(
            scored,
            [rngs[b] for b in sample_rows.tolist()],
            greedy=cfg["greedy"][sample_rows],
            temperature=cfg["temperature"][sample_rows],
            top_p=cfg["top_p"][sample_rows],
            kind_preserving_top_p=cfg["kind_preserving_top_p"][sample_rows],
            note_kind_temperature=cfg["note_kind_temperature"][sample_rows],
        )
        if sample_sel is None:
            codes_by_row[:] = sampled
        else:
            codes_by_row[sample_sel] = sampled

    max_gen_len = int(prep.generated_codes_pad.shape[1])
    for idx, b in enumerate(active_rows.tolist()):
        code = int(codes_by_row[idx])
        ch = prep.ref_charts[b]
        beat_t = float(ch.beats[t])
        time_t = float(ch.times_sec[t])
        tracker.sync_row_if_needed(b, generated_lists[b], holding_mat[b], ch.beats)
        tracker.advance_row(b, code, t, beat_t)
        generated_lists[b].append(code)
        prev_tok_np[b, 0] = code
        next_du = motif.update_consec_du(consec_du_hists[b][-1], code)
        consec_du_hists[b].append(next_du)
        if t < max_gen_len:
            prep.generated_codes_pad[b, t] = code
            prep.consec_du_pad[b, t + 1] = next_du

        holding_mat[b] = sampling_batch_state.HOLD_BITS_VEC_LUT[
            int(tracker.hold_bits[b])
        ]
        if (
            0 <= code < constants.N_ARROW_CLASSES
            and sampling_batch_state.CODE_INFO[code][3]
        ):
            p_mask = sampling_batch_state.PRESS_DIGITS_MASK[code]
            has_active_mat[b] |= p_mask
            last_active_mat[b, p_mask] = beat_t
        foot_states[b] = hold_state.update_foot_stance_state(
            foot_states[b], code, beat_t, time_t
        )
        if eff_facing is not None:
            eff_facing[b], _ = playability.step_biomech_transition(
                eff_facing[b], code, beat=beat_t, time_sec=time_t
            )
        rc = rate_ctrls[b]
        if rc is not None:
            sampling_batch_state.update_rate_controller_fast(
                rc, code, is_crossover=hold_state.is_crossed_stance(foot_states[b])
            )


__all__ = [
    "BatchStepTracker",
    "apply_rep_penalty_row_inplace",
    "fill_valid_action_masks_batched",
    "panel_recency_features_batched",
    "sample_from_logits_batched",
    "sample_step_and_advance_state_batched",
    "score_step_logits_batched",
]
