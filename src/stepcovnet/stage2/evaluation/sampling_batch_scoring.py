"""Vectorized batch logit scoring, rate control, and playability penalties."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from stepcovnet.stage2 import (
    constants,
    datasets,
    hold_state,
    kind_planner,
    playability,
)
from stepcovnet.stage2.evaluation import motif_prior, sampling, sampling_batch_state

_SINGLE_TAP_IDX: np.ndarray = np.flatnonzero(constants.IS_SINGLE_TAP_CLASS)
_SINGLE_TAP_MASK: np.ndarray = constants.IS_SINGLE_TAP_CLASS
_HOLD_START_MASK: np.ndarray = constants.IS_HOLD_START_CLASS
_HOLD_START_IDX: np.ndarray = np.flatnonzero(constants.IS_HOLD_START_CLASS)
_HOLD_END_MASK: np.ndarray = constants.IS_HOLD_END_CLASS
_HOLD_END_IDX: np.ndarray = np.flatnonzero(constants.IS_HOLD_END_CLASS)
_JUMP_MASK: np.ndarray = constants.IS_JUMP_CLASS
_TWO_FOOT_JUMP_MASK_LUT: np.ndarray = hold_state.two_foot_jump_mask_table()
_TWO_FOOT_PURE_JUMP_MASK_LUT: np.ndarray = hold_state.two_foot_pure_jump_mask_table()
_SINGLE_HOLD_START_IDX: np.ndarray = np.flatnonzero(
    constants.IS_HOLD_START_CLASS
    & ~constants.IS_JUMP_CLASS
    & ~constants.IS_HOLD_END_CLASS
)
_NON_JUMP_HOLD_START_MASK: np.ndarray = (
    constants.IS_HOLD_START_CLASS & ~constants.IS_JUMP_CLASS
)
_NOT_RELEASE_MASKS: np.ndarray = (constants.ARROW_TO_DIGITS != 3).T.astype(np.float32)
_PANEL_RELEASE_MASKS: tuple[np.ndarray, ...] = tuple(
    constants.ARROW_TO_DIGITS[:, p] == 3 for p in range(constants.N_PANELS)
)
_N_ACTIVE_KINDS: int = kind_planner.N_ACTIVE_NOTE_KINDS
_ACTIVE_NOTE_KIND_IDX: np.ndarray = np.flatnonzero(
    constants.ARROW_TO_NOTE_KIND < _N_ACTIVE_KINDS
)
_ACTIVE_NOTE_KIND_IDS: np.ndarray = constants.ARROW_TO_NOTE_KIND[_ACTIVE_NOTE_KIND_IDX]
_ACTIVE_NOTE_KIND_MASK_T: np.ndarray = sampling.NOTE_KIND_MASK_MAT[
    :_N_ACTIVE_KINDS
].T.astype(np.float64, copy=True)
_S2A_LOG_TRAIN_PRIOR: np.ndarray = kind_planner.STAGE2A_LOG_TRAIN_KIND_PRIOR.astype(
    np.float64
)
_S2A_DEFAULT_CLAMP: float = float(sampling.DEFAULT_S2A_LOGODDS_CLAMP)
_S2A_POOL_PROB_EPS: float = 1e-12


def apply_rep_penalty_row_inplace(
    logits_row: np.ndarray,
    history: Sequence[int],
    *,
    base: float,
    window: int = 20,
    min_ngram: int = 4,
    max_ngram: int = 8,
    exempt_code: int | None = None,
) -> None:
    """Apply ITGPT n-gram repetition penalty in-place via a single 3-suffix scan."""
    n_hist = len(history)
    if base <= 1.0 or n_hist < min_ngram:
        return
    recent = history[-int(window) :]
    n_rec = len(recent)
    if n_rec < 4 or min_ngram != 4:
        pen = sampling.apply_itgpt_repetition_penalty(
            logits_row,
            list(history),
            base=base,
            window=window,
            min_ngram=min_ngram,
            max_ngram=max_ngram,
            exempt_code=exempt_code,
        )
        np.copyto(logits_row, pen)
        return

    t3, t2, t1 = recent[-3], recent[-2], recent[-1]
    cap_len = min(int(max_ngram), n_rec)
    max_scale: dict[int, float] = {}
    for j in range(n_rec - 3):
        if recent[j] == t3 and recent[j + 1] == t2 and recent[j + 2] == t1:
            offending = recent[j + 3]
            if exempt_code is not None and offending == int(exempt_code):
                continue
            max_len = 4
            k = 1
            while 4 + k <= cap_len and j - k >= 0 and recent[j - k] == recent[-3 - k]:
                max_len = 4 + k
                k += 1
            scale = float(base ** (max_len - 3))
            if scale > max_scale.get(offending, 1.0):
                max_scale[offending] = scale

    if not max_scale:
        return
    n_cls = int(logits_row.shape[0])
    for token_id, scale in max_scale.items():
        if 0 <= token_id < n_cls:
            val = float(logits_row[token_id])
            delta = val - val / scale if val > 0.0 else abs(val * scale - val)
            logits_row[token_id] = val - max(delta, math.log(scale))


def _compute_raw_probs_batched(
    logits: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(probs_f64, row_has_valid)`` over ``logits > -1e8`` (and ``valid_mask``)."""
    finite = logits > -1e8
    if valid_mask is not None:
        finite = finite & valid_mask
    has_any = np.any(finite, axis=-1)
    safe_l = np.where(finite, logits.astype(np.float64), -np.inf)
    row_max = np.where(has_any, np.max(np.where(finite, safe_l, -np.inf), axis=-1), 0.0)
    probs = np.exp(np.where(finite, safe_l - row_max[:, None], -np.inf))
    probs[~finite] = 0.0
    totals = np.sum(probs, axis=-1)
    ok = has_any & np.isfinite(totals) & (totals > 0.0)
    probs /= np.where(ok, totals, 1.0)[:, None]
    return probs, ok


def _deadband_delta_scalar(
    rate: float, lo: float, hi: float, gain: float, min_bias: float, max_bias: float
) -> float:
    if lo > 0.0 and rate < lo:
        d = (lo - rate) * gain
        return 0.0 if d < 0.0 else (max_bias if d > max_bias else d)
    if rate > hi:
        d = (hi - rate) * gain
        return min_bias if d < min_bias else (0.0 if d > 0.0 else d)
    return 0.0


def _apply_rate_controllers_batched(
    logits_v: np.ndarray,
    *,
    row_indices: np.ndarray,
    ref_charts: Sequence[datasets.SelectionChart],
    t: int,
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    holding_mat: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray | None,
    hold_bits: np.ndarray,
    enforce_validity: bool,
) -> None:
    """Apply ``NoteKindRateController`` adjustments in-place across ``logits_v``."""
    b_s = int(row_indices.shape[0])
    h_deltas = np.zeros((b_s,), dtype=np.float64)
    j_deltas = np.zeros((b_s,), dtype=np.float64)
    c_deltas = np.zeros((b_s,), dtype=np.float64)
    rc_rows: list[tuple[int, int, sampling.NoteKindRateController]] = []
    need_prob_rows: list[int] = []
    overheld_rows: list[tuple[int, np.ndarray, sampling.NoteKindRateController]] = []

    for i in range(b_s):
        b = int(row_indices[i])
        rc = rate_ctrls[b]
        if rc is None:
            continue
        rc_rows.append((i, b, rc))
        ch = ref_charts[b]
        if rc.apply_note_kind:
            denom = float(rc.steps) + rc.prior_steps
            h_rate = (float(rc.n_holds) + rc.prior_steps * rc.hold_min * 0.5) / denom
            j_rate = (float(rc.n_jumps) + rc.prior_steps * rc.jump_min * 0.5) / denom
            hd = _deadband_delta_scalar(
                h_rate, rc.hold_min, rc.hold_max, rc.gain, rc.min_bias, rc.max_bias
            )
            jd = _deadband_delta_scalar(
                j_rate, rc.jump_min, rc.jump_max, rc.gain, rc.min_bias, rc.max_bias
            )
            if hd > 0.0 and (
                int(hold_bits[b]) != 0
                or float(ch.delta_beat_next[t]) < rc.min_hold_gap_beats
            ):
                hd = 0.0
            if hd > 0.0 and rc.s1_hold_rc_gate > 0.0:
                hp = sampling.get_s1_hold_prob_at_step(ch.s1_hold_start_probs, t)
                if hp is not None and (
                    not math.isfinite(hp) or hp < rc.s1_hold_rc_gate
                ):
                    hd = 0.0
            if (
                jd > 0.0
                and rc.stream_jump_damping > 0.0
                and rc.min_jump_gap_sec > 0.0
                and ch.times_sec is not None
                and 0 < t < int(ch.times_sec.shape[0]) - 1
            ):
                dt_prev = float(ch.times_sec[t] - ch.times_sec[t - 1])
                dt_next = float(ch.times_sec[t + 1] - ch.times_sec[t])
                if (
                    math.isfinite(dt_prev)
                    and math.isfinite(dt_next)
                    and 0.0 < dt_prev < rc.min_jump_gap_sec
                    and 0.0 < dt_next < rc.min_jump_gap_sec
                ):
                    jd *= 1.0 - rc.stream_jump_damping
            h_deltas[i], j_deltas[i] = hd, jd
            if hd > 0.0 or jd > 0.0:
                need_prob_rows.append(i)
            h_row = holding_mat[b]
            if int(hold_bits[b]) != 0 and any(
                h_row[p] > 0.5 and int(rc.taps_while_held[p]) >= rc.max_taps_while_held
                for p in range(constants.N_PANELS)
            ):
                overheld_rows.append((i, h_row, rc))

        if rc.crossover_deadband > 0.0 and rc.crossover_min > 0.0:
            cd_denom = float(rc.n_single_steps) + rc.prior_steps
            if cd_denom > 0.0:
                c_rate = (
                    float(rc.n_crossovers) + rc.prior_steps * rc.crossover_min * 0.5
                ) / cd_denom
                if c_rate < rc.crossover_min:
                    cd = (rc.crossover_min - c_rate) * rc.gain
                    c_deltas[i] = min(max(cd, 0.0), rc.crossover_deadband)

    if need_prob_rows:
        p_idx = np.asarray(need_prob_rows, dtype=np.int64)
        raw_p, ok_p = _compute_raw_probs_batched(logits_v[p_idx])
        hs_probs = np.sum(raw_p[:, _HOLD_START_MASK], axis=-1)
        p_hb = hold_bits[row_indices[p_idx]]
        jmp_probs = np.sum(raw_p * _TWO_FOOT_JUMP_MASK_LUT[p_hb], axis=-1)
        for k, row_i in enumerate(need_prob_rows):
            if not ok_p[k]:
                continue
            rc = rate_ctrls[int(row_indices[row_i])]
            assert rc is not None
            if h_deltas[row_i] > 0.0 and float(hs_probs[k]) < rc.min_raw_hold_prob:
                h_deltas[row_i] = 0.0
            if j_deltas[row_i] > 0.0 and float(jmp_probs[k]) < rc.min_raw_jump_prob:
                j_deltas[row_i] = 0.0

    pos_h = np.flatnonzero(h_deltas > 0.0)
    if pos_h.size > 0:
        logits_v[pos_h[:, None], _SINGLE_HOLD_START_IDX] += h_deltas[
            pos_h, None
        ].astype(np.float32)
    neg_h = np.flatnonzero(h_deltas < 0.0)
    if neg_h.size > 0:
        logits_v[neg_h[:, None], _HOLD_START_IDX] += h_deltas[neg_h, None].astype(
            np.float32
        )
    nz_j = np.flatnonzero(j_deltas != 0.0)
    if nz_j.size > 0:
        j_hb = hold_bits[row_indices[nz_j]]
        j_mask = _TWO_FOOT_PURE_JUMP_MASK_LUT[j_hb]
        logits_v[nz_j] += np.where(
            j_mask, j_deltas[nz_j, None].astype(np.float32), np.float32(0.0)
        )
    for row_i, h_row, rc in overheld_rows:
        for p in range(constants.N_PANELS):
            if h_row[p] > 0.5 and int(rc.taps_while_held[p]) >= rc.max_taps_while_held:
                pen = (
                    20.0 if int(rc.taps_while_held[p]) > rc.max_taps_while_held else 4.0
                )
                logits_v[row_i] -= np.float32(pen) * _NOT_RELEASE_MASKS[p]

    if bool(np.any(c_deltas > 0.0)):
        for i, b, rc in rc_rows:
            cd = float(c_deltas[i])
            if cd <= 0.0:
                continue
            ch = ref_charts[b]
            logits_v[i] = sampling.apply_crossover_penalty(
                logits_v[i],
                foot_states[b],
                penalty=-cd,
                step_beat=float(ch.beats[t]),
                step_time_sec=float(ch.times_sec[t]),
                legal_mask=legal_np[b] if enforce_validity else None,
                precomputed_crossed_mask=(
                    crossed_full_np[b]
                    if (crossed_full_np is not None and rc.crossover_deadband > 0.0)
                    else None
                ),
                min_raw_prob=rc.crossover_min_raw_prob,
            )


def _apply_s1_hold_prior_guarded_rows(
    logits_v: np.ndarray,
    *,
    guarded_rows: list[tuple[int, float, str]],
    eff_legal: np.ndarray,
    enforce_validity: bool,
) -> None:
    """Apply guarded Stage-1 hold-start prior for rows using non-``none`` jump guard."""
    g_idx = np.asarray([r[0] for r in guarded_rows], dtype=np.int64)
    v_mask = eff_legal[g_idx] if enforce_validity else None
    probs, ok = _compute_raw_probs_batched(logits_v[g_idx], valid_mask=v_mask)
    for k, (row_i, delta_f, guard) in enumerate(guarded_rows):
        if not ok[k]:
            continue
        p = probs[k]
        if guard == "scale_non_jump":
            eff_delta = delta_f * min(max(1.0 - float(p[_JUMP_MASK].sum()), 0.0), 1.0)
            if eff_delta != 0.0:
                logits_v[row_i, _HOLD_START_MASK] += eff_delta
        elif guard == "gate_jump":
            if float(p[_JUMP_MASK].sum()) <= float(p[_HOLD_START_MASK].sum()):
                logits_v[row_i, _HOLD_START_MASK] += delta_f
        else:
            p_non_jump = float(p[~_JUMP_MASK].sum())
            p_hold = float(p[_NON_JUMP_HOLD_START_MASK].sum())
            if p_hold > 0.0 and p_non_jump > 0.0:
                frac = min(max(p_hold / p_non_jump, 0.0), 1.0)
                jump_shift = (
                    delta_f + math.log(frac)
                    if delta_f > 500.0
                    else math.log1p(math.expm1(delta_f) * frac)
                )
                logits_v[row_i, _NON_JUMP_HOLD_START_MASK] += delta_f
                if jump_shift != 0.0:
                    logits_v[row_i, _JUMP_MASK] += jump_shift


def _apply_s2a_logodds_batched(
    logits_v: np.ndarray,
    *,
    rows_list: Sequence[int],
    ref_charts: Sequence[datasets.SelectionChart],
    t: int,
    betas: np.ndarray,
) -> None:
    """Apply Stage-2A prior-normalized log-odds deltas in-place in one vectorized op."""
    idx_list: list[int] = []
    lp_rows: list[np.ndarray] = []
    beta_list: list[float] = []
    for i, b in enumerate(rows_list):
        beta_i = float(betas[i])
        if not math.isfinite(beta_i) or beta_i <= 0.0:
            continue
        post = getattr(ref_charts[b], "stage2a_posteriors", None)
        if post is None or t < 0 or t >= int(post.shape[0]):
            continue
        idx_list.append(i)
        lp_rows.append(post[t, :_N_ACTIVE_KINDS])
        beta_list.append(beta_i)
    if not idx_list:
        return
    lp_mat = np.asarray(lp_rows, dtype=np.float64)
    finite_ok = np.all(np.isfinite(lp_mat), axis=1)
    if not bool(np.any(finite_ok)):
        return
    idx_arr = np.asarray(idx_list, dtype=np.int64)[finite_ok]
    beta_arr = np.asarray(beta_list, dtype=np.float64)[finite_ok]
    llr = np.clip(
        lp_mat[finite_ok] - _S2A_LOG_TRAIN_PRIOR[None, :],
        -_S2A_DEFAULT_CLAMP,
        _S2A_DEFAULT_CLAMP,
    )
    deltas = (beta_arr[:, None] * llr).astype(np.float32)
    logits_v[idx_arr[:, None], _ACTIVE_NOTE_KIND_IDX] += deltas[
        :, _ACTIVE_NOTE_KIND_IDS
    ]


def _apply_s2a_jump_logodds_batched(
    logits_v: np.ndarray,
    *,
    rows_list: Sequence[int],
    ref_charts: Sequence[datasets.SelectionChart],
    t: int,
    betas: np.ndarray,
    hold_bits: np.ndarray,
) -> None:
    """Apply positive-only Stage-2A jump log-odds deltas in-place (2-foot jumps only)."""
    for i, b in enumerate(rows_list):
        beta_i = float(betas[i])
        if not math.isfinite(beta_i) or beta_i <= 0.0:
            continue
        ch = ref_charts[b]
        delta_j = sampling.compute_s2a_jump_logodds_delta(
            getattr(ch, "stage2a_posteriors", None),
            t,
            beta=beta_i,
            difficulty=ch.difficulty,
        )
        if delta_j > 0.0:
            logits_v[i, sampling.two_foot_jump_mask(int(hold_bits[b]))] += np.float32(
                delta_j
            )


def _apply_s2a_kind_marginal_pool_batched(
    logits_v: np.ndarray,
    *,
    rows_list: Sequence[int],
    row_indices: np.ndarray,
    ref_charts: Sequence[datasets.SelectionChart],
    t: int,
    weights: np.ndarray,
    pool_modes: Sequence[str] | None,
    legal_np: np.ndarray,
    enforce_validity: bool,
) -> None:
    """Apply Stage-2A kind-marginal pooling (geo/linear) in-place via one matmul."""
    idx_list: list[int] = []
    lp_rows: list[np.ndarray] = []
    w_list: list[float] = []
    lin_list: list[bool] = []
    for i, b in enumerate(rows_list):
        raw_w = float(weights[i])
        if raw_w <= 0.0:
            continue
        mode_i = sampling.validate_s2a_pool_mode(
            pool_modes[i] if pool_modes is not None else sampling.DEFAULT_S2A_POOL_MODE
        )
        w_i = sampling.validate_s2a_pool_weight(raw_w)
        post = getattr(ref_charts[b], "stage2a_posteriors", None)
        if post is None or t < 0 or t >= int(post.shape[0]):
            continue
        idx_list.append(i)
        lp_rows.append(post[t, :_N_ACTIVE_KINDS])
        w_list.append(w_i)
        lin_list.append(mode_i == "linear")
    if not idx_list:
        return
    lp_mat = np.asarray(lp_rows, dtype=np.float64)
    finite_ok = np.all(np.isfinite(lp_mat), axis=1)
    if not bool(np.any(finite_ok)):
        return
    idx_arr = np.asarray(idx_list, dtype=np.int64)[finite_ok]
    lp_f = lp_mat[finite_ok]
    w_f = np.asarray(w_list, dtype=np.float64)[finite_ok]
    is_lin_f = np.asarray(lin_list, dtype=bool)[finite_ok]
    v_mask = legal_np[row_indices[idx_arr]] if enforce_validity else None
    probs, ok = _compute_raw_probs_batched(logits_v[idx_arr], valid_mask=v_mask)
    p_s2_k = probs @ _ACTIVE_NOTE_KIND_MASK_T
    active_mask = p_s2_k > _S2A_POOL_PROB_EPS
    row_ok = ok & (np.count_nonzero(active_mask, axis=1) >= 2)
    if not bool(np.any(row_ok)):
        return
    idx_ok = idx_arr[row_ok]
    act_ok = active_mask[row_ok]
    lp_ok = lp_f[row_ok]
    w_ok = w_f[row_ok]
    is_lin_ok = is_lin_f[row_ok]
    p_s2_masked = np.where(act_ok, p_s2_k[row_ok], 0.0)
    p_s2_sum = np.maximum(
        np.sum(p_s2_masked, axis=1, keepdims=True), _S2A_POOL_PROB_EPS
    )
    p_s2_act = np.where(
        act_ok, np.maximum(p_s2_masked / p_s2_sum, _S2A_POOL_PROB_EPS), 0.0
    )
    lp_masked = np.where(act_ok, lp_ok, -np.inf)
    m_s2a = np.max(lp_masked, axis=1, keepdims=True)
    exp_s2a = np.where(act_ok, np.exp(lp_masked - m_s2a), 0.0)
    s2a_sum = np.maximum(np.sum(exp_s2a, axis=1, keepdims=True), _S2A_POOL_PROB_EPS)
    deltas = np.zeros((int(idx_ok.shape[0]), _N_ACTIVE_KINDS), dtype=np.float32)

    lin_sel = np.flatnonzero(is_lin_ok)
    if lin_sel.size > 0:
        act_l = act_ok[lin_sel]
        p2 = p_s2_act[lin_sel]
        p2_norm = np.where(
            act_l,
            p2 / np.maximum(np.sum(p2, axis=1, keepdims=True), _S2A_POOL_PROB_EPS),
            0.0,
        )
        pa = exp_s2a[lin_sel] / s2a_sum[lin_sel]
        pf = (1.0 - w_ok[lin_sel, None]) * p2_norm + w_ok[lin_sel, None] * pa
        pf = np.where(
            act_l,
            pf / np.maximum(np.sum(pf, axis=1, keepdims=True), _S2A_POOL_PROB_EPS),
            0.0,
        )
        diff_l = np.log(np.maximum(pf, _S2A_POOL_PROB_EPS)) - np.log(
            np.maximum(p2_norm, _S2A_POOL_PROB_EPS)
        )
        diff_l = np.clip(diff_l, -_S2A_DEFAULT_CLAMP, _S2A_DEFAULT_CLAMP)
        deltas[lin_sel] = np.where(act_l, diff_l, 0.0).astype(np.float32)

    geo_sel = np.flatnonzero(~is_lin_ok)
    if geo_sel.size > 0:
        act_g = act_ok[geo_sel]
        lp2 = np.log(np.maximum(p_s2_act[geo_sel], _S2A_POOL_PROB_EPS))
        lse_g = m_s2a[geo_sel] + np.log(s2a_sum[geo_sel])
        diff_g = np.clip(
            (lp_ok[geo_sel] - lse_g) - lp2, -_S2A_DEFAULT_CLAMP, _S2A_DEFAULT_CLAMP
        )
        deltas[geo_sel] = np.where(act_g, w_ok[geo_sel, None] * diff_g, 0.0).astype(
            np.float32
        )

    logits_v[idx_ok[:, None], _ACTIVE_NOTE_KIND_IDX] += deltas[:, _ACTIVE_NOTE_KIND_IDS]


def score_step_logits_batched(
    raw_logits: np.ndarray,
    *,
    row_indices: np.ndarray,
    ref_charts: Sequence[datasets.SelectionChart],
    t: int,
    rate_ctrls: Sequence[sampling.NoteKindRateController | None],
    generated_lists: Sequence[list[int]],
    holding_mat: np.ndarray,
    is_last_arr: np.ndarray,
    foot_states: Sequence[hold_state.FootStanceState],
    legal_np: np.ndarray,
    crossed_full_np: np.ndarray | None,
    hold_start_bias: np.ndarray,
    enforce_validity: bool,
    repetition_penalty_base: np.ndarray,
    hold_chain_penalty: np.ndarray,
    crossover_penalty: np.ndarray,
    doublestep_penalty: np.ndarray,
    s1_hold_prior_alpha: np.ndarray,
    s1_hold_prior_center: np.ndarray,
    s1_hold_prior_jump_guard: Sequence[str],
    s1_hold_end_alpha: np.ndarray,
    s1_hold_end_center: np.ndarray,
    tracker: sampling_batch_state.BatchStepTracker,
    streak_penalty: float | np.ndarray = sampling.DEFAULT_STREAK_PENALTY,
    hold_dur_release_bias: np.ndarray | None = None,
    s1_jump_prior_alpha: np.ndarray | None = None,
    s1_jump_prior_center: np.ndarray | None = None,
    s2a_logodds_beta: np.ndarray | None = None,
    s2a_jump_logodds_beta: np.ndarray | None = None,
    s2a_kind_pool_weight: np.ndarray | None = None,
    s2a_kind_pool_mode: Sequence[str] | None = None,
    drum_repeat_guard: np.ndarray | None = None,
    drum_repeat_jack_bonus: np.ndarray | None = None,
    extreme_twist_penalty: np.ndarray | None = None,
    fast_jack_penalty: np.ndarray | None = None,
    fast_jump_overlap_penalty: np.ndarray | None = None,
    fast_jack_max_dt_sec: np.ndarray | None = None,
    fourgram_rep_penalty: np.ndarray | None = None,
    trill_penalty: np.ndarray | None = None,
    cycle_penalty: np.ndarray | None = None,
    facing_states: (
        Sequence[sampling.TorsoFacingState | playability.BioMechState | None] | None
    ) = None,
) -> np.ndarray:
    """Vectorize rate-control and ``score_step_logits`` across active batch rows."""
    b_s = int(row_indices.shape[0])
    logits_v = raw_logits[row_indices].copy()
    if b_s == 0:
        return logits_v

    rows_list = row_indices.tolist()
    for b in rows_list:
        tracker.sync_row_if_needed(
            b, generated_lists[b], holding_mat[b], ref_charts[b].beats
        )

    if any(rate_ctrls[b] is not None for b in rows_list):
        _apply_rate_controllers_batched(
            logits_v,
            row_indices=row_indices,
            ref_charts=ref_charts,
            t=t,
            rate_ctrls=rate_ctrls,
            holding_mat=holding_mat,
            foot_states=foot_states,
            legal_np=legal_np,
            crossed_full_np=crossed_full_np,
            hold_bits=tracker.hold_bits,
            enforce_validity=enforce_validity,
        )

    dr_ctx = sampling.get_active_drum_repeat_guard()
    drum_rep_flags = np.zeros((b_s,), dtype=bool)
    drum_rep_bonuses = np.zeros((b_s,), dtype=np.float64)
    has_any_dr = (
        (drum_repeat_guard is not None and bool(np.any(drum_repeat_guard)))
        or (
            drum_repeat_jack_bonus is not None
            and bool(np.any(drum_repeat_jack_bonus > 0.0))
        )
        or dr_ctx.is_active
    )
    if has_any_dr and t > 0:
        for i, b in enumerate(rows_list):
            if drum_repeat_jack_bonus is not None:
                row_jb = float(drum_repeat_jack_bonus[i])
                row_dr = (
                    bool(drum_repeat_guard[i]) or row_jb > 0.0
                    if drum_repeat_guard is not None
                    else (dr_ctx.is_active or row_jb > 0.0)
                )
            elif drum_repeat_guard is not None:
                row_dr = bool(drum_repeat_guard[i])
                row_jb = float(dr_ctx.jack_bonus) if row_dr else 0.0
            else:
                row_dr = bool(dr_ctx.is_active)
                row_jb = float(dr_ctx.jack_bonus) if row_dr else 0.0
            if not row_dr or int(tracker.hold_bits[b]) != 0:
                continue
            row_cfg = sampling.DrumRepeatGuardConfig(
                enabled=True,
                streak_soft_start=dr_ctx.streak_soft_start,
                streak_hard_cap=dr_ctx.streak_hard_cap,
                jack_bonus=row_jb,
                min_cos_raw=dr_ctx.min_cos_raw,
                min_energy_z=dr_ctx.min_energy_z,
                min_sim_ema=dr_ctx.min_sim_ema,
                min_dt_sec=dr_ctx.min_dt_sec,
                max_dt_sec=dr_ctx.max_dt_sec,
            )
            if sampling.is_drum_repeat_step(ref_charts[b], t, row_cfg):
                drum_rep_flags[i] = True
                drum_rep_bonuses[i] = row_jb

    for i, b in enumerate(rows_list):
        rep_b = float(repetition_penalty_base[i])
        if rep_b > 1.0 and len(generated_lists[b]) >= 4:
            exempt_c: int | None = None
            if drum_rep_flags[i] and int(tracker.streak_panel[b]) >= 0:
                exempt_c = int(generated_lists[b][-1])
            apply_rep_penalty_row_inplace(
                logits_v[i],
                generated_lists[b],
                base=rep_b,
                exempt_code=exempt_c,
            )

    need_xover_legal = bool(np.any(crossover_penalty < 0.0))
    if enforce_validity or not need_xover_legal:
        eff_legal = legal_np[row_indices]
    else:
        eff_legal = sampling_batch_state.VALID_ACTION_MASK_LUT[
            tracker.hold_bits[row_indices], is_last_arr[row_indices].astype(np.int64), 0
        ]

    for i, b in enumerate(rows_list):
        if getattr(ref_charts[b], "motif_prior_alpha", 0.0) > 0.0:
            motif_prior.apply_motif_prior_row_inplace(
                logits_v[i],
                t_idx=t,
                generated=generated_lists[b],
                legal_mask=eff_legal[i],
                chart=ref_charts[b],
            )

    s1_he_bias = np.zeros((b_s,), dtype=np.float64)
    s1_jump_bias = np.zeros((b_s,), dtype=np.float64)
    has_prior_alpha = bool(np.any(s1_hold_prior_alpha != 0.0))
    has_he_alpha = bool(np.any(s1_hold_end_alpha != 0.0))
    has_jump_alpha = s1_jump_prior_alpha is not None and bool(
        np.any(s1_jump_prior_alpha != 0.0)
    )
    guarded_rows: list[tuple[int, float, str]] = []
    plain_hold_bias = hold_start_bias.copy()

    for i, b in enumerate(rows_list):
        ch = ref_charts[b]
        if has_prior_alpha and s1_hold_prior_alpha[i] != 0.0:
            pb = sampling.compute_s1_hold_prior_bias(
                ch.s1_hold_start_probs,
                t,
                alpha=float(s1_hold_prior_alpha[i]),
                center=float(s1_hold_prior_center[i]),
            )
            guard = sampling.validate_s1_hold_prior_jump_guard(
                s1_hold_prior_jump_guard[i]
            )
            if guard == "none" or pb < 0.0:
                plain_hold_bias[i] += pb
            elif pb != 0.0 and math.isfinite(pb):
                guarded_rows.append((i, pb, guard))
        if (
            has_he_alpha
            and s1_hold_end_alpha[i] != 0.0
            and int(tracker.hold_bits[b]) != 0
        ):
            hb = sampling.compute_s1_hold_end_bias(
                getattr(ch, "s1_hold_end_probs", None),
                t,
                holding=holding_mat[b],
                alpha=float(s1_hold_end_alpha[i]),
                center=float(s1_hold_end_center[i]),
            )
            if (
                hb != 0.0
                and math.isfinite(hb)
                and bool(np.any(eff_legal[i, _HOLD_END_MASK]))
            ):
                s1_he_bias[i] = hb
        if (
            has_jump_alpha
            and s1_jump_prior_alpha is not None
            and s1_jump_prior_alpha[i] != 0.0
        ):
            j_center = (
                float(s1_jump_prior_center[i])
                if s1_jump_prior_center is not None
                else sampling.DEFAULT_S1_JUMP_PRIOR_CENTER
            )
            jb = sampling.compute_s1_jump_prior_delta(
                getattr(ch, "s1_jump_probs", None),
                t,
                alpha=float(s1_jump_prior_alpha[i]),
                center=j_center,
            )
            if jb != 0.0 and math.isfinite(jb):
                s1_jump_bias[i] = jb

    nz_hb = np.flatnonzero(plain_hold_bias != 0.0)
    if nz_hb.size == b_s:
        logits_v[:, _HOLD_START_IDX] += plain_hold_bias[:, None].astype(np.float32)
    elif nz_hb.size > 0:
        logits_v[nz_hb[:, None], _HOLD_START_IDX] += plain_hold_bias[
            nz_hb, None
        ].astype(np.float32)
    if guarded_rows:
        _apply_s1_hold_prior_guarded_rows(
            logits_v,
            guarded_rows=guarded_rows,
            eff_legal=eff_legal,
            enforce_validity=enforce_validity,
        )
    nz_he = np.flatnonzero(s1_he_bias != 0.0)
    if nz_he.size > 0:
        logits_v[nz_he[:, None], _HOLD_END_IDX] += s1_he_bias[nz_he, None].astype(
            np.float32
        )
    nz_jb = np.flatnonzero(s1_jump_bias != 0.0)
    if nz_jb.size > 0:
        jb_hb = tracker.hold_bits[row_indices[nz_jb]]
        jb_mask = _TWO_FOOT_JUMP_MASK_LUT[jb_hb]
        logits_v[nz_jb] += np.where(
            jb_mask, s1_jump_bias[nz_jb, None].astype(np.float32), np.float32(0.0)
        )

    if s2a_logodds_beta is not None and bool(np.any(s2a_logodds_beta > 0.0)):
        _apply_s2a_logodds_batched(
            logits_v,
            rows_list=rows_list,
            ref_charts=ref_charts,
            t=t,
            betas=s2a_logodds_beta,
        )

    eff_s2a_jmp = (
        s2a_jump_logodds_beta
        if s2a_jump_logodds_beta is not None
        else np.full(
            (b_s,), sampling.get_active_s2a_jump_logodds_beta(), dtype=np.float64
        )
    )
    if bool(np.any(eff_s2a_jmp > 0.0)):
        _apply_s2a_jump_logodds_batched(
            logits_v,
            rows_list=rows_list,
            ref_charts=ref_charts,
            t=t,
            betas=eff_s2a_jmp,
            hold_bits=tracker.hold_bits,
        )

    if s2a_kind_pool_weight is not None and bool(np.any(s2a_kind_pool_weight > 0.0)):
        _apply_s2a_kind_marginal_pool_batched(
            logits_v,
            rows_list=rows_list,
            row_indices=row_indices,
            ref_charts=ref_charts,
            t=t,
            weights=s2a_kind_pool_weight,
            pool_modes=s2a_kind_pool_mode,
            legal_np=legal_np,
            enforce_validity=enforce_validity,
        )

    if hold_dur_release_bias is not None:
        for i, b in enumerate(rows_list):
            if int(tracker.hold_bits[b]) != 0:
                for p_idx in range(constants.N_PANELS):
                    if float(holding_mat[b, p_idx]) > 0.5:
                        b_p = float(hold_dur_release_bias[i, p_idx])
                        if math.isfinite(b_p) and abs(b_p) > 1e-6:
                            logits_v[i, _PANEL_RELEASE_MASKS[p_idx]] += np.float32(b_p)

    streak_arr = np.broadcast_to(np.asarray(streak_penalty, dtype=np.float64), (b_s,))
    for i, b in enumerate(rows_list):
        hc_pen = float(hold_chain_penalty[i])
        if hc_pen > 0.0 and t > 0 and generated_lists[b]:
            beats_b = ref_charts[b].beats
            if t < int(beats_b.shape[0]):
                if len(generated_lists[b]) == t:
                    has_act, n_sr = tracker.short_hold_chain_counts(
                        b, t_idx=t, cur_beat=float(beats_b[t])
                    )
                    if has_act:
                        logits_v[i, _HOLD_START_MASK] -= np.float32(
                            hc_pen * float(1 + n_sr)
                        )
                    if n_sr >= 2:
                        logits_v[i, _HOLD_START_MASK] -= np.float32(
                            hc_pen * float(n_sr - 1)
                        )
                else:
                    logits_v[i] = sampling.apply_short_hold_chain_guard(
                        logits_v[i],
                        generated_lists[b],
                        beats_b,
                        t,
                        holding_mat[b],
                        penalty=hc_pen,
                    )
        sp_pen_val = float(streak_arr[i])
        soft_s = (
            dr_ctx.streak_soft_start
            if drum_rep_flags[i]
            else sampling.DEFAULT_STREAK_SOFT_START
        )
        hard_c = (
            dr_ctx.streak_hard_cap
            if drum_rep_flags[i]
            else sampling.DEFAULT_STREAK_HARD_CAP
        )
        sp_i, sl_i = int(tracker.streak_panel[b]), int(tracker.streak_len[b])
        if sp_pen_val > 0.0 and sp_i >= 0 and sl_i >= soft_s:
            step_pen = (
                sampling._STREAK_HARD_PENALTY
                if sl_i >= hard_c
                else sp_pen_val * float(sl_i - soft_s + 1)
            )
            logits_v[i, sampling_batch_state.PANEL_SINGLE_STEP_MASKS[sp_i]] -= step_pen
        if (
            drum_rep_flags[i]
            and drum_rep_bonuses[i] > 0.0
            and sp_i >= 0
            and float(holding_mat[b, sp_i]) <= 0.5
        ):
            logits_v[i, sampling.single_tap_code_for_panel(sp_i)] += np.float32(
                drum_rep_bonuses[i]
            )

    ds_masks: dict[int, np.ndarray] = {}
    if bool(np.any(doublestep_penalty > 0.0)) or need_xover_legal:
        for i, b in enumerate(rows_list):
            if int(tracker.hold_bits[b]) != 0 and (
                doublestep_penalty[i] > 0.0 or crossover_penalty[i] < 0.0
            ):
                ts_b = ref_charts[b].times_sec
                step_t = (
                    float(ts_b[t])
                    if ts_b is not None and 0 <= t < int(ts_b.shape[0])
                    else None
                )
                dm = sampling._doublestep_single_press_mask(
                    foot_states[b], step_time_sec=step_t
                )
                if dm is not None:
                    ds_masks[i] = dm

    if bool(np.any(crossover_penalty != 0.0)):
        if crossed_full_np is not None:
            cr_sub = crossed_full_np[row_indices]
            pos_x = crossover_penalty > 0.0
            if bool(np.any(pos_x)):
                p_idx = np.flatnonzero(pos_x)
                cr_mask = cr_sub[p_idx] > 0.0
                if bool(np.any(cr_mask)):
                    logits_v[p_idx] -= (
                        cr_mask * crossover_penalty[p_idx, None]
                    ).astype(np.float32)

            neg_x = crossover_penalty < 0.0
            if bool(np.any(neg_x)):
                n_idx = np.flatnonzero(neg_x)
                eff_n = eff_legal[n_idx] & (logits_v[n_idx] > -1e8)
                pot = np.any(
                    eff_n[:, _SINGLE_TAP_IDX]
                    & (cr_sub[n_idx][:, _SINGLE_TAP_IDX] > 0.0),
                    axis=-1,
                )
                if bool(np.any(pot)):
                    cand_rows = n_idx[pot]
                    raw_p, ok_p = _compute_raw_probs_batched(
                        logits_v[cand_rows], valid_mask=eff_n[pot]
                    )
                    for k, row_i in enumerate(cand_rows.tolist()):
                        if not ok_p[k]:
                            continue
                        cm = (
                            _SINGLE_TAP_MASK
                            & eff_n[pot][k]
                            & (raw_p[k] >= sampling.DEFAULT_CROSSOVER_MIN_RAW_PROB)
                            & (cr_sub[row_i] > 0.0)
                        )
                        dm = ds_masks.get(row_i)
                        if dm is not None:
                            cm &= ~dm
                        if bool(np.any(cm)):
                            logits_v[row_i, cm] += float(-crossover_penalty[row_i])
        else:
            for i, b in enumerate(rows_list):
                xp = float(crossover_penalty[i])
                if xp != 0.0:
                    ch = ref_charts[b]
                    logits_v[i] = sampling.apply_crossover_penalty(
                        logits_v[i],
                        foot_states[b],
                        penalty=xp,
                        step_beat=float(ch.beats[t]),
                        step_time_sec=float(ch.times_sec[t]),
                        legal_mask=eff_legal[i] if xp < 0.0 else None,
                    )

    for row_i, dm in ds_masks.items():
        dp = float(doublestep_penalty[row_i])
        if dp > 0.0:
            logits_v[row_i, dm] -= dp

    if (
        extreme_twist_penalty is not None
        and facing_states is not None
        and bool(np.any(extreme_twist_penalty > 0.0))
    ):
        for i, b in enumerate(rows_list):
            et_pen = float(extreme_twist_penalty[i])
            if et_pen <= 0.0:
                continue
            fs_b = facing_states[b]
            if fs_b is None:
                continue
            ch = ref_charts[b]
            t_mask = sampling.compute_extreme_twist_mask(
                foot_states[b],
                fs_b,
                step_beat=float(ch.beats[t]) if t < int(ch.beats.shape[0]) else None,
                step_time_sec=(
                    float(ch.times_sec[t]) if t < int(ch.times_sec.shape[0]) else None
                ),
            )
            if t_mask is not None:
                logits_v[i, t_mask] -= np.float32(et_pen)

    for _ft_name, _ft_arr, _allow_zero in (
        ("fast_jack_penalty", fast_jack_penalty, True),
        ("fast_jump_overlap_penalty", fast_jump_overlap_penalty, True),
        ("fast_jack_max_dt_sec", fast_jack_max_dt_sec, False),
    ):
        if _ft_arr is None:
            continue
        if _ft_arr.dtype == np.bool_ or (
            _ft_arr.dtype == object
            and any(isinstance(x, (bool, np.bool_)) for x in _ft_arr.flat)
        ):
            raise ValueError(f"{_ft_name} entries must be non-bool floats")
        _ft_vals = np.asarray(_ft_arr, dtype=np.float64)
        _ok = bool(np.all(np.isfinite(_ft_vals))) and (
            bool(np.all(_ft_vals >= 0.0))
            if _allow_zero
            else bool(np.all(_ft_vals > 0.0))
        )
        if not _ok:
            _bound = ">= 0.0" if _allow_zero else "> 0.0"
            raise ValueError(f"{_ft_name} entries must be finite and {_bound}")
    ft_cfg = sampling.get_active_fast_transition_guard()
    ft_fj_active = (
        fast_jack_penalty is not None and bool(np.any(fast_jack_penalty > 0.0))
    ) or (fast_jack_penalty is None and ft_cfg.fast_jack_penalty > 0.0)
    ft_fjo_active = (
        fast_jump_overlap_penalty is not None
        and bool(np.any(fast_jump_overlap_penalty > 0.0))
    ) or (fast_jump_overlap_penalty is None and ft_cfg.fast_jump_overlap_penalty > 0.0)
    if (ft_fj_active or ft_fjo_active) and t > 0:
        for i, b in enumerate(rows_list):
            row_fj = (
                float(fast_jack_penalty[i])
                if fast_jack_penalty is not None
                else ft_cfg.fast_jack_penalty
            )
            row_fjo = (
                float(fast_jump_overlap_penalty[i])
                if fast_jump_overlap_penalty is not None
                else ft_cfg.fast_jump_overlap_penalty
            )
            if row_fj <= 0.0 and row_fjo <= 0.0:
                continue
            row_max_dt = (
                float(fast_jack_max_dt_sec[i])
                if fast_jack_max_dt_sec is not None
                else ft_cfg.max_dt_sec
            )
            sampling.apply_fast_transition_guards_inplace(
                logits_v[i],
                generated_lists[b],
                ref_charts[b].times_sec,
                t,
                fast_jack_penalty=row_fj,
                fast_jump_overlap_penalty=row_fjo,
                max_dt_sec=row_max_dt,
                legal_mask=eff_legal[i] if enforce_validity else None,
            )

    fg_cfg = sampling.get_active_fourgram_rep_guard()
    fg_row_active = (
        fourgram_rep_penalty is not None and bool(np.any(fourgram_rep_penalty > 0.0))
    ) or (fourgram_rep_penalty is None and fg_cfg.is_active)
    if fg_row_active and t >= 3:
        hit_rows: list[int] = []
        hit_cols: list[int] = []
        hit_vals: list[float] = []
        fg_bufs = tracker.fourgram_buffers
        if fg_bufs is None or len(fg_bufs) != tracker.b_cnt:
            fg_bufs = [
                sampling.FourgramRingBuffer(window=fg_cfg.window)
                for _ in range(tracker.b_cnt)
            ]
            for b_init in range(tracker.b_cnt):
                fg_bufs[b_init].rebuild(generated_lists[b_init])
            tracker.fourgram_buffers = fg_bufs
        for i, b in enumerate(rows_list):
            eff_pen = (
                float(fourgram_rep_penalty[i])
                if fourgram_rep_penalty is not None
                else float(fg_cfg.penalty)
            )
            if eff_pen <= 0.0 or len(generated_lists[b]) < 3:
                continue
            matches = fg_bufs[b].matched_next_codes()
            if matches:
                for code in matches:
                    hit_rows.append(i)
                    hit_cols.append(code)
                    hit_vals.append(eff_pen)
        if hit_rows:
            np.add.at(
                logits_v,
                (
                    np.asarray(hit_rows, dtype=np.intp),
                    np.asarray(hit_cols, dtype=np.intp),
                ),
                -np.asarray(hit_vals, dtype=logits_v.dtype),
            )

    if trill_penalty is not None and (
        trill_penalty.dtype == np.bool_
        or not (
            bool(np.all(np.isfinite(trill_penalty)))
            and bool(np.all(trill_penalty >= 0.0))
        )
    ):
        raise ValueError("trill_penalty entries must be finite and >= 0.0")
    tg_cfg = sampling.get_active_trill_guard()
    tg_row_active = (
        trill_penalty is not None and bool(np.any(trill_penalty > 0.0))
    ) or (trill_penalty is None and tg_cfg.is_active)
    if tg_row_active and tg_cfg.max_penalty > 0.0:
        for i, b in enumerate(rows_list):
            eff_trill_pen = (
                float(trill_penalty[i])
                if trill_penalty is not None
                else float(tg_cfg.penalty)
            )
            if eff_trill_pen > 0.0:
                sampling.apply_trill_damping_inplace(
                    logits_v[i],
                    generated_lists[b],
                    penalty=eff_trill_pen,
                    min_run=tg_cfg.min_run,
                    max_penalty=tg_cfg.max_penalty,
                )

    if cycle_penalty is not None and (
        cycle_penalty.dtype == np.bool_
        or not (
            bool(np.all(np.isfinite(cycle_penalty)))
            and bool(np.all(cycle_penalty >= 0.0))
        )
    ):
        raise ValueError("cycle_penalty entries must be finite and >= 0.0")
    cg_cfg = sampling.get_active_cycle_guard()
    cg_row_active = (
        cycle_penalty is not None and bool(np.any(cycle_penalty > 0.0))
    ) or (cycle_penalty is None and cg_cfg.is_active)
    if cg_row_active and cg_cfg.max_penalty > 0.0:
        for i, b in enumerate(rows_list):
            eff_cycle_pen = (
                float(cycle_penalty[i])
                if cycle_penalty is not None
                else float(cg_cfg.penalty)
            )
            if eff_cycle_pen > 0.0:
                sampling.apply_cycle_damping_inplace(
                    logits_v[i],
                    generated_lists[b],
                    penalty=eff_cycle_pen,
                    min_period=cg_cfg.min_period,
                    max_period=cg_cfg.max_period,
                    min_run=cg_cfg.min_run,
                    min_extra=cg_cfg.min_extra,
                    max_penalty=cg_cfg.max_penalty,
                )

    if enforce_validity:
        logits_v = np.where(legal_np[row_indices], logits_v, np.float32(-1e9))
    return logits_v


__all__ = [
    "apply_rep_penalty_row_inplace",
    "score_step_logits_batched",
]
