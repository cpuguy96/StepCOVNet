"""Full-chart static and candidate meta-stacker feature builders."""

from __future__ import annotations

import collections.abc

import numpy as np

from stepcovnet.stacking.meta_stacker_features import constants as feat_const
from stepcovnet.stacking.meta_stacker_features import crossed, groups, stage1_aux
from stepcovnet.stage2 import constants, datasets, hold_state

__all__ = [
    "build_chart_cand_features",
    "build_chart_static_features",
]


def _compute_kind_calibration_extras_seq(
    probs_all: np.ndarray,
    base_p: np.ndarray,
    base_lp_k: np.ndarray,
    p_mk: np.ndarray,
    top_idx: np.ndarray,
    bb_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-backbone and 5-way note-kind calibration features over ``T``."""
    n_steps = int(top_idx.shape[0])
    k_val = int(top_idx.shape[1])
    nk_oh_f64 = feat_const._NOTE_KIND_ONEHOT.astype(np.float64)
    nk_m = probs_all @ nk_oh_f64  # (M, T, 5)
    nk_base = np.clip(base_p @ nk_oh_f64, feat_const.META_PROB_EPS, 1.0)  # (T, 5)
    nk_base_lp = np.log(nk_base)  # (T, 5)
    cand_nk_oh = nk_oh_f64[top_idx]  # (T, K, 5)

    cand_nk_base = np.einsum("tkf,tf->tk", cand_nk_oh, nk_base)
    cand_share_of_nk = np.exp(base_lp_k) / np.maximum(
        cand_nk_base, feat_const.META_VAR_EPS
    )
    nk_m_std_cand = np.einsum("tkf,tf->tk", cand_nk_oh, nk_m.std(axis=0))

    if bb_weights is not None:
        bb_w_f64 = bb_weights.astype(np.float64)
        p_bb_k = np.einsum("gm,mtk->gtk", bb_w_f64, p_mk)
        nk_bb = np.einsum("gm,mtf->gtf", bb_w_f64, nk_m)
        bb_cand_p_diff = p_bb_k[0] - p_bb_k[1]
        bb_cand_lp_diff = np.log(
            np.clip(p_bb_k[0], feat_const.META_PROB_EPS, 1.0)
        ) - np.log(np.clip(p_bb_k[1], feat_const.META_PROB_EPS, 1.0))
        bb_nk_diff = nk_bb[0] - nk_bb[1]
        cand_bb_nk_diff = np.einsum("tkf,tf->tk", cand_nk_oh, bb_nk_diff)
        bb_nk_l1 = 0.5 * np.sum(np.abs(bb_nk_diff), axis=-1)
    else:
        bb_cand_p_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_cand_lp_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_nk_diff = np.zeros((n_steps, constants.N_NOTE_KINDS), dtype=np.float64)
        cand_bb_nk_diff = np.zeros((n_steps, k_val), dtype=np.float64)
        bb_nk_l1 = np.zeros((n_steps,), dtype=np.float64)

    cand_extra = np.stack(
        [
            cand_nk_base,
            cand_share_of_nk,
            nk_m_std_cand,
            bb_cand_p_diff,
            bb_cand_lp_diff,
            cand_bb_nk_diff,
        ],
        axis=-1,
    ).astype(np.float32)

    nk_ent = -np.sum(nk_base * nk_base_lp, axis=-1) / feat_const._LOG_N_NOTE_KINDS
    nk_sorted = np.sort(nk_base, axis=-1)[:, ::-1]
    nk_top1_top2_margin = np.log(nk_sorted[:, 0]) - np.log(nk_sorted[:, 1])
    nk_hs_minus_tap_lp = nk_base_lp[:, 2] - nk_base_lp[:, 0]
    nk_jmp_minus_tap_lp = nk_base_lp[:, 1] - nk_base_lp[:, 0]
    step_extra = np.concatenate(
        [
            nk_base.astype(np.float32),
            np.stack(
                [
                    nk_ent,
                    nk_top1_top2_margin,
                    nk_hs_minus_tap_lp,
                    nk_jmp_minus_tap_lp,
                ],
                axis=-1,
            ).astype(np.float32),
            bb_nk_diff.astype(np.float32),
            bb_nk_l1[:, None].astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)
    return cand_extra, step_extra


def build_chart_static_features(
    model_probs_list: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
    stage1_aux_probs: np.ndarray | None = None,
    top_k: int = feat_const.DEFAULT_META_TOP_K,
    scores_are_logits: bool = False,
) -> feat_const.ChartStaticMetaFeatures:
    """Vectorized state-independent feature extraction over all steps of ``chart``.

    Args:
        model_probs_list: Sequence of ``M`` per-chart ``(T, 256)`` probability
            (or logit) arrays.
        chart: Ground-truth :class:`SelectionChart`.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model.
        model_backbones: Optional audio backbone tags per model.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        top_k: Candidate slate size per step.
        scores_are_logits: Set False for probability arrays, True for logits.

    Returns:
        :class:`feat_const.ChartStaticMetaFeatures` with static features populated across
        all ``T`` steps and dynamic hold/stance slots zero-initialized.

    Raises:
        ValueError: If ``model_probs_list`` is empty or array shapes mismatch.
    """
    n_models = len(model_probs_list)
    if n_models < 1:
        raise ValueError("model_probs_list must contain at least one model array")
    n_steps = int(chart.n_steps)
    k_val = max(1, min(int(top_k), constants.N_ARROW_CLASSES))
    eff_s1_mode = feat_const.normalize_stage1_aux_mode(stage1_aux_mode)
    f_cand = feat_const.cand_feature_dim(
        n_models,
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=eff_s1_mode,
    )
    f_step = feat_const.step_feature_dim(
        n_models,
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=eff_s1_mode,
    )

    if n_steps == 0:
        return feat_const.ChartStaticMetaFeatures(
            top_idx=np.zeros((0, k_val), dtype=np.int64),
            base_lp_topk=np.zeros((0, k_val), dtype=np.float32),
            cand_xf=np.zeros((0, k_val, f_cand), dtype=np.float32),
            step_xf=np.zeros((0, f_step), dtype=np.float32),
            base_lp_full=np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32),
            top_w=np.zeros((0, k_val), dtype=np.float32),
        )

    for arr in model_probs_list:
        if arr.shape != (n_steps, constants.N_ARROW_CLASSES):
            raise ValueError(
                f"Expected shape ({n_steps}, {constants.N_ARROW_CLASSES}), got {arr.shape}"
            )

    w_arr = groups.normalize_weights(n_models, weights)
    fam_groups = groups.resolve_family_groups(n_models, model_families)
    bb_groups = (
        groups.resolve_backbone_groups(n_models, model_backbones)
        if use_kind_calibration_features
        else []
    )
    bb_weights = groups.compute_backbone_weights(n_models, w_arr, bb_groups)
    diff_idx = feat_const.difficulty_to_index(chart.difficulty)
    diff_onehot = np.zeros((len(constants.DIFFICULTY_LABELS),), dtype=np.float32)
    diff_onehot[diff_idx] = 1.0

    stacked = np.stack(
        [np.asarray(a, dtype=np.float64) for a in model_probs_list], axis=0
    )
    if scores_are_logits:
        shifted = stacked - np.max(stacked, axis=-1, keepdims=True)
        exp_m = np.exp(shifted)
        probs_all = exp_m / np.maximum(
            np.sum(exp_m, axis=-1, keepdims=True), feat_const.META_NORM_EPS
        )
    else:
        probs_all = np.maximum(stacked, 0.0)
        probs_all = probs_all / np.maximum(
            np.sum(probs_all, axis=-1, keepdims=True), feat_const.META_NORM_EPS
        )
    probs_all = np.clip(probs_all, feat_const.META_PROB_EPS, 1.0)
    lp_all = np.log(probs_all)

    base_p = np.einsum("m,mtc->tc", w_arr, probs_all)
    base_p = base_p / np.maximum(
        base_p.sum(axis=-1, keepdims=True), feat_const.META_NORM_EPS
    )
    base_lp_full = np.log(np.clip(base_p, feat_const.META_NORM_EPS, 1.0)).astype(
        np.float32
    )

    top_idx = np.argsort(-base_lp_full, axis=-1, kind="stable")[:, :k_val].astype(
        np.int64
    )
    base_lp_k = np.take_along_axis(base_lp_full, top_idx, axis=-1).astype(np.float64)

    p_mk = np.take_along_axis(probs_all, top_idx[None, :, :], axis=-1)
    lp_mk = np.take_along_axis(lp_all, top_idx[None, :, :], axis=-1)
    lp_rel = lp_mk - base_lp_k[None, :, :]

    top1_cls = np.argmax(probs_all, axis=-1)
    top3_k = min(3, constants.N_ARROW_CLASSES)
    top3_cls = np.argpartition(-probs_all, top3_k - 1, axis=-1)[:, :, :top3_k]
    top1_vote = np.mean(top1_cls[:, :, None] == top_idx[None, :, :], axis=0)
    top3_vote = np.mean(
        np.any(top3_cls[:, :, :, None] == top_idx[None, :, None, :], axis=2),
        axis=0,
    )

    if fam_groups:
        fam_lp = np.stack([lp_mk[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_range = fam_lp.max(axis=0) - fam_lp.min(axis=0)
        fam_std = fam_lp.std(axis=0)
        p_top1 = probs_all[:, np.arange(n_steps, dtype=np.int64), top_idx[:, 0]]
        fam_top1_p = np.stack([p_top1[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_top1_spread = fam_top1_p.std(axis=0)
    else:
        fam_range = np.zeros((n_steps, k_val), dtype=np.float64)
        fam_std = np.zeros((n_steps, k_val), dtype=np.float64)
        fam_top1_spread = np.zeros((n_steps,), dtype=np.float64)

    rank_norm_1d = (
        np.arange(k_val, dtype=np.float32) / max(1.0, float(k_val - 1))
    ).astype(np.float64)
    rank_norm = np.broadcast_to(rank_norm_1d[None, :], (n_steps, k_val))
    gap_top1 = (base_lp_k - base_lp_k[:, :1]).astype(np.float32)

    cand_stats = np.stack(
        [
            lp_mk.mean(axis=0),
            lp_mk.std(axis=0),
            lp_mk.min(axis=0),
            lp_mk.max(axis=0),
            p_mk.mean(axis=0),
            p_mk.std(axis=0),
            p_mk.max(axis=0),
            top1_vote,
            top3_vote,
            fam_range,
            fam_std,
            rank_norm,
            gap_top1.astype(np.float64),
        ],
        axis=-1,
    ).astype(np.float32)

    zero_dyn = np.zeros((n_steps, k_val, 2), dtype=np.float32)
    cand_xf_parts = [
        np.transpose(lp_mk, (1, 2, 0)).astype(np.float32),
        np.transpose(lp_rel, (1, 2, 0)).astype(np.float32),
        np.transpose(p_mk, (1, 2, 0)).astype(np.float32),
        cand_stats,
        feat_const._NOTE_KIND_ONEHOT[top_idx],
        feat_const._ACTIVE_PANEL_FRAC[top_idx, None],
        zero_dyn,
    ]
    step_extra_parts: list[np.ndarray] = []
    if use_kind_calibration_features:
        cand_extra, step_extra_kc = _compute_kind_calibration_extras_seq(
            probs_all,
            base_p,
            base_lp_k,
            p_mk,
            top_idx,
            bb_weights,
        )
        cand_xf_parts.append(cand_extra)
        step_extra_parts.append(step_extra_kc)
    if eff_s1_mode != "none":
        s1_cand_extra, s1_step_extra = stage1_aux.compute_stage1_aux_extras_seq(
            base_p,
            top_idx,
            stage1_aux_probs,
            mode=eff_s1_mode,
        )
        cand_xf_parts.append(s1_cand_extra)
        step_extra_parts.append(s1_step_extra)
    cand_xf = np.concatenate(cand_xf_parts, axis=-1).astype(np.float32)

    base_p_clip = np.clip(base_p, feat_const.META_PROB_EPS, 1.0)
    mix_ent = (
        -np.sum(base_p_clip * np.log(base_p_clip), axis=-1)
        / feat_const._LOG_N_ARROW_CLASSES
    )
    m_ent = -np.sum(probs_all * lp_all, axis=-1) / feat_const._LOG_N_ARROW_CLASSES
    ent_mean = m_ent.mean(axis=0)
    ent_std = m_ent.std(axis=0)
    js_div = np.maximum(0.0, mix_ent - ent_mean)
    top1_agree = np.mean(top1_cls == top_idx[:, 0][None, :], axis=0)

    top1_top2_margin = base_lp_k[:, 0] - base_lp_k[:, min(1, k_val - 1)]
    top1_top5_margin = base_lp_k[:, 0] - base_lp_k[:, min(4, k_val - 1)]
    topk_mass = np.clip(
        np.sum(np.take_along_axis(base_p, top_idx, axis=-1), axis=-1), 0.0, 1.0
    )

    progress = (
        np.arange(n_steps, dtype=np.float64) / float(max(1, n_steps - 1))
        if n_steps > 1
        else np.zeros((1,), dtype=np.float64)
    )
    db_prev_norm = (
        np.log1p(
            np.clip(
                np.asarray(chart.delta_beat_prev, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / feat_const._LOG1P_MAX_BEATS
    )
    db_next_norm = (
        np.log1p(
            np.clip(
                np.asarray(chart.delta_beat_next, dtype=np.float64),
                0.0,
                float(constants.MAX_DELTA_BEATS),
            )
        )
        / feat_const._LOG1P_MAX_BEATS
    )
    hold_zeros = np.zeros((n_steps, constants.N_PANELS), dtype=np.float32)
    diff_oh_seq = np.broadcast_to(
        diff_onehot[None, :], (n_steps, len(constants.DIFFICULTY_LABELS))
    ).copy()

    top_w = np.exp(base_lp_k - np.max(base_lp_k, axis=-1, keepdims=True))
    top_w = top_w / np.maximum(
        np.sum(top_w, axis=-1, keepdims=True), feat_const.META_NORM_EPS
    )
    cand_f64 = cand_xf.astype(np.float64)
    pool_mean = np.sum(top_w[:, :, None] * cand_f64, axis=1)
    pool_var = np.sum(
        top_w[:, :, None] * (cand_f64 - pool_mean[:, None, :]) ** 2,
        axis=1,
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + feat_const.META_VAR_EPS)

    scalar_head = np.stack(
        [
            progress,
            mix_ent,
            ent_mean,
            ent_std,
            js_div,
            top1_agree,
            fam_top1_spread,
            top1_top2_margin,
            top1_top5_margin,
            topk_mass,
            db_prev_norm,
            db_next_norm,
        ],
        axis=-1,
    ).astype(np.float32)
    scalar_parts = [scalar_head, hold_zeros, diff_oh_seq]
    if step_extra_parts:
        scalar_parts.extend(step_extra_parts)
    step_xf = np.concatenate(
        [
            *scalar_parts,
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ],
        axis=-1,
    ).astype(np.float32)

    return feat_const.ChartStaticMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_k.astype(np.float32),
        cand_xf=cand_xf,
        step_xf=step_xf,
        base_lp_full=base_lp_full,
        top_w=top_w.astype(np.float32),
    )


def build_chart_cand_features(
    model_probs_list: collections.abc.Sequence[np.ndarray],
    chart: datasets.SelectionChart,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
    stage1_aux_probs: np.ndarray | None = None,
    top_k: int = feat_const.DEFAULT_META_TOP_K,
    scores_are_logits: bool = False,
    history_codes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal meta-stacker sequence tensors for an entire chart.

    Matches step-by-step :func:`build_step_cand_features` identically while
    advancing causal hold and 2-foot stance states from ``history_codes`` (or
    ``chart.arrow_codes`` by default).

    Args:
        model_probs_list: Sequence of ``M`` per-chart ``(T, 256)`` probability
            (or logit) arrays.
        chart: Ground-truth :class:`SelectionChart` supplying timings, beat gaps,
            difficulty, and arrow targets.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model.
        model_backbones: Optional audio backbone tags per model.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        top_k: Candidate slate size per step.
        scores_are_logits: Set False for probability arrays (default), True for logits.
        history_codes: Optional ``(T,)`` arrow code trajectory used to advance
            causal hold and stance state instead of ``chart.arrow_codes``.

    Returns:
        Tuple ``(top_idx, base_lp_topk, cand_xf, step_xf, cand_valid, base_lp_full)``
        with leading time dimension ``T = chart.n_steps``.

    Raises:
        ValueError: If model arrays have mismatched shapes or lengths.
    """
    n_models = len(model_probs_list)
    eff_s1_mode = feat_const.normalize_stage1_aux_mode(stage1_aux_mode)
    static = build_chart_static_features(
        model_probs_list,
        chart,
        weights=weights,
        model_families=model_families,
        model_backbones=model_backbones,
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=eff_s1_mode,
        stage1_aux_probs=stage1_aux_probs,
        top_k=top_k,
        scores_are_logits=scores_are_logits,
    )
    n_steps = int(chart.n_steps)
    k_val = int(static.top_idx.shape[1])
    if n_steps == 0:
        return (
            static.top_idx,
            static.base_lp_topk,
            static.cand_xf,
            static.step_xf,
            np.zeros((0, k_val), dtype=bool),
            static.base_lp_full,
        )

    state_codes = (
        np.asarray(history_codes, dtype=np.int64)
        if history_codes is not None
        else np.asarray(chart.arrow_codes, dtype=np.int64)
    )
    if state_codes.shape != (n_steps,):
        raise ValueError(
            f"Expected history_codes shape ({n_steps},), got {state_codes.shape}"
        )

    top_idx_seq = static.top_idx
    cand_xf_seq = static.cand_xf
    step_xf_seq = static.step_xf
    cand_valid_seq = np.empty((n_steps, k_val), dtype=bool)

    valid_col = 3 * n_models + 19
    crossed_col = 3 * n_models + 20
    f_cand = int(cand_xf_seq.shape[-1])
    pool_mean_off = feat_const.step_pool_mean_offset(
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=eff_s1_mode,
    )
    pool_std_off = pool_mean_off + f_cand

    valid_lut = hold_state.valid_action_mask_table()
    hold_vec_lut = hold_state.hold_bits_vec_table()
    hold_next_lut = hold_state.hold_bits_next_table()

    hold_bits = 0
    foot_state = hold_state.FootStanceState()
    beats_arr = np.asarray(chart.beats, dtype=np.float64)
    times_arr = np.asarray(chart.times_sec, dtype=np.float64)

    for t in range(n_steps):
        t_idx_row = top_idx_seq[t]
        is_last_i = 1 if t == n_steps - 1 else 0
        c_valid = valid_lut[hold_bits, is_last_i, 0, t_idx_row]
        cand_valid_seq[t] = c_valid
        cand_xf_seq[t, :, valid_col] = c_valid
        b_val = float(beats_arr[t])
        t_val = float(times_arr[t])
        cand_xf_seq[t, :, crossed_col] = crossed.step_crossed_row(
            foot_state, b_val, t_val
        )[t_idx_row]
        step_xf_seq[t, 12:16] = hold_vec_lut[hold_bits]

        state_code = int(state_codes[t])
        if 0 <= state_code < constants.N_ARROW_CLASSES:
            hold_bits = int(hold_next_lut[hold_bits, state_code])
        foot_state = hold_state.update_foot_stance_state(
            foot_state,
            state_code,
            b_val,
            t_val,
        )

    # Refresh pool_mean and pool_std strictly for the two dynamic columns.
    top_w_f64 = static.top_w.astype(np.float64)[:, :, None]
    dyn_2 = cand_xf_seq[:, :, valid_col : crossed_col + 1].astype(np.float64)
    dyn_mean = np.sum(top_w_f64 * dyn_2, axis=1)
    dyn_var = np.sum(top_w_f64 * (dyn_2 - dyn_mean[:, None, :]) ** 2, axis=1)
    dyn_std = np.sqrt(np.maximum(dyn_var, 0.0) + feat_const.META_VAR_EPS)
    step_xf_seq[:, pool_mean_off + valid_col : pool_mean_off + crossed_col + 1] = (
        dyn_mean.astype(np.float32)
    )
    step_xf_seq[:, pool_std_off + valid_col : pool_std_off + crossed_col + 1] = (
        dyn_std.astype(np.float32)
    )

    return (
        top_idx_seq,
        static.base_lp_topk,
        cand_xf_seq,
        step_xf_seq,
        cand_valid_seq,
        static.base_lp_full,
    )
