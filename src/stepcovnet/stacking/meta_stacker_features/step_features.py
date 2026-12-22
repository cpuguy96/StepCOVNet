"""Single-step online meta-stacker feature extraction for autoregressive decoding."""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from stepcovnet.stacking.meta_stacker_features import constants as feat_const
from stepcovnet.stacking.meta_stacker_features import crossed, groups, stage1_aux
from stepcovnet.stage2 import constants, hold_state

__all__ = ["build_step_cand_features"]


def _compute_kind_calibration_extras(
    p_m: np.ndarray,
    base_p: np.ndarray,
    base_lp_k: np.ndarray,
    p_mk: np.ndarray,
    top_idx: np.ndarray,
    bb_weights: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute cross-backbone and 5-way note-kind calibration features."""
    k_val = int(top_idx.shape[0])
    nk_m = p_m @ feat_const._NOTE_KIND_ONEHOT.astype(np.float64)
    nk_base = np.clip(
        base_p @ feat_const._NOTE_KIND_ONEHOT.astype(np.float64),
        feat_const.META_PROB_EPS,
        1.0,
    )
    nk_base_lp = np.log(nk_base)
    cand_nk_oh = feat_const._NOTE_KIND_ONEHOT[top_idx].astype(np.float64)

    cand_nk_base = cand_nk_oh @ nk_base
    cand_share_of_nk = np.exp(base_lp_k) / np.maximum(
        cand_nk_base, feat_const.META_VAR_EPS
    )
    nk_m_std_cand = cand_nk_oh @ nk_m.std(axis=0)

    if bb_weights is not None:
        bb_w_f64 = bb_weights.astype(np.float64)
        p_bb_k = bb_w_f64 @ p_mk
        nk_bb = bb_w_f64 @ nk_m
        bb_cand_p_diff = p_bb_k[0] - p_bb_k[1]
        bb_cand_lp_diff = np.log(
            np.clip(p_bb_k[0], feat_const.META_PROB_EPS, 1.0)
        ) - np.log(np.clip(p_bb_k[1], feat_const.META_PROB_EPS, 1.0))
        bb_nk_diff = nk_bb[0] - nk_bb[1]
        cand_bb_nk_diff = cand_nk_oh @ bb_nk_diff
        bb_nk_l1 = 0.5 * float(np.sum(np.abs(bb_nk_diff)))
    else:
        bb_cand_p_diff = np.zeros((k_val,), dtype=np.float64)
        bb_cand_lp_diff = np.zeros((k_val,), dtype=np.float64)
        bb_nk_diff = np.zeros((constants.N_NOTE_KINDS,), dtype=np.float64)
        cand_bb_nk_diff = np.zeros((k_val,), dtype=np.float64)
        bb_nk_l1 = 0.0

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

    nk_ent = float(-np.sum(nk_base * nk_base_lp) / feat_const._LOG_N_NOTE_KINDS)
    nk_sorted = np.sort(nk_base)[::-1]
    nk_top1_top2_margin = float(
        math.log(float(nk_sorted[0])) - math.log(float(nk_sorted[1]))
    )
    nk_hs_minus_tap_lp = float(nk_base_lp[2] - nk_base_lp[0])
    nk_jmp_minus_tap_lp = float(nk_base_lp[1] - nk_base_lp[0])
    step_extra = np.concatenate(
        [
            nk_base.astype(np.float32),
            np.array(
                [
                    nk_ent,
                    nk_top1_top2_margin,
                    nk_hs_minus_tap_lp,
                    nk_jmp_minus_tap_lp,
                ],
                dtype=np.float32,
            ),
            bb_nk_diff.astype(np.float32),
            np.array([bb_nk_l1], dtype=np.float32),
        ]
    ).astype(np.float32)
    return cand_extra, step_extra


def _extract_step_meta_features_from_dists(
    p_m: np.ndarray,
    lp_m: np.ndarray,
    *,
    w_arr: np.ndarray,
    fam_groups: list[list[int]],
    bb_weights: np.ndarray | None = None,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
    stage1_aux_probs: np.ndarray | None = None,
    holding: np.ndarray,
    is_last_step: bool,
    progress: float,
    delta_beat_prev: float,
    delta_beat_next: float,
    diff_onehot: np.ndarray,
    foot_state: hold_state.FootStanceState | None,
    step_beat: float | None,
    step_time_sec: float | None,
    top_k: int,
) -> feat_const.StepMetaFeatures:
    k_val = max(1, min(int(top_k), constants.N_ARROW_CLASSES))

    base_p = np.einsum("m,mc->c", w_arr, p_m)
    base_p = base_p / max(float(base_p.sum()), feat_const.META_NORM_EPS)
    base_lp_full = np.log(np.clip(base_p, feat_const.META_NORM_EPS, 1.0)).astype(
        np.float32
    )

    top_idx = np.argsort(-base_lp_full, kind="stable")[:k_val].astype(np.int64)
    base_lp_k = base_lp_full[top_idx].astype(np.float64)

    p_mk = p_m[:, top_idx]
    lp_mk = lp_m[:, top_idx]
    lp_rel = lp_mk - base_lp_k[None, :]

    top1_cls = np.argmax(p_m, axis=-1)
    top3_k = min(3, constants.N_ARROW_CLASSES)
    top3_cls = np.argpartition(-p_m, top3_k - 1, axis=-1)[:, :top3_k]
    top1_vote = np.mean(top1_cls[:, None] == top_idx[None, :], axis=0)
    top3_vote = np.mean(
        np.any(top3_cls[:, :, None] == top_idx[None, None, :], axis=1),
        axis=0,
    )

    if fam_groups:
        fam_lp = np.stack([lp_mk[grp].mean(axis=0) for grp in fam_groups], axis=0)
        fam_range = fam_lp.max(axis=0) - fam_lp.min(axis=0)
        fam_std = fam_lp.std(axis=0)
        fam_top1_p = np.array([p_m[grp, int(top_idx[0])].mean() for grp in fam_groups])
        fam_top1_spread = float(fam_top1_p.std())
    else:
        fam_range = np.zeros((k_val,), dtype=np.float64)
        fam_std = np.zeros((k_val,), dtype=np.float64)
        fam_top1_spread = 0.0

    legal_full = hold_state.valid_action_mask(holding, is_last_step=is_last_step)
    cand_valid = legal_full[top_idx]
    crossed_k = crossed.crossed_mask_for_candidates(
        top_idx, foot_state, step_beat, step_time_sec
    )

    rank_norm = np.arange(k_val, dtype=np.float32) / max(1.0, float(k_val - 1))
    gap_top1 = (base_lp_k - base_lp_k[0]).astype(np.float32)

    cand_xf_parts = [
        lp_mk.T.astype(np.float32),
        lp_rel.T.astype(np.float32),
        p_mk.T.astype(np.float32),
        np.stack(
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
                rank_norm.astype(np.float64),
                gap_top1.astype(np.float64),
            ],
            axis=-1,
        ).astype(np.float32),
        feat_const._NOTE_KIND_ONEHOT[top_idx],
        feat_const._ACTIVE_PANEL_FRAC[top_idx, None],
        cand_valid.astype(np.float32)[:, None],
        crossed_k[:, None],
    ]
    step_extra_parts: list[np.ndarray] = []
    if use_kind_calibration_features:
        cand_extra, step_extra_kc = _compute_kind_calibration_extras(
            p_m,
            base_p,
            base_lp_k,
            p_mk,
            top_idx,
            bb_weights,
        )
        cand_xf_parts.append(cand_extra)
        step_extra_parts.append(step_extra_kc)
    eff_s1_mode = feat_const.normalize_stage1_aux_mode(stage1_aux_mode)
    if eff_s1_mode != "none":
        s1_cand_extra, s1_step_extra = stage1_aux.compute_stage1_aux_extras_step(
            base_p,
            top_idx,
            stage1_aux_probs,
            mode=eff_s1_mode,
        )
        cand_xf_parts.append(s1_cand_extra)
        step_extra_parts.append(s1_step_extra)
    cand_xf = np.concatenate(cand_xf_parts, axis=-1).astype(np.float32)

    base_p_clip = np.clip(base_p, feat_const.META_PROB_EPS, 1.0)
    mix_ent = float(
        -np.sum(base_p_clip * np.log(base_p_clip)) / feat_const._LOG_N_ARROW_CLASSES
    )
    m_ent = -np.sum(p_m * lp_m, axis=-1) / feat_const._LOG_N_ARROW_CLASSES
    ent_mean = float(m_ent.mean())
    ent_std = float(m_ent.std())
    js_div = max(0.0, mix_ent - ent_mean)
    top1_agree = float(np.mean(top1_cls == int(top_idx[0])))

    top1_top2_margin = float(base_lp_k[0] - base_lp_k[min(1, k_val - 1)])
    top1_top5_margin = float(base_lp_k[0] - base_lp_k[min(4, k_val - 1)])
    topk_mass = float(np.clip(base_p[top_idx].sum(), 0.0, 1.0))

    db_prev_norm = (
        math.log1p(
            min(max(float(delta_beat_prev), 0.0), float(constants.MAX_DELTA_BEATS))
        )
        / feat_const._LOG1P_MAX_BEATS
    )
    db_next_norm = (
        math.log1p(
            min(max(float(delta_beat_next), 0.0), float(constants.MAX_DELTA_BEATS))
        )
        / feat_const._LOG1P_MAX_BEATS
    )
    hold_vec = np.asarray(holding, dtype=np.float32).reshape(constants.N_PANELS)

    top_w = np.exp(base_lp_k - np.max(base_lp_k))
    top_w = top_w / max(float(top_w.sum()), feat_const.META_NORM_EPS)
    pool_mean = np.sum(top_w[:, None] * cand_xf.astype(np.float64), axis=0)
    pool_var = np.sum(
        top_w[:, None] * (cand_xf.astype(np.float64) - pool_mean[None, :]) ** 2,
        axis=0,
    )
    pool_std = np.sqrt(np.maximum(pool_var, 0.0) + feat_const.META_VAR_EPS)

    scalar_parts = [
        np.array(
            [
                float(progress),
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
            dtype=np.float32,
        ),
        hold_vec,
        diff_onehot,
    ]
    if step_extra_parts:
        scalar_parts.extend(step_extra_parts)
    scalars = np.concatenate(scalar_parts)
    step_xf = np.concatenate(
        [
            scalars,
            pool_mean.astype(np.float32),
            pool_std.astype(np.float32),
        ]
    ).astype(np.float32)

    return feat_const.StepMetaFeatures(
        top_idx=top_idx,
        base_lp_topk=base_lp_k.astype(np.float32),
        cand_xf=cand_xf,
        step_xf=step_xf,
        cand_valid=cand_valid,
        base_lp_full=base_lp_full,
    )


def build_step_cand_features(
    step_scores: collections.abc.Sequence[np.ndarray] | np.ndarray,
    *,
    weights: collections.abc.Sequence[float] | None = None,
    model_families: collections.abc.Sequence[str] | None = None,
    model_backbones: collections.abc.Sequence[str] | None = None,
    use_kind_calibration_features: bool = False,
    stage1_aux_mode: str = "none",
    stage1_aux_probs: np.ndarray | None = None,
    holding: np.ndarray,
    is_last_step: bool,
    progress: float,
    delta_beat_prev: float,
    delta_beat_next: float,
    difficulty: str | int,
    foot_state: hold_state.FootStanceState | None = None,
    step_beat: float | None = None,
    step_time_sec: float | None = None,
    top_k: int = feat_const.DEFAULT_META_TOP_K,
    scores_are_logits: bool = True,
) -> feat_const.StepMetaFeatures:
    """Build strictly causal candidate and step features for one decoding step.

    Args:
        step_scores: Sequence or stacked ``(M, 256)`` array of per-model scores.
        weights: Optional ensemble weights matching ``M``.
        model_families: Optional family names per model for cross-family spread.
        model_backbones: Optional audio backbone tags per model (e.g. ``"mert"``,
            ``"muq"``) for cross-backbone note-kind calibration features.
        use_kind_calibration_features: Whether to append cross-backbone and
            note-kind calibration features.
        holding: Active 4-panel hold vector prior to the current step.
        is_last_step: Whether this step is the final step of the chart.
        progress: Normalized chart position in ``[0.0, 1.0]``.
        delta_beat_prev: Beats since the preceding step.
        delta_beat_next: Beats until the following step.
        difficulty: Difficulty label or index in ``0..4``.
        foot_state: Causal 2-foot stance prior to the current step.
        step_beat: Optional current beat timestamp for jack/stance updates.
        step_time_sec: Optional current time in seconds for jack/stance updates.
        top_k: Number of Top-K candidate classes kept from the weighted blend.
        scores_are_logits: Set True when ``step_scores`` holds unnormalized
            logits; False when ``step_scores`` already holds probabilities.

    Returns:
        Populated :class:`feat_const.StepMetaFeatures` bundle.
    """
    p_m, lp_m = groups.normalize_model_distributions(
        step_scores, is_logits=scores_are_logits
    )
    n_models = int(p_m.shape[0])
    w_arr = groups.normalize_weights(n_models, weights)
    fam_groups = groups.resolve_family_groups(n_models, model_families)
    bb_groups = (
        groups.resolve_backbone_groups(n_models, model_backbones)
        if use_kind_calibration_features
        else []
    )
    bb_weights = groups.compute_backbone_weights(n_models, w_arr, bb_groups)
    diff_idx = (
        int(difficulty)
        if isinstance(difficulty, (int, np.integer))
        else feat_const.difficulty_to_index(difficulty)
    )
    diff_idx = min(max(diff_idx, 0), len(constants.DIFFICULTY_LABELS) - 1)
    diff_onehot = np.zeros((len(constants.DIFFICULTY_LABELS),), dtype=np.float32)
    diff_onehot[diff_idx] = 1.0

    return _extract_step_meta_features_from_dists(
        p_m,
        lp_m,
        w_arr=w_arr,
        fam_groups=fam_groups,
        bb_weights=bb_weights,
        use_kind_calibration_features=use_kind_calibration_features,
        stage1_aux_mode=stage1_aux_mode,
        stage1_aux_probs=stage1_aux_probs,
        holding=holding,
        is_last_step=is_last_step,
        progress=progress,
        delta_beat_prev=delta_beat_prev,
        delta_beat_next=delta_beat_next,
        diff_onehot=diff_onehot,
        foot_state=foot_state,
        step_beat=step_beat,
        step_time_sec=step_time_sec,
        top_k=top_k,
    )
