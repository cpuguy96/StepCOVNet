"""Single-fold and hierarchical family-grouped OOF meta-router evaluators."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]
try:
    from threadpoolctl import threadpool_limits
except ImportError:  # pragma: no cover - optional dependency guard
    threadpool_limits = None  # type: ignore[assignment]

from stepcovnet.selection import (
    config,
    datasets,
)
from stepcovnet.selection.ensemble import common, oof_mlp_fit, router_features


def eval_hybrid_meta_router_fold(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    rich_features: bool,
    *,
    mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    note_kind: bool = False,
    prob_temp_alpha: float = 0.0,
    bias_l2_reg: float = 0.0,
) -> tuple[dict[int, np.ndarray], list[float], dict[str, float]]:
    """Run one outer fold of Hybrid Prob + Calibrated-LogP + inner-CV T_ens."""
    n_models = int(prior_bias.shape[0])
    temps = oof_mlp_fit.fit_fold_temperatures(
        ref_charts, per_chart_model_logits, tr_idx, n_models
    )
    eff_prob_alpha = float(prob_temp_alpha)
    prob_temps = (
        [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in temps]
        if eff_prob_alpha > 0.0
        else None
    )

    x_tr_np = np.concatenate([chart_feats[i] for i in tr_idx], axis=0)
    mean = x_tr_np.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr_np.std(axis=0, keepdims=True), 1e-6)
    x_tr_scaled = (x_tr_np - mean) / std
    tr_targets = np.concatenate([ref_charts[i].arrow_codes for i in tr_idx], axis=0)

    y_tr_prob = oof_mlp_fit.collect_fold_prob_targets(
        ref_charts, per_chart_model_logits, chart_uncal_probs, tr_idx, prob_temps
    )
    gate_model_p = oof_mlp_fit.fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode="probs",
        temp_scale=prob_temps is not None,
        temps=prob_temps if prob_temps is not None else [1.0] * n_models,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed,
        note_kind=note_kind,
        y_tr_prob=y_tr_prob,
        bias_l2_reg=bias_l2_reg,
    )
    tr_logp = oof_mlp_fit.collect_fold_logp_inputs(
        per_chart_model_logits, tr_idx, temps
    )
    gate_model_l = oof_mlp_fit.fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode="logits",
        temp_scale=True,
        temps=temps,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed + 100,
        note_kind=note_kind,
        tr_targets=tr_targets,
        tr_logp=tr_logp,
        bias_l2_reg=bias_l2_reg,
    )

    tr_songs = sorted({ref_charts[i].song_key for i in tr_idx})
    in_prob_by_chart: dict[int, np.ndarray] = {}
    in_logp_by_chart: dict[int, np.ndarray] = {}
    if len(tr_songs) >= 2:
        in_folds = min(4, len(tr_songs))
        in_song_to_fold = {sk: idx % in_folds for idx, sk in enumerate(tr_songs)}
        for in_f in range(in_folds):
            in_tr = [
                i for i in tr_idx if in_song_to_fold[ref_charts[i].song_key] != in_f
            ]
            in_va = [
                i for i in tr_idx if in_song_to_fold[ref_charts[i].song_key] == in_f
            ]
            in_temps = oof_mlp_fit.fit_fold_temperatures(
                ref_charts, per_chart_model_logits, in_tr, n_models
            )
            in_x = np.concatenate([chart_feats[i] for i in in_tr], axis=0)
            in_mean = in_x.mean(axis=0, keepdims=True)
            in_std = np.maximum(in_x.std(axis=0, keepdims=True), 1e-6)
            in_x_scaled = (in_x - in_mean) / in_std
            in_targets = np.concatenate(
                [ref_charts[i].arrow_codes for i in in_tr], axis=0
            )
            in_prob_temps = (
                [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in in_temps]
                if eff_prob_alpha > 0.0
                else None
            )
            in_y_prob = oof_mlp_fit.collect_fold_prob_targets(
                ref_charts,
                per_chart_model_logits,
                chart_uncal_probs,
                in_tr,
                in_prob_temps,
            )
            in_gate_p = oof_mlp_fit.fit_fold_gate_model(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=in_tr,
                x_tr_scaled=in_x_scaled,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                use_sum_l2=bool(rich_features),
                blend_mode="probs",
                temp_scale=in_prob_temps is not None,
                temps=in_prob_temps if in_prob_temps is not None else [1.0] * n_models,
                use_mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=(
                    gate_model_p.residual_scale
                    if mlp_residual_scale is None
                    else mlp_residual_scale
                ),
                seed=seed + in_f + 1,
                note_kind=note_kind,
                y_tr_prob=in_y_prob,
                bias_l2_reg=bias_l2_reg,
            )
            in_logp = oof_mlp_fit.collect_fold_logp_inputs(
                per_chart_model_logits, in_tr, in_temps
            )
            in_gate_l = oof_mlp_fit.fit_fold_gate_model(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=in_tr,
                x_tr_scaled=in_x_scaled,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                use_sum_l2=bool(rich_features),
                blend_mode="logits",
                temp_scale=True,
                temps=in_temps,
                use_mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=(
                    gate_model_l.residual_scale
                    if mlp_residual_scale is None
                    else mlp_residual_scale
                ),
                seed=seed + in_f + 101,
                note_kind=note_kind,
                tr_targets=in_targets,
                tr_logp=in_logp,
                bias_l2_reg=bias_l2_reg,
            )
            for ci in in_va:
                xv = (chart_feats[ci] - in_mean) / in_std
                lp_p_c = router_features.apply_fold_gate_to_chart(
                    xv,
                    in_gate_p,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode="probs",
                    temps=in_prob_temps,
                )
                lp_l_c = router_features.apply_fold_gate_to_chart(
                    xv,
                    in_gate_l,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode="logits",
                    temps=in_temps,
                )
                in_prob_by_chart[ci] = common.logits_to_probs(lp_p_c)
                in_logp_by_chart[ci] = common.logits_to_probs(lp_l_c)
    else:
        for ci in tr_idx:
            xv = (chart_feats[ci] - mean) / std
            lp_p_c = router_features.apply_fold_gate_to_chart(
                xv,
                gate_model_p,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="probs",
                temps=prob_temps,
            )
            lp_l_c = router_features.apply_fold_gate_to_chart(
                xv,
                gate_model_l,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="logits",
                temps=temps,
            )
            in_prob_by_chart[ci] = common.logits_to_probs(lp_p_c)
            in_logp_by_chart[ci] = common.logits_to_probs(lp_l_c)

    in_prob_all = np.concatenate([in_prob_by_chart[i] for i in tr_idx], axis=0)
    in_logp_all = np.concatenate([in_logp_by_chart[i] for i in tr_idx], axis=0)
    alpha_logp, t_ens = oof_mlp_fit.fit_hybrid_alpha_t(
        in_prob_all, in_logp_all, tr_targets
    )

    va_out: dict[int, np.ndarray] = {}
    for ci in va_idx:
        x_va = (chart_feats[ci] - mean) / std
        lp_p = router_features.apply_fold_gate_to_chart(
            x_va,
            gate_model_p,
            per_chart_model_logits[ci],
            chart_uncal_probs[ci],
            blend_mode="probs",
            temps=prob_temps,
        )
        lp_l = common.logits_to_log_probs(
            router_features.apply_fold_gate_to_chart(
                x_va,
                gate_model_l,
                per_chart_model_logits[ci],
                chart_uncal_probs[ci],
                blend_mode="logits",
                temps=temps,
            )
        )
        va_out[ci] = (((1.0 - alpha_logp) * lp_p + alpha_logp * lp_l) / t_ens).astype(
            np.float32
        )

    hybrid_meta: dict[str, float] = {
        "alpha_logp": round(alpha_logp, 4),
        "t_ens": round(t_ens, 4),
    }
    if mlp:
        hybrid_meta["mlp_scale_prob"] = round(gate_model_p.residual_scale, 4)
        hybrid_meta["mlp_scale_logp"] = round(gate_model_l.residual_scale, 4)
    return (
        va_out,
        [round(t_val, 4) for t_val in temps],
        hybrid_meta,
    )


def eval_single_oof_fold(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    chart_feats: Sequence[np.ndarray],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    prior_bias: torch.Tensor,
    l2_reg: float,
    bias_l2_reg: float,
    slsqp_prior: bool,
    blend_mode: str,
    rich_features: bool,
    temp_scale: bool,
    hybrid: bool,
    mlp: bool,
    mlp_hidden_dim: int,
    mlp_dropout: float,
    mlp_residual_scale: float | None,
    seed: int,
    note_kind: bool,
    eff_prob_alpha: float,
    oof_temperature: bool,
) -> tuple[
    dict[int, np.ndarray],
    list[float],
    dict[str, float] | None,
    float | None,
    float | None,
]:
    """Run one song-grouped outer fold for direct or family-collapsed meta-routing."""
    n_models = int(prior_bias.shape[0])
    if slsqp_prior and n_models > 1:
        y_tr_uncal = oof_mlp_fit.collect_fold_prob_targets(
            ref_charts, per_chart_model_logits, chart_uncal_probs, tr_idx, None
        )
        w_fold = router_features.fit_fold_slsqp_weights(y_tr_uncal)
        eff_prior_bias = torch.log(
            torch.tensor(w_fold, dtype=torch.float32).clamp(min=1e-4)
        )
    else:
        eff_prior_bias = prior_bias

    if hybrid:
        va_out, f_temps, h_par = eval_hybrid_meta_router_fold(
            ref_charts,
            per_chart_model_logits,
            chart_uncal_probs,
            chart_feats,
            tr_idx,
            va_idx,
            eff_prior_bias,
            l2_reg,
            rich_features,
            mlp=mlp,
            mlp_hidden_dim=mlp_hidden_dim,
            mlp_dropout=mlp_dropout,
            mlp_residual_scale=mlp_residual_scale,
            seed=seed,
            note_kind=note_kind,
            prob_temp_alpha=eff_prob_alpha,
            bias_l2_reg=bias_l2_reg,
        )
        return va_out, f_temps, h_par, None, None

    eff_temp_scale = bool(
        temp_scale or (eff_prob_alpha > 0.0 and blend_mode == "probs")
    )
    if eff_temp_scale:
        raw_temps = oof_mlp_fit.fit_fold_temperatures(
            ref_charts, per_chart_model_logits, tr_idx, n_models
        )
        if blend_mode == "probs" and eff_prob_alpha > 0.0 and not temp_scale:
            temps = [1.0 + eff_prob_alpha * (float(t_m) - 1.0) for t_m in raw_temps]
        else:
            temps = raw_temps
        f_temps = [round(t_val, 4) for t_val in temps]
    else:
        temps = [1.0] * n_models
        f_temps = []

    x_tr_np = np.concatenate([chart_feats[i] for i in tr_idx], axis=0)
    mean = x_tr_np.mean(axis=0, keepdims=True)
    std = np.maximum(x_tr_np.std(axis=0, keepdims=True), 1e-6)
    x_tr_scaled = (x_tr_np - mean) / std

    gate_model = oof_mlp_fit.fit_fold_gate_model(
        ref_charts=ref_charts,
        per_chart_model_logits=per_chart_model_logits,
        chart_uncal_probs=chart_uncal_probs,
        chart_feats=chart_feats,
        tr_idx=tr_idx,
        x_tr_scaled=x_tr_scaled,
        prior_bias=eff_prior_bias,
        l2_reg=l2_reg,
        use_sum_l2=bool(rich_features),
        blend_mode=blend_mode,
        temp_scale=eff_temp_scale,
        temps=temps,
        use_mlp=mlp,
        mlp_hidden_dim=mlp_hidden_dim,
        mlp_dropout=mlp_dropout,
        mlp_residual_scale=mlp_residual_scale,
        seed=seed,
        note_kind=note_kind,
        bias_l2_reg=bias_l2_reg,
    )
    f_mlp_scale = round(gate_model.residual_scale, 4) if mlp else None

    eff_gate_temps = temps if (eff_temp_scale or blend_mode == "logits") else None
    t_out = 1.0
    f_oof_temp: float | None = None
    if oof_temperature:
        tr_raw_logits = np.concatenate(
            [
                router_features.apply_fold_gate_to_chart(
                    (chart_feats[ci] - mean) / std,
                    gate_model,
                    per_chart_model_logits[ci],
                    chart_uncal_probs[ci],
                    blend_mode=blend_mode,
                    temps=eff_gate_temps,
                )
                for ci in tr_idx
            ],
            axis=0,
        )
        tr_targets_arr = np.concatenate(
            [ref_charts[ci].arrow_codes for ci in tr_idx], axis=0
        )
        t_out = common.fit_temperature_scalar(tr_raw_logits, tr_targets_arr)
        f_oof_temp = round(t_out, 4)

    va_out = {}
    for ci in va_idx:
        ci_logits = router_features.apply_fold_gate_to_chart(
            (chart_feats[ci] - mean) / std,
            gate_model,
            per_chart_model_logits[ci],
            chart_uncal_probs[ci],
            blend_mode=blend_mode,
            temps=eff_gate_temps,
        )
        va_out[ci] = (
            (ci_logits / t_out).astype(np.float32) if oof_temperature else ci_logits
        )
    return va_out, f_temps, None, f_mlp_scale, f_oof_temp


def build_hierarchical_family_fold_inputs(
    *,
    ref_charts: Sequence[datasets.SelectionChart],
    f_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    chart_uncal_probs: Sequence[Sequence[np.ndarray]],
    tr_idx: Sequence[int],
    va_idx: Sequence[int],
    fam_names: Sequence[str],
    fam_groups: Sequence[Sequence[int]],
    prior_weights: Sequence[float],
    collapse_mode: str,
    rich_features: bool,
    dataset_config: config.SelectionDatasetConfig | None,
) -> tuple[
    list[list[np.ndarray]],
    list[list[np.ndarray]],
    list[np.ndarray],
    torch.Tensor,
    dict[str, list[float]],
]:
    """Fit fold-local intra-family SLSQP weights and collapse M models to F families."""
    w_fam_map: dict[str, list[float]] = {}
    w_fam_vecs: list[list[float]] = []
    for fam_name, grp in zip(fam_names, fam_groups, strict=True):
        if len(grp) <= 1:
            w_arr = np.ones((len(grp),), dtype=np.float32)
        else:
            rows_f = []
            for ci in tr_idx:
                ch = ref_charts[ci]
                r_idx = np.arange(ch.n_steps)
                cols_f = [
                    chart_uncal_probs[ci][m_i][r_idx, ch.arrow_codes] for m_i in grp
                ]
                rows_f.append(np.stack(cols_f, axis=1).astype(np.float32))
            w_arr = router_features.fit_fold_slsqp_weights(
                np.concatenate(rows_f, axis=0)
            )
        w_list = [float(x) for x in w_arr]
        w_fam_vecs.append(w_list)
        w_fam_map[str(fam_name)] = [round(x, 6) for x in w_list]

    n_all = len(ref_charts)
    fam_logits: list[list[np.ndarray]] = [[] for _ in range(n_all)]
    fam_probs: list[list[np.ndarray]] = [[] for _ in range(n_all)]
    fam_feats: list[np.ndarray] = [
        np.zeros((0, 0), dtype=np.float32) for _ in range(n_all)
    ]
    active_indices = list(tr_idx) + list(va_idx)
    for ci in active_indices:
        m_logits_ci = per_chart_model_logits[ci]
        f_logs = [
            common.blend_logits(
                [m_logits_ci[m_i] for m_i in grp],
                w_list,
                mode=collapse_mode,
            )
            for grp, w_list in zip(fam_groups, w_fam_vecs, strict=True)
        ]
        f_probs = [common.logits_to_probs(arr) for arr in f_logs]
        fam_logits[ci] = f_logs
        fam_probs[ci] = f_probs
        fam_feats[ci] = router_features.build_meta_router_features(
            f_charts[ci],
            f_probs,
            rich_features=rich_features,
            dataset_config=dataset_config,
        )

    fam_prior_w = [
        max(1e-6, sum(float(prior_weights[m_i]) for m_i in grp)) for grp in fam_groups
    ]
    fam_prior_bias = torch.log(torch.tensor(fam_prior_w, dtype=torch.float32))
    return fam_logits, fam_probs, fam_feats, fam_prior_bias, w_fam_map


__all__ = [
    "eval_hybrid_meta_router_fold",
    "eval_single_oof_fold",
    "build_hierarchical_family_fold_inputs",
]
