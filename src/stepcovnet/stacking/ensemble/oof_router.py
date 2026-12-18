"""Song-grouped out-of-fold meta-router evaluation orchestrator."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
from stepcovnet.stacking.ensemble import (
    cand_stacker,
    common,
    oof_fold,
    postproc,
    router_features,
)
from stepcovnet.stage2 import config, constants, datasets


def evaluate_oof_meta_router(
    ref_charts: Sequence[datasets.SelectionChart],
    per_chart_model_logits: Sequence[Sequence[np.ndarray]],
    prior_weights: Sequence[float],
    *,
    n_folds: int = 5,
    l2_reg: float = 0.01,
    blend_mode: str = "probs",
    rich_features: bool = False,
    rich_router_feature_version: int = 1,
    temp_scale: bool = False,
    hybrid: bool = False,
    mlp: bool = False,
    mlp_hidden_dim: int = 32,
    mlp_dropout: float = 0.25,
    mlp_residual_scale: float | None = None,
    seed: int = 42,
    feature_charts: Sequence[datasets.SelectionChart] | None = None,
    dataset_config: config.SelectionDatasetConfig | None = None,
    note_kind: bool = False,
    cal_prob: bool = False,
    prob_temp_alpha: float = 0.0,
    apply_valid_action_mask: bool = False,
    knn_cache_lam: float = 0.0,
    knn_k: int = 16,
    knn_temp: float = 0.05,
    oof_temperature: bool = False,
    oof_causal_song_cal: bool = False,
    top16_cand_stacker: str = "none",
    top16_cand_v3: bool = False,
    cand_weighted_family_feats: bool = False,
    top16_cand_mlp_hidden: int = 32,
    top16_cand_mlp_epochs: int = 12,
    top16_cand_mlp_cosine: bool = False,
    top16_cand_hgb_mode: str = "newton_raw",
    top16_cand_hgb_weight: float = 0.20,
    top16_cand_hgb_geo: bool = False,
    top16_cand_regime_feats: bool = False,
    top16_cand_guard_mv3_prev_cont: bool = False,
    top16_cand_slsqp_heads: bool = False,
    top16_cand_seq_neural: bool = False,
    top16_cand_seq_epochs: int = 30,
    top16_cand_seq_dim: int = 64,
    top16_cand_seq_device: str = "auto",
    model_families: Sequence[str] | None = None,
    slsqp_prior: bool = False,
    bias_l2_reg: float = 0.0,
    hierarchical_families: bool = False,
    hier_blend: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a song-grouped OOF soft meta-router over model logits.

    Strictly groups folds by ``chart.song_key`` with zero song overlap between
    train and validation folds, standardizes features on train-fold statistics
    only, optionally fits per-model scalar temperatures ``1/T_m`` on train-fold
    logits only, and fits a regularized softmax linear gate initialized at
    ``log(prior_weights)``. When ``mlp=True``, extends the linear gate with a
    zero-init-output regularized residual 2-layer MLP tuned via inner song CV.
    When ``hybrid=True``, combines the uncalibrated ``probs`` router and
    calibrated ``logp`` router with inner song-grouped CV tuning of
    ``(alpha_logp, T_ens)``.

    Args:
        ref_charts: Reference charts aligned with ``per_chart_model_logits``.
        per_chart_model_logits: Per-chart sequence of ``(N, 256)`` logits per model.
        prior_weights: Normalized static ensemble weights used as gate bias init.
        n_folds: Target number of song-grouped folds (capped to unique songs).
        l2_reg: L2 regularization weight on linear/MLP gate coefficients.
        blend_mode: ``"probs"`` (arithmetic probability mix) or ``"logits"``
            (geometric log-probability mix).
        rich_features: Use extended causal Klein-4 invariant step features.
        temp_scale: Fit per-model temperature scalars ``T_m`` strictly inside
            each training fold before computing blended probs/log-probs.
        hybrid: Blend uncalibrated ``probs`` + calibrated ``logp`` routers via
            inner song-grouped CV ``(alpha_logp, T_ens)``.
        mlp: Extend linear gating head with a zero-init regularized residual
            2-layer GELU+Dropout MLP.
        mlp_hidden_dim: Hidden layer width of the residual MLP branch.
        mlp_dropout: Dropout rate inside the residual MLP branch.
        mlp_residual_scale: Optional fixed residual scaling factor (``0.0``
            gives exact linear parity; ``None`` selects via inner song CV).
        seed: Deterministic seed used for residual MLP training.
        feature_charts: Optional aligned charts carrying cached audio/motif
            data when computing ``rich_features``.
        dataset_config: Optional dataset config for ``rich_features`` radii and
            motif parameters.

    Returns:
        Report dict with ``micro``, ``macro``, ``by_difficulty``, ``n_folds``,
        ``n_songs``, ``l2_reg``, ``blend_mode``, ``rich_features``,
        ``temp_scale``, ``hybrid``, ``mlp``, and optional fold diagnostics.

    Raises:
        ValueError: If fewer than 2 unique songs exist, ``blend_mode`` is
            invalid, or inputs are mismatched.
    """
    if blend_mode not in common.VALID_BLEND_MODES:
        raise ValueError(
            f"blend_mode must be one of {common.VALID_BLEND_MODES}, got {blend_mode!r}"
        )
    if not 0.0 <= float(prob_temp_alpha) <= 1.0:
        raise ValueError(f"prob_temp_alpha must be in [0, 1], got {prob_temp_alpha}")
    if float(bias_l2_reg) < 0.0:
        raise ValueError(f"bias_l2_reg must be >= 0, got {bias_l2_reg}")
    if not 0.0 <= float(hier_blend) <= 1.0:
        raise ValueError(f"hier_blend must be in [0, 1], got {hier_blend}")
    if int(rich_router_feature_version) not in (1, 2):
        raise ValueError(
            "rich_router_feature_version must be 1 or 2, "
            f"got {rich_router_feature_version}"
        )
    eff_prob_alpha = float(prob_temp_alpha)
    if cal_prob and eff_prob_alpha == 0.0:
        eff_prob_alpha = 1.0
    if len(ref_charts) != len(per_chart_model_logits):
        raise ValueError("ref_charts and per_chart_model_logits lengths must match")
    f_charts = ref_charts if feature_charts is None else feature_charts
    if len(f_charts) != len(ref_charts):
        raise ValueError("feature_charts and ref_charts lengths must match")
    unique_songs = sorted({c.song_key for c in ref_charts if c.n_steps > 0})
    if len(unique_songs) < 2:
        raise ValueError(
            f"OOF meta-router requires >= 2 unique songs, got {len(unique_songs)}"
        )
    eff_folds = max(2, min(int(n_folds), len(unique_songs)))
    song_to_fold = {sk: idx % eff_folds for idx, sk in enumerate(unique_songs)}

    n_models = len(prior_weights)
    fam_names: list[str] = []
    fam_groups: list[list[int]] = []
    eff_hier = False
    if hierarchical_families:
        if model_families is None or len(model_families) != n_models:
            raise ValueError(
                "meta_router_hierarchical_families requires model_families matching prior_weights length"
            )
        fam_names = sorted({str(f) for f in model_families})
        fam_groups = [
            [i for i, f in enumerate(model_families) if str(f) == fn]
            for fn in fam_names
        ]
        eff_hier = len(fam_names) >= 2 and float(hier_blend) > 0.0

    need_direct = (not eff_hier) or (float(hier_blend) < 1.0 - 1e-6)
    prior_bias = torch.log(
        torch.tensor(prior_weights, dtype=torch.float32).clamp(min=1e-6)
    )
    chart_uncal_probs: list[list[np.ndarray]] = []
    chart_feats: list[np.ndarray] = []
    for ch, f_ch, m_logits in zip(
        ref_charts, f_charts, per_chart_model_logits, strict=True
    ):
        if ch.n_steps == 0:
            chart_uncal_probs.append([])
            chart_feats.append(np.zeros((0, 0), dtype=np.float32))
            continue
        p_list = [common.logits_to_probs(arr) for arr in m_logits]
        chart_uncal_probs.append(p_list)
        if need_direct:
            chart_feats.append(
                router_features.build_meta_router_features(
                    f_ch,
                    p_list,
                    rich_features=rich_features,
                    dataset_config=dataset_config,
                    rich_router_feature_version=int(rich_router_feature_version),
                )
            )
        else:
            chart_feats.append(np.zeros((0, 0), dtype=np.float32))

    oof_logits: list[np.ndarray] = [
        np.zeros((ch.n_steps, constants.N_ARROW_CLASSES), dtype=np.float32)
        for ch in ref_charts
    ]
    fold_temps: list[list[float]] = []
    hybrid_params: list[dict[str, float]] = []
    fold_mlp_scales: list[float] = []
    fold_oof_temps: list[float] = []
    fold_family_weights: list[dict[str, list[float]]] = []
    eff_collapse_mode = "logits" if (blend_mode == "logits" and not hybrid) else "probs"
    for fold_idx in range(eff_folds):
        tr_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] != fold_idx
        ]
        va_idx = [
            i
            for i, ch in enumerate(ref_charts)
            if ch.n_steps > 0 and song_to_fold[ch.song_key] == fold_idx
        ]
        va_direct: dict[int, np.ndarray] | None = None
        if need_direct:
            va_direct, f_temps, h_par, f_mlp_s, f_oof_t = oof_fold.eval_single_oof_fold(
                ref_charts=ref_charts,
                per_chart_model_logits=per_chart_model_logits,
                chart_uncal_probs=chart_uncal_probs,
                chart_feats=chart_feats,
                tr_idx=tr_idx,
                va_idx=va_idx,
                prior_bias=prior_bias,
                l2_reg=l2_reg,
                bias_l2_reg=bias_l2_reg,
                slsqp_prior=slsqp_prior,
                blend_mode=blend_mode,
                rich_features=rich_features,
                temp_scale=temp_scale,
                hybrid=hybrid,
                mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=mlp_residual_scale,
                seed=int(seed) + fold_idx * 17,
                note_kind=note_kind,
                eff_prob_alpha=eff_prob_alpha,
                oof_temperature=oof_temperature,
            )
            if not eff_hier:
                if f_temps:
                    fold_temps.append(f_temps)
                if h_par is not None:
                    hybrid_params.append(h_par)
                if f_mlp_s is not None:
                    fold_mlp_scales.append(f_mlp_s)
                if f_oof_t is not None:
                    fold_oof_temps.append(f_oof_t)

        va_hier: dict[int, np.ndarray] | None = None
        if eff_hier:
            fam_logits, fam_probs, fam_feats, fam_prior, w_fam_map = (
                oof_fold.build_hierarchical_family_fold_inputs(
                    ref_charts=ref_charts,
                    f_charts=f_charts,
                    per_chart_model_logits=per_chart_model_logits,
                    chart_uncal_probs=chart_uncal_probs,
                    tr_idx=tr_idx,
                    va_idx=va_idx,
                    fam_names=fam_names,
                    fam_groups=fam_groups,
                    prior_weights=prior_weights,
                    collapse_mode=eff_collapse_mode,
                    rich_features=rich_features,
                    dataset_config=dataset_config,
                    rich_router_feature_version=int(rich_router_feature_version),
                )
            )
            fold_family_weights.append(w_fam_map)
            va_hier, h_temps, h_hpar, h_mlp_s, h_oof_t = oof_fold.eval_single_oof_fold(
                ref_charts=ref_charts,
                per_chart_model_logits=fam_logits,
                chart_uncal_probs=fam_probs,
                chart_feats=fam_feats,
                tr_idx=tr_idx,
                va_idx=va_idx,
                prior_bias=fam_prior,
                l2_reg=l2_reg,
                bias_l2_reg=bias_l2_reg,
                slsqp_prior=slsqp_prior,
                blend_mode=blend_mode,
                rich_features=rich_features,
                temp_scale=temp_scale,
                hybrid=hybrid,
                mlp=mlp,
                mlp_hidden_dim=mlp_hidden_dim,
                mlp_dropout=mlp_dropout,
                mlp_residual_scale=mlp_residual_scale,
                seed=int(seed) + fold_idx * 17 + 7,
                note_kind=note_kind,
                eff_prob_alpha=eff_prob_alpha,
                oof_temperature=oof_temperature,
            )
            if h_temps:
                fold_temps.append(h_temps)
            if h_hpar is not None:
                hybrid_params.append(h_hpar)
            if h_mlp_s is not None:
                fold_mlp_scales.append(h_mlp_s)
            if h_oof_t is not None:
                fold_oof_temps.append(h_oof_t)

        eff_hb = float(hier_blend)
        for ci in va_idx:
            if va_hier is not None and va_direct is not None:
                if eff_collapse_mode == "logits":
                    oof_logits[ci] = (
                        (1.0 - eff_hb) * common.logits_to_log_probs(va_direct[ci])
                        + eff_hb * common.logits_to_log_probs(va_hier[ci])
                    ).astype(np.float32)
                else:
                    p_mix = (1.0 - eff_hb) * common.logits_to_probs(
                        va_direct[ci]
                    ) + eff_hb * common.logits_to_probs(va_hier[ci])
                    oof_logits[ci] = np.log(np.clip(p_mix, 1e-12, 1.0)).astype(
                        np.float32
                    )
            elif va_hier is not None:
                oof_logits[ci] = va_hier[ci]
            else:
                assert va_direct is not None
                oof_logits[ci] = va_direct[ci]

    oof_logits = postproc.postproc_chart_logits_sequence(
        ref_charts,
        oof_logits,
        apply_valid_action_mask=apply_valid_action_mask,
        knn_cache_lam=knn_cache_lam,
        knn_k=knn_k,
        knn_temp=knn_temp,
        feature_charts=f_charts,
        dataset_config=dataset_config,
    )
    if str(top16_cand_stacker).strip().lower() != "none" or top16_cand_seq_neural:
        oof_logits = cand_stacker.apply_oof_top16_cand_stacker(
            ref_charts,
            oof_logits,
            per_chart_model_logits,
            mode=top16_cand_stacker,
            n_folds=eff_folds,
            apply_valid_action_mask=apply_valid_action_mask,
            seed=int(seed) + 77,
            feature_charts=f_charts,
            dataset_config=dataset_config,
            cand_v3=bool(top16_cand_v3),
            cand_weighted_family_feats=bool(cand_weighted_family_feats),
            cand_regime_feats=bool(top16_cand_regime_feats),
            cand_guard_mv3_prev_cont=bool(top16_cand_guard_mv3_prev_cont),
            cand_slsqp_heads=bool(top16_cand_slsqp_heads),
            model_families=model_families,
            cand_mlp_hidden=int(top16_cand_mlp_hidden),
            cand_mlp_epochs=int(top16_cand_mlp_epochs),
            cand_mlp_cosine=bool(top16_cand_mlp_cosine),
            cand_hgb_mode=top16_cand_hgb_mode,
            cand_hgb_weight=float(top16_cand_hgb_weight),
            cand_hgb_geo=bool(top16_cand_hgb_geo),
            cand_seq_neural=bool(top16_cand_seq_neural),
            cand_seq_epochs=int(top16_cand_seq_epochs),
            cand_seq_dim=int(top16_cand_seq_dim),
            cand_seq_device=top16_cand_seq_device,
        )
    report = common.score_chart_logits_sequence(
        ref_charts, oof_logits, dataset_config=dataset_config
    )
    report["n_folds"] = eff_folds
    report["n_songs"] = len(unique_songs)
    report["l2_reg"] = float(l2_reg)
    report["blend_mode"] = "hybrid" if hybrid else blend_mode
    report["rich_features"] = bool(rich_features)
    report["rich_router_feature_version"] = int(rich_router_feature_version)
    report["temp_scale"] = bool(temp_scale)
    report["hybrid"] = bool(hybrid)
    report["mlp"] = bool(mlp)
    report["note_kind"] = bool(note_kind)
    report["cal_prob"] = bool(eff_prob_alpha > 0.0)
    report["prob_temp_alpha"] = float(eff_prob_alpha)
    report["top16_cand_stacker"] = str(top16_cand_stacker).strip().lower()
    report["top16_cand_v3"] = bool(top16_cand_v3)
    report["cand_weighted_family_feats"] = bool(cand_weighted_family_feats)
    report["top16_cand_mlp_hidden"] = int(top16_cand_mlp_hidden)
    report["top16_cand_mlp_epochs"] = int(top16_cand_mlp_epochs)
    report["top16_cand_mlp_cosine"] = bool(top16_cand_mlp_cosine)
    report["top16_cand_hgb_mode"] = str(top16_cand_hgb_mode).strip().lower()
    report["top16_cand_hgb_weight"] = float(top16_cand_hgb_weight)
    report["top16_cand_hgb_geo"] = bool(top16_cand_hgb_geo)
    report["top16_cand_regime_feats"] = bool(top16_cand_regime_feats)
    report["top16_cand_guard_mv3_prev_cont"] = bool(top16_cand_guard_mv3_prev_cont)
    report["top16_cand_slsqp_heads"] = bool(top16_cand_slsqp_heads)
    report["top16_cand_seq_neural"] = bool(top16_cand_seq_neural)
    report["top16_cand_seq_epochs"] = int(top16_cand_seq_epochs)
    report["top16_cand_seq_dim"] = int(top16_cand_seq_dim)
    report["slsqp_prior"] = bool(slsqp_prior)
    report["bias_l2_reg"] = float(bias_l2_reg)
    report["hierarchical_families"] = bool(eff_hier)
    report["hier_blend"] = float(hier_blend)
    if eff_hier:
        report["family_names"] = fam_names
        report["fold_family_weights"] = fold_family_weights
    report["oof_causal_song_cal"] = bool(oof_causal_song_cal)
    if oof_causal_song_cal:
        cal_logits, cal_meta = postproc.apply_oof_causal_song_cal(
            ref_charts, oof_logits, n_folds=eff_folds
        )
        cal_rep = common.score_chart_logits_sequence(
            ref_charts, cal_logits, dataset_config=dataset_config
        )
        cal_rep.update(cal_meta)
        report["causal_song_cal"] = cal_rep
    if oof_temperature and not hybrid:
        report["fold_oof_temperatures"] = fold_oof_temps
    if mlp:
        report["mlp_hidden_dim"] = int(mlp_hidden_dim)
        report["mlp_dropout"] = float(mlp_dropout)
        if not hybrid:
            report["fold_mlp_residual_scales"] = fold_mlp_scales
    if temp_scale or hybrid or (eff_prob_alpha > 0.0 and blend_mode == "probs"):
        report["fold_temperatures"] = fold_temps
    if hybrid:
        report["hybrid_inner_cv_params"] = hybrid_params
    return report


__all__ = [
    "evaluate_oof_meta_router",
]
