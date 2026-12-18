"""End-to-end teacher-forced and free-run selection ensemble evaluators."""

from __future__ import annotations

import gc
import pathlib
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

try:
    from scipy import optimize as scipy_optimize
except ImportError:  # pragma: no cover - optional dependency guard
    scipy_optimize = None  # type: ignore[assignment]
from stepcovnet import runtime
from stepcovnet.core import metrics
from stepcovnet.stacking.ensemble import (
    cache,
    cand_stacker,
    common,
    oof_router,
    postproc,
)
from stepcovnet.stage2 import (
    config,
    constants,
    datasets,
    evaluation,
    hold_state,
    models,
    playability,
)


def evaluate_teacher_forced_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
) -> dict[str, Any]:
    """Evaluate weighted teacher-forced ensemble predictions across charts.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        k4_tta: When True, apply 4-way Klein-4 equivariant TTA averaging per
            member via batched inference.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0`` when
            ``k4_tta=True``.
        eval_chart_batch_size: Chart/view batch size for batched DDC/ITGPT inference.
        ddcl_batch_size: Step-row batch size for flattened DDCL inference.

    Returns:
        Dictionary with ``micro``, ``macro``, and ``by_difficulty`` metrics.
    """
    ref_charts = charts_by_model[0]
    per_chart_logits = cache.collect_ensemble_chart_logits(
        loaded_models,
        charts_by_model,
        blend_mode=blend_mode,
        device=device,
        k4_tta=k4_tta,
        k4_tta_keep_step0=k4_tta_keep_step0,
        eval_chart_batch_size=eval_chart_batch_size,
        ddcl_batch_size=ddcl_batch_size,
    )
    blended = [
        (
            common.blend_logits(m_logits, weights, mode=blend_mode)
            if m_logits
            else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
        )
        for m_logits in per_chart_logits
    ]
    return common.score_chart_logits_sequence(ref_charts, blended)


def evaluate_freerun_ensemble(
    loaded_models: Sequence[tuple[nn.Module, config.SelectionExperimentConfig]],
    charts_by_model: Sequence[Sequence[datasets.SelectionChart]],
    weights: Sequence[float],
    *,
    blend_mode: str = "probs",
    device: torch.device,
    greedy: bool = False,
    temperature: float = 1.0,
    top_p: float = 0.9,
    enforce_validity: bool = True,
    repetition_penalty_base: float = 1.07,
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate constrained free-run validity, ergonomics, and playability.

    Args:
        loaded_models: Sequence of ``(model, experiment_config)`` pairs.
        charts_by_model: Per-model aligned chart lists.
        weights: Normalized model weights summing to 1.0.
        blend_mode: ``"probs"`` or ``"logits"``.
        device: Compute device.
        greedy: Argmax vs nucleus sampling.
        temperature: Sampling temperature.
        top_p: Nucleus threshold.
        enforce_validity: Apply 4-panel hold-state validity mask.
        repetition_penalty_base: N-gram repetition penalty base.
        seed: Base RNG seed.

    Returns:
        Free-run report including validity, distribution match, ergonomics, and
        aggregated ``playability`` metrics.
    """
    dist_metric = metrics.ArrowDistributionMatchMetric(ignore_class=-1)
    kind_metric = metrics.ArrowNoteKindDistributionMetric(ignore_class=-1)
    total_steps = 0.0
    total_violations = 0.0
    pred_erg_list: list[dict[str, float]] = []
    gt_erg_list: list[dict[str, float]] = []
    choreo_list: list[dict[str, float | int]] = []
    gt_choreo_list: list[dict[str, float | int]] = []
    confusion_totals: dict[str, int] = {
        "n_steps": 0,
        "exact_match": 0,
    }
    hold_dur_counts = {
        "n_completed_holds": 0,
        "n_unterminated_holds": 0,
        "n_nested_holds": 0,
        "n_unmatched_releases": 0,
    }

    ref_charts = charts_by_model[0]
    for c_idx, ref_chart in enumerate(ref_charts):
        variants = [m_charts[c_idx] for m_charts in charts_by_model]
        pred_codes = evaluation.generate_chart_ensemble_autoregressive(
            loaded_models,
            variants,
            weights,
            blend_mode=blend_mode,
            device=device,
            greedy=greedy,
            temperature=temperature,
            top_p=top_p,
            enforce_validity=enforce_validity,
            repetition_penalty_base=repetition_penalty_base,
            seed=int(seed) + c_idx,
        )
        if pred_codes.size == 0:
            continue
        one_hot = np.zeros(
            (1, pred_codes.size, constants.N_ARROW_CLASSES), dtype=np.float32
        )
        one_hot[0, np.arange(pred_codes.size), pred_codes] = 1.0
        dist_metric.update_state(ref_chart.arrow_codes[np.newaxis, :], one_hot)
        kind_metric.update_state(ref_chart.arrow_codes[np.newaxis, :], one_hot)

        pred_erg = hold_state.compute_sequence_ergonomics(
            pred_codes, ref_chart.delta_beat_prev
        )
        gt_erg = hold_state.compute_sequence_ergonomics(
            ref_chart.arrow_codes, ref_chart.delta_beat_prev
        )
        total_steps += pred_erg["n_steps"]
        total_violations += pred_erg["n_violations"]
        pred_erg_list.append(pred_erg)
        gt_erg_list.append(gt_erg)

        play = playability.analyze_playability(
            pred_codes,
            ref_chart.arrow_codes,
            beats=ref_chart.beats,
            times=ref_chart.times_sec,
        )
        choreo_list.append(play["choreography"])
        gt_choreo_list.append(play["gt_choreography"])
        for k in hold_dur_counts:
            hold_dur_counts[k] += int(play["hold_durations"][k])
        confusion_totals["n_steps"] += int(play["confusion"]["n_steps"])
        confusion_totals["exact_match"] += int(play["confusion"]["exact_match"])

    def _mean(items: Sequence[dict[str, Any]], key: str) -> float:
        return float(np.mean([float(d[key]) for d in items])) if items else 0.0

    return {
        "n_charts": float(len(pred_erg_list)),
        "n_steps": total_steps,
        "enforce_validity": float(enforce_validity),
        "hard_validity": float(
            np.clip(1.0 - total_violations / max(1.0, 4.0 * total_steps), 0.0, 1.0)
        ),
        "n_violations": total_violations,
        "arrow_dist_match": dist_metric.result(),
        "note_kind_dist_match": kind_metric.result(),
        "pred_hold_start_rate": _mean(pred_erg_list, "hold_start_rate"),
        "gt_hold_start_rate": _mean(gt_erg_list, "hold_start_rate"),
        "pred_jump_rate": _mean(pred_erg_list, "jump_rate"),
        "gt_jump_rate": _mean(gt_erg_list, "jump_rate"),
        "pred_repeat_rate": _mean(pred_erg_list, "same_panel_repeat_rate"),
        "gt_repeat_rate": _mean(gt_erg_list, "same_panel_repeat_rate"),
        "pred_fast_jack_rate": _mean(pred_erg_list, "fast_jack_rate"),
        "gt_fast_jack_rate": _mean(gt_erg_list, "fast_jack_rate"),
        "pred_panel_entropy": _mean(pred_erg_list, "panel_entropy"),
        "gt_panel_entropy": _mean(gt_erg_list, "panel_entropy"),
        "playability": {
            "pred_doublestep_rate": _mean(choreo_list, "doublestep_rate"),
            "gt_doublestep_rate": _mean(gt_choreo_list, "doublestep_rate"),
            "pred_footswitch_rate": _mean(choreo_list, "footswitch_rate"),
            "gt_footswitch_rate": _mean(gt_choreo_list, "footswitch_rate"),
            "pred_crossover_rate": _mean(choreo_list, "crossover_rate"),
            "gt_crossover_rate": _mean(gt_choreo_list, "crossover_rate"),
            "pred_candle_rate": _mean(choreo_list, "candle_rate"),
            "gt_candle_rate": _mean(gt_choreo_list, "candle_rate"),
            "pred_hand_rate": _mean(choreo_list, "hand_rate"),
            "gt_hand_rate": _mean(gt_choreo_list, "hand_rate"),
            "hold_durations": hold_dur_counts,
            "freerun_exact_match_rate": (
                float(confusion_totals["exact_match"])
                / float(confusion_totals["n_steps"])
                if confusion_totals["n_steps"] > 0
                else 0.0
            ),
        },
    }


def evaluate_selection_ensemble(
    checkpoint_paths: Sequence[str | pathlib.Path],
    *,
    weights: Sequence[float] | None = None,
    blend_mode: str = "probs",
    split: str = "val",
    device: str | torch.device = "auto",
    seed: int = 42,
    max_charts: int | None = None,
    include_freerun: bool = True,
    freerun_greedy: bool = False,
    freerun_rep_penalty: float = 1.07,
    k4_tta: bool = False,
    k4_tta_keep_step0: bool = False,
    k4_tta_only: bool = False,
    logits_cache_dir: str | pathlib.Path = "",
    cache_logits_only: bool = False,
    oof_meta_router: bool = False,
    meta_router_folds: int = 5,
    meta_router_l2: float = 0.01,
    meta_router_rich_features: bool = False,
    rich_router_feature_version: int = 1,
    meta_router_temp_scale: bool = False,
    meta_router_hybrid: bool = False,
    meta_router_mlp: bool = False,
    meta_router_mlp_hidden: int = 32,
    meta_router_mlp_dropout: float = 0.25,
    meta_router_mlp_residual_scale: float | None = None,
    meta_router_note_kind: bool = False,
    meta_router_cal_prob: bool = False,
    meta_router_prob_temp_alpha: float = 0.0,
    meta_router_slsqp_prior: bool = False,
    meta_router_bias_l2: float = 0.0,
    meta_router_hierarchical_families: bool = False,
    meta_router_hier_blend: float = 1.0,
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
    eval_chart_batch_size: int = 16,
    ddcl_batch_size: int | None = None,
) -> dict[str, Any]:
    """Load checkpoints and run teacher-forced + free-run ensemble evaluation.

    Uses model-major inference (1 model on ``device`` at a time) and reuses the
    ``m=0`` identity forward pass when both single-view and ``k4_tta=True``
    metrics are requested. When ``include_freerun=False``, checkpoints are
    streamed and freed one by one to keep host RAM and GPU VRAM minimal.

    Args:
        checkpoint_paths: Paths to Stage-2 selection ``.pt`` checkpoints.
        weights: Optional member weights matching ``checkpoint_paths``.
        blend_mode: ``"probs"`` or ``"logits"``.
        split: Dataset split (``"train"`` or ``"val"``).
        device: Compute device.
        seed: Random seed for free-run sampling.
        max_charts: Optional cap on evaluated charts.
        include_freerun: Run constrained free-run + playability analysis.
        freerun_greedy: Use greedy argmax during free-run.
        freerun_rep_penalty: ITGPT repetition penalty base during free-run.
        k4_tta: When True, also compute 4-way Klein-4 equivariant TTA ensemble
            metrics under ``report["k4_tta"]``.
        k4_tta_keep_step0: Preserve canonical ``m=0`` logits at ``t=0`` when
            ``k4_tta=True``.
        k4_tta_only: When ``k4_tta=True``, skip single-view ``eval`` and
            single-view ``oof_meta_router`` solves.
        logits_cache_dir: Optional directory for caching per-model chart logits
            (``.npz``) keyed by checkpoint fingerprint, split, charts, and TTA.
        cache_logits_only: When True (requires ``logits_cache_dir``), populate
            missing per-model ``.npz`` caches one by one and return early without
            running OOF meta-router or ensemble blending.
        oof_meta_router: When True, also evaluate a song-grouped OOF linear
            soft meta-router under ``report["oof_meta_router"]`` (and
            ``report["k4_tta_oof_meta_router"]`` when ``k4_tta=True``).
        meta_router_folds: Number of song-grouped folds for OOF meta-router.
        meta_router_l2: L2 regularization penalty for OOF meta-router.
        meta_router_rich_features: Use causal Klein-4 invariant rich step
            features in OOF meta-router.
        meta_router_temp_scale: Fit per-model temperature scalars ``1/T_m``
            inside each train fold before OOF meta-router blending.
        meta_router_hybrid: Blend uncalibrated ``probs`` and calibrated ``logp``
            meta-routers with inner song-grouped CV ``(alpha_logp, T_ens)``.
        meta_router_mlp: Extend linear gating head with a regularized zero-init
            residual 2-layer GELU+Dropout MLP.
        meta_router_mlp_hidden: Hidden width for the residual MLP branch.
        meta_router_mlp_dropout: Dropout probability for the residual MLP branch.
        meta_router_mlp_residual_scale: Optional fixed residual MLP scale
            (``0.0`` gives exact linear parity; ``None`` uses inner song CV).

    Returns:
        Nested evaluation report dictionary.

    Raises:
        ValueError: If ``cache_logits_only=True`` without ``logits_cache_dir``.
    """
    cache_root = (
        pathlib.Path(logits_cache_dir) if str(logits_cache_dir).strip() else None
    )
    if cache_logits_only and cache_root is None:
        raise ValueError("cache_logits_only requires non-empty logits_cache_dir")
    if not 0.0 <= float(knn_cache_lam) <= 1.0:
        raise ValueError(f"knn_cache_lam must be in [0, 1], got {knn_cache_lam}")
    if not 0.0 <= float(meta_router_prob_temp_alpha) <= 1.0:
        raise ValueError(
            "meta_router_prob_temp_alpha must be in [0, 1], "
            f"got {meta_router_prob_temp_alpha}"
        )
    if float(meta_router_bias_l2) < 0.0:
        raise ValueError(f"meta_router_bias_l2 must be >= 0, got {meta_router_bias_l2}")
    if not 0.0 <= float(meta_router_hier_blend) <= 1.0:
        raise ValueError(
            f"meta_router_hier_blend must be in [0, 1], got {meta_router_hier_blend}"
        )
    if int(knn_k) < 1:
        raise ValueError(f"knn_k must be >= 1, got {knn_k}")
    if float(knn_temp) <= 0.0:
        raise ValueError(f"knn_temp must be > 0, got {knn_temp}")
    eff_cand_stacker = str(top16_cand_stacker).strip().lower()
    if eff_cand_stacker not in common.VALID_CAND_STACKER_MODES:
        raise ValueError(
            f"top16_cand_stacker must be in {common.VALID_CAND_STACKER_MODES}, "
            f"got {top16_cand_stacker!r}"
        )
    eff_cand_hgb_mode = str(top16_cand_hgb_mode).strip().lower()
    if eff_cand_hgb_mode not in common.VALID_CAND_HGB_MODES:
        raise ValueError(
            f"top16_cand_hgb_mode must be in {common.VALID_CAND_HGB_MODES}, "
            f"got {top16_cand_hgb_mode!r}"
        )
    if not 0.0 <= float(top16_cand_hgb_weight) <= 1.0:
        raise ValueError(
            f"top16_cand_hgb_weight must be in [0, 1], got {top16_cand_hgb_weight}"
        )
    if int(top16_cand_mlp_hidden) < 1 or int(top16_cand_mlp_epochs) < 1:
        raise ValueError("top16_cand_mlp_hidden and top16_cand_mlp_epochs must be >= 1")
    if int(top16_cand_seq_epochs) < 1 or int(top16_cand_seq_dim) < 1:
        raise ValueError("top16_cand_seq_epochs and top16_cand_seq_dim must be >= 1")
    if int(rich_router_feature_version) not in (1, 2):
        raise ValueError(
            "rich_router_feature_version must be 1 or 2, "
            f"got {rich_router_feature_version}"
        )

    norm_weights = common.normalize_weights(len(checkpoint_paths), weights)
    target_device = (
        runtime.resolve_device(device) if isinstance(device, str) else device
    )
    eff_freerun = bool(include_freerun and not cache_logits_only)
    loaded: list[tuple[nn.Module, config.SelectionExperimentConfig]] | None = None
    if eff_freerun:
        loaded = [
            models.load_selection_checkpoint(p, device="cpu")[:2]
            for p in checkpoint_paths
        ]
        experiments = [exp for _, exp in loaded]
    else:
        experiments = [cache.peek_checkpoint_experiment(p) for p in checkpoint_paths]

    charts_by_model = common.load_charts_for_models(
        experiments,
        split=split,
        max_charts=max_charts,
    )
    ref_charts = charts_by_model[0]
    n_charts = len(ref_charts)
    feature_charts: Sequence[datasets.SelectionChart] | None = None
    feature_ds_cfg: config.SelectionDatasetConfig | None = None
    if (not cache_logits_only) and (
        (oof_meta_router and meta_router_rich_features)
        or float(knn_cache_lam) > 0.0
        or eff_cand_stacker != "none"
        or bool(top16_cand_seq_neural)
    ):
        feature_charts, feature_ds_cfg = cache.pick_rich_feature_source(
            experiments, charts_by_model
        )
    corpus_ds_cfg = (
        feature_ds_cfg if feature_ds_cfg is not None else experiments[0].dataset
    )

    eff_k4_only = bool(k4_tta and k4_tta_only)
    need_single = not eff_k4_only
    need_k4 = bool(k4_tta)
    chart_sig = cache.chart_keys_signature(ref_charts) if cache_root is not None else ""

    per_model_single: list[list[np.ndarray]] = []
    per_model_k4: list[list[np.ndarray]] = []
    cache_written = 0
    cache_hits = 0

    for m_idx, ckpt_path in enumerate(checkpoint_paths):
        exp_m = experiments[m_idx]
        charts_m = charts_by_model[m_idx]
        s_path = (
            cache.model_logits_cache_path(
                cache_root,
                ckpt_path,
                split=split,
                chart_keys_sig=chart_sig,
                k4_tta=False,
                k4_tta_keep_step0=False,
                blend_mode=blend_mode,
            )
            if (cache_root is not None and need_single)
            else None
        )
        k4_path = (
            cache.model_logits_cache_path(
                cache_root,
                ckpt_path,
                split=split,
                chart_keys_sig=chart_sig,
                k4_tta=True,
                k4_tta_keep_step0=k4_tta_keep_step0,
                blend_mode=blend_mode,
            )
            if (cache_root is not None and need_k4)
            else None
        )
        s_logits = (
            cache.try_load_cached_model_logits(s_path, ref_charts)
            if s_path is not None
            else None
        )
        k4_logits = (
            cache.try_load_cached_model_logits(k4_path, ref_charts)
            if k4_path is not None
            else None
        )
        if s_logits is not None:
            cache_hits += 1
        if k4_logits is not None:
            cache_hits += 1

        miss_single = need_single and s_logits is None
        miss_k4 = need_k4 and k4_logits is None
        if miss_single or miss_k4:
            if loaded is not None:
                mdl_m = loaded[m_idx][0]
            else:
                mdl_m, exp_m, _ = models.load_selection_checkpoint(
                    ckpt_path, device=target_device
                )
            comp_single, comp_k4 = cache.collect_single_model_chart_logits(
                mdl_m,
                exp_m,
                charts_m,
                blend_mode=blend_mode,
                device=target_device,
                k4_tta=miss_k4,
                k4_tta_keep_step0=k4_tta_keep_step0,
                return_single_view=miss_single,
                eval_chart_batch_size=eval_chart_batch_size,
                ddcl_batch_size=ddcl_batch_size,
            )
            if loaded is None:
                del mdl_m
                if target_device.type != "cpu" or len(charts_m) >= 16:
                    gc.collect()
                if target_device.type == "cuda":
                    torch.cuda.empty_cache()

            if miss_single:
                assert comp_single is not None
                s_logits = comp_single
                if s_path is not None:
                    cache.save_cached_model_logits(s_path, s_logits)
                    cache_written += 1
            if miss_k4:
                assert comp_k4 is not None
                k4_logits = comp_k4
                if k4_path is not None:
                    cache.save_cached_model_logits(k4_path, k4_logits)
                    cache_written += 1

        if not cache_logits_only:
            if need_single:
                assert s_logits is not None
                per_model_single.append(s_logits)
            if need_k4:
                assert k4_logits is not None
                per_model_k4.append(k4_logits)

    report: dict[str, Any] = {
        "checkpoints": [str(p) for p in checkpoint_paths],
        "weights": list(norm_weights),
        "blend_mode": blend_mode,
        "split": split,
        "model_types": [exp.model.model_type for exp in experiments],
    }
    if cache_logits_only:
        report["cache_logits_only"] = True
        report["logits_cache_dir"] = str(cache_root)
        report["n_charts"] = n_charts
        report["n_cached_written"] = cache_written
        report["n_cached_hits"] = cache_hits
        return report

    if need_single:
        raw_logits = cache.transpose_model_major_logits(per_model_single, n_charts)
        blended_static = [
            (
                common.blend_logits(m_logits, norm_weights, mode=blend_mode)
                if m_logits
                else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            for m_logits in raw_logits
        ]
        if oof_temperature:
            blended_static, static_oof_temps = postproc.apply_oof_temperature_scaling(
                ref_charts, blended_static, n_folds=meta_router_folds
            )
        else:
            static_oof_temps = []
        blended_static = postproc.postproc_chart_logits_sequence(
            ref_charts,
            blended_static,
            apply_valid_action_mask=apply_valid_action_mask,
            knn_cache_lam=knn_cache_lam,
            knn_k=knn_k,
            knn_temp=knn_temp,
            feature_charts=feature_charts,
            dataset_config=feature_ds_cfg,
        )
        if eff_cand_stacker != "none" or bool(top16_cand_seq_neural):
            blended_static = cand_stacker.apply_oof_top16_cand_stacker(
                ref_charts,
                blended_static,
                raw_logits,
                mode=eff_cand_stacker,
                n_folds=meta_router_folds,
                apply_valid_action_mask=apply_valid_action_mask,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=feature_ds_cfg,
                cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                cand_regime_feats=bool(top16_cand_regime_feats),
                cand_guard_mv3_prev_cont=bool(top16_cand_guard_mv3_prev_cont),
                cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                model_families=report["model_types"],
                cand_mlp_hidden=int(top16_cand_mlp_hidden),
                cand_mlp_epochs=int(top16_cand_mlp_epochs),
                cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                cand_hgb_mode=eff_cand_hgb_mode,
                cand_hgb_weight=float(top16_cand_hgb_weight),
                cand_hgb_geo=bool(top16_cand_hgb_geo),
                cand_seq_neural=bool(top16_cand_seq_neural),
                cand_seq_epochs=int(top16_cand_seq_epochs),
                cand_seq_dim=int(top16_cand_seq_dim),
                cand_seq_device=top16_cand_seq_device,
            )
        report["eval"] = common.score_chart_logits_sequence(
            ref_charts, blended_static, dataset_config=corpus_ds_cfg
        )
        if oof_temperature:
            report["eval"]["fold_oof_temperatures"] = static_oof_temps
        if (
            oof_causal_song_cal
            and len({c.song_key for c in ref_charts if c.n_steps > 0}) >= 2
        ):
            s_cal_logits, s_cal_meta = postproc.apply_oof_causal_song_cal(
                ref_charts, blended_static, n_folds=meta_router_folds
            )
            s_cal_rep = common.score_chart_logits_sequence(
                ref_charts, s_cal_logits, dataset_config=corpus_ds_cfg
            )
            s_cal_rep.update(s_cal_meta)
            report["eval"]["causal_song_cal"] = s_cal_rep
        if oof_meta_router:
            report["oof_meta_router"] = common.resolve_facade_hook(
                "evaluate_oof_meta_router", oof_router.evaluate_oof_meta_router
            )(
                ref_charts,
                raw_logits,
                norm_weights,
                n_folds=meta_router_folds,
                l2_reg=meta_router_l2,
                blend_mode=blend_mode,
                rich_features=meta_router_rich_features,
                rich_router_feature_version=int(rich_router_feature_version),
                temp_scale=meta_router_temp_scale,
                hybrid=meta_router_hybrid,
                mlp=meta_router_mlp,
                mlp_hidden_dim=meta_router_mlp_hidden,
                mlp_dropout=meta_router_mlp_dropout,
                mlp_residual_scale=meta_router_mlp_residual_scale,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=(
                    feature_ds_cfg if feature_ds_cfg is not None else corpus_ds_cfg
                ),
                note_kind=meta_router_note_kind,
                cal_prob=meta_router_cal_prob,
                prob_temp_alpha=meta_router_prob_temp_alpha,
                apply_valid_action_mask=apply_valid_action_mask,
                knn_cache_lam=knn_cache_lam,
                knn_k=knn_k,
                knn_temp=knn_temp,
                oof_temperature=oof_temperature,
                oof_causal_song_cal=oof_causal_song_cal,
                top16_cand_stacker=eff_cand_stacker,
                top16_cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                top16_cand_mlp_hidden=int(top16_cand_mlp_hidden),
                top16_cand_mlp_epochs=int(top16_cand_mlp_epochs),
                top16_cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                top16_cand_hgb_mode=eff_cand_hgb_mode,
                top16_cand_hgb_weight=float(top16_cand_hgb_weight),
                top16_cand_hgb_geo=bool(top16_cand_hgb_geo),
                top16_cand_regime_feats=bool(top16_cand_regime_feats),
                top16_cand_guard_mv3_prev_cont=bool(top16_cand_guard_mv3_prev_cont),
                top16_cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                top16_cand_seq_neural=bool(top16_cand_seq_neural),
                top16_cand_seq_epochs=int(top16_cand_seq_epochs),
                top16_cand_seq_dim=int(top16_cand_seq_dim),
                top16_cand_seq_device=top16_cand_seq_device,
                model_families=report["model_types"],
                slsqp_prior=bool(meta_router_slsqp_prior),
                bias_l2_reg=float(meta_router_bias_l2),
                hierarchical_families=bool(meta_router_hierarchical_families),
                hier_blend=float(meta_router_hier_blend),
            )

    if need_k4:
        k4_raw_logits = cache.transpose_model_major_logits(per_model_k4, n_charts)
        blended_k4 = [
            (
                common.blend_logits(m_logits, norm_weights, mode=blend_mode)
                if m_logits
                else np.zeros((0, constants.N_ARROW_CLASSES), dtype=np.float32)
            )
            for m_logits in k4_raw_logits
        ]
        if oof_temperature:
            blended_k4, k4_oof_temps = postproc.apply_oof_temperature_scaling(
                ref_charts, blended_k4, n_folds=meta_router_folds
            )
        else:
            k4_oof_temps = []
        blended_k4 = postproc.postproc_chart_logits_sequence(
            ref_charts,
            blended_k4,
            apply_valid_action_mask=apply_valid_action_mask,
            knn_cache_lam=knn_cache_lam,
            knn_k=knn_k,
            knn_temp=knn_temp,
            feature_charts=feature_charts,
            dataset_config=feature_ds_cfg,
        )
        if eff_cand_stacker != "none" or bool(top16_cand_seq_neural):
            blended_k4 = cand_stacker.apply_oof_top16_cand_stacker(
                ref_charts,
                blended_k4,
                k4_raw_logits,
                mode=eff_cand_stacker,
                n_folds=meta_router_folds,
                apply_valid_action_mask=apply_valid_action_mask,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=feature_ds_cfg,
                cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                cand_regime_feats=bool(top16_cand_regime_feats),
                cand_guard_mv3_prev_cont=bool(top16_cand_guard_mv3_prev_cont),
                cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                model_families=report["model_types"],
                cand_mlp_hidden=int(top16_cand_mlp_hidden),
                cand_mlp_epochs=int(top16_cand_mlp_epochs),
                cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                cand_hgb_mode=eff_cand_hgb_mode,
                cand_hgb_weight=float(top16_cand_hgb_weight),
                cand_hgb_geo=bool(top16_cand_hgb_geo),
                cand_seq_neural=bool(top16_cand_seq_neural),
                cand_seq_epochs=int(top16_cand_seq_epochs),
                cand_seq_dim=int(top16_cand_seq_dim),
                cand_seq_device=top16_cand_seq_device,
            )
        report["k4_tta"] = common.score_chart_logits_sequence(
            ref_charts, blended_k4, dataset_config=corpus_ds_cfg
        )
        if oof_temperature:
            report["k4_tta"]["fold_oof_temperatures"] = k4_oof_temps
        if (
            oof_causal_song_cal
            and len({c.song_key for c in ref_charts if c.n_steps > 0}) >= 2
        ):
            k_cal_logits, k_cal_meta = postproc.apply_oof_causal_song_cal(
                ref_charts, blended_k4, n_folds=meta_router_folds
            )
            k_cal_rep = common.score_chart_logits_sequence(
                ref_charts, k_cal_logits, dataset_config=corpus_ds_cfg
            )
            k_cal_rep.update(k_cal_meta)
            report["k4_tta"]["causal_song_cal"] = k_cal_rep
        if oof_meta_router:
            report["k4_tta_oof_meta_router"] = common.resolve_facade_hook(
                "evaluate_oof_meta_router", oof_router.evaluate_oof_meta_router
            )(
                ref_charts,
                k4_raw_logits,
                norm_weights,
                n_folds=meta_router_folds,
                l2_reg=meta_router_l2,
                blend_mode=blend_mode,
                rich_features=meta_router_rich_features,
                rich_router_feature_version=int(rich_router_feature_version),
                temp_scale=meta_router_temp_scale,
                hybrid=meta_router_hybrid,
                mlp=meta_router_mlp,
                mlp_hidden_dim=meta_router_mlp_hidden,
                mlp_dropout=meta_router_mlp_dropout,
                mlp_residual_scale=meta_router_mlp_residual_scale,
                seed=seed,
                feature_charts=feature_charts,
                dataset_config=(
                    feature_ds_cfg if feature_ds_cfg is not None else corpus_ds_cfg
                ),
                note_kind=meta_router_note_kind,
                cal_prob=meta_router_cal_prob,
                prob_temp_alpha=meta_router_prob_temp_alpha,
                apply_valid_action_mask=apply_valid_action_mask,
                knn_cache_lam=knn_cache_lam,
                knn_k=knn_k,
                knn_temp=knn_temp,
                oof_temperature=oof_temperature,
                oof_causal_song_cal=oof_causal_song_cal,
                top16_cand_stacker=eff_cand_stacker,
                top16_cand_v3=bool(top16_cand_v3),
                cand_weighted_family_feats=bool(cand_weighted_family_feats),
                top16_cand_mlp_hidden=int(top16_cand_mlp_hidden),
                top16_cand_mlp_epochs=int(top16_cand_mlp_epochs),
                top16_cand_mlp_cosine=bool(top16_cand_mlp_cosine),
                top16_cand_hgb_mode=eff_cand_hgb_mode,
                top16_cand_hgb_weight=float(top16_cand_hgb_weight),
                top16_cand_hgb_geo=bool(top16_cand_hgb_geo),
                top16_cand_regime_feats=bool(top16_cand_regime_feats),
                top16_cand_guard_mv3_prev_cont=bool(top16_cand_guard_mv3_prev_cont),
                top16_cand_slsqp_heads=bool(top16_cand_slsqp_heads),
                top16_cand_seq_neural=bool(top16_cand_seq_neural),
                top16_cand_seq_epochs=int(top16_cand_seq_epochs),
                top16_cand_seq_dim=int(top16_cand_seq_dim),
                top16_cand_seq_device=top16_cand_seq_device,
                model_families=report["model_types"],
                slsqp_prior=bool(meta_router_slsqp_prior),
                bias_l2_reg=float(meta_router_bias_l2),
                hierarchical_families=bool(meta_router_hierarchical_families),
                hier_blend=float(meta_router_hier_blend),
            )

    if eff_freerun:
        assert loaded is not None
        for mdl_m, _ in loaded:
            mdl_m.to(target_device)
        report["freerun_constrained"] = evaluate_freerun_ensemble(
            loaded,
            charts_by_model,
            norm_weights,
            blend_mode=blend_mode,
            device=target_device,
            greedy=freerun_greedy,
            enforce_validity=True,
            repetition_penalty_base=freerun_rep_penalty,
            seed=seed,
        )
    return report


def print_corpus_breakdown(prefix: str, block: dict[str, Any]) -> None:
    """Print optional 49v/45v (final_data/fraxtil) corpus breakdown line."""
    by_corpus = block.get("by_corpus")
    if not by_corpus:
        return
    parts: list[str] = []
    for corp_name, corp_vals in sorted(by_corpus.items()):
        tag = (
            "final_data(49v)"
            if corp_name == "final_data"
            else ("fraxtil(45v)" if corp_name == "fraxtil" else corp_name)
        )
        cm = corp_vals["micro"]
        cM = corp_vals["macro"]
        parts.append(
            f"{tag}[n={cm['n_charts']}]: "
            f"loss={cm['loss']:.4f} ppl={cm['ppl']:.3f} "
            f"top1={cm['top1_acc']:.4f} macro_top1={cM['top1_acc']:.4f} "
            f"hold={cm['hold_acc']:.4f} jump={cm['jump_acc']:.4f}"
        )
    print(f"{prefix}BY_CORPUS: {' | '.join(parts)}", flush=True)


__all__ = [
    "evaluate_teacher_forced_ensemble",
    "evaluate_freerun_ensemble",
    "evaluate_selection_ensemble",
    "print_corpus_breakdown",
]
