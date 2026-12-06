#!/usr/bin/env python3
"""Evaluate weighted probability or logit ensembles of Stage-2 selection checkpoints.

Thin CLI wrapper delegating to ``stepcovnet.selection.ensemble``.
"""

from __future__ import annotations

from stepcovnet import wsl_gpu

wsl_gpu.bootstrap_gpu_script("scripts/eval_selection_ensemble.py")

try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:  # pragma: no cover - optional dependency guard
    HistGradientBoostingRegressor = None  # type: ignore[assignment,misc]

from stepcovnet.selection import datasets as datasets  # noqa: E402
from stepcovnet.selection import evaluation  # noqa: E402
from stepcovnet.selection.ensemble import (  # noqa: E402
    cache,
    cand_features,
    cand_hgb,
    cand_seq,
    cand_stacker,
    cli,
    common,
    oof_fold,
    oof_mlp_fit,
    postproc,
    router_features,
    runner,
)
from stepcovnet.selection.ensemble.cli import main  # noqa: E402
from stepcovnet.selection.ensemble.common import (  # noqa: E402
    VALID_BLEND_MODES,
    VALID_CAND_HGB_MODES,
    VALID_CAND_STACKER_MODES,
    blend_logits,
)
from stepcovnet.selection.ensemble.oof_router import evaluate_oof_meta_router  # noqa: E402
from stepcovnet.selection.ensemble.runner import (  # noqa: E402
    evaluate_freerun_ensemble,
    evaluate_selection_ensemble,
    evaluate_teacher_forced_ensemble,
)

generate_chart_ensemble_autoregressive = (
    evaluation.generate_chart_ensemble_autoregressive
)
_EnsembleMemberState = evaluation._EnsembleMemberState
_init_member_state = evaluation._init_ensemble_member_state
_step_member_logits = evaluation._step_ensemble_member_logits

# Legacy private aliases preserved outside __all__ for existing callers/tests.
_normalize_weights = common.normalize_weights
_dataset_cache_key = common.dataset_cache_key
_load_charts_for_models = common.load_charts_for_models
_resolve_chart_corpora_safe = common.resolve_chart_corpora_safe
_score_chart_logits_sequence = common.score_chart_logits_sequence
_logits_to_probs = common.logits_to_probs
_logits_to_log_probs = common.logits_to_log_probs
_fit_temperature_scalar = common.fit_temperature_scalar
_bias_anchor_penalty = common.bias_anchor_penalty
_MLP_RESIDUAL_SCALES = common.MLP_RESIDUAL_SCALES
_softmax_np = common.softmax_np
_mean_ce_chunked = common.mean_ce_chunked
_pick_rich_feature_source = cache.pick_rich_feature_source
_peek_checkpoint_experiment = cache.peek_checkpoint_experiment
_chart_keys_signature = cache.chart_keys_signature
_model_logits_cache_path = cache.model_logits_cache_path
_try_load_cached_model_logits = cache.try_load_cached_model_logits
_save_cached_model_logits = cache.save_cached_model_logits
_collect_single_model_chart_logits = cache.collect_single_model_chart_logits
_transpose_model_major_logits = cache.transpose_model_major_logits
_collect_ensemble_chart_logits = cache.collect_ensemble_chart_logits
_apply_chart_valid_action_mask = postproc.apply_chart_valid_action_mask
_compute_chart_causal_knn_probs = postproc.compute_chart_causal_knn_probs
_postproc_chart_logits_sequence = postproc.postproc_chart_logits_sequence
_apply_oof_temperature_scaling = postproc.apply_oof_temperature_scaling
_apply_oof_causal_song_cal = postproc.apply_oof_causal_song_cal
_build_rich_meta_router_cols = router_features.build_rich_meta_router_cols
_build_meta_router_features = router_features.build_meta_router_features
_fit_fold_slsqp_weights = router_features.fit_fold_slsqp_weights
_fit_fold_linear_meta_router = router_features.fit_fold_linear_meta_router
_fit_fold_logp_linear_meta_router = router_features.fit_fold_logp_linear_meta_router
_ResidualMlpMetaRouter = router_features.ResidualMlpMetaRouter
_FoldGateModel = router_features.FoldGateModel
_predict_gate_weights = router_features.predict_gate_weights
_predict_fold_gate_logits = router_features.predict_fold_gate_logits
_predict_fold_gate_weights = router_features.predict_fold_gate_weights
_collect_fold_note_kind_prob_stats = router_features.collect_fold_note_kind_prob_stats
_fit_fold_prob_note_kind_meta_router = (
    router_features.fit_fold_prob_note_kind_meta_router
)
_fit_fold_logp_note_kind_meta_router = (
    router_features.fit_fold_logp_note_kind_meta_router
)
_apply_fold_gate_to_chart = router_features.apply_fold_gate_to_chart
_CandTopKStacker = cand_features.CandTopKStacker
_compute_cand_v3_family_slice = cand_features.compute_cand_v3_family_slice
_build_top16_cand_features = cand_features.build_top16_cand_features
_build_cand_seq_step_context = cand_features.build_cand_seq_step_context
_score_cand_stacker_variant_oof = cand_hgb.score_cand_stacker_variant_oof
_score_cand_stacker_hgb_oof = cand_hgb.score_cand_stacker_hgb_oof
_fit_cand_hgb_fast_delta = cand_hgb.fit_cand_hgb_fast_delta
_fit_cand_ab_lbfgs = cand_hgb.fit_cand_ab_lbfgs
_fit_single_cal_hgb_oof = cand_hgb.fit_single_cal_hgb_oof
_score_cand_stacker_hgb_cal_heads_oof = cand_hgb.score_cand_stacker_hgb_cal_heads_oof
_score_cand_stacker_hgb_cal_oof = cand_hgb.score_cand_stacker_hgb_cal_oof
_SeqCandResidualNet = cand_seq.SeqCandResidualNet
_score_cand_seq_neural_oof = cand_seq.score_cand_seq_neural_oof
_blend_oof_cand_heads_slsqp = cand_seq.blend_oof_cand_heads_slsqp
_apply_oof_top16_cand_stacker = cand_stacker.apply_oof_top16_cand_stacker
_fit_residual_mlp_module = oof_mlp_fit.fit_residual_mlp_module
_select_mlp_residual_scale_inner_cv = oof_mlp_fit.select_mlp_residual_scale_inner_cv
_fit_fold_temperatures = oof_mlp_fit.fit_fold_temperatures
_collect_fold_prob_targets = oof_mlp_fit.collect_fold_prob_targets
_collect_fold_logp_inputs = oof_mlp_fit.collect_fold_logp_inputs
_fit_hybrid_alpha_t = oof_mlp_fit.fit_hybrid_alpha_t
_fit_fold_gate_model = oof_mlp_fit.fit_fold_gate_model
_eval_hybrid_meta_router_fold = oof_fold.eval_hybrid_meta_router_fold
_eval_single_oof_fold = oof_fold.eval_single_oof_fold
_build_hierarchical_family_fold_inputs = oof_fold.build_hierarchical_family_fold_inputs
_print_corpus_breakdown = runner.print_corpus_breakdown
_build_parser = cli.build_parser

__all__ = [
    "HistGradientBoostingRegressor",
    "VALID_BLEND_MODES",
    "VALID_CAND_HGB_MODES",
    "VALID_CAND_STACKER_MODES",
    "blend_logits",
    "evaluate_freerun_ensemble",
    "evaluate_oof_meta_router",
    "evaluate_selection_ensemble",
    "evaluate_teacher_forced_ensemble",
    "generate_chart_ensemble_autoregressive",
    "main",
]

if __name__ == "__main__":
    raise SystemExit(main())
