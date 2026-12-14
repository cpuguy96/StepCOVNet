"""Standalone causal GRU meta-stacker for Stage-2 multi-model ensembling."""

from __future__ import annotations

from stepcovnet.stacking.meta_stacker import gpu_refine, io, model
from stepcovnet.stacking.meta_stacker.io import (
    is_meta_stacker_checkpoint,
    load_meta_stacker_checkpoint,
    save_meta_stacker_checkpoint,
)
from stepcovnet.stacking.meta_stacker.model import (
    META_STACKER_FORMAT,
    CausalEnsembleMetaStacker,
    _resolve_concrete_device,  # noqa: F401
)
from stepcovnet.stacking.meta_stacker_cudagraph import (
    MetaStackerCudaGraphRunner,
    clear_meta_cg_cache,
    get_or_create_meta_cg_runner,
)
from stepcovnet.stacking.meta_stacker_features import (
    _ACTIVE_PANEL_FRAC,  # noqa: F401
    _LOG1P_MAX_BEATS,  # noqa: F401
    _LOG_N_ARROW_CLASSES,  # noqa: F401
    _LOG_N_NOTE_KINDS,  # noqa: F401
    _NOTE_KIND_ONEHOT,  # noqa: F401
    DEFAULT_META_SEQ_DIM,
    DEFAULT_META_TOP_K,
    STAGE1_AUX_INPUT_DIM,
    STAGE1_AUX_MODES,
    ChartStaticMetaFeatures,
    StepMetaFeatures,
    align_stage1_npz_aux_probs,
    build_chart_cand_features,
    build_chart_static_features,
    build_step_cand_features,
    cand_feature_dim,
    compute_backbone_weights,
    compute_stage1_aux_extras_seq,
    compute_stage1_aux_extras_step,
    difficulty_to_index,
    fill_step_crossed_row,
    infer_model_backbone,
    normalize_stage1_aux_mode,
    normalize_weights,
    resolve_backbone_groups,
    resolve_family_groups,
    sanitize_stage1_aux_array,
    stage1_aux_cand_dim,
    stage1_aux_step_dim,
    step_crossed_row,
    step_feature_dim,
    step_pool_mean_offset,
)

__all__ = [
    "CausalEnsembleMetaStacker",
    "ChartStaticMetaFeatures",
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "META_STACKER_FORMAT",
    "MetaStackerCudaGraphRunner",
    "STAGE1_AUX_INPUT_DIM",
    "STAGE1_AUX_MODES",
    "StepMetaFeatures",
    "align_stage1_npz_aux_probs",
    "build_chart_cand_features",
    "build_chart_static_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "clear_meta_cg_cache",
    "compute_backbone_weights",
    "compute_stage1_aux_extras_seq",
    "compute_stage1_aux_extras_step",
    "difficulty_to_index",
    "fill_step_crossed_row",
    "get_or_create_meta_cg_runner",
    "gpu_refine",
    "infer_model_backbone",
    "io",
    "is_meta_stacker_checkpoint",
    "load_meta_stacker_checkpoint",
    "model",
    "normalize_stage1_aux_mode",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
    "sanitize_stage1_aux_array",
    "save_meta_stacker_checkpoint",
    "stage1_aux_cand_dim",
    "stage1_aux_step_dim",
    "step_crossed_row",
    "step_feature_dim",
    "step_pool_mean_offset",
]
