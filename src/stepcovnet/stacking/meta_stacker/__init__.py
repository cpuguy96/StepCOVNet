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
    ChartStaticMetaFeatures,
    StepMetaFeatures,
    build_chart_cand_features,
    build_chart_static_features,
    build_step_cand_features,
    cand_feature_dim,
    compute_backbone_weights,
    difficulty_to_index,
    fill_step_crossed_row,
    infer_model_backbone,
    normalize_weights,
    resolve_backbone_groups,
    resolve_family_groups,
    step_crossed_row,
    step_feature_dim,
)

__all__ = [
    "CausalEnsembleMetaStacker",
    "ChartStaticMetaFeatures",
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "META_STACKER_FORMAT",
    "MetaStackerCudaGraphRunner",
    "StepMetaFeatures",
    "build_chart_cand_features",
    "build_chart_static_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "clear_meta_cg_cache",
    "compute_backbone_weights",
    "difficulty_to_index",
    "fill_step_crossed_row",
    "get_or_create_meta_cg_runner",
    "gpu_refine",
    "infer_model_backbone",
    "io",
    "is_meta_stacker_checkpoint",
    "load_meta_stacker_checkpoint",
    "model",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
    "save_meta_stacker_checkpoint",
    "step_crossed_row",
    "step_feature_dim",
]
