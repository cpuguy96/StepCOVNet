"""Step- and chart-level feature extraction for the ensemble meta-stacker."""

from __future__ import annotations

from stepcovnet.stacking.meta_stacker_features import (  # noqa: F401
    chart_features,
    constants,
    crossed,
    groups,
    stage1_aux,
    step_features,
)
from stepcovnet.stacking.meta_stacker_features.chart_features import (
    build_chart_cand_features,
    build_chart_static_features,
)
from stepcovnet.stacking.meta_stacker_features.constants import (
    _ACTIVE_PANEL_FRAC,  # noqa: F401
    _KIND_CAL_CAND_EXTRA_DIM,  # noqa: F401
    _KIND_CAL_STEP_EXTRA_DIM,  # noqa: F401
    _LOG1P_MAX_BEATS,  # noqa: F401
    _LOG_N_ACTIVE_NOTE_KINDS,  # noqa: F401
    _LOG_N_ARROW_CLASSES,  # noqa: F401
    _LOG_N_NOTE_KINDS,  # noqa: F401
    _NOTE_KIND_ONEHOT,  # noqa: F401
    AUX_LOGIT_SCALE,
    AUX_PROB_EPS,
    DEFAULT_META_SEQ_DIM,
    DEFAULT_META_TOP_K,
    META_NORM_EPS,
    META_PROB_EPS,
    META_VAR_EPS,
    STAGE1_AUX_INPUT_DIM,
    STAGE1_AUX_MODES,
    STAGE2A_AUX_INPUT_DIM,
    STAGE2A_LOGIT_MAX,
    STAGE2A_LOGP_MIN,
    ChartStaticMetaFeatures,
    StepMetaFeatures,
    cand_feature_dim,
    difficulty_to_index,
    normalize_stage1_aux_mode,
    stage1_aux_cand_dim,
    stage1_aux_input_dim,
    stage1_aux_step_dim,
    step_feature_dim,
    step_pool_mean_offset,
)
from stepcovnet.stacking.meta_stacker_features.crossed import (
    fill_step_crossed_row,
    step_crossed_row,
)
from stepcovnet.stacking.meta_stacker_features.groups import (
    compute_backbone_weights,
    infer_model_backbone,
    normalize_weights,
    resolve_backbone_groups,
    resolve_family_groups,
)
from stepcovnet.stacking.meta_stacker_features.stage1_aux import (
    align_stage1_npz_aux_probs,
    compute_stage1_aux_extras_seq,
    compute_stage1_aux_extras_step,
    extract_stage2a_posteriors_for_charts,
    sanitize_stage1_aux_array,
)
from stepcovnet.stacking.meta_stacker_features.step_features import (
    build_step_cand_features,
)

__all__ = [
    "AUX_LOGIT_SCALE",
    "AUX_PROB_EPS",
    "ChartStaticMetaFeatures",
    "DEFAULT_META_SEQ_DIM",
    "DEFAULT_META_TOP_K",
    "META_NORM_EPS",
    "META_PROB_EPS",
    "META_VAR_EPS",
    "STAGE1_AUX_INPUT_DIM",
    "STAGE1_AUX_MODES",
    "STAGE2A_AUX_INPUT_DIM",
    "STAGE2A_LOGIT_MAX",
    "STAGE2A_LOGP_MIN",
    "StepMetaFeatures",
    "align_stage1_npz_aux_probs",
    "build_chart_cand_features",
    "build_chart_static_features",
    "build_step_cand_features",
    "cand_feature_dim",
    "compute_backbone_weights",
    "compute_stage1_aux_extras_seq",
    "compute_stage1_aux_extras_step",
    "difficulty_to_index",
    "extract_stage2a_posteriors_for_charts",
    "fill_step_crossed_row",
    "infer_model_backbone",
    "normalize_stage1_aux_mode",
    "normalize_weights",
    "resolve_backbone_groups",
    "resolve_family_groups",
    "sanitize_stage1_aux_array",
    "stage1_aux_cand_dim",
    "stage1_aux_input_dim",
    "stage1_aux_step_dim",
    "step_crossed_row",
    "step_feature_dim",
    "step_pool_mean_offset",
]
