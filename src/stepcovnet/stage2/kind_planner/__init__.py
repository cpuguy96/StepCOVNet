"""Stage-2A Bidirectional Full-Song Note-Kind Planner & Viterbi Span Decoder."""

from __future__ import annotations

from stepcovnet.stage2.kind_planner import features, model
from stepcovnet.stage2.kind_planner.model import (
    N_ACTIVE_NOTE_KINDS,
    STAGE2A_LOG_TRAIN_KIND_PRIOR,
    STAGE2A_POSTERIOR_DIM,
    STAGE2A_TRAIN_KIND_PRIOR,
    STAGE2A_TRAIN_KIND_PRIOR_BY_DIFF,
    BidirectionalNoteKindPlanner,
    KindPlannerConfig,
    evaluate_note_kind_predictions,
    kind_planner_feature_flags,
    kind_planner_requires_accomp_hpss48,
    kind_planner_requires_spectral48_44k,
    kind_planner_requires_stems48,
    load_kind_planner,
    pack_stage2a_posteriors,
    predict_chart_kind_posteriors,
    predict_chart_kind_posteriors_for_gt_chart,
    predict_chart_kind_priors,
    predict_chart_kind_priors_and_posteriors,
    release_cached_kind_planners,
    resolve_kind_planner_spec,
    viterbi_decode_note_kinds,
)

_UNPATCHED_PREDICT_CHART_KIND = model._UNPATCHED_PREDICT_CHART_KIND
_apply_rope = model._apply_rope

__all__ = [
    "BidirectionalNoteKindPlanner",
    "KindPlannerConfig",
    "N_ACTIVE_NOTE_KINDS",
    "STAGE2A_LOG_TRAIN_KIND_PRIOR",
    "STAGE2A_POSTERIOR_DIM",
    "STAGE2A_TRAIN_KIND_PRIOR",
    "STAGE2A_TRAIN_KIND_PRIOR_BY_DIFF",
    "evaluate_note_kind_predictions",
    "features",
    "kind_planner_feature_flags",
    "kind_planner_requires_accomp_hpss48",
    "kind_planner_requires_spectral48_44k",
    "kind_planner_requires_stems48",
    "load_kind_planner",
    "model",
    "pack_stage2a_posteriors",
    "predict_chart_kind_posteriors",
    "predict_chart_kind_posteriors_for_gt_chart",
    "predict_chart_kind_priors",
    "predict_chart_kind_priors_and_posteriors",
    "release_cached_kind_planners",
    "resolve_kind_planner_spec",
    "viterbi_decode_note_kinds",
]
