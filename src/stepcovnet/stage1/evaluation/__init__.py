"""``M-slot48`` evaluation and audio-grounding for PyTorch ITGPT."""

from __future__ import annotations

from stepcovnet.stage1.evaluation import (
    decoding,
    grounding,
    predict,
    slices,
    slot48,
    types,
)

# Public re-exports from submodules.
CORRUPTION_KINDS = types.CORRUPTION_KINDS
DEFAULT_GROUNDING_SEED = types.DEFAULT_GROUNDING_SEED
DEFAULT_THRESHOLDS = types.DEFAULT_THRESHOLDS
METER_BUCKET_ORDER = types.METER_BUCKET_ORDER
POSITION_SLICE_ORDER = types.POSITION_SLICE_ORDER
SUBDIVISION_ORDER = types.SUBDIVISION_ORDER
AudioGroundingConditionReport = types.AudioGroundingConditionReport
AudioGroundingReport = types.AudioGroundingReport
Slot48Counts = types.Slot48Counts
Slot48EvalReport = types.Slot48EvalReport
SlotPredictor = types.SlotPredictor
TorchSlotPredictor = types.TorchSlotPredictor
add_counts = types.add_counts
corrupt_chart_audio = types.corrupt_chart_audio
counts_at_threshold = types.counts_at_threshold
finalize_slice_metrics = types.finalize_slice_metrics
meter_bucket = types.meter_bucket
prediction_shift_stats = types.prediction_shift_stats
shuffle_slot_null = types.shuffle_slot_null
slice_metrics_dict = types.slice_metrics_dict
subdivision_slot_map = types.subdivision_slot_map
validate_eval_charts = types.validate_eval_charts

as_predictor = predict.as_predictor
difficulty_source = predict.difficulty_source
forward_aux_with_self_cond = predict.forward_aux_with_self_cond
predict_chart_slots = predict.predict_chart_slots
predict_charts_slots_and_holds = predict.predict_charts_slots_and_holds
prepare_eval_tensor_inputs = predict.prepare_eval_tensor_inputs
resolve_self_cond_args = predict.resolve_self_cond_args
supports_draft_probs = predict.supports_draft_probs
supports_subslot_offset = predict.supports_subslot_offset

evaluate_hold_event_slots = slot48.evaluate_hold_event_slots
evaluate_slot48 = slot48.evaluate_slot48
evaluate_slot48_and_holds = slot48.evaluate_slot48_and_holds
report_as_dict = slot48.report_as_dict
save_val_probs_npz = slot48.save_val_probs_npz
score_hold_event_predictions = slot48.score_hold_event_predictions

evaluate_audio_grounding = grounding.evaluate_audio_grounding

evaluate_slot48_slices = slices.evaluate_slot48_slices

decode_topk_slots = decoding.decode_topk_slots
evaluate_decoding_strategies = decoding.evaluate_decoding_strategies
fit_subdivision_thresholds = decoding.fit_subdivision_thresholds
safe_logit = decoding.safe_logit
score_binary_predictions = decoding.score_binary_predictions

# Non-__all__ compatibility aliases for pre-split internal imports.
_prediction_shift_stats = prediction_shift_stats
_as_predictor = as_predictor
_difficulty_source = difficulty_source
_prepare_eval_tensor_inputs = prepare_eval_tensor_inputs
_resolve_self_cond_args = resolve_self_cond_args
_supports_draft_probs = supports_draft_probs
_forward_aux_with_self_cond = forward_aux_with_self_cond
_score_hold_event_predictions = score_hold_event_predictions
_slice_metrics_dict = slice_metrics_dict
_meter_bucket = meter_bucket
_add_counts = add_counts
_subdivision_slot_map = subdivision_slot_map
_safe_logit = safe_logit
_fit_subdivision_thresholds = fit_subdivision_thresholds
_score_binary_predictions = score_binary_predictions

__all__ = [
    "AudioGroundingConditionReport",
    "AudioGroundingReport",
    "CORRUPTION_KINDS",
    "DEFAULT_GROUNDING_SEED",
    "DEFAULT_THRESHOLDS",
    "METER_BUCKET_ORDER",
    "POSITION_SLICE_ORDER",
    "SUBDIVISION_ORDER",
    "Slot48Counts",
    "Slot48EvalReport",
    "SlotPredictor",
    "TorchSlotPredictor",
    "add_counts",
    "as_predictor",
    "corrupt_chart_audio",
    "counts_at_threshold",
    "decode_topk_slots",
    "difficulty_source",
    "evaluate_audio_grounding",
    "evaluate_decoding_strategies",
    "evaluate_hold_event_slots",
    "evaluate_slot48",
    "evaluate_slot48_and_holds",
    "evaluate_slot48_slices",
    "finalize_slice_metrics",
    "fit_subdivision_thresholds",
    "forward_aux_with_self_cond",
    "meter_bucket",
    "predict_chart_slots",
    "predict_charts_slots_and_holds",
    "prediction_shift_stats",
    "prepare_eval_tensor_inputs",
    "report_as_dict",
    "resolve_self_cond_args",
    "safe_logit",
    "save_val_probs_npz",
    "score_binary_predictions",
    "score_hold_event_predictions",
    "shuffle_slot_null",
    "slice_metrics_dict",
    "subdivision_slot_map",
    "supports_draft_probs",
    "supports_subslot_offset",
    "validate_eval_charts",
]
