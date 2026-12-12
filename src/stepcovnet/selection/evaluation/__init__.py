"""Unified evaluation, audio-grounding, and autoregressive decoding for selection."""

from __future__ import annotations

# Keep runtime accessible as `evaluation.runtime` for mock targets in tests.
from stepcovnet import runtime as runtime
from stepcovnet.selection.evaluation import (
    batch_dispatch,
    chart_eval,
    ddcl_eval_chunks,
    ddcl_eval_dispatch,
    ensemble_features,
    ensemble_generate,
    ensemble_member,
    ensemble_prepare,
    ensemble_runners,
    ensemble_step,
    eval_common,
    freerun_decoders,
    freerun_generate,
    freerun_state,
    fused_runner,
    hold_lookahead,
    itgpt_eval,
    metrics_eval,
    roll_predict,
    sampling,
    static_runners,
)
from stepcovnet.selection.evaluation.batch_dispatch import (
    accumulate_chart_eval_metrics,
    dispatch_charts_logits_batched,
    emit_single_pair_logits,
    predict_charts_logits_batched,
    predict_charts_logits_single_and_k4_batched,
)
from stepcovnet.selection.evaluation.chart_eval import (
    decode_chunk_chart_logits,
    predict_chart_logits,
    predict_chart_logits_k4_tta,
    predict_chart_logits_k4_with_m0,
    predict_selection_chart_batch,
    score_chart_logits,
)
from stepcovnet.selection.evaluation.ddcl_eval_chunks import (
    build_ddcl_gpu_chart_payload,
    build_unfolded_chunk_kwargs,
    ddcl_batch_to_device,
    estimate_ddcl_device_batch_bytes,
    estimate_ddcl_payload_bytes,
    eval_ddcl_device_batch,
    iter_ddcl_eval_chunks,
    record_ddcl_chunk_logits,
    resolve_ddcl_unfold_anchor_batch_size,
    resolve_effective_ddcl_target_steps,
    run_ddcl_step_batch,
)
from stepcovnet.selection.evaluation.ddcl_eval_dispatch import (
    dispatch_ddcl_charts_flattened,
    eval_ddcl_unfolded_chart,
    eval_ddcl_unfolded_packed_charts,
)
from stepcovnet.selection.evaluation.ensemble_generate import (
    generate_chart_ensemble_autoregressive,
    generate_charts_ensemble_autoregressive_batched,
)
from stepcovnet.selection.evaluation.ensemble_member import (
    EnsembleMemberState,
    init_ensemble_member_state,
    make_single_freerun_proxy,
    precompute_biaudio_context,
    step_ensemble_member_logits,
)
from stepcovnet.selection.evaluation.eval_common import (
    DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE,
    DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE,
    DUAL_EMA_CUDA_CACHE_BYTES,
    DUAL_EMA_HOST_CACHE_BYTES,
    DUAL_EMA_MAX_CUDA_CACHE_BYTES,
    K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE,
    K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES,
    K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE,
    K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES,
    EmaParamSwapper,
    finalize_mode_logits,
    foreach_copy_pairs,
    gather_itgpt_step_audio,
    pad_batch_axis,
    prefetch_iter,
    resolve_ddcl_eval_batch_size,
    resolve_dual_ema_cache_bytes,
    resolve_eval_amp_dtype,
    resolve_facade_hook,
    safe_ratio,
    should_pool_seq_mert,
    to_audio_tensor,
)
from stepcovnet.selection.evaluation.freerun_decoders import (
    decode_freerun_ddc_batch,
    decode_freerun_ddcl_batch,
    decode_freerun_itgpt_batch,
)
from stepcovnet.selection.evaluation.freerun_generate import (
    evaluate_freerun_charts,
    generate_chart_autoregressive,
    generate_charts_autoregressive_batched,
)
from stepcovnet.selection.evaluation.freerun_state import (
    FreeRunChartState,
    advance_freerun_state,
    commit_freerun_step_choices,
    freerun_motif_cand_kwargs,
    precompute_ddcl_chunked_audio,
    precompute_seq_audio_and_biaudio,
    prepare_freerun_chart_state,
    step_freerun_aux_and_cands,
)
from stepcovnet.selection.evaluation.fused_runner import (
    FusedEnsembleStepRunner,
    guard_cuda_vram_headroom,
    init_member_cache_padded,
    log_ensemble_collapse_diagnostic,
    max_identical_run,
    prefill_member_gpu_inputs,
    trim_cuda_prefill_pool_if_high,
)
from stepcovnet.selection.evaluation.hold_lookahead import (
    NEXT_HOLD_BITS_LUT,
    aggregate_mbr_or_map,
    array_from_hold_bits,
    decode_logits_constrained_hold_mbr,
    gather_freerun_cache,
    hold_bits_from_array,
    log_softmax_legal,
    resolve_batched_lookahead_choices,
    resolve_single_lookahead_choice,
    select_lookahead_candidates,
    select_lookahead_surrogate_members,
    should_trigger_lookahead,
    validate_hold_lookahead_top_m,
)
from stepcovnet.selection.evaluation.itgpt_eval import (
    compute_itgpt_sliding_windows,
    dispatch_itgpt_charts_window_batched,
    predict_itgpt_chart_batch,
    run_itgpt_window,
    run_itgpt_windows_batched,
)
from stepcovnet.selection.evaluation.metrics_eval import (
    SelectionEvalAccumulator,
    diagnose_selection_grounding,
    evaluate_selection_charts,
    evaluate_selection_charts_k4_and_m0,
    evaluate_selection_charts_with_ema,
)
from stepcovnet.selection.evaluation.motif_prior import (
    DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS,
    DEFAULT_MOTIF_PRIOR_MIN_SIM,
    DEFAULT_MOTIF_PRIOR_TOP_K,
    apply_motif_prior_row_inplace,
    compute_motif_step_bonus,
    validate_motif_prior_alpha,
)
from stepcovnet.selection.evaluation.roll_predict import (
    DEFAULT_ROLL_CALIBRATION_THRESHOLDS,
    DEFAULT_ROLL_THRESHOLD,
    apply_rolls_to_arrow_rows,
    compute_roll_metrics,
    evaluate_roll_head,
    model_has_roll_head,
    predict_chart_roll_probs,
)
from stepcovnet.selection.evaluation.sampling import (
    DEFAULT_CROSSOVER_MIN_RAW_PROB,
    DEFAULT_HOLD_CHAIN_PENALTY,
    DEFAULT_PAD_CROSSOVER_BANDS,
    DEFAULT_PAD_HOLD_TAP_CAPS,
    DEFAULT_PAD_NOTE_KIND_BANDS,
    DEFAULT_S1_HOLD_PRIOR_ALPHA,
    DEFAULT_S1_HOLD_PRIOR_CENTER,
    DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD,
    DEFAULT_STREAK_HARD_CAP,
    DEFAULT_STREAK_PENALTY,
    DEFAULT_STREAK_SOFT_START,
    FREERUN_CACHE_MODES,
    NOTE_KIND_MASK_MAT,
    SEQ_ATTN_MODEL_TYPES,
    VALID_ENSEMBLE_BLEND_MODES,
    VALID_MBR_MODES,
    VALID_S1_HOLD_PRIOR_JUMP_GUARDS,
    NoteKindRateController,
    apply_crossover_penalty,
    apply_doublestep_penalty,
    apply_itgpt_repetition_penalty,
    apply_s1_hold_prior_with_jump_guard,
    apply_same_panel_streak_guard,
    apply_short_hold_chain_guard,
    blend_selection_logits,
    compute_s1_hold_prior_bias,
    finalize_step_choice,
    normalize_ensemble_weights,
    resolve_pad_crossover_band,
    resolve_pad_rate_control_spec,
    sample_from_logits,
    score_step_logits,
    supports_incremental_freerun_cache,
    validate_crossover_deadband,
    validate_freerun_cache_mode,
    validate_hold_lookahead_options,
    validate_s1_hold_prior_jump_guard,
)
from stepcovnet.selection.evaluation.static_runners import (
    FUSED_ENSEMBLE_RUNNER_CACHE,
    STATIC_STEP_RUNNER_CACHE,
    STATIC_STEP_RUNNER_STATS,
    StaticMemberStepRunner,
    alloc_pinned_host_pair,
    copy_padded_time_tensor,
    copy_static_song_cache_inputs,
    cuda_vram_snapshot,
    evict_stale_fused_runners,
    evict_stale_static_runners,
    get_static_step_runner_stats,
    inductor_freezing_context,
    pad_time_tensor,
    reset_static_mutable_state,
)

# Legacy private aliases preserved outside __all__ for existing internal callers/tests.
_SEQ_ATTN_MODEL_TYPES = sampling.SEQ_ATTN_MODEL_TYPES
_FREERUN_CACHE_MODES = sampling.FREERUN_CACHE_MODES
_NOTE_KIND_MASK_MAT = sampling.NOTE_KIND_MASK_MAT
_validate_freerun_cache_mode = sampling.validate_freerun_cache_mode
_supports_incremental_freerun_cache = sampling.supports_incremental_freerun_cache
_apply_itgpt_repetition_penalty = sampling.apply_itgpt_repetition_penalty
_sample_from_logits = sampling.sample_from_logits
_apply_short_hold_chain_guard = sampling.apply_short_hold_chain_guard
_apply_crossover_penalty = sampling.apply_crossover_penalty
_apply_doublestep_penalty = sampling.apply_doublestep_penalty
_NoteKindRateController = sampling.NoteKindRateController
_finalize_step_choice = sampling.finalize_step_choice
_resolve_eval_amp_dtype = eval_common.resolve_eval_amp_dtype
_to_audio_tensor = eval_common.to_audio_tensor
_should_pool_seq_mert = eval_common.should_pool_seq_mert
_gather_itgpt_step_audio = eval_common.gather_itgpt_step_audio
_pad_batch_axis = eval_common.pad_batch_axis
_DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE = eval_common.DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE
_DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE = eval_common.DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE
_DUAL_EMA_CUDA_CACHE_BYTES = eval_common.DUAL_EMA_CUDA_CACHE_BYTES
_DUAL_EMA_MAX_CUDA_CACHE_BYTES = eval_common.DUAL_EMA_MAX_CUDA_CACHE_BYTES
_DUAL_EMA_HOST_CACHE_BYTES = eval_common.DUAL_EMA_HOST_CACHE_BYTES
_resolve_dual_ema_cache_bytes = eval_common.resolve_dual_ema_cache_bytes
_prefetch_iter = eval_common.prefetch_iter
_K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES = (
    eval_common.K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES
)
_K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE = (
    eval_common.K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE
)
_K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES = (
    eval_common.K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES
)
_K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE = eval_common.K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE
_resolve_ddcl_eval_batch_size = eval_common.resolve_ddcl_eval_batch_size
_foreach_copy_pairs = eval_common.foreach_copy_pairs
_EmaParamSwapper = eval_common.EmaParamSwapper
_safe_ratio = eval_common.safe_ratio
_finalize_mode_logits = eval_common.finalize_mode_logits
_run_itgpt_windows_batched = itgpt_eval.run_itgpt_windows_batched
_run_itgpt_window = itgpt_eval.run_itgpt_window
_predict_itgpt_chart_batch = itgpt_eval.predict_itgpt_chart_batch
_compute_itgpt_sliding_windows = itgpt_eval.compute_itgpt_sliding_windows
_dispatch_itgpt_charts_window_batched = itgpt_eval.dispatch_itgpt_charts_window_batched
_ddcl_batch_to_device = ddcl_eval_chunks.ddcl_batch_to_device
_eval_ddcl_device_batch = ddcl_eval_chunks.eval_ddcl_device_batch
_estimate_ddcl_device_batch_bytes = ddcl_eval_chunks.estimate_ddcl_device_batch_bytes
_run_ddcl_step_batch = ddcl_eval_chunks.run_ddcl_step_batch
_record_ddcl_chunk_logits = ddcl_eval_chunks.record_ddcl_chunk_logits
_iter_ddcl_eval_chunks = ddcl_eval_chunks.iter_ddcl_eval_chunks
_estimate_ddcl_payload_bytes = ddcl_eval_chunks.estimate_ddcl_payload_bytes
_build_ddcl_gpu_chart_payload = ddcl_eval_chunks.build_ddcl_gpu_chart_payload
_build_unfolded_chunk_kwargs = ddcl_eval_chunks.build_unfolded_chunk_kwargs
_resolve_ddcl_unfold_anchor_batch_size = (
    ddcl_eval_chunks.resolve_ddcl_unfold_anchor_batch_size
)
_eval_ddcl_unfolded_packed_charts = ddcl_eval_dispatch.eval_ddcl_unfolded_packed_charts
_eval_ddcl_unfolded_chart = ddcl_eval_dispatch.eval_ddcl_unfolded_chart
_dispatch_ddcl_charts_flattened = ddcl_eval_dispatch.dispatch_ddcl_charts_flattened
_predict_chart_logits_k4_with_m0 = chart_eval.predict_chart_logits_k4_with_m0
_decode_chunk_chart_logits = chart_eval.decode_chunk_chart_logits
_predict_selection_chart_batch = chart_eval.predict_selection_chart_batch
_accumulate_chart_eval_metrics = batch_dispatch.accumulate_chart_eval_metrics
_emit_single_pair_logits = batch_dispatch.emit_single_pair_logits
_dispatch_charts_logits_batched = batch_dispatch.dispatch_charts_logits_batched
_SelectionEvalAccumulator = metrics_eval.SelectionEvalAccumulator
_FreeRunChartState = freerun_state.FreeRunChartState
_prepare_freerun_chart_state = freerun_state.prepare_freerun_chart_state
_step_freerun_aux_and_cands = freerun_state.step_freerun_aux_and_cands
_advance_freerun_state = freerun_state.advance_freerun_state
_freerun_motif_cand_kwargs = freerun_state.freerun_motif_cand_kwargs
_commit_freerun_step_choices = freerun_state.commit_freerun_step_choices
_precompute_ddcl_chunked_audio = freerun_state.precompute_ddcl_chunked_audio
_precompute_seq_audio_and_biaudio = freerun_state.precompute_seq_audio_and_biaudio
_EnsembleMemberState = ensemble_member.EnsembleMemberState
_make_single_freerun_proxy = ensemble_member.make_single_freerun_proxy
_precompute_biaudio_context = ensemble_member.precompute_biaudio_context
_init_ensemble_member_state = ensemble_member.init_ensemble_member_state
_step_ensemble_member_logits = ensemble_member.step_ensemble_member_logits
_inductor_freezing_context = static_runners.inductor_freezing_context
_pad_time_tensor = static_runners.pad_time_tensor
_copy_padded_time_tensor = static_runners.copy_padded_time_tensor
_reset_static_mutable_state = static_runners.reset_static_mutable_state
_copy_static_song_cache_inputs = static_runners.copy_static_song_cache_inputs
_StaticMemberStepRunner = static_runners.StaticMemberStepRunner
_STATIC_STEP_RUNNER_CACHE = static_runners.STATIC_STEP_RUNNER_CACHE
_FUSED_ENSEMBLE_RUNNER_CACHE = static_runners.FUSED_ENSEMBLE_RUNNER_CACHE
_STATIC_STEP_RUNNER_STATS = static_runners.STATIC_STEP_RUNNER_STATS
_cuda_vram_snapshot = static_runners.cuda_vram_snapshot
_evict_stale_static_runners = static_runners.evict_stale_static_runners
_evict_stale_fused_runners = static_runners.evict_stale_fused_runners
_alloc_pinned_host_pair = static_runners.alloc_pinned_host_pair
_FusedEnsembleStepRunner = fused_runner.FusedEnsembleStepRunner
_guard_cuda_vram_headroom = fused_runner.guard_cuda_vram_headroom
_init_member_cache_padded = fused_runner.init_member_cache_padded
_max_identical_run = fused_runner.max_identical_run
_log_ensemble_collapse_diagnostic = fused_runner.log_ensemble_collapse_diagnostic
_prefill_member_gpu_inputs = fused_runner.prefill_member_gpu_inputs
_trim_cuda_prefill_pool_if_high = fused_runner.trim_cuda_prefill_pool_if_high
_decode_freerun_ddc_batch = freerun_decoders.decode_freerun_ddc_batch
_decode_freerun_ddcl_batch = freerun_decoders.decode_freerun_ddcl_batch
_decode_freerun_itgpt_batch = freerun_decoders.decode_freerun_itgpt_batch

__all__ = [
    "sampling",
    "eval_common",
    "itgpt_eval",
    "ddcl_eval_chunks",
    "ddcl_eval_dispatch",
    "chart_eval",
    "batch_dispatch",
    "metrics_eval",
    "roll_predict",
    "DEFAULT_ROLL_CALIBRATION_THRESHOLDS",
    "DEFAULT_ROLL_THRESHOLD",
    "apply_rolls_to_arrow_rows",
    "compute_roll_metrics",
    "evaluate_roll_head",
    "model_has_roll_head",
    "predict_chart_roll_probs",
    "freerun_state",
    "ensemble_member",
    "static_runners",
    "fused_runner",
    "hold_lookahead",
    "ensemble_features",
    "ensemble_generate",
    "ensemble_prepare",
    "ensemble_runners",
    "ensemble_step",
    "freerun_decoders",
    "freerun_generate",
    "SEQ_ATTN_MODEL_TYPES",
    "FREERUN_CACHE_MODES",
    "NOTE_KIND_MASK_MAT",
    "validate_freerun_cache_mode",
    "supports_incremental_freerun_cache",
    "apply_itgpt_repetition_penalty",
    "sample_from_logits",
    "VALID_ENSEMBLE_BLEND_MODES",
    "DEFAULT_HOLD_CHAIN_PENALTY",
    "apply_short_hold_chain_guard",
    "DEFAULT_STREAK_SOFT_START",
    "DEFAULT_STREAK_HARD_CAP",
    "DEFAULT_STREAK_PENALTY",
    "apply_same_panel_streak_guard",
    "DEFAULT_PAD_NOTE_KIND_BANDS",
    "DEFAULT_PAD_HOLD_TAP_CAPS",
    "DEFAULT_S1_HOLD_PRIOR_ALPHA",
    "DEFAULT_S1_HOLD_PRIOR_CENTER",
    "DEFAULT_S1_HOLD_PRIOR_JUMP_GUARD",
    "VALID_S1_HOLD_PRIOR_JUMP_GUARDS",
    "validate_s1_hold_prior_jump_guard",
    "compute_s1_hold_prior_bias",
    "apply_s1_hold_prior_with_jump_guard",
    "DEFAULT_CROSSOVER_MIN_RAW_PROB",
    "DEFAULT_PAD_CROSSOVER_BANDS",
    "resolve_pad_crossover_band",
    "validate_crossover_deadband",
    "apply_crossover_penalty",
    "apply_doublestep_penalty",
    "resolve_pad_rate_control_spec",
    "NoteKindRateController",
    "finalize_step_choice",
    "normalize_ensemble_weights",
    "blend_selection_logits",
    "resolve_facade_hook",
    "resolve_eval_amp_dtype",
    "to_audio_tensor",
    "should_pool_seq_mert",
    "gather_itgpt_step_audio",
    "pad_batch_axis",
    "DEFAULT_DDCL_CUDA_EVAL_BATCH_SIZE",
    "DEFAULT_DDCL_HOST_EVAL_BATCH_SIZE",
    "DUAL_EMA_CUDA_CACHE_BYTES",
    "DUAL_EMA_MAX_CUDA_CACHE_BYTES",
    "DUAL_EMA_HOST_CACHE_BYTES",
    "resolve_dual_ema_cache_bytes",
    "prefetch_iter",
    "K4_DDCL_ATTN_VERY_LOW_VRAM_THRESHOLD_BYTES",
    "K4_DDCL_ATTN_VERY_LOW_VRAM_BATCH_SIZE",
    "K4_DDCL_ATTN_LOW_VRAM_THRESHOLD_BYTES",
    "K4_DDCL_ATTN_LOW_VRAM_BATCH_SIZE",
    "resolve_ddcl_eval_batch_size",
    "foreach_copy_pairs",
    "EmaParamSwapper",
    "safe_ratio",
    "finalize_mode_logits",
    "run_itgpt_windows_batched",
    "run_itgpt_window",
    "predict_itgpt_chart_batch",
    "compute_itgpt_sliding_windows",
    "dispatch_itgpt_charts_window_batched",
    "ddcl_batch_to_device",
    "eval_ddcl_device_batch",
    "estimate_ddcl_device_batch_bytes",
    "run_ddcl_step_batch",
    "record_ddcl_chunk_logits",
    "iter_ddcl_eval_chunks",
    "estimate_ddcl_payload_bytes",
    "build_ddcl_gpu_chart_payload",
    "build_unfolded_chunk_kwargs",
    "resolve_effective_ddcl_target_steps",
    "resolve_ddcl_unfold_anchor_batch_size",
    "eval_ddcl_unfolded_packed_charts",
    "eval_ddcl_unfolded_chart",
    "dispatch_ddcl_charts_flattened",
    "predict_chart_logits",
    "predict_chart_logits_k4_with_m0",
    "predict_chart_logits_k4_tta",
    "score_chart_logits",
    "decode_chunk_chart_logits",
    "predict_selection_chart_batch",
    "accumulate_chart_eval_metrics",
    "emit_single_pair_logits",
    "dispatch_charts_logits_batched",
    "predict_charts_logits_batched",
    "predict_charts_logits_single_and_k4_batched",
    "SelectionEvalAccumulator",
    "evaluate_selection_charts",
    "evaluate_selection_charts_k4_and_m0",
    "evaluate_selection_charts_with_ema",
    "diagnose_selection_grounding",
    "FreeRunChartState",
    "prepare_freerun_chart_state",
    "step_freerun_aux_and_cands",
    "advance_freerun_state",
    "freerun_motif_cand_kwargs",
    "commit_freerun_step_choices",
    "precompute_ddcl_chunked_audio",
    "precompute_seq_audio_and_biaudio",
    "EnsembleMemberState",
    "make_single_freerun_proxy",
    "precompute_biaudio_context",
    "init_ensemble_member_state",
    "step_ensemble_member_logits",
    "inductor_freezing_context",
    "pad_time_tensor",
    "copy_padded_time_tensor",
    "reset_static_mutable_state",
    "copy_static_song_cache_inputs",
    "StaticMemberStepRunner",
    "STATIC_STEP_RUNNER_CACHE",
    "FUSED_ENSEMBLE_RUNNER_CACHE",
    "STATIC_STEP_RUNNER_STATS",
    "get_static_step_runner_stats",
    "cuda_vram_snapshot",
    "evict_stale_static_runners",
    "evict_stale_fused_runners",
    "alloc_pinned_host_pair",
    "FusedEnsembleStepRunner",
    "DEFAULT_MOTIF_PRIOR_MIN_LAG_BEATS",
    "DEFAULT_MOTIF_PRIOR_MIN_SIM",
    "DEFAULT_MOTIF_PRIOR_TOP_K",
    "apply_motif_prior_row_inplace",
    "compute_motif_step_bonus",
    "validate_motif_prior_alpha",
    "guard_cuda_vram_headroom",
    "init_member_cache_padded",
    "max_identical_run",
    "log_ensemble_collapse_diagnostic",
    "prefill_member_gpu_inputs",
    "trim_cuda_prefill_pool_if_high",
    "generate_charts_ensemble_autoregressive_batched",
    "generate_chart_ensemble_autoregressive",
    "NEXT_HOLD_BITS_LUT",
    "aggregate_mbr_or_map",
    "array_from_hold_bits",
    "decode_logits_constrained_hold_mbr",
    "gather_freerun_cache",
    "hold_bits_from_array",
    "log_softmax_legal",
    "resolve_batched_lookahead_choices",
    "resolve_single_lookahead_choice",
    "select_lookahead_candidates",
    "select_lookahead_surrogate_members",
    "should_trigger_lookahead",
    "validate_hold_lookahead_top_m",
    "VALID_MBR_MODES",
    "score_step_logits",
    "validate_hold_lookahead_options",
    "decode_freerun_ddc_batch",
    "decode_freerun_ddcl_batch",
    "decode_freerun_itgpt_batch",
    "generate_charts_autoregressive_batched",
    "generate_chart_autoregressive",
    "evaluate_freerun_charts",
]
