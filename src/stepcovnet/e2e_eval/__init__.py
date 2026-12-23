"""End-to-end audio-to-StepMania evaluation, caching, guardrails, and attribution."""

from __future__ import annotations

from stepcovnet.e2e_eval.aggregation import (
    aggregate_mode_results,
    aggregate_subset_stats,
    build_subset_score_payload,
)
from stepcovnet.e2e_eval.dataset import load_e2e_song_groups
from stepcovnet.e2e_eval.diagnostics import (
    BOTTLENECK_ACTIONS,
    build_perf_profile,
    check_stage1_silence_fp,
    compute_sm_quantization_stats,
    compute_stage_attribution,
)
from stepcovnet.e2e_eval.multi_suite import (
    CANONICAL_4_SUITES,
    CANONICAL_5_SUITES,
    SuiteSpec,
    parse_suite_specs,
    run_multi_suite_eval,
)
from stepcovnet.e2e_eval.runner import (
    evaluate_e2e_decoding_sweep,
    evaluate_e2e_pipeline,
)
from stepcovnet.e2e_eval.scoring import (
    binary_f1,
    compute_e2e_score,
    compute_pack_monotonicity,
    delta_beats_prev,
    jsd_similarity_from_counts,
    match_times_pair,
    max_same_panel_streak,
    score_generated_chart,
)
from stepcovnet.e2e_eval.stage1_cache import E2eStage1Cache
from stepcovnet.e2e_eval.stage_helpers import (
    group_phase2_superbatches,
    phase1_is_fully_cached,
    release_beat_this_cuda_cache,
    resolve_grid_for_mode,
    resolve_grid_target_density,
    resolve_phase1_for_songs,
    resolve_song_onsets_for_mode,
    resolve_stage2_batch_size,
    set_arrow_model_device,
    set_onset_model_device,
    should_compile_step_inductor,
    song_stage2_sort_key,
)
from stepcovnet.e2e_eval.superbatch import (
    evaluate_song_with_decoding,
    evaluate_superbatch_with_decoding,
    score_decoded_chart_batch,
)
from stepcovnet.e2e_eval.types import (
    DEFAULT_E2E_MODES,
    EPS,
    MAX_CANDLE_GT_RATIO,
    MAX_CANDLE_RATE_FLOOR,
    MAX_CROSSOVER_GT_RATIO,
    MAX_CROSSOVER_RATE_FLOOR,
    MAX_DOUBLESTEP_RATE_FLOOR,
    MAX_FAST_JACK_RATE_FLOOR,
    MAX_SAME_PANEL_STREAK,
    MIN_ARROW_DIST_MATCH,
    MIN_PACK_MONOTONICITY,
    MIN_PANEL_ENTROPY,
    MODE_E2E,
    MODE_ORACLE_GRID,
    MODE_ORACLE_ONSETS,
    SCHEMA_VERSION,
    VALID_E2E_MODES,
    WEIGHT_ALIGNMENT,
    WEIGHT_DENSITY,
    WEIGHT_PLAYABILITY,
    WEIGHT_TIMING,
    E2eChartGroundTruth,
    E2eDecodingConfig,
    E2eSongGroup,
    Phase2Item,
    hash_cache_key,
)
from stepcovnet.e2e_eval.watchdog import (
    LivePerfWatchdog,
    cuda_vram_brief,
    release_cuda_stage_cache,
)

# Non-__all__ compatibility aliases for legacy private callers and tests.
_EPS = EPS
_MODE_E2E = MODE_E2E
_MODE_ORACLE_GRID = MODE_ORACLE_GRID
_MODE_ORACLE_ONSETS = MODE_ORACLE_ONSETS
_BOTTLENECK_ACTIONS = BOTTLENECK_ACTIONS
_LivePerfWatchdog = LivePerfWatchdog
_aggregate_mode_results = aggregate_mode_results
_aggregate_subset_stats = aggregate_subset_stats
_binary_f1 = binary_f1
_cuda_vram_brief = cuda_vram_brief
_delta_beats_prev = delta_beats_prev
_evaluate_song_with_decoding = evaluate_song_with_decoding
_evaluate_superbatch_with_decoding = evaluate_superbatch_with_decoding
_group_phase2_superbatches = group_phase2_superbatches
_hash_cache_key = hash_cache_key
_match_times_pair = match_times_pair
_release_cuda_stage_cache = release_cuda_stage_cache
_resolve_grid_for_mode = resolve_grid_for_mode
_resolve_grid_target_density = resolve_grid_target_density
_resolve_phase1_for_songs = resolve_phase1_for_songs
_resolve_song_onsets_for_mode = resolve_song_onsets_for_mode
_resolve_stage2_batch_size = resolve_stage2_batch_size
_set_onset_model_device = set_onset_model_device
_song_stage2_sort_key = song_stage2_sort_key

__all__ = [
    "BOTTLENECK_ACTIONS",
    "CANONICAL_4_SUITES",
    "CANONICAL_5_SUITES",
    "DEFAULT_E2E_MODES",
    "EPS",
    "E2eChartGroundTruth",
    "E2eDecodingConfig",
    "E2eSongGroup",
    "E2eStage1Cache",
    "LivePerfWatchdog",
    "MAX_CANDLE_GT_RATIO",
    "MAX_CANDLE_RATE_FLOOR",
    "MAX_CROSSOVER_GT_RATIO",
    "MAX_CROSSOVER_RATE_FLOOR",
    "MAX_DOUBLESTEP_RATE_FLOOR",
    "MAX_FAST_JACK_RATE_FLOOR",
    "MAX_SAME_PANEL_STREAK",
    "MIN_ARROW_DIST_MATCH",
    "MIN_PACK_MONOTONICITY",
    "MIN_PANEL_ENTROPY",
    "MODE_E2E",
    "MODE_ORACLE_GRID",
    "MODE_ORACLE_ONSETS",
    "Phase2Item",
    "SCHEMA_VERSION",
    "SuiteSpec",
    "VALID_E2E_MODES",
    "WEIGHT_ALIGNMENT",
    "WEIGHT_DENSITY",
    "WEIGHT_PLAYABILITY",
    "WEIGHT_TIMING",
    "aggregate_mode_results",
    "aggregate_subset_stats",
    "binary_f1",
    "build_perf_profile",
    "build_subset_score_payload",
    "check_stage1_silence_fp",
    "compute_e2e_score",
    "compute_pack_monotonicity",
    "compute_sm_quantization_stats",
    "compute_stage_attribution",
    "cuda_vram_brief",
    "delta_beats_prev",
    "evaluate_e2e_decoding_sweep",
    "evaluate_e2e_pipeline",
    "evaluate_song_with_decoding",
    "evaluate_superbatch_with_decoding",
    "group_phase2_superbatches",
    "hash_cache_key",
    "jsd_similarity_from_counts",
    "load_e2e_song_groups",
    "match_times_pair",
    "max_same_panel_streak",
    "parse_suite_specs",
    "phase1_is_fully_cached",
    "release_beat_this_cuda_cache",
    "release_cuda_stage_cache",
    "resolve_grid_for_mode",
    "resolve_grid_target_density",
    "resolve_phase1_for_songs",
    "resolve_song_onsets_for_mode",
    "resolve_stage2_batch_size",
    "run_multi_suite_eval",
    "score_decoded_chart_batch",
    "score_generated_chart",
    "set_arrow_model_device",
    "set_onset_model_device",
    "should_compile_step_inductor",
    "song_stage2_sort_key",
]
