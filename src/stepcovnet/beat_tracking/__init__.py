"""Beat tracking, onset envelope regularization, and Stage-1 placement inference."""

from __future__ import annotations

from stepcovnet.beat_tracking import (
    beat_grid,
    hmm_params,
    inference,
    lattice,
    onset_envelope,
    onset_models,
    regularize,
)
from stepcovnet.beat_tracking.beat_grid import (
    DEFAULT_MERT_CACHE_SUFFIX,
    DEFAULT_MERT_LAYERS,
    DEFAULT_SILENCE_ABS_DB,
    DEFAULT_SILENCE_REL_DB,
    DEFAULT_SILENCE_WINDOW_SEC,
    TRACKER_AUTO,
    TRACKER_BEAT_THIS,
    TRACKER_LIBROSA,
    VALID_TRACKERS,
    BeatGrid,
    clean_beat_times,
    load_mono_audio_cached,
    resolve_facade_hook,
    robust_bpm_from_beats,
)
from stepcovnet.beat_tracking.beat_this import (
    model as beat_this_model,  # noqa: F401
)
from stepcovnet.beat_tracking.hmm_params import (
    attach_stage1_beat_hmm_params,
    clear_beat_hmm_params_cache,
    embed_beat_hmm_params_in_checkpoint,
    resolve_stage1_beat_hmm_params,
    resolve_stage1_dataset_config,
    resolve_stage1_vocab_patterns,
)
from stepcovnet.beat_tracking.inference import (
    align_inputs_to_downbeat_phase,
    apply_beat_trim_or_pad,
    compute_downbeat_phase_adjustment,
    predict_itgpt_onsets_for_mert,
    predict_itgpt_onsets_from_audio,
    predict_itgpt_pack_from_audio,
    sample_hold_probs_at_times,
    validate_s1_beat_card_weight,
    validate_s1_density_clamp_and_nms,
    validate_s1_quiet_gate,
)
from stepcovnet.beat_tracking.lattice import (
    build_regularized_beat_grid,
    fold_ibi_to_bpm_range,
    maybe_double_halftime_from_onset_envelope,
    octave_folded_ibi_dist,
    onset_comb_profile,
    onset_comb_score,
    optimal_attack_shift_sec,
    refine_constant_bpm_from_onset_envelope,
    segment_beats_by_tempo,
    snap_beats_to_onsets,
)
from stepcovnet.beat_tracking.onset_envelope import (
    attack_mel_tensors,
    audible_mask_for_times,
    centered_rms_envelope,
    compute_attack_onset_envelope,
    compute_highband_onset_envelope,
    estimate_sample_preview,
    filter_silent_onsets,
    load_audio_rms_envelope,
)
from stepcovnet.beat_tracking.onset_models import (
    DEFAULT_DIFFICULTY_PACK,
    SLOTS_8TH,
    SLOTS_16TH,
    SLOTS_16TH_24TH,
    DifficultyPreset,
    OnsetEnsembleModelWrapper,
    decode_itgpt_slots_to_times,
    extract_optional_beat_this_act,
    extract_optional_spectral48,
    is_itgpt_checkpoint,
    load_onset_model_auto,
    load_onset_models_auto,
    load_or_extract_mert_for_audio,
    needs_beat_this_activations,
    needs_spectral48_transient,
    normalize_onset_hold_weights,
    normalize_onset_weights,
    onset_model_supports_beat_card,
    onset_model_supports_hold_end_probs,
    onset_model_supports_hold_probs,
    onset_model_supports_subslot_offset,
    prepare_beat_mert_for_onset_model,
    prepare_beat_ssl_for_onset_model,
    resolve_member_hold_end_active_loss_weight,
    resolve_member_mert_suffix,
    resolve_member_secondary_mert_suffix,
    resolve_member_ssl_cache_key,
    resolve_member_subslot_offset_loss_weight,
    resolve_member_tertiary_mert_suffix,
    single_needs_beat_this_activations,
    single_needs_spectral48_transient,
    validate_subslot_offset_scale,
)
from stepcovnet.beat_tracking.regularize import (
    beat_this_available,
    choose_musical_octave_and_phase,
    estimate_beats,
    estimate_beats_beat_this,
    estimate_beats_librosa,
    fit_octave_aware_global_lattice,
    harmonic_ibi_fraction,
    regularize_beat_grid,
)
from stepcovnet.beat_tracking.riff_boost import (
    DEFAULT_RIFF_HIGH_DENSITY_ADD,
    DEFAULT_RIFF_HIGH_DENSITY_MAX,
    DEFAULT_RIFF_HIGH_DENSITY_SCALE,
    DEFAULT_RIFF_HIGH_PROB_FLOOR,
    DEFAULT_RIFF_MID_BASE_FLOOR,
    DEFAULT_RIFF_MID_HIGH_FLOOR,
    DEFAULT_RIFF_MIN_BASE_DENSITY,
    apply_riff_boost_to_slot_probs,
    resolve_riff_probe_density_and_meter,
    validate_s1_riff_boost,
)
from stepcovnet.beat_tracking.vocal_boost import (
    DEFAULT_VOCAL_MIN_BASE_DENSITY,
    HALF_TIME_VOCAL_MAX_BPM,
    SLOTS_16TH_24TH_32ND,
    apply_vocal_boost_to_slot_probs,
    compute_vocal_onset_scores,
    validate_s1_vocal_boost,
)
from stepcovnet.itgpt import evaluation as itgpt_eval  # noqa: F401
from stepcovnet.itgpt import trainers as itgpt_trainers  # noqa: F401
from stepcovnet.slot48 import spectral48  # noqa: F401

# Legacy private aliases preserved outside __all__ for existing callers/tests.
_load_mono_audio_cached = beat_grid.load_mono_audio_cached
_clean_beat_times = beat_grid.clean_beat_times
_robust_bpm_from_beats = beat_grid.robust_bpm_from_beats
_centered_rms_envelope = onset_envelope.centered_rms_envelope
_attack_mel_tensors = onset_envelope.attack_mel_tensors
_compute_attack_onset_envelope = onset_envelope.compute_attack_onset_envelope
_load_audio_rms_envelope = onset_envelope.load_audio_rms_envelope
_audible_mask_for_times = onset_envelope.audible_mask_for_times
_compute_highband_onset_envelope = onset_envelope.compute_highband_onset_envelope
_fold_ibi_to_bpm_range = lattice.fold_ibi_to_bpm_range
_octave_folded_ibi_dist = lattice.octave_folded_ibi_dist
_segment_beats_by_tempo = lattice.segment_beats_by_tempo
_optimal_attack_shift_sec = lattice.optimal_attack_shift_sec
_onset_comb_profile = lattice.onset_comb_profile
_onset_comb_score = lattice.onset_comb_score
_build_regularized_beat_grid = lattice.build_regularized_beat_grid
_refine_constant_bpm_from_onset_envelope = (
    lattice.refine_constant_bpm_from_onset_envelope
)
_maybe_double_halftime_from_onset_envelope = (
    lattice.maybe_double_halftime_from_onset_envelope
)
_harmonic_ibi_fraction = regularize.harmonic_ibi_fraction
_choose_musical_octave_and_phase = regularize.choose_musical_octave_and_phase
_fit_octave_aware_global_lattice = regularize.fit_octave_aware_global_lattice
_load_or_extract_mert_for_audio = onset_models.load_or_extract_mert_for_audio
_single_needs_spectral48_transient = onset_models.single_needs_spectral48_transient
_needs_spectral48_transient = onset_models.needs_spectral48_transient
_extract_optional_spectral48 = onset_models.extract_optional_spectral48
_single_needs_beat_this_activations = onset_models.single_needs_beat_this_activations
_needs_beat_this_activations = onset_models.needs_beat_this_activations
_extract_optional_beat_this_act = onset_models.extract_optional_beat_this_act
_resolve_member_mert_suffix = onset_models.resolve_member_mert_suffix
_prepare_beat_ssl_for_onset_model = onset_models.prepare_beat_ssl_for_onset_model
_prepare_beat_mert_for_onset_model = onset_models.prepare_beat_mert_for_onset_model
_compute_downbeat_phase_adjustment = inference.compute_downbeat_phase_adjustment
_apply_beat_trim_or_pad = inference.apply_beat_trim_or_pad
_align_inputs_to_downbeat_phase = inference.align_inputs_to_downbeat_phase
_predict_itgpt_onsets_for_mert = inference.predict_itgpt_onsets_for_mert

__all__ = [
    "beat_grid",
    "hmm_params",
    "onset_envelope",
    "lattice",
    "regularize",
    "onset_models",
    "inference",
    "resolve_facade_hook",
    "TRACKER_AUTO",
    "TRACKER_BEAT_THIS",
    "TRACKER_LIBROSA",
    "VALID_TRACKERS",
    "DEFAULT_MERT_LAYERS",
    "DEFAULT_MERT_CACHE_SUFFIX",
    "DEFAULT_SILENCE_REL_DB",
    "DEFAULT_SILENCE_ABS_DB",
    "DEFAULT_SILENCE_WINDOW_SEC",
    "load_mono_audio_cached",
    "BeatGrid",
    "clean_beat_times",
    "robust_bpm_from_beats",
    "centered_rms_envelope",
    "attack_mel_tensors",
    "compute_attack_onset_envelope",
    "load_audio_rms_envelope",
    "audible_mask_for_times",
    "filter_silent_onsets",
    "compute_highband_onset_envelope",
    "estimate_sample_preview",
    "fold_ibi_to_bpm_range",
    "octave_folded_ibi_dist",
    "segment_beats_by_tempo",
    "optimal_attack_shift_sec",
    "onset_comb_profile",
    "onset_comb_score",
    "build_regularized_beat_grid",
    "refine_constant_bpm_from_onset_envelope",
    "maybe_double_halftime_from_onset_envelope",
    "snap_beats_to_onsets",
    "harmonic_ibi_fraction",
    "choose_musical_octave_and_phase",
    "fit_octave_aware_global_lattice",
    "regularize_beat_grid",
    "beat_this_available",
    "estimate_beats_beat_this",
    "estimate_beats_librosa",
    "estimate_beats",
    "is_itgpt_checkpoint",
    "OnsetEnsembleModelWrapper",
    "onset_model_supports_beat_card",
    "onset_model_supports_hold_probs",
    "onset_model_supports_hold_end_probs",
    "onset_model_supports_subslot_offset",
    "resolve_member_hold_end_active_loss_weight",
    "resolve_member_subslot_offset_loss_weight",
    "validate_subslot_offset_scale",
    "normalize_onset_weights",
    "normalize_onset_hold_weights",
    "load_onset_model_auto",
    "load_onset_models_auto",
    "SLOTS_8TH",
    "SLOTS_16TH",
    "SLOTS_16TH_24TH",
    "decode_itgpt_slots_to_times",
    "load_or_extract_mert_for_audio",
    "DifficultyPreset",
    "DEFAULT_DIFFICULTY_PACK",
    "single_needs_spectral48_transient",
    "needs_spectral48_transient",
    "extract_optional_spectral48",
    "single_needs_beat_this_activations",
    "needs_beat_this_activations",
    "extract_optional_beat_this_act",
    "resolve_member_mert_suffix",
    "resolve_member_secondary_mert_suffix",
    "resolve_member_tertiary_mert_suffix",
    "resolve_member_ssl_cache_key",
    "prepare_beat_ssl_for_onset_model",
    "prepare_beat_mert_for_onset_model",
    "compute_downbeat_phase_adjustment",
    "apply_beat_trim_or_pad",
    "align_inputs_to_downbeat_phase",
    "predict_itgpt_onsets_for_mert",
    "predict_itgpt_onsets_from_audio",
    "predict_itgpt_pack_from_audio",
    "attach_stage1_beat_hmm_params",
    "clear_beat_hmm_params_cache",
    "embed_beat_hmm_params_in_checkpoint",
    "resolve_stage1_beat_hmm_params",
    "resolve_stage1_dataset_config",
    "resolve_stage1_vocab_patterns",
    "DEFAULT_RIFF_HIGH_DENSITY_ADD",
    "DEFAULT_RIFF_HIGH_DENSITY_MAX",
    "DEFAULT_RIFF_HIGH_DENSITY_SCALE",
    "DEFAULT_RIFF_HIGH_PROB_FLOOR",
    "DEFAULT_RIFF_MID_BASE_FLOOR",
    "DEFAULT_RIFF_MID_HIGH_FLOOR",
    "DEFAULT_RIFF_MIN_BASE_DENSITY",
    "apply_riff_boost_to_slot_probs",
    "resolve_riff_probe_density_and_meter",
    "sample_hold_probs_at_times",
    "validate_s1_beat_card_weight",
    "validate_s1_density_clamp_and_nms",
    "validate_s1_quiet_gate",
    "DEFAULT_VOCAL_MIN_BASE_DENSITY",
    "HALF_TIME_VOCAL_MAX_BPM",
    "SLOTS_16TH_24TH_32ND",
    "apply_vocal_boost_to_slot_probs",
    "compute_vocal_onset_scores",
    "validate_s1_riff_boost",
    "validate_s1_vocal_boost",
]
