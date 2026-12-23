"""Beat tracking, onset envelope regularization, and beat-grid utilities."""

from __future__ import annotations

from stepcovnet.beat_tracking import (
    beat_grid,
    lattice,
    onset_envelope,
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
    dominant_downbeat_phase_idx,
    dominant_phase_from_matched_indices,
    load_mono_audio_cached,
    match_downbeats_to_beats,
    resolve_facade_hook,
    robust_bpm_from_beats,
)
from stepcovnet.beat_tracking.beat_this import (
    model as beat_this_model,  # noqa: F401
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
    repair_chaotic_leading_intro,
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
from stepcovnet.beat_tracking.regularize import (
    beat_this_available,
    choose_musical_octave_and_phase,
    estimate_beats,
    estimate_beats_beat_this,
    estimate_beats_librosa,
    fit_octave_aware_global_lattice,
    fit_outlier_trimmed_global_lattice,
    harmonic_ibi_fraction,
    regularize_beat_grid,
)

# Legacy private aliases preserved outside __all__ for existing callers/tests.
_load_mono_audio_cached = beat_grid.load_mono_audio_cached
_clean_beat_times = beat_grid.clean_beat_times

__all__ = [
    "BeatGrid",
    "DEFAULT_MERT_CACHE_SUFFIX",
    "DEFAULT_MERT_LAYERS",
    "DEFAULT_SILENCE_ABS_DB",
    "DEFAULT_SILENCE_REL_DB",
    "DEFAULT_SILENCE_WINDOW_SEC",
    "TRACKER_AUTO",
    "TRACKER_BEAT_THIS",
    "TRACKER_LIBROSA",
    "VALID_TRACKERS",
    "attack_mel_tensors",
    "audible_mask_for_times",
    "beat_grid",
    "beat_this_available",
    "build_regularized_beat_grid",
    "centered_rms_envelope",
    "choose_musical_octave_and_phase",
    "clean_beat_times",
    "compute_attack_onset_envelope",
    "compute_highband_onset_envelope",
    "dominant_downbeat_phase_idx",
    "dominant_phase_from_matched_indices",
    "estimate_beats",
    "estimate_beats_beat_this",
    "estimate_beats_librosa",
    "estimate_sample_preview",
    "filter_silent_onsets",
    "fit_octave_aware_global_lattice",
    "fit_outlier_trimmed_global_lattice",
    "fold_ibi_to_bpm_range",
    "harmonic_ibi_fraction",
    "lattice",
    "load_audio_rms_envelope",
    "load_mono_audio_cached",
    "match_downbeats_to_beats",
    "maybe_double_halftime_from_onset_envelope",
    "octave_folded_ibi_dist",
    "onset_comb_profile",
    "onset_comb_score",
    "onset_envelope",
    "optimal_attack_shift_sec",
    "refine_constant_bpm_from_onset_envelope",
    "regularize",
    "regularize_beat_grid",
    "repair_chaotic_leading_intro",
    "resolve_facade_hook",
    "robust_bpm_from_beats",
    "segment_beats_by_tempo",
    "snap_beats_to_onsets",
]
