"""Global octave-aware beat-grid regularization and beat tracker entrypoints."""

from __future__ import annotations

from stepcovnet.beat_tracking.regularize import backends, grid, lattice_fit

beat_this_available = backends.beat_this_available
estimate_beats_beat_this = backends.estimate_beats_beat_this
estimate_beats_fallback_grid = backends.estimate_beats_fallback_grid
estimate_beats_librosa = backends.estimate_beats_librosa
harmonic_ibi_fraction = lattice_fit.harmonic_ibi_fraction
choose_musical_octave_and_phase = lattice_fit.choose_musical_octave_and_phase
fit_octave_aware_global_lattice = lattice_fit.fit_octave_aware_global_lattice
fit_outlier_trimmed_global_lattice = lattice_fit.fit_outlier_trimmed_global_lattice
regularize_beat_grid = grid.regularize_beat_grid
estimate_beats = grid.estimate_beats

__all__ = [
    "beat_this_available",
    "choose_musical_octave_and_phase",
    "estimate_beats",
    "estimate_beats_beat_this",
    "estimate_beats_fallback_grid",
    "estimate_beats_librosa",
    "fit_octave_aware_global_lattice",
    "fit_outlier_trimmed_global_lattice",
    "harmonic_ibi_fraction",
    "regularize_beat_grid",
]
