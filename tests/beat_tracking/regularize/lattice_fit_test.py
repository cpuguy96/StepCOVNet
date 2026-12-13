from __future__ import annotations

import numpy as np

from stepcovnet.beat_tracking.regularize import lattice_fit


def test_harmonic_ibi_fraction_and_octave_choice() -> None:
    ibis = np.full(16, 0.5, dtype=np.float64)
    assert lattice_fit.harmonic_ibi_fraction(ibis, 0.5) == 1.0
    beat_times = np.arange(0.0, 8.0, 0.5, dtype=np.float64)
    downbeats = beat_times[::4]
    ibi, anchor = lattice_fit.choose_musical_octave_and_phase(
        beat_times, downbeats, 0.5, 0.0
    )
    assert np.isclose(ibi, 0.5, atol=1e-2)
    assert np.isfinite(anchor)
