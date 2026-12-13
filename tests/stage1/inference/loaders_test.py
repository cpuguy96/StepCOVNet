from __future__ import annotations

import numpy as np

from stepcovnet.stage1.inference import loaders


def test_difficulty_preset_resolves_bpm_adaptive_density() -> None:
    preset = loaders.DifficultyPreset(
        name="Hard",
        meter=9,
        target_density=1.45,
        target_nps=3.0,
        min_density=0.9,
        max_density=2.2,
    )
    assert np.isclose(preset.resolve_target_density(120.0), 1.5)
    assert np.isclose(preset.resolve_target_density(60.0), 2.2)
    assert len(loaders.DEFAULT_DIFFICULTY_PACK) == 5
