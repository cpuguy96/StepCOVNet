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
    # Verify slow-BPM (80 BPM) tracks are not prematurely clipped below target_nps.
    for dp in loaders.DEFAULT_DIFFICULTY_PACK:
        assert dp.target_nps is not None
        assert np.isclose(
            dp.resolve_target_density(80.0) * (80.0 / 60.0), dp.target_nps
        )


def test_candidate_checkpoint_config_paths_uses_active_config_dirs() -> None:
    paths = [
        p.as_posix()
        for p in loaders.iter_checkpoint_config_candidates("models/my_run/best.pt")
    ]
    assert "models/my_run/config.json" in paths
    assert "configs/stage1/my_run.json" in paths
    assert "configs/baselines/my_run.json" in paths
    assert all("configs/archive" not in p for p in paths)
