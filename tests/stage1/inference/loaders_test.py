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
    # Verify sub-linear BPM power-law: faster tempos yield higher NPS yet lower steps/beat,
    # and slow-BPM (80 BPM) tracks are not prematurely clipped below their power-law target.
    for dp in loaders.DEFAULT_DIFFICULTY_PACK:
        assert dp.target_nps is not None
        assert dp.bpm_nps_exponent > 0.0
        spb_80 = dp.resolve_target_density(80.0)
        spb_140 = dp.resolve_target_density(140.0)
        spb_180 = dp.resolve_target_density(180.0)
        assert spb_80 > spb_140 > spb_180
        assert (
            (spb_180 * 180.0 / 60.0) > (spb_140 * 140.0 / 60.0) > (spb_80 * 80.0 / 60.0)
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


def test_resolve_allowed_slots_for_bpm_unlocks_32nds_below_100_bpm() -> None:
    # Slow half-time tracks (<100 BPM) automatically unlock 32nds for Hard/Challenge.
    unlocked = loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_16TH_24TH, 82.0)
    assert unlocked == loaders.SLOTS_16TH_24TH_32ND
    for slot in (6, 18, 30, 42):
        assert unlocked is not None and slot in unlocked

    # Fast/normal tracks (>=100 BPM) keep standard 16th+24th grid.
    assert (
        loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_16TH_24TH, 100.0)
        == loaders.SLOTS_16TH_24TH
    )
    assert (
        loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_16TH_24TH, 160.0)
        == loaders.SLOTS_16TH_24TH
    )

    # Simpler grids (Beginner 8th, Easy/Medium 16th) and None stay untouched.
    assert (
        loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_8TH, 80.0)
        == loaders.SLOTS_8TH
    )
    assert (
        loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_16TH, 80.0)
        == loaders.SLOTS_16TH
    )
    assert loaders.resolve_allowed_slots_for_bpm(None, 80.0) is None
    assert (
        loaders.resolve_allowed_slots_for_bpm(loaders.SLOTS_16TH_24TH, 0.0)
        == loaders.SLOTS_16TH_24TH
    )
