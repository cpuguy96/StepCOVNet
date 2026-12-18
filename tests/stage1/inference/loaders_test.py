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
    # Beginner/Easy/Medium preset keys never unlock 32nds even with SLOTS_16TH_24TH.
    for diff in ("beginner", "easy:5:0", "medium:7:1"):
        assert (
            loaders.resolve_allowed_slots_for_bpm(
                loaders.SLOTS_16TH_24TH, 75.0, difficulty=diff
            )
            == loaders.SLOTS_16TH_24TH
        )
    for diff in ("hard", "challenge:10:2"):
        assert (
            loaders.resolve_allowed_slots_for_bpm(
                loaders.SLOTS_16TH_24TH, 75.0, difficulty=diff
            )
            == loaders.SLOTS_16TH_24TH_32ND
        )


def test_gap4_nms_suppresses_gap2_when_32nds_enabled() -> None:
    import numpy as np

    from stepcovnet.stage1.inference import decoding

    active = np.zeros((1, 48), dtype=bool)
    probs = np.zeros((1, 48), dtype=np.float32)
    # 32nd slot 6 (stronger) vs 24th slot 8 (weaker, gap=2).
    active[0, 6] = True
    active[0, 8] = True
    probs[0, 6] = 0.85
    probs[0, 8] = 0.55

    kept_no_g2 = decoding._apply_gap4_nms(active, probs, 0.70, include_gap2=False)
    assert bool(kept_no_g2[0, 6]) and bool(kept_no_g2[0, 8])
    kept_g2 = decoding._apply_gap4_nms(active, probs, 0.70, include_gap2=True)
    assert bool(kept_g2[0, 6]) and not bool(kept_g2[0, 8])


def test_onset_model_supports_hold_probs_handles_boolean_false_flag() -> None:
    import torch

    class _BoolHoldModel(torch.nn.Module):
        def __init__(self, *, hold_flag: bool) -> None:
            super().__init__()
            self.hold_event_head = hold_flag
            self.hold_event = torch.nn.Linear(2, 2) if hold_flag else None

    no_hold = _BoolHoldModel(hold_flag=False)
    with_hold = _BoolHoldModel(hold_flag=True)
    assert not loaders.onset_model_supports_hold_probs(no_hold)
    assert loaders.onset_model_supports_hold_probs(with_hold)
    assert loaders.normalize_onset_hold_weights([no_hold, with_hold], [0.5, 0.5]) == (
        0.0,
        1.0,
    )
