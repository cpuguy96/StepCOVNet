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


def test_loaders_validation_checkpoints_and_metadata_extraction(tmp_path) -> None:
    import json
    import types
    from unittest import mock

    import pytest
    import torch

    from stepcovnet.beat_tracking import beat_grid

    # is_itgpt_checkpoint: missing, corrupt, non-dict
    assert not loaders.is_itgpt_checkpoint(tmp_path / "missing.pt")
    bad = tmp_path / "bad.pt"
    bad.write_bytes(b"not a torch file")
    assert not loaders.is_itgpt_checkpoint(bad)
    nd = tmp_path / "nd.pt"
    torch.save([1, 2, 3], nd)
    assert not loaders.is_itgpt_checkpoint(nd)

    # Ensemble support checks with explicit weights & jump_weights
    class _JumpHoldMod(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.hold_event = types.SimpleNamespace(jump_head=torch.nn.Linear(2, 2))
            self.jump_event_head = False
            self.card_head = torch.nn.Linear(2, 2)
            self.offset_head = torch.nn.Linear(2, 2)
            self.run_config = {"hold_event_end_active_loss_weight": 0.5}

    jm = _JumpHoldMod()
    wrap_j = loaders.OnsetEnsembleModelWrapper(
        models=(jm,), weights=(1.0,), jump_weights=(1.0,), hold_weights=(1.0,)
    )
    assert loaders.onset_model_supports_jump_probs(wrap_j)
    assert loaders.onset_model_supports_jump_probs(
        loaders.OnsetEnsembleModelWrapper(models=(jm,), weights=(1.0,))
    )
    assert not loaders.onset_model_supports_jump_probs(object())
    assert loaders.onset_model_supports_hold_end_probs(wrap_j)
    assert loaders.onset_model_supports_beat_card(wrap_j)
    assert loaders.onset_model_supports_subslot_offset(wrap_j)
    assert not loaders.onset_model_supports_beat_card(object())
    assert not loaders.onset_model_supports_subslot_offset(object())
    assert (
        loaders.resolve_member_hold_end_active_neg_weight(
            types.SimpleNamespace(
                _orig_mod=types.SimpleNamespace(hold_event_end_active_neg_weight=3.0)
            )
        )
        == 3.0
    )
    assert (
        loaders.resolve_member_hold_end_active_loss_weight(
            types.SimpleNamespace(
                _orig_mod=types.SimpleNamespace(hold_event_end_active_loss_weight=0.7)
            )
        )
        == 0.7
    )
    assert (
        loaders.resolve_member_subslot_offset_loss_weight(
            types.SimpleNamespace(
                _orig_mod=types.SimpleNamespace(subslot_offset_loss_weight=0.4)
            )
        )
        == 0.4
    )
    assert (
        loaders.resolve_member_hold_end_active_loss_weight({"nested": {"a": 1}}) == 0.0
    )
    assert (
        loaders.resolve_member_hold_end_active_loss_weight(
            {"run": {"hold_event_end_active_loss_weight": 0.25}}
        )
        == 0.25
    )
    assert (
        loaders.resolve_member_hold_end_active_loss_weight(
            types.SimpleNamespace(
                config=types.SimpleNamespace(hold_event_end_active_loss_weight=0.3)
            )
        )
        == 0.3
    )
    assert loaders.resolve_member_hold_end_active_loss_weight(None) == 0.0

    # normalize_onset_hold_weights / jump_weights edge cases
    assert loaders.normalize_onset_hold_weights([object()], [1.0]) == (1.0,)
    assert loaders.normalize_onset_jump_weights([object()], [1.0]) == (1.0,)
    with pytest.raises(ValueError, match="onset_jump_weights"):
        loaders.normalize_onset_jump_weights([jm, object()], [0.0, 1.0])

    # load_onset_model_auto enriches weights from sibling config.json (skipping corrupt file)
    run_dir = tmp_path / "run_x"
    run_dir.mkdir()
    ckpt = run_dir / "best.pt"
    ckpt.write_bytes(b"ok")
    (run_dir / "config.json").write_text("{corrupt", encoding="utf-8")
    (run_dir / "experiment.json").write_text(
        json.dumps(
            {
                "hold_event_end_active_loss_weight": 0.8,
                "hold_event_end_active_neg_weight": 2.5,
                "subslot_offset_loss_weight": 0.6,
            }
        ),
        encoding="utf-8",
    )
    loaded_m = types.SimpleNamespace()
    with (
        mock.patch(
            "stepcovnet.stage1.inference.is_itgpt_checkpoint",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(
            loaders.itgpt_trainers,
            "load_placement_model",
            return_value=loaded_m,
            autospec=True,
        ),
    ):
        got = loaders.load_onset_model_auto(ckpt, device="cpu")
        assert got.hold_event_end_active_loss_weight == 0.8
        assert got.hold_event_end_active_neg_weight == 2.5
        assert got.subslot_offset_loss_weight == 0.6
        # load_onset_models_auto with str path and jump_weights/hold_weights
        got_s = loaders.load_onset_models_auto(
            ckpt, weights=[1.0], hold_weights=[1.0], jump_weights=[1.0], device="cpu"
        )
        assert got_s is loaded_m
        got_l = loaders.load_onset_models_auto(
            [ckpt], weights=[1.0], hold_weights=[1.0], jump_weights=[1.0], device="cpu"
        )
        assert got_l is loaded_m
        # Single str path with hold_weights=None and jump_weights=None (517->519, 519->521)
        got_s2 = loaders.load_onset_models_auto(ckpt, weights=[1.0], device="cpu")
        assert got_s2 is loaded_m
    # Duplicate candidate config paths (267->266) and load_onset_model_auto returning None (459->462)
    with (
        mock.patch.object(
            loaders.itgpt_trainers,
            "load_placement_model",
            return_value=None,
            autospec=True,
        ),
        mock.patch.object(
            loaders.runtime.facade,
            "resolve_facade_hook",
            return_value=lambda _p: True,
            autospec=True,
        ),
    ):
        assert loaders.load_onset_model_auto(ckpt, device="cpu") is None
    cands = loaders.iter_checkpoint_config_candidates("configs/stage1/x.pt")
    assert len(cands) == len(set(cands))

    # decode_itgpt_slots_to_times: subslot_offset shape mismatch & empty output
    bt = np.array([0.0, 0.5, 1.0], dtype=np.float64)
    grid = beat_grid.BeatGrid(
        beat_times=bt,
        downbeat_times=np.array([0.0], dtype=np.float64),
        bpm=120.0,
        tracker=beat_grid.TRACKER_LIBROSA,
    )
    with pytest.raises(ValueError, match="probs must be 2D"):
        loaders.decode_itgpt_slots_to_times(np.zeros((2,)), grid)
    with pytest.raises(ValueError, match="exceeds|only has"):
        loaders.decode_itgpt_slots_to_times(np.zeros((5, 48)), grid)
    with pytest.raises(ValueError, match="subslot_offsets shape"):
        loaders.decode_itgpt_slots_to_times(
            np.zeros((2, 48)),
            grid,
            subslot_offsets=np.zeros((2, 24)),
            subslot_offset_scale=0.5,
        )
    assert loaders.decode_itgpt_slots_to_times(np.zeros((2, 48)), grid).size == 0

    # DifficultyPreset validation errors
    with pytest.raises(ValueError, match="name"):
        loaders.DifficultyPreset(name="  ", meter=1, target_density=1.0)
    with pytest.raises(ValueError, match="meter"):
        loaders.DifficultyPreset(name="Hard", meter=0, target_density=1.0)
    with pytest.raises(ValueError, match="target_density"):
        loaders.DifficultyPreset(name="Hard", meter=1, target_density=0.0)
    with pytest.raises(ValueError, match="target_nps"):
        loaders.DifficultyPreset(
            name="Hard", meter=1, target_density=1.0, target_nps=-1.0
        )
    with pytest.raises(ValueError, match="bpm_nps_exponent"):
        loaders.DifficultyPreset(
            name="Hard", meter=1, target_density=1.0, bpm_nps_exponent=float("nan")
        )
    with pytest.raises(ValueError, match="ref_bpm"):
        loaders.DifficultyPreset(name="Hard", meter=1, target_density=1.0, ref_bpm=0.0)
    with pytest.raises(ValueError, match="density bounds"):
        loaders.DifficultyPreset(
            name="Hard", meter=1, target_density=1.0, min_density=2.0, max_density=1.0
        )


def test_iter_checkpoint_config_candidates_honors_portable_env(
    tmp_path,
) -> None:
    from unittest import mock

    app_root = tmp_path / "portable"
    presets_dir = app_root / "app" / "configs" / "generation"
    ckpt = app_root / "models" / "release" / "stage1" / "my_s1_run" / "best.pt"
    with mock.patch.dict(
        "os.environ",
        {
            "STEPCOVNET_APP_ROOT": str(app_root),
            "STEPCOVNET_PRESETS_DIR": str(presets_dir),
        },
        clear=True,
    ):
        cands = loaders.iter_checkpoint_config_candidates(ckpt)
    assert (app_root / "app" / "configs" / "stage1" / "my_s1_run.json") in cands
    assert (app_root / "configs" / "stage1" / "my_s1_run.json") in cands
