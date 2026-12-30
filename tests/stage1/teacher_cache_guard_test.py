from __future__ import annotations

import json
import pathlib
from unittest import mock

import numpy as np
import pytest

from stepcovnet.slot48 import constants as ddcl_constants
from stepcovnet.slot48 import datasets as ddcl_datasets
from stepcovnet.stage1 import constants, teacher_cache_guard


def _make_stage1_chart(
    song_key: str,
    difficulty: str,
    meter: int,
    n_beats: int,
    *,
    mark_slot: int = 0,
    gt_times: list[float] | None = None,
) -> ddcl_datasets.DdclChart:
    slots = np.zeros((n_beats, constants.N_SLOTS), dtype=np.float32)
    if n_beats > 0:
        slots[0, mark_slot] = 1.0
    stream = np.zeros((n_beats, ddcl_constants.STREAM_DIM), dtype=np.float32)
    stream[:, 0] = float(meter)
    return ddcl_datasets.DdclChart(
        song_key=song_key,
        difficulty=difficulty,
        meter=meter,
        beat_audio=np.zeros((0,), dtype=np.float16),
        stream=stream,
        slots=slots,
        memlen=0,
        gt_times_sec=np.array(gt_times or [], dtype=np.float64),
    )


def test_stage1_song_key_guard_allows_id_title_and_blocks_ood(
    tmp_path: pathlib.Path,
) -> None:
    id_chart = _make_stage1_chart("lobster_roll/cute_turn", "Hard", 8, 4)
    ood_chart = _make_stage1_chart("fraxtil_cute/song", "Hard", 8, 4)
    bs_chart = _make_stage1_chart("cute\\song", "Hard", 8, 4)

    teacher_cache_guard.validate_chart_song_keys([id_chart], context="s1_test")
    with pytest.raises(PermissionError, match="cute"):
        teacher_cache_guard.validate_chart_song_keys([ood_chart], context="s1_test")
    with pytest.raises(PermissionError, match="cute"):
        teacher_cache_guard.validate_chart_song_keys([bs_chart], context="s1_test")

    id_npz = tmp_path / "id_bundle.npz"
    np.savez(id_npz, song_keys=np.array(["lobster_roll/cute_turn"]))
    teacher_cache_guard.validate_stage1_teacher_inputs(
        input_bundles=[id_npz], val_verify_npz=id_npz
    )

    bad_song_npz = tmp_path / "clean_bundle.npz"
    np.savez(bad_song_npz, song_keys=np.array(["fraxtil_cute/song"]))
    with pytest.raises(PermissionError, match="cute"):
        teacher_cache_guard.validate_stage1_teacher_inputs(input_bundles=[bad_song_npz])


def test_deduplicate_identical_stage1_charts(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import dataclasses

    from stepcovnet.dataset_prep import models as prep_models

    c1 = _make_stage1_chart("pack/gravity_blast", "Beginner", 3, 4, gt_times=[0.5, 1.0])
    c1_dup = _make_stage1_chart(
        "pack/gravity_blast", "beginner", 3, 4, gt_times=[0.5, 1.0]
    )
    c1_tol = _make_stage1_chart(
        "pack/gravity_blast", "beginner", 3, 4, gt_times=[0.5, 1.0 + 5e-7]
    )
    c2 = _make_stage1_chart("lobster_roll/cute_turn", "Hard", 8, 4)

    deduped = teacher_cache_guard.deduplicate_identical_stage1_charts(
        [c1, c1_dup, c1_tol, c2], label="group[0]"
    )
    assert deduped == [c1, c2]
    assert (
        "[teacher_cache] deduplicated 2 identical duplicate chart(s) in group[0]"
        in capsys.readouterr().out
    )

    bad_stream = c1.stream.copy()
    bad_stream[0, 1] = 180.0
    bad_hold = np.zeros((4, constants.N_SLOTS), dtype=np.float32)
    for bad in (
        _make_stage1_chart("pack/gravity_blast", "beginner", 3, 5, gt_times=[0.5, 1.0]),
        _make_stage1_chart(
            "pack/gravity_blast", "beginner", 3, 4, mark_slot=1, gt_times=[0.5, 1.0]
        ),
        _make_stage1_chart("pack/gravity_blast", "beginner", 3, 4, gt_times=[0.5, 2.0]),
        dataclasses.replace(c1, memlen=7),
        dataclasses.replace(c1, offset_sec=0.25),
        dataclasses.replace(c1, bpm_segments=(prep_models.BpmSegment(0.0, 140.0),)),
        dataclasses.replace(
            c1,
            timing_segments=(
                prep_models.TimingSegment(
                    start_beat=0.0, start_time_sec=0.0, bpm=140.0
                ),
            ),
        ),
        dataclasses.replace(c1, stream=bad_stream),
        dataclasses.replace(c1, hold_start_slots=bad_hold),
        dataclasses.replace(c1, beat_activations=np.zeros((4, 2), dtype=np.float32)),
        dataclasses.replace(c1, transient_features=np.zeros((4, 2), dtype=np.float32)),
    ):
        with pytest.raises(ValueError, match="conflicting chart data"):
            teacher_cache_guard.deduplicate_identical_stage1_charts([c1, bad])
    c_opt_a = dataclasses.replace(c1, hold_start_slots=bad_hold)
    c_opt_b = dataclasses.replace(c1, hold_start_slots=bad_hold.copy())
    c_opt_c = dataclasses.replace(c1, hold_start_slots=bad_hold + 1.0)
    assert teacher_cache_guard.deduplicate_identical_stage1_charts(
        [c_opt_a, c_opt_b]
    ) == [c_opt_a]
    with pytest.raises(ValueError, match="conflicting chart data"):
        teacher_cache_guard.deduplicate_identical_stage1_charts([c_opt_a, c_opt_c])


def test_stage1_run_cache_dedups_before_parity_check(tmp_path: pathlib.Path) -> None:
    from stepcovnet.stage1 import config, datasets, evaluation, teacher_cache

    c1 = _make_stage1_chart("pack/gravity_blast", "Beginner", 3, 4, gt_times=[0.5, 1.0])
    c1_dup = _make_stage1_chart(
        "pack/gravity_blast", "beginner", 3, 4, gt_times=[0.5, 1.0]
    )
    c2 = _make_stage1_chart("lobster_roll/cute_turn", "Hard", 8, 4)
    exp = config.ItgptExperimentConfig(
        dataset=config.ItgptDatasetConfig(
            training_index_path=str(tmp_path / "idx.json"),
            data_root=str(tmp_path),
            max_beats=64,
            audio_feature_type="mert",
            n_frames_per_beat=24,
        ),
        model=config.ItgptModelConfig(d_model=8, n_heads=2, n_enc_layers=1),
        run=config.ItgptRunConfig(epoch=1, model_output_dir=str(tmp_path / "out")),
    )
    cfg_p = tmp_path / "cfg.json"
    cfg_p.write_text(json.dumps(exp.as_dict()), encoding="utf-8")
    out_npz = tmp_path / "out.npz"
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[c1, c1_dup, c2], autospec=True
        ),
        mock.patch.object(
            teacher_cache, "load_stage1_model", return_value=object(), autospec=True
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_slots_and_holds",
            side_effect=lambda _m, chs, **_kw: (
                [np.full((c.n_beats, constants.N_SLOTS), 0.1, np.float32) for c in chs],
                None,
                None,
            ),
            autospec=True,
        ),
    ):
        report = teacher_cache.run_cache_teacher_probs(
            config_path=cfg_p,
            checkpoints=[tmp_path / "m.pt"],
            output_path=out_npz,
            device="cpu",
            precision="fp32",
        )
    assert report["n_charts"] == 2
    assert report["matched_charts"] == 2

    # Multi-group and input_bundles modes also dedup identical duplicate charts.
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[c1, c1_dup, c2], autospec=True
        ),
        mock.patch.object(
            teacher_cache, "load_stage1_model", return_value=object(), autospec=True
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_slots_and_holds",
            side_effect=lambda _m, chs, **_kw: (
                [np.full((c.n_beats, constants.N_SLOTS), 0.1, np.float32) for c in chs],
                None,
                None,
            ),
            autospec=True,
        ),
    ):
        rep_grp = teacher_cache.run_cache_teacher_probs(
            groups=[f"{cfg_p}::{tmp_path / 'm.pt'}"],
            output_path=tmp_path / "grp.npz",
            device="cpu",
            precision="fp32",
        )
    assert rep_grp["n_charts"] == 2

    with mock.patch.object(
        datasets, "load_split_charts", return_value=[c1, c1_dup, c2], autospec=True
    ):
        rep_bun = teacher_cache.run_cache_teacher_probs(
            config_path=cfg_p,
            input_bundles=[out_npz],
            output_path=tmp_path / "bun.npz",
        )
    assert rep_bun["n_charts"] == 2

    # Assert safeguard raises AssertionError if calibration alters inactive slots.
    with (
        mock.patch.object(
            datasets, "load_split_charts", return_value=[c1, c2], autospec=True
        ),
        mock.patch.object(
            teacher_cache, "load_stage1_model", return_value=object(), autospec=True
        ),
        mock.patch.object(
            evaluation,
            "predict_charts_slots_and_holds",
            side_effect=lambda _m, chs, **_kw: (
                [np.full((c.n_beats, constants.N_SLOTS), 0.1, np.float32) for c in chs],
                None,
                None,
            ),
            autospec=True,
        ),
        mock.patch.object(
            teacher_cache,
            "verify_cached_bundle_parity",
            return_value={"inactive_slot_max_abs_diff": 0.25},
            autospec=True,
        ),
        pytest.raises(AssertionError, match="modified inactive slots"),
    ):
        teacher_cache.run_cache_teacher_probs(
            config_path=cfg_p,
            checkpoints=[tmp_path / "m.pt"],
            output_path=tmp_path / "bad_cal.npz",
            device="cpu",
            precision="fp32",
            calibrate_active_slots=True,
        )
